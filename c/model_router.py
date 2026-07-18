#!/usr/bin/env python3
"""Zero-configuration model/runtime routing with measured-choice caching.

This module does not import optional AI frameworks into the controller process.
Each adapter is probed in an isolated subprocess so a broken vendor runtime
cannot make hardware discovery or the Colibri CLI unusable.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


RUNTIMES = ("auto", "colibri", "onnxruntime", "iree", "llama.cpp", "max")
ROUTE_CACHE_VERSION = 1


def _capture(command, timeout=12, env=None):
    try:
        completed = subprocess.run(
            [str(item) for item in command], capture_output=True, text=True,
            timeout=timeout, check=False, encoding="utf-8", errors="replace",
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return (completed.stdout or "") + (completed.stderr or "")


def _which(name, extra_dirs=()):
    found = shutil.which(name)
    if found:
        return str(Path(found).resolve())
    suffixes = (".exe", "") if os.name == "nt" else ("",)
    for directory in extra_dirs:
        for suffix in suffixes:
            candidate = Path(directory, name + suffix)
            if candidate.is_file():
                return str(candidate.resolve())
    return None


def _dedupe_paths(paths):
    result = []
    seen = set()
    for value in paths:
        if not value:
            continue
        try:
            normalized = os.path.normcase(str(Path(value).resolve()))
        except OSError:
            continue
        if normalized not in seen:
            seen.add(normalized)
            result.append(str(Path(value).resolve()))
    return result


def project_python_candidates(root):
    """Return Python interpreters that may own optional runtime packages."""
    root = Path(root)
    explicit = os.environ.get("COLI_AI_PYTHON")
    local = root / "c" / "mio_env" / ("Scripts" if os.name == "nt" else "bin")
    candidates = [explicit, sys.executable]
    for name in (("python.exe", "python") if os.name == "nt" else ("python3", "python")):
        candidates.append(str(local / name))
    return [item for item in _dedupe_paths(candidates) if Path(item).is_file()]


def _probe_python(python):
    script = r'''
import importlib.util, json
r={"python":__import__("sys").executable,"modules":{}}
for name in ("onnxruntime","onnx","iree.compiler","iree.runtime","max"):
  try:
    spec=importlib.util.find_spec(name)
  except (ImportError,AttributeError,ValueError):
    spec=None
  r["modules"][name]=bool(spec)
if r["modules"]["onnxruntime"]:
  try:
    import onnxruntime as ort
    r["onnxruntime"]={"version":ort.__version__,"providers":ort.get_available_providers()}
  except Exception as e:
    r["onnxruntime"]={"error":type(e).__name__+": "+str(e)}
print(json.dumps(r))
'''
    raw = _capture([python, "-c", script], timeout=15)
    for line in reversed(raw.splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {"python": python, "modules": {}, "error": "probe failed"}


def _llama_roots():
    roots = []
    explicit = os.environ.get("COLI_LLAMA_ROOTS", "")
    roots.extend(item for item in explicit.split(os.pathsep) if item)
    for variable in ("COLI_LLAMA_SERVER", "COLI_LLAMA_CLI", "COLI_LLAMA_BENCH"):
        value = os.environ.get(variable)
        if value:
            roots.append(str(Path(value).parent))
    for executable in ("llama-server", "llama-cli", "llama-bench"):
        value = shutil.which(executable)
        if value:
            roots.append(str(Path(value).parent))
    return _dedupe_paths(roots)


def _llama_variant(root):
    root = Path(root)
    server = _which("llama-server", [root])
    cli = _which("llama-cli", [root])
    bench = _which("llama-bench", [root])
    if not (server or cli or bench):
        return None
    probe = server or cli or bench
    version_text = _capture([probe, "--version"], timeout=8)
    first_line = next((line.strip() for line in version_text.splitlines()
                       if "version" in line.lower()), "unknown version")
    help_text = _capture([server, "--help"], timeout=10) if server else ""
    devices_text = _capture([bench, "--list-devices"], timeout=10) if bench else version_text
    lowered_devices = devices_text.lower()
    accelerators = []
    if "vulkan" in lowered_devices:
        accelerators.append("vulkan")
    if "cuda" in lowered_devices:
        accelerators.append("cuda")
    if "metal" in lowered_devices:
        accelerators.append("metal")
    if "sycl" in lowered_devices:
        accelerators.append("sycl")
    marker = ""
    readme = root / "README.md"
    if readme.is_file():
        try:
            marker = readme.read_text(encoding="utf-8", errors="replace")[:12000].lower()
        except OSError:
            marker = ""
    fable = "fable's moe-offload" in marker or "ggml_sched_prefetch_experts" in marker
    atomic = "turboquant" in marker and "gemma 4 mtp" in marker
    digest = hashlib.sha256(os.path.normcase(str(root)).encode()).hexdigest()[:8]
    variant = "fable-moe" if fable else ("atomic-turboquant" if atomic else "upstream")
    return {
        "id": f"llama.cpp:{variant}:{digest}", "runtime": "llama.cpp",
        "variant": variant, "available": True, "root": str(root),
        "server": server, "cli": cli, "bench": bench, "version": first_line,
        "accelerators": accelerators,
        "features": {
            "gemma4_mtp": "draft-mtp" in help_text,
            "dflash": "draft-dflash" in help_text,
            "fable_moe_prefetch": fable,
            "turboquant": atomic,
        },
        # The published Fable implementation registers POSIX mmap pages through
        # CUDA.  It is intentionally not advertised as a Windows/Vulkan win.
        "constraints": ({"os": ["Linux"], "accelerator": "cuda",
                         "workload": "large-batch MoE prefill with CPU experts"}
                        if fable else {}),
        "base_score": 100 if variant == "upstream" else 92,
    }


def discover_adapters(root, engine=None):
    """Discover runnable model engines, including isolated Python environments."""
    root = Path(root).resolve()
    engine = Path(engine or root / "c" / ("glm.exe" if os.name == "nt" else "glm"))
    adapters = []

    if engine.is_file():
        capabilities = {"cpu": True}
        raw = _capture([engine, "--capabilities"], timeout=5)
        try:
            capabilities.update(json.loads(raw.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            pass
        adapters.append({
            "id": "colibri", "runtime": "colibri", "available": True,
            "engine": str(engine), "cli": str(root / "c" / "coli"),
            "capabilities": capabilities, "architectures": ["glm"],
            "tasks": ["generate", "serve", "evaluate"], "base_score": 120,
        })

    olmoe = root / "c" / ("olmoe.exe" if os.name == "nt" else "olmoe")
    if olmoe.is_file():
        adapters.append({
            "id": "colibri:olmoe-oracle", "runtime": "colibri", "available": True,
            "engine": str(olmoe), "mode": "token-oracle",
            "architectures": ["olmoe"], "tasks": ["evaluate"], "base_score": 110,
        })

    for python in project_python_candidates(root):
        probe = _probe_python(python)
        ort = probe.get("onnxruntime", {})
        for provider in ort.get("providers", []):
            priorities = {
                "DmlExecutionProvider": 105, "OpenVINOExecutionProvider": 102,
                "QNNExecutionProvider": 101, "MIGraphXExecutionProvider": 100,
                "CoreMLExecutionProvider": 100, "ROCMExecutionProvider": 98,
                "CUDAExecutionProvider": 96, "CPUExecutionProvider": 45,
            }
            provider_key = provider.removesuffix("ExecutionProvider").lower()
            adapters.append({
                "id": f"onnxruntime:{provider_key}:{hashlib.sha256(python.encode()).hexdigest()[:8]}",
                "runtime": "onnxruntime", "available": True, "python": python,
                "provider": provider, "version": ort.get("version", "unknown"),
                "base_score": priorities.get(provider, 70),
                "features": {"windows_ml_family": platform.system() == "Windows",
                             "directml": provider == "DmlExecutionProvider"},
            })
        modules = probe.get("modules", {})
        python_bin = str(Path(python).parent)
        python_iree_compile = _which("iree-compile", [python_bin])
        python_iree_import_onnx = _which("iree-import-onnx", [python_bin])
        python_iree_run = _which("iree-run-module", [python_bin])
        python_iree_bench = _which("iree-benchmark-module", [python_bin])
        if ((modules.get("iree.compiler") and python_iree_compile) or
                (modules.get("iree.runtime") and python_iree_run)):
            adapters.append({
                "id": f"iree:python:{hashlib.sha256(python.encode()).hexdigest()[:8]}",
                "runtime": "iree", "available": True, "python": python,
                "compiler_module": bool(modules.get("iree.compiler")),
                "runtime_module": bool(modules.get("iree.runtime")),
                "compile": python_iree_compile, "import_onnx": python_iree_import_onnx,
                "run": python_iree_run, "bench": python_iree_bench,
                "base_score": 78,
            })

    for root_dir in _llama_roots():
        variant = _llama_variant(root_dir)
        if variant:
            adapters.append(variant)

    iree_dirs = []
    if os.environ.get("COLI_IREE_ROOT"):
        iree_dirs.append(os.environ["COLI_IREE_ROOT"])
    iree_compile = _which("iree-compile", iree_dirs)
    iree_import_onnx = _which("iree-import-onnx", iree_dirs)
    iree_run = _which("iree-run-module", iree_dirs)
    iree_bench = _which("iree-benchmark-module", iree_dirs)
    if iree_compile or iree_run:
        adapters.append({
            "id": "iree:cli", "runtime": "iree", "available": True,
            "compile": iree_compile, "import_onnx": iree_import_onnx,
            "run": iree_run, "bench": iree_bench,
            "base_score": 80,
        })

    max_cli = _which("max")
    if max_cli:
        adapters.append({
            "id": "max", "runtime": "max", "available": True,
            "cli": max_cli, "version": _capture([max_cli, "--version"], timeout=8).strip(),
            "base_score": 88,
        })

    unique = {}
    for adapter in adapters:
        unique[adapter["id"]] = adapter
    return list(unique.values())


def inspect_model(reference):
    """Classify a local artifact or a remote model identifier without loading weights."""
    path = Path(reference).expanduser()
    result = {"reference": str(reference), "local": path.exists(), "kind": "repository",
              "artifact": str(reference), "config": {}}
    if not path.exists():
        return result
    path = path.resolve()
    result.update({"reference": str(path), "artifact": str(path)})
    if path.is_file():
        suffix = path.suffix.lower()
        result["kind"] = {".gguf": "gguf", ".onnx": "onnx", ".mlir": "mlir",
                          ".vmfb": "vmfb"}.get(suffix, "file")
        result["size_bytes"] = path.stat().st_size
        return result

    result["kind"] = "directory"
    container_path = path / "colibri_config.json"
    if container_path.is_file():
        try:
            result["container_config"] = json.loads(
                container_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            result["container_config"] = {}
    config_path = path / "config.json"
    if config_path.is_file():
        try:
            result["config"] = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    artifacts = {}
    for suffix, kind in (("*.gguf", "gguf"), ("*.onnx", "onnx"),
                         ("*.mlir", "mlir"), ("*.vmfb", "vmfb")):
        files = sorted(path.glob(suffix))
        if files:
            artifacts[kind] = [str(item.resolve()) for item in files]
    result["artifacts"] = artifacts
    if container_path.is_file():
        result["kind"] = "colibri"
    elif len(artifacts) == 1:
        kind, files = next(iter(artifacts.items()))
        if len(files) == 1:
            result["kind"] = kind
            result["artifact"] = files[0]
    elif list(path.glob("*.safetensors")) and config_path.is_file():
        result["kind"] = "safetensors"
    return result


def model_fingerprint(model):
    path = Path(model["reference"])
    payload = {"reference": model["reference"], "kind": model["kind"]}
    try:
        if path.is_file():
            stat = path.stat()
            payload.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        elif path.is_dir():
            marker = path / "config.json"
            if marker.is_file():
                stat = marker.stat()
                payload.update({"config_size": stat.st_size, "config_mtime_ns": stat.st_mtime_ns})
            payload["artifacts"] = model.get("artifacts", {})
    except OSError:
        pass
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def hardware_fingerprint(inventory):
    payload = {
        "os": inventory.get("os", {}), "cpu": inventory.get("cpu", {}),
        "gpus": [{key: item.get(key) for key in (
            "name", "vendor", "backends", "driver", "vulkan_api", "vulkan_driver"
        )}
                 for item in inventory.get("gpus", [])],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def default_cache_path():
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "colibri" / "routes.json"


def load_route_cache(path=None):
    path = Path(path or default_cache_path())
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") == ROUTE_CACHE_VERSION:
            return data
    except (OSError, ValueError):
        pass
    return {"schema_version": ROUTE_CACHE_VERSION, "measurements": {}, "failures": {}}


def save_route_cache(cache, path=None):
    path = Path(path or default_cache_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="routes-", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(cache, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def cache_key(model, inventory, task, adapter_id):
    return ":".join((model_fingerprint(model), hardware_fingerprint(inventory), task, adapter_id))


def record_measurement(cache, model, inventory, task, adapter_id, metric, value,
                       details=None):
    key = cache_key(model, inventory, task, adapter_id)
    cache.setdefault("measurements", {})[key] = {
        "metric": metric, "value": float(value), "details": details or {},
        "recorded_at": int(time.time()),
    }


def record_failure(cache, model, inventory, task, adapter_id, reason):
    key = cache_key(model, inventory, task, adapter_id)
    cache.setdefault("failures", {})[key] = {
        "reason": str(reason), "recorded_at": int(time.time()),
    }


def _compatibility(adapter, model, task, inventory):
    runtime = adapter["runtime"]
    kind = model["kind"]
    if runtime == "colibri":
        architecture = (model.get("container_config", {}).get("architecture") or
                        model.get("config", {}).get("model_type") or "glm").lower()
        architectures = [item.lower() for item in adapter.get("architectures", [])]
        architecture_ok = not architectures or architecture in architectures
        task_ok = task in adapter.get("tasks", ("generate", "serve", "evaluate"))
        detail = f"Colibri {architecture} container through {adapter['id']}"
        return kind == "colibri" and architecture_ok and task_ok, detail
    if runtime == "onnxruntime":
        return (kind == "onnx" and task in ("infer", "evaluate"),
                f"ONNX graph through {adapter.get('provider')}")
    if runtime == "iree":
        supported = kind in ("onnx", "mlir", "vmfb") and task in ("infer", "compile", "evaluate")
        if kind == "onnx" and not (adapter.get("import_onnx") and
                                    adapter.get("compile")):
            supported = False
        if kind == "mlir" and not adapter.get("compile"):
            supported = False
        if task != "compile" and not adapter.get("run"):
            supported = False
        return supported, "IREE AOT graph compiler/runtime"
    if runtime == "llama.cpp":
        if adapter.get("variant") == "fable-moe":
            if platform.system() != "Linux" or "cuda" not in adapter.get("accelerators", []):
                return False, "Fable patch is presently Linux/CUDA-only"
        return (kind == "gguf" and task in ("generate", "serve", "evaluate"),
                f"GGUF with {adapter.get('variant', 'llama.cpp')}")
    if runtime == "max":
        supported_kind = kind in ("repository", "safetensors", "gguf")
        return (supported_kind and task in ("generate", "serve", "embed", "evaluate"),
                "MAX supported-model pipeline")
    return False, "unknown runtime"


def route_model(model, adapters, inventory, task, requested="auto", cache=None):
    """Rank compatible adapters; cached same-metric measurements beat heuristics."""
    if requested not in RUNTIMES:
        raise ValueError(f"runtime must be one of: {', '.join(RUNTIMES)}")
    cache = cache or {"measurements": {}, "failures": {}}
    candidates = []
    rejected = []
    for adapter in adapters:
        if requested != "auto" and adapter["runtime"] != requested:
            continue
        compatible, reason = _compatibility(adapter, model, task, inventory)
        item = dict(adapter)
        item["compatibility_reason"] = reason
        if not compatible:
            rejected.append(item)
            continue
        key = cache_key(model, inventory, task, adapter["id"])
        measurement = cache.get("measurements", {}).get(key)
        failure = cache.get("failures", {}).get(key)
        item["measurement"] = measurement
        item["last_failure"] = failure
        item["score"] = int(item.get("base_score", 0))
        if failure and time.time() - failure.get("recorded_at", 0) < 86400:
            # A recent real launch/calibration failure must outrank optimistic
            # capability heuristics so automatic fallback is sticky.
            item["score"] -= 10000
        candidates.append(item)
    if not candidates:
        label = requested if requested != "auto" else model["kind"]
        raise ValueError(f"no installed compatible runtime for {label} ({task})")

    measured = [item for item in candidates if item.get("measurement")]
    metric_groups = {}
    for item in measured:
        metric_groups.setdefault(item["measurement"]["metric"], []).append(item)
    comparable = [group for group in metric_groups.values() if len(group) >= 2]
    for group in comparable:
        values = [item["measurement"]["value"] for item in group]
        high_is_good = not group[0]["measurement"]["metric"].endswith("latency_ms")
        ordered = sorted(set(values), reverse=high_is_good)
        for item in group:
            # Comparable measurements are the primary selector.  The base
            # score only breaks ties and ranks unmeasured paths.
            rank = ordered.index(item["measurement"]["value"])
            item["score"] += 1000 - rank * 100
            item["selection_evidence"] = (
                "cached measured winner" if rank == 0 else
                f"cached measurement rank {rank + 1}"
            )
    for item in candidates:
        item.setdefault("selection_evidence", "capability and format policy")
    candidates.sort(key=lambda item: (item["score"], item["id"]), reverse=True)
    return {
        "schema_version": 1, "requested": requested, "task": task,
        "model": model, "selected": candidates[0], "fallbacks": candidates[1:],
        "rejected": rejected,
        "calibration_needed": len(candidates) > 1 and len(comparable) == 0,
    }
