#!/usr/bin/env python3
"""Cross-platform accelerator inventory and Colibri backend policy.

The module is intentionally dependency-free.  It asks the native operating
system and installed runtimes what they can actually execute; a display adapter
alone is never treated as proof that an inference backend is usable.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path


SOFTWARE_GPU_MARKERS = (
    "llvmpipe", "lavapipe", "swiftshader", "software rasterizer", "microsoft basic",
)


def _capture(command, timeout=8):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout,
                                check=False, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def _vendor(name):
    lowered = name.lower()
    for marker, vendor in (("nvidia", "NVIDIA"), ("geforce", "NVIDIA"),
                           ("radeon", "AMD"), ("advanced micro", "AMD"),
                           ("intel", "Intel"), ("apple", "Apple"),
                           ("qualcomm", "Qualcomm"), ("microsoft", "Microsoft")):
        if marker in lowered:
            return vendor
    return "unknown"


def parse_vulkan_summary(text):
    """Parse the stable key/value portion of ``vulkaninfo --summary``."""
    devices = []
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        match = re.fullmatch(r"GPU(\d+):", line)
        if match:
            if current and current.get("name"):
                devices.append(current)
            current = {"index": int(match.group(1)), "backend": "vulkan"}
            continue
        if current is None or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if key == "deviceName":
            current["name"] = value
        elif key == "deviceType":
            current["type"] = value.removeprefix("PHYSICAL_DEVICE_TYPE_").lower()
        elif key == "apiVersion":
            current["api_version"] = value
        elif key == "driverName":
            current["driver"] = value
        elif key == "driverInfo":
            current["driver_info"] = value
    if current and current.get("name"):
        devices.append(current)
    for device in devices:
        name = device["name"]
        dtype = device.get("type", "unknown")
        device["vendor"] = _vendor(name + " " + device.get("driver", ""))
        device["software"] = dtype == "cpu" or any(
            marker in name.lower() for marker in SOFTWARE_GPU_MARKERS
        )
        device["compute"] = True
    return devices


def discover_vulkan(capture=_capture):
    text = capture(["vulkaninfo", "--summary"])
    devices = parse_vulkan_summary(text)
    loader = bool(text) or bool(ctypes.util.find_library("vulkan"))
    if sys.platform == "win32" and not loader:
        loader = Path(os.environ.get("WINDIR", r"C:\Windows"), "System32", "vulkan-1.dll").is_file()
    return {"available": bool(devices), "loader": loader, "devices": devices,
            "hardware_devices": [item for item in devices if not item["software"]]}


def discover_openvino():
    try:
        import openvino as ov
        core = ov.Core()
        devices = []
        for identifier in core.available_devices:
            try:
                name = str(core.get_property(identifier, "FULL_DEVICE_NAME"))
            except Exception:
                name = identifier
            kind = identifier.split(".", 1)[0].lower()
            devices.append({"id": identifier, "name": name, "type": kind,
                            "vendor": _vendor(name), "compute": True, "software": False})
        return {"available": bool(devices), "devices": devices}
    except (ImportError, RuntimeError, OSError):
        return {"available": False, "devices": []}


def _windows_displays(capture):
    script = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterCompatibility,DriverVersion,Status,AdapterRAM,PNPDeviceID | "
        "ConvertTo-Json -Compress"
    )
    raw = capture(["powershell", "-NoProfile", "-NonInteractive", "-Command", script])
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    rows = parsed if isinstance(parsed, list) else [parsed]
    result = []
    for index, row in enumerate(rows):
        name = str(row.get("Name") or "").strip()
        if not name:
            continue
        result.append({"index": index, "name": name,
                       "vendor": str(row.get("AdapterCompatibility") or _vendor(name)),
                       "driver": str(row.get("DriverVersion") or ""),
                       "status": str(row.get("Status") or "unknown"),
                       "total_bytes": int(row.get("AdapterRAM") or 0),
                       "pnp_id": str(row.get("PNPDeviceID") or "")})
    return result


def _linux_displays(capture):
    text = capture(["lspci", "-D"])
    result = []
    for line in text.splitlines():
        if not re.search(r"VGA compatible controller|3D controller|Display controller", line, re.I):
            continue
        name = line.split(": ", 1)[-1].strip()
        result.append({"index": len(result), "name": name, "vendor": _vendor(name),
                       "status": "present"})
    return result


def _mac_displays(capture):
    raw = capture(["system_profiler", "SPDisplaysDataType", "-json"])
    try:
        rows = json.loads(raw).get("SPDisplaysDataType", []) if raw else []
    except ValueError:
        rows = []
    result = []
    for row in rows:
        name = str(row.get("sppci_model") or row.get("_name") or "").strip()
        if not name:
            continue
        metal = str(row.get("spdisplays_metal") or "").lower()
        result.append({"index": len(result), "name": name, "vendor": _vendor(name),
                       "status": "present", "metal": "unsupported" not in metal})
    return result


def discover_displays(system=None, capture=_capture):
    system = system or platform.system()
    if system == "Windows":
        return _windows_displays(capture)
    if system == "Darwin":
        return _mac_displays(capture)
    if system == "Linux":
        return _linux_displays(capture)
    return []


def _merge_gpus(displays, vulkan_devices, openvino_devices, metal_available):
    result = []

    def normalized(name):
        return re.sub(r"[^a-z0-9]+", "", name.lower())

    def find(name):
        needle = normalized(name)
        for item in result:
            known = normalized(item["name"])
            if needle == known or (len(needle) > 8 and (needle in known or known in needle)):
                return item
        return None

    for display in displays:
        item = dict(display)
        item["backends"] = []
        item["software"] = any(marker in item["name"].lower() for marker in SOFTWARE_GPU_MARKERS)
        result.append(item)
    for vk in vulkan_devices:
        item = find(vk["name"])
        if item is None:
            item = {"index": len(result), "name": vk["name"], "vendor": vk["vendor"],
                    "backends": [], "software": vk["software"]}
            result.append(item)
        item["vulkan_index"] = vk["index"]
        item["vulkan_type"] = vk.get("type", "unknown")
        item["vulkan_api"] = vk.get("api_version", "")
        item["vulkan_driver"] = vk.get("driver", "")
        if "vulkan" not in item["backends"]:
            item["backends"].append("vulkan")
        item["software"] = bool(vk["software"])
    for ov in openvino_devices:
        if ov["type"] not in ("gpu", "npu"):
            continue
        item = find(ov["name"])
        if item is None:
            item = {"index": len(result), "name": ov["name"], "vendor": ov["vendor"],
                    "backends": [], "software": False}
            result.append(item)
        item["openvino_id"] = ov["id"]
        if "openvino" not in item["backends"]:
            item["backends"].append("openvino")
    if metal_available:
        for item in result:
            if item.get("metal", True) and not item["software"] and "metal" not in item["backends"]:
                item["backends"].append("metal")
    return result


def discover_hardware(system=None, capture=_capture, openvino=None):
    system = system or platform.system()
    vulkan = discover_vulkan(capture)
    openvino = discover_openvino() if openvino is None else openvino
    displays = discover_displays(system, capture)
    metal_available = system == "Darwin" and any(row.get("metal", True) for row in displays)
    gpus = _merge_gpus(displays, vulkan["devices"], openvino["devices"], metal_available)
    tpu_endpoint = os.environ.get("COLI_TPU_ENDPOINT")
    return {
        "schema_version": 1,
        "os": {"name": system, "release": platform.release(),
               "architecture": platform.machine()},
        "cpu": {"available": True, "name": platform.processor() or platform.machine(),
                "logical_cores": os.cpu_count() or 1},
        "gpus": gpus,
        "vulkan": vulkan,
        "openvino": openvino,
        "metal": {"available": metal_available,
                  "devices": [row for row in displays if row.get("metal", True)] if metal_available else []},
        "npu": {"available": any(item["type"] == "npu" for item in openvino["devices"]),
                "devices": [item for item in openvino["devices"] if item["type"] == "npu"]},
        "tpu": {"available": bool(tpu_endpoint or ctypes.util.find_library("edgetpu")),
                "endpoint": tpu_endpoint, "integrated": False},
    }


def _json_output(raw, default):
    for line in reversed(raw.splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return default


def discover_frameworks(capture=_capture, deep=False, python_executable=None):
    """Inventory optional AI frameworks; deep probes run in isolated processes."""
    python_executable = str(python_executable or sys.executable)
    modules = {
        "torch": "torch", "tensorflow": "tensorflow", "jax": "jax",
        "onnxruntime": "onnxruntime", "openvino": "openvino", "mlx": "mlx",
        "sklearn": "sklearn", "torch_directml": "torch_directml",
        "torch_xla": "torch_xla", "safetensors": "safetensors", "max": "max",
    }
    if os.path.normcase(python_executable) == os.path.normcase(sys.executable):
        installed = {name: importlib.util.find_spec(module) is not None
                     for name, module in modules.items()}
    else:
        module_probe = (
            "import importlib.util,json; m=" + repr(modules) + "; "
            "print(json.dumps({k:importlib.util.find_spec(v) is not None for k,v in m.items()}))"
        )
        installed = _json_output(capture([python_executable, "-c", module_probe]), {})
    result = {name: {"installed": bool(installed.get(name)), "accelerators": []}
              for name in modules}
    if not deep:
        return result

    if result["torch"]["installed"]:
        script = r'''
import json, torch
r={"version":str(torch.__version__),"accelerators":[]}
if getattr(torch,"cuda",None) and torch.cuda.is_available():
  for i in range(torch.cuda.device_count()):
    p=torch.cuda.get_device_properties(i)
    r["accelerators"].append({"type":"cuda","index":i,"name":p.name,"total_bytes":p.total_memory})
xpu=getattr(torch,"xpu",None)
if xpu and xpu.is_available():
  for i in range(xpu.device_count()): r["accelerators"].append({"type":"xpu","index":i,"name":xpu.get_device_name(i)})
mps=getattr(getattr(torch,"backends",None),"mps",None)
if mps and mps.is_available(): r["accelerators"].append({"type":"mps","index":0,"name":"Apple Metal Performance Shaders"})
print(json.dumps(r))
'''
        probe = _json_output(capture([python_executable, "-c", script]), {})
        result["torch"].update(probe)
    if result["torch_directml"]["installed"]:
        script = r'''
import json, torch_directml
d=torch_directml.device()
name="DirectML device"
try: name=torch_directml.device_name(0).rstrip("\x00")
except Exception: pass
print(json.dumps({"accelerators":[{"type":"directml","index":0,"name":name,"torch_device":str(d)}]}))
'''
        probe = _json_output(capture([python_executable, "-c", script]), {})
        result["torch_directml"].update(probe)
        if probe.get("accelerators") and result["torch"]["installed"]:
            result["torch"]["accelerators"].extend(probe["accelerators"])
    if result["onnxruntime"]["installed"]:
        script = "import json,onnxruntime as o; print(json.dumps({'version':o.__version__,'providers':o.get_available_providers()}))"
        result["onnxruntime"].update(
            _json_output(capture([python_executable, "-c", script]), {}))
    if result["jax"]["installed"]:
        script = "import json,jax; print(json.dumps({'version':jax.__version__,'accelerators':[{'type':d.platform,'index':d.id,'name':d.device_kind} for d in jax.devices()]}))"
        result["jax"].update(_json_output(capture([python_executable, "-c", script]), {}))
    if result["tensorflow"]["installed"]:
        script = "import json,tensorflow as t; print(json.dumps({'version':t.__version__,'accelerators':[{'type':d.device_type.lower(),'name':d.name} for d in t.config.list_physical_devices() if d.device_type!='CPU']}))"
        result["tensorflow"].update(
            _json_output(capture([python_executable, "-c", script]), {}))
    return result


def _framework_accelerators(frameworks):
    candidates = []
    priorities = {"tpu": 100, "mps": 95, "xpu": 90, "rocm": 90,
                  "cuda": 85, "gpu": 80, "directml": 75}
    for framework, info in frameworks.items():
        for accelerator in info.get("accelerators", []):
            kind = str(accelerator.get("type", "unknown")).lower()
            name = str(accelerator.get("name", kind))
            if kind == "cuda" and "amd" in name.lower():
                kind = "rocm"
            candidates.append((priorities.get(kind, 50), framework, kind, accelerator))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def plan_ai_workloads(inventory, frameworks, inference_selection, physical_cores,
                      utilization="adaptive"):
    """Create one placement plan for the complete local AI lifecycle."""
    if utilization not in ("efficient", "adaptive", "full"):
        raise ValueError("utilization must be efficient, adaptive, or full")
    cores = max(1, int(physical_cores))
    threads = max(1, cores // 2) if utilization == "efficient" else cores
    memory_fraction = {"efficient": 0.70, "adaptive": 0.88, "full": 0.95}[utilization]
    accelerator_candidates = _framework_accelerators(frameworks)
    training = None
    if accelerator_candidates:
        _, framework, kind, device = accelerator_candidates[0]
        training = {"target": kind, "framework": framework, "device": device,
                    "reason": f"installed {framework} {kind} adapter"}
    else:
        cpu_framework = next((name for name in ("torch", "jax", "tensorflow", "sklearn")
                              if frameworks.get(name, {}).get("installed")), None)
        training = {"target": "cpu", "framework": cpu_framework,
                    "reason": "no installed training accelerator adapter; CPU remains correct"}

    quant_framework = "torch" if frameworks.get("torch", {}).get("installed") else None
    quant_target = training["target"] if quant_framework and training["framework"] == "torch" else "cpu"
    quant_device = training.get("device") if quant_target != "cpu" else None
    media = dict(training)
    media["reason"] = (
        f"installed {training['framework']} {training['target']} adapter for denoising, "
        "attention, and decoder graphs" if training.get("framework") else
        "no installed media framework adapter; CPU remains available"
    )
    return {
        "schema_version": 1,
        "utilization": utilization,
        "limits": {"cpu_threads": threads, "ram_fraction": memory_fraction,
                   "safety_headroom": utilization != "full"},
        "activities": {
            "data-preparation": {"target": "cpu+ram", "framework": None,
                                 "reason": "I/O, parsing, and tokenization stay near host memory"},
            "machine-learning": dict(training),
            "training": dict(training),
            "fine-tuning": dict(training),
            "image-generation": dict(media),
            "video-generation": dict(media),
            "quantization": {"target": quant_target, "framework": quant_framework,
                             "device": quant_device,
                             "reason": "per-shard quantization with bounded host/RAM staging"},
            "evaluation": {"target": inference_selection["backend"], "framework": "colibri",
                           "device": inference_selection.get("device"),
                           "reason": "use the same execution path being evaluated"},
            "inference": {"target": inference_selection["backend"], "framework": "colibri",
                          "device": inference_selection.get("device"),
                          "reason": inference_selection["reason"]},
            "max-graph-inference": {
                "target": "max" if frameworks.get("max", {}).get("installed") else inference_selection["backend"],
                "framework": "max" if frameworks.get("max", {}).get("installed") else "colibri",
                "device": inference_selection.get("device"),
                "reason": ("MAX graph compiler/runtime is installed" if frameworks.get("max", {}).get("installed")
                           else "MAX is not installed on this platform; use the native Colibri backend"),
            },
        },
        "unavailable": {
            "npu": not inventory["npu"]["available"],
            "tpu": not inventory["tpu"]["available"],
        },
    }


def environment_for_activity(plan, activity, env=None):
    if activity not in plan["activities"]:
        raise ValueError(f"unknown AI activity: {activity}")
    result = dict(env or {})
    placement = plan["activities"][activity]
    threads = str(plan["limits"]["cpu_threads"])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        result.setdefault(key, threads)
    result.setdefault("COLI_UTILIZATION", plan["utilization"])
    result.setdefault("COLI_AI_ACTIVITY", activity)
    result.setdefault("COLI_RAM_FRACTION", str(plan["limits"]["ram_fraction"]))
    target = placement["target"]
    device = placement.get("device") or {}
    result.setdefault("COLI_ACCELERATOR_TARGET", str(target))
    if placement.get("framework"):
        result.setdefault("COLI_AI_FRAMEWORK", str(placement["framework"]))
    if "index" in device:
        result.setdefault("COLI_DEVICE_INDEX", str(device["index"]))
    if device.get("torch_device"):
        result.setdefault("COLI_TORCH_DEVICE", str(device["torch_device"]))
    if target == "mps":
        result.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    elif target in ("cuda", "rocm") and "index" in device:
        result.setdefault("CUDA_VISIBLE_DEVICES", str(device["index"]))
    elif target == "xpu" and "index" in device:
        result.setdefault("ONEAPI_DEVICE_SELECTOR", f"level_zero:{device['index']}")
    elif target == "tpu":
        result.setdefault("PJRT_DEVICE", "TPU")
    return result


def engine_capabilities(engine):
    defaults = {"cpu": True, "vulkan": False, "openvino": False,
                "metal": False, "cuda": False}
    path = Path(engine)
    if not path.is_file():
        return defaults
    raw = _capture([str(path), "--capabilities"], timeout=4)
    try:
        parsed = json.loads(raw)
    except ValueError:
        return defaults
    return {key: bool(parsed.get(key, defaults[key])) for key in defaults}


def select_backend(inventory, capabilities=None, requested="auto"):
    """Choose a usable compiled backend; never select a software Vulkan GPU."""
    capabilities = capabilities or {"cpu": True, "vulkan": True,
                                     "openvino": True, "metal": True, "cuda": False}
    requested = (requested or "auto").lower()
    candidates = []
    if capabilities.get("metal") and inventory["metal"]["available"]:
        candidates.append((100, "metal", None, "Metal GPU with unified-memory expert execution"))
    for device in inventory["vulkan"]["hardware_devices"]:
        score = 90 if device.get("type") == "discrete_gpu" else 80
        if capabilities.get("vulkan"):
            candidates.append((score, "vulkan", str(device["index"]),
                               f"hardware Vulkan compute device: {device['name']}"))
    ov_devices = inventory["openvino"]["devices"]
    if capabilities.get("openvino"):
        for kind, score in (("gpu", 85), ("npu", 75)):
            matching = [item for item in ov_devices if item["type"] == kind]
            if matching:
                candidates.append((score, "openvino", matching[0]["id"],
                                   f"OpenVINO {kind.upper()} device: {matching[0]['name']}"))
    candidates.append((10, "cpu", None, "portable CPU completion path"))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if requested == "auto":
        score, backend, device, reason = candidates[0]
        return {"requested": requested, "backend": backend, "device": device,
                "reason": reason, "score": score, "fallback": backend == "cpu"}
    if requested not in ("cpu", "vulkan", "openvino", "metal"):
        raise ValueError("backend must be auto, cpu, vulkan, openvino, or metal")
    matching = [item for item in candidates if item[1] == requested]
    if not matching:
        raise ValueError(f"{requested} was requested but no compatible compiled device is available")
    score, backend, device, reason = matching[0]
    return {"requested": requested, "backend": backend, "device": device,
            "reason": reason, "score": score, "fallback": False}


def environment_for_backend(selection, physical_cores, utilization="adaptive", env=None):
    """Translate placement into runtime controls while respecting user overrides."""
    if utilization not in ("efficient", "adaptive", "full"):
        raise ValueError("utilization must be efficient, adaptive, or full")
    result = dict(env or {})
    backend = selection["backend"]
    result["COLI_BACKEND"] = backend
    result.setdefault("COLI_UTILIZATION", utilization)
    cores = max(1, int(physical_cores))
    if utilization == "efficient":
        threads = max(1, cores // 2)
    elif utilization == "adaptive" and backend != "cpu":
        threads = max(2, cores // 4)
    else:
        threads = cores
    if "COLI_NO_OMP_TUNE" not in result:
        result.setdefault("OMP_NUM_THREADS", str(threads))
        result.setdefault("OMP_DYNAMIC", "FALSE")
    if backend == "vulkan":
        if selection.get("device") is not None:
            result.setdefault("COLI_VULKAN_DEVICE", str(selection["device"]))
        result.setdefault("COLI_VULKAN_ALLOW_SOFTWARE", "0")
    elif backend == "openvino":
        result.setdefault("COLI_OPENVINO_DEVICE", selection.get("device") or "AUTO")
        # Accuracy is the default. Full mode is an explicit request to prioritize
        # throughput and may choose lower precision on capable devices.
        result.setdefault("COLI_OPENVINO_MODE", "performance" if utilization == "full" else "accuracy")
    elif backend == "metal":
        result.setdefault("COLI_METAL", "1")
        result.setdefault("COLI_NO_OMP_TUNE", "1")
        result.setdefault("PIPE", "1")
    return result
