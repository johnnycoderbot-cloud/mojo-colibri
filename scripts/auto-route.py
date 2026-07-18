#!/usr/bin/env python3
"""Choose, calibrate, and launch the best installed runtime for a model."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "c"))

from hardware import discover_hardware
from model_router import (RUNTIMES, default_cache_path, discover_adapters,
                          inspect_model, load_route_cache, model_fingerprint,
                          record_failure, record_measurement, route_model,
                          save_route_cache)
from resource_plan import physical_cpu_count


def _json_from_output(raw):
    try:
        return json.loads(raw)
    except ValueError:
        pass
    starts = [index for index, character in enumerate(raw) if character in "[{"]
    for index in starts:
        try:
            return json.loads(raw[index:])
        except ValueError:
            continue
    raise ValueError("command did not return JSON")


def _candidate_list(route):
    return [route["selected"]] + list(route["fallbacks"])


def _adapter_environment(adapter, route=None, args=None):
    env = dict(os.environ)
    if adapter.get("variant") == "fable-moe":
        env.setdefault("GGML_CUDA_REGISTER_HOST", "1")
        env.setdefault("GGML_SCHED_PREFETCH_EXPERTS", "1")
    if adapter.get("mode") == "token-oracle" and route:
        env["SNAP"] = route["model"]["reference"]
        if args:
            env["COLI_ORACLE_MIN_MATCH"] = str(args.oracle_min_match)
            env["COLI_ORACLE_REQUIRE_FIRST"] = (
                "0" if args.allow_first_token_mismatch else "1"
            )
    return env


def _llama_metrics(raw, prompt_tokens, generation_tokens):
    data = _json_from_output(raw)
    records = data if isinstance(data, list) else data.get("results", [data])
    prompt_rate = None
    generation_rate = None
    for record in records:
        if not isinstance(record, dict):
            continue
        rate = record.get("avg_ts", record.get("tokens_per_second"))
        if rate is None:
            continue
        if int(record.get("n_prompt", 0) or 0) > 0:
            prompt_rate = float(rate)
        if int(record.get("n_gen", 0) or 0) > 0:
            generation_rate = float(rate)
    if not prompt_rate and not generation_rate:
        raise ValueError("llama-bench JSON had no throughput fields")
    if prompt_rate and generation_rate:
        seconds = prompt_tokens / prompt_rate + generation_tokens / generation_rate
        mixed = (prompt_tokens + generation_tokens) / seconds
    else:
        mixed = prompt_rate or generation_rate
    return {"prompt_tokens_per_second": prompt_rate,
            "generation_tokens_per_second": generation_rate,
            "mixed_tokens_per_second": mixed}


def calibrate(route, inventory, cache, args):
    model = route["model"]
    candidates = _candidate_list(route)
    runtimes = {}
    for candidate in candidates:
        runtimes.setdefault(candidate["runtime"], []).append(candidate)
    attempts = []

    for adapter in runtimes.get("onnxruntime", []):
        command = [adapter["python"], str(ROOT / "scripts" / "run-onnx.py"),
                   "--model", model["artifact"], "--provider", adapter["provider"],
                   "--benchmark", "--warmup", str(args.warmup),
                   "--repetitions", str(args.repetitions)]
        if args.inputs:
            command += ["--inputs", args.inputs]
        completed = subprocess.run(command, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", check=False)
        attempt = {"adapter": adapter["id"], "command": command,
                   "returncode": completed.returncode}
        if completed.returncode == 0:
            report = _json_from_output(completed.stdout)
            value = float(report["metrics"]["runs_per_second"])
            record_measurement(cache, model, inventory, route["task"], adapter["id"],
                               "onnx_runs_per_second", value, report)
            attempt.update({"ok": True, "value": value,
                            "correctness": report.get("correctness")})
        else:
            detail = (completed.stderr or completed.stdout)[-2000:]
            record_failure(cache, model, inventory, route["task"], adapter["id"], detail)
            attempt.update({"ok": False, "error": detail})
        attempts.append(attempt)

    llama_candidates = runtimes.get("llama.cpp", [])
    if len(llama_candidates) >= 2 and model["kind"] == "gguf":
        for adapter in llama_candidates:
            if not adapter.get("bench"):
                continue
            command = [adapter["bench"], "-m", model["artifact"],
                       "-p", str(args.prompt_tokens), "-n", str(args.generation_tokens),
                       "-r", str(max(1, args.repetitions)), "-o", "json",
                       "-t", str(physical_cpu_count()), "-ngl", "-1", "-fitt", "512"]
            if args.cpu_moe_layers:
                command += ["-ncmoe", str(args.cpu_moe_layers)]
            completed = subprocess.run(command, capture_output=True, text=True,
                                       encoding="utf-8", errors="replace", check=False,
                                       env=_adapter_environment(adapter))
            attempt = {"adapter": adapter["id"], "command": command,
                       "returncode": completed.returncode}
            if completed.returncode == 0:
                metrics = _llama_metrics(completed.stdout, args.prompt_tokens,
                                         args.generation_tokens)
                value = metrics["mixed_tokens_per_second"]
                record_measurement(cache, model, inventory, route["task"], adapter["id"],
                                   "llama_mixed_tokens_per_second", value, metrics)
                attempt.update({"ok": True, "value": value, "metrics": metrics})
            else:
                detail = (completed.stderr or completed.stdout)[-2000:]
                record_failure(cache, model, inventory, route["task"], adapter["id"], detail)
                attempt.update({"ok": False, "error": detail})
            attempts.append(attempt)

    return attempts


def _iree_cache_path(model, backend):
    base = default_cache_path().parent / "iree"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{model_fingerprint(model)[:24]}-{backend}.vmfb"


def _prepare_iree(adapter, model, inventory, dry_run=False):
    if model["kind"] == "vmfb":
        return model["artifact"]
    backend = "vulkan-spirv" if inventory.get("vulkan", {}).get("hardware_devices") else "llvm-cpu"
    output = _iree_cache_path(model, backend)
    if output.is_file():
        return str(output)
    compiler = adapter.get("compile")
    if not compiler:
        raise RuntimeError("IREE compiler command is unavailable")
    source = model["artifact"]
    if model["kind"] == "onnx":
        importer = adapter.get("import_onnx")
        if not importer:
            raise RuntimeError("IREE ONNX importer is unavailable")
        source_path = output.with_suffix(".mlir")
        if not dry_run:
            subprocess.run([importer, source, "--opset-version", "17", "-o", source_path],
                           check=True)
        source = str(source_path)
    if not dry_run:
        subprocess.run([compiler, source, f"--iree-hal-target-backends={backend}",
                        "--iree-opt-level=O3", "-o", output], check=True)
    return str(output)


def build_command(adapter, route, args, inventory):
    model = route["model"]
    task = route["task"]
    extra = list(getattr(args, "extra", []) or [])
    if extra and extra[0] == "--":
        extra.pop(0)
    if adapter["runtime"] == "colibri":
        if adapter.get("mode") == "token-oracle":
            if not args.inputs:
                raise RuntimeError("OLMoE evaluation requires --inputs <token-oracle.json>")
            return [adapter["engine"], "auto", "auto", args.inputs] + extra
        action = "serve" if task == "serve" else "run"
        command = [sys.executable, adapter["cli"], action, "--model", model["reference"],
                   "--backend", args.device_backend, "--utilization", args.utilization]
        if action == "serve":
            command += ["--host", args.host, "--port", str(args.port)]
        else:
            command.append(args.prompt or "Hello")
        return command + extra

    if adapter["runtime"] == "onnxruntime":
        if task == "serve":
            raise RuntimeError("generic ONNX serving needs a model-specific request schema")
        command = [adapter["python"], str(ROOT / "scripts" / "run-onnx.py"),
                   "--model", model["artifact"], "--provider", adapter["provider"]]
        if args.inputs:
            command += ["--inputs", args.inputs]
        return command + extra

    if adapter["runtime"] == "llama.cpp":
        executable = adapter.get("server") if task == "serve" else adapter.get("cli")
        if not executable:
            raise RuntimeError(f"{adapter['id']} lacks the required executable")
        command = [executable, "-m", model["artifact"], "--threads",
                   str(physical_cpu_count()), "--fit", "on"]
        if task == "serve":
            command += ["--host", args.host, "--port", str(args.port)]
        else:
            command += ["--prompt", args.prompt or "Hello", "--n-predict", str(args.max_tokens)]
        if args.draft_model:
            if not adapter.get("features", {}).get("gemma4_mtp"):
                raise RuntimeError(f"{adapter['id']} does not expose draft-mtp")
            command += ["--spec-draft-model", args.draft_model, "--spec-type", "draft-mtp",
                        "--spec-draft-n-max", str(args.draft_tokens)]
        if args.cpu_moe_layers:
            command += ["--n-cpu-moe", str(args.cpu_moe_layers)]
        return command + extra

    if adapter["runtime"] == "iree":
        module = _prepare_iree(adapter, model, inventory,
                               dry_run=bool(getattr(args, "dry_run", False)))
        if task == "compile":
            return [sys.executable, "-c", f"print({module!r})"]
        runner = adapter.get("run")
        if not runner:
            raise RuntimeError("IREE runner command is unavailable")
        device = "vulkan" if inventory.get("vulkan", {}).get("hardware_devices") else "local-task"
        return [runner, f"--module={module}", f"--device={device}"] + extra

    if adapter["runtime"] == "max":
        action = "serve" if task == "serve" else "generate"
        command = [adapter["cli"], action, "--model", model["reference"]]
        if task == "serve":
            command += ["--host", args.host, "--port", str(args.port)]
        else:
            command += ["--prompt", args.prompt or "Hello"]
        return command + extra
    raise RuntimeError(f"unsupported runtime: {adapter['runtime']}")


def print_route(route):
    selected = route["selected"]
    print(f"model    : {route['model']['reference']} ({route['model']['kind']})")
    print(f"task     : {route['task']}")
    print(f"selected : {selected['id']}")
    print(f"reason   : {selected['compatibility_reason']}; {selected['selection_evidence']}")
    if selected.get("measurement"):
        measurement = selected["measurement"]
        print(f"measured : {measurement['value']:.4f} {measurement['metric']}")
    print(f"fallbacks: {', '.join(item['id'] for item in route['fallbacks']) or 'none'}")
    print(f"calibrate: {'yes' if route['calibration_needed'] else 'no'}")


def resolve_task(requested, model, command):
    if requested != "auto":
        return requested
    if command == "serve":
        return "serve"
    if model["kind"] in ("onnx", "mlir", "vmfb"):
        return "infer"
    return "generate"


def context(args):
    inventory = discover_hardware()
    adapters = discover_adapters(ROOT, args.engine)
    model = inspect_model(args.model)
    task = resolve_task(args.task, model, args.command)
    cache = load_route_cache(args.cache)
    route = route_model(model, adapters, inventory, task, args.runtime, cache)
    return inventory, adapters, cache, route


def run_with_fallback(route, inventory, cache, args):
    candidates = _candidate_list(route) if args.runtime == "auto" else [route["selected"]]
    errors = []
    for index, adapter in enumerate(candidates):
        try:
            command = build_command(adapter, route, args, inventory)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            errors.append(f"{adapter['id']}: {error}")
            record_failure(cache, route["model"], inventory, route["task"], adapter["id"], error)
            continue
        print(f"[AUTO ROUTE] {adapter['id']} ({index + 1}/{len(candidates)})", file=sys.stderr)
        print("[COMMAND] " + shlex.join(str(item) for item in command), file=sys.stderr)
        if args.dry_run:
            return 0
        try:
            returncode = subprocess.call(command, env=_adapter_environment(adapter, route, args))
        except OSError as error:
            returncode = 127
            errors.append(f"{adapter['id']}: {error}")
        if returncode == 0:
            save_route_cache(cache, args.cache)
            return 0
        reason = f"process exited with code {returncode}"
        errors.append(f"{adapter['id']}: {reason}")
        record_failure(cache, route["model"], inventory, route["task"], adapter["id"], reason)
        save_route_cache(cache, args.cache)
        if args.runtime != "auto":
            return returncode
        print(f"[FALLBACK] {reason}; trying the next compatible runtime", file=sys.stderr)
    print("all compatible runtimes failed:\n  " + "\n  ".join(errors), file=sys.stderr)
    return 1


def add_shared(parser, needs_model=True):
    if needs_model:
        parser.add_argument("model")
    parser.add_argument("--runtime", choices=RUNTIMES, default="auto")
    parser.add_argument("--task", choices=("auto", "generate", "serve", "infer",
                                           "compile", "embed", "evaluate"), default="auto")
    parser.add_argument("--engine", default=str(ROOT / "c" / ("glm.exe" if os.name == "nt" else "glm")))
    parser.add_argument("--cache", default=str(default_cache_path()))


def add_calibration(parser):
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--generation-tokens", type=int, default=64)
    parser.add_argument("--cpu-moe-layers", type=int, default=0)
    parser.add_argument("--inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    adapters_parser = subparsers.add_parser("adapters", help="show installed runtime adapters")
    adapters_parser.add_argument("--engine", default=str(ROOT / "c" / ("glm.exe" if os.name == "nt" else "glm")))
    adapters_parser.add_argument("--json", action="store_true")

    plan_parser = subparsers.add_parser("plan", help="show the selected path without launching")
    add_shared(plan_parser)
    plan_parser.add_argument("--json", action="store_true")

    calibrate_parser = subparsers.add_parser("calibrate", help="measure comparable installed paths")
    add_shared(calibrate_parser)
    add_calibration(calibrate_parser)
    calibrate_parser.add_argument("--json", action="store_true")

    for name, default_task in (("run", "auto"), ("serve", "serve")):
        launch = subparsers.add_parser(name, help=f"auto-select and {name} the model")
        add_shared(launch)
        launch.set_defaults(task=default_task)
        launch.add_argument("--prompt")
        launch.add_argument("--inputs")
        launch.add_argument("--host", default="127.0.0.1")
        launch.add_argument("--port", type=int, default=8000)
        launch.add_argument("--max-tokens", type=int, default=256)
        launch.add_argument("--draft-model")
        launch.add_argument("--draft-tokens", type=int, default=4)
        launch.add_argument("--cpu-moe-layers", type=int, default=0)
        launch.add_argument("--oracle-min-match", type=float, default=1.0)
        launch.add_argument("--allow-first-token-mismatch", action="store_true")
        launch.add_argument("--device-backend", choices=("auto", "cpu", "vulkan", "openvino", "metal"),
                            default="auto")
        launch.add_argument("--utilization", choices=("efficient", "adaptive", "full"),
                            default="adaptive")
        launch.add_argument("--dry-run", action="store_true")

    args, extra = parser.parse_known_args()
    if extra and args.command not in ("run", "serve"):
        parser.error("unrecognized arguments: " + " ".join(extra))
    args.extra = extra
    if hasattr(args, "oracle_min_match") and not 0.0 <= args.oracle_min_match <= 1.0:
        parser.error("--oracle-min-match must be between 0 and 1")
    if args.command == "adapters":
        adapters = discover_adapters(ROOT, args.engine)
        if args.json:
            print(json.dumps(adapters, indent=2))
        else:
            for adapter in adapters:
                detail = adapter.get("provider") or adapter.get("variant") or adapter.get("version", "")
                print(f"{adapter['id']:<42} {detail}")
        return 0

    inventory, adapters, cache, route = context(args)
    if args.command == "plan":
        if args.json:
            print(json.dumps(route, indent=2))
        else:
            print_route(route)
        return 0
    if args.command == "calibrate":
        attempts = calibrate(route, inventory, cache, args)
        save_route_cache(cache, args.cache)
        rerouted = route_model(route["model"], adapters, inventory, route["task"],
                               args.runtime, cache)
        report = {"attempts": attempts, "route": rerouted, "cache": args.cache}
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for attempt in attempts:
                state = f"{attempt.get('value'):.4f}" if attempt.get("ok") else "FAILED"
                print(f"{attempt['adapter']:<42} {state}")
            print_route(rerouted)
        return 0 if attempts and all(item.get("ok") for item in attempts) else 1

    # First launch calibrates only when at least two compatible paths can be
    # compared.  Unsupported calibrators are skipped; routing remains usable.
    if route["calibration_needed"]:
        calibration_args = argparse.Namespace(
            warmup=3, repetitions=3, prompt_tokens=512, generation_tokens=64,
            cpu_moe_layers=args.cpu_moe_layers, inputs=args.inputs,
        )
        attempts = calibrate(route, inventory, cache, calibration_args)
        if attempts:
            save_route_cache(cache, args.cache)
            route = route_model(route["model"], adapters, inventory, route["task"],
                                args.runtime, cache)
    return run_with_fallback(route, inventory, cache, args)


if __name__ == "__main__":
    raise SystemExit(main())
