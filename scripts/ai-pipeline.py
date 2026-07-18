#!/usr/bin/env python3
"""Plan or launch any local AI workload with cross-platform resource placement."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "c"))

from hardware import (discover_frameworks, discover_hardware, engine_capabilities,
                      environment_for_activity, environment_for_backend,
                      plan_ai_workloads, select_backend)
from model_router import (RUNTIMES, discover_adapters, inspect_model,
                          load_route_cache, project_python_candidates, route_model)
from resource_plan import memory_available, memory_total, physical_cpu_count


def create_plan(args):
    inventory = discover_hardware()
    capabilities = engine_capabilities(args.engine)
    inference = select_backend(inventory, capabilities, args.backend)
    framework_python = project_python_candidates(ROOT)[-1]
    frameworks = discover_frameworks(deep=not args.fast,
                                      python_executable=framework_python)
    cores = physical_cpu_count()
    plan = plan_ai_workloads(inventory, frameworks, inference, cores, args.utilization)
    plan["hardware"] = inventory
    plan["frameworks"] = frameworks
    plan["framework_python"] = framework_python
    plan["engine_capabilities"] = capabilities
    plan["memory"] = {"available_bytes": memory_available(), "total_bytes": memory_total()}
    if args.model:
        model = inspect_model(args.model)
        default_task = "infer" if model["kind"] in ("onnx", "mlir", "vmfb") else "generate"
        if getattr(args, "activity", None) == "evaluation":
            default_task = "evaluate"
        model_route = route_model(model, discover_adapters(ROOT, args.engine), inventory,
                                  default_task, args.runtime, load_route_cache())
        plan["model_route"] = model_route
        for activity in ("inference", "evaluation"):
            plan["activities"][activity] = {
                "target": model_route["selected"]["id"],
                "framework": model_route["selected"]["runtime"],
                "device": model_route["selected"].get("provider") or
                          model_route["selected"].get("accelerators"),
                "reason": model_route["selected"]["compatibility_reason"],
            }
    return plan, inference, cores


def print_plan(plan):
    print(f"AI pipeline · {plan['hardware']['os']['name']} · utilization {plan['utilization']}")
    for activity, placement in plan["activities"].items():
        framework = f" via {placement['framework']}" if placement.get("framework") else ""
        print(f"  {activity:<18} -> {placement['target']}{framework} · {placement['reason']}")
    print(f"  CPU threads        -> {plan['limits']['cpu_threads']}")
    print(f"  RAM working budget -> {plan['limits']['ram_fraction'] * 100:.0f}% of available")
    if plan.get("model_route"):
        route = plan["model_route"]
        print(f"  Model route        -> {route['selected']['id']} ({route['model']['kind']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "cpu", "vulkan", "openvino", "metal"),
                        default="auto")
    parser.add_argument("--utilization", choices=("efficient", "adaptive", "full"),
                        default="adaptive")
    default_engine = ROOT / "c" / ("glm.exe" if sys.platform == "win32" else "glm")
    parser.add_argument("--engine", default=str(default_engine))
    parser.add_argument("--model", help="optional model for format-aware inference routing")
    parser.add_argument("--runtime", choices=RUNTIMES, default="auto")
    parser.add_argument("--fast", action="store_true",
                        help="skip isolated framework device probes")
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--json", action="store_true")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--activity", required=True,
                            choices=("data-preparation", "machine-learning", "training",
                                     "fine-tuning", "image-generation", "video-generation",
                                     "quantization", "evaluation", "inference",
                                     "max-graph-inference"))
    run_parser.add_argument("program", nargs=argparse.REMAINDER,
                            help="command to execute; prefix it with --")
    args = parser.parse_args()
    plan, inference, cores = create_plan(args)
    if args.command == "plan":
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print_plan(plan)
        return 0
    command = list(args.program)
    if command and command[0] == "--":
        command.pop(0)
    if not command and args.model and args.activity in ("inference", "evaluation"):
        command = [sys.executable, str(ROOT / "scripts" / "auto-route.py"),
                   "run", args.model, "--runtime", args.runtime,
                   "--task", "evaluate" if args.activity == "evaluation" else "auto",
                   "--utilization", args.utilization]
    if not command:
        parser.error("run requires a command after --, or --model for inference/evaluation")
    env = environment_for_activity(plan, args.activity, os.environ)
    if args.activity in ("inference", "evaluation"):
        env = environment_for_backend(inference, cores, args.utilization, env)
    placement = plan["activities"][args.activity]
    print(f"[AI PIPELINE] {args.activity} -> {placement['target']} · {placement['reason']}",
          file=sys.stderr)
    if (placement.get("framework") in ("torch", "jax", "tensorflow", "sklearn") and
            command and Path(command[0]).name.lower() in
            ("python", "python.exe", "python3")):
        command[0] = plan["framework_python"]
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
