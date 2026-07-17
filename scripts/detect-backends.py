#!/usr/bin/env python3
"""Report native hardware and the pipeline's cross-platform placement decisions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "c"))

from hardware import (discover_frameworks, discover_hardware, engine_capabilities,
                      plan_ai_workloads, select_backend)
from model_router import project_python_candidates
from resource_plan import (analyze_model, memory_available, memory_total,
                           physical_cpu_count)


def main():
    default_engine = ROOT / "c" / ("glm.exe" if sys.platform == "win32" else "glm")
    parser = argparse.ArgumentParser(
        description="Report Colibri hardware, precision, and full-lifecycle AI placement")
    parser.add_argument("--model", type=Path,
                        help="optional converted model for RAM-tier planning")
    parser.add_argument("--engine", default=str(default_engine))
    parser.add_argument("--backend", choices=("auto", "cpu", "vulkan", "openvino", "metal"),
                        default="auto")
    parser.add_argument("--utilization", choices=("efficient", "adaptive", "full"),
                        default="adaptive")
    parser.add_argument("--deep", action="store_true",
                        help="probe installed ML frameworks in isolated subprocesses")
    args = parser.parse_args()

    inventory = discover_hardware()
    capabilities = engine_capabilities(args.engine)
    selected = select_backend(inventory, capabilities, args.backend)
    hardware_recommended = select_backend(
        inventory, {"cpu": True, "vulkan": True, "openvino": True,
                    "metal": True, "cuda": False}, args.backend)
    frameworks = discover_frameworks(
        deep=args.deep, python_executable=project_python_candidates(ROOT)[-1]
    )
    cores = physical_cpu_count()
    lifecycle = plan_ai_workloads(inventory, frameworks, selected, cores, args.utilization)

    available = memory_available()
    total = memory_total()
    model = analyze_model(args.model) if args.model else None
    ram_plan = {
        "available_bytes": available,
        "total_bytes": total,
        "safe_budget_bytes": int(available * (0.95 if args.utilization == "full" else 0.88)),
        "rule": "retain experts in RAM; read backing storage only on cache misses",
    }
    if model:
        ram_plan.update({
            "model_bytes": model["model_bytes"],
            "entire_container_fits": model["model_bytes"] <= ram_plan["safe_budget_bytes"],
            "recommended_tier": ("ram-resident" if model["model_bytes"] <= ram_plan["safe_budget_bytes"]
                                 else "ram-lru-plus-storage"),
        })

    report = {
        "schema_version": 2,
        "selected": selected,
        "hardware_recommended": hardware_recommended,
        "selection_gap": (None if selected["backend"] == hardware_recommended["backend"] else
                          f"hardware supports {hardware_recommended['backend']}, but the current engine "
                          "binary was not built with that backend"),
        "engine_capabilities": capabilities,
        "hardware": inventory,
        "frameworks": frameworks,
        "ram": ram_plan,
        "lifecycle": lifecycle,
        "precision": {
            "source_ingest": ["fp32", "bf16", "fp16", "fp8-via-converter"],
            "runtime": {
                "fp32": {"accumulator": "fp32", "backends": ["cpu", "vulkan", "openvino", "metal"]},
                "bf16": {"behavior": "decoded or delegated to a capable framework/backend"},
                "fp16": {"behavior": "decoded or delegated to a capable framework/backend"},
                "fp8": {"behavior": "offline conversion; never relabeled as fp4"},
                "int8": {"accumulator": "int32 CPU IDOT or backend-native exact graph"},
                "int4": {"storage": "packed", "accumulator": "int32 or fp32 exact fallback"},
                "fp4-e2m1": {"storage": "packed", "accumulator": "fp32", "backends": ["cpu"]},
            },
        },
        "distribution_policy": {
            "control_tokenization_io": "CPU and RAM",
            "resident_dense_tensors": "selected accelerator when measured faster; CPU fallback on error",
            "streamed_experts": "RAM-resident hot/warm tiers; storage only on miss",
            "training_quantization_ml": "installed framework adapter selected per activity",
            "unavailable_device": "report clearly; never silently claim acceleration",
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
