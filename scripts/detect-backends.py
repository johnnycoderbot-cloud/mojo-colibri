#!/usr/bin/env python3
"""Report the backend choices without assuming a particular hardware vendor."""

from __future__ import annotations

import ctypes
import ctypes.util
import argparse
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "c"))
from resource_plan import analyze_model, memory_available, physical_cpu_count


def openvino_devices() -> list[str]:
    try:
        import openvino as ov

        return list(ov.Core().available_devices)
    except (ImportError, RuntimeError):
        return []


def vulkan_icds() -> list[str]:
    candidates: list[Path] = []
    explicit = os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES")
    if explicit:
        candidates.extend(Path(value) for value in explicit.split(os.pathsep) if value)
    roots = [Path("/usr/share/vulkan/icd.d"), Path("/etc/vulkan/icd.d")]
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        roots.insert(0, Path(prefix) / "share/vulkan/icd.d")
    for root in roots:
        if root.is_dir():
            candidates.extend(root.glob("*.json"))
    return sorted({str(path) for path in candidates if path.is_file()})


def memory_total() -> int:
    try:
        text = Path("/proc/meminfo").read_text()
        for line in text.splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report Colibri precision and heterogeneous placement capabilities"
    )
    parser.add_argument("--model", type=Path, help="Optional converted model to include in RAM-tier planning")
    args = parser.parse_args()
    system = platform.system()
    openvino = openvino_devices()
    vulkan = vulkan_icds()
    vulkan_software_only = bool(vulkan) and all(
        any(marker in Path(path).name.lower() for marker in ("lvp", "swiftshader"))
        for path in vulkan
    )
    available = memory_available()
    total = memory_total()
    model = analyze_model(args.model) if args.model else None
    ram_plan = {
        "available_bytes": available,
        "total_bytes": total,
        "rule": "keep experts in the process RAM cache; stream only cache misses",
    }
    if model:
        safe_budget = int(available * 0.88)
        ram_plan.update({
            "model_bytes": model["model_bytes"],
            "safe_budget_bytes": safe_budget,
            "entire_container_fits": model["model_bytes"] <= safe_budget,
            "recommended_tier": "ram-resident" if model["model_bytes"] <= safe_budget else "ram-lru-plus-storage",
        })
    report = {
        "selected_default": "cpu",
        "cpu": {
            "available": True,
            "detail": platform.processor() or platform.machine(),
            "physical_cores": physical_cpu_count(),
        },
        "ram": ram_plan,
        "metal": {"available": system == "Darwin", "detail": "Apple platforms only"},
        "openvino": {
            "available": bool(openvino),
            "devices": openvino,
            "cpu": any(device.startswith("CPU") for device in openvino),
            "gpu": any(device.startswith("GPU") for device in openvino),
            "npu": any(device.startswith("NPU") for device in openvino),
        },
        "vulkan": {
            "available": bool(vulkan and ctypes.util.find_library("vulkan")),
            "icd_manifests": vulkan,
            "software_only": vulkan_software_only,
        },
        "tpu": {
            "available": bool(ctypes.util.find_library("edgetpu") or os.environ.get("COLI_TPU_ENDPOINT")),
            "integrated": False,
            "detail": "TPU requires an explicit Edge TPU or remote service adapter; it is never an implicit dependency",
        },
        "precision": {
            "source_ingest": ["fp32", "bf16", "fp16", "fp8-via-converter"],
            "runtime": {
                "fp32": {"accumulator": "fp32", "backends": ["cpu", "vulkan", "openvino"]},
                "bf16": {"behavior": "decoded to fp32 at load"},
                "fp16": {"behavior": "decoded to fp32 at load"},
                "fp8": {"behavior": "converted offline; no relabeling as fp4"},
                "int8": {"accumulator": "int32 on CPU IDOT, fp32 after decode on portable accelerators"},
                "int4": {"storage": "packed", "accumulator": "int32 on CPU IDOT, fp32 exact fallback"},
                "fp4-e2m1": {"storage": "packed", "accumulator": "fp32 software decode", "backends": ["cpu"]},
            },
        },
        "distribution_policy": {
            "resident_dense_tensors": "selected accelerator when supported; CPU fallback on error",
            "streamed_experts": "RAM LRU cache plus CPU kernels; disk/storage only on miss",
            "unavailable_device": "fail clearly when explicitly selected; never silently claim acceleration",
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
