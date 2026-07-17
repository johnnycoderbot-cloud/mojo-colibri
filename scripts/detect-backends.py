#!/usr/bin/env python3
"""Report the backend choices without assuming a particular hardware vendor."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import platform
from pathlib import Path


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


def main() -> None:
    system = platform.system()
    openvino = openvino_devices()
    vulkan = vulkan_icds()
    report = {
        "selected_default": "cpu",
        "cpu": {"available": True, "detail": platform.processor() or platform.machine()},
        "metal": {"available": system == "Darwin", "detail": "Apple platforms only"},
        "openvino": {"available": bool(openvino), "devices": openvino},
        "vulkan": {
            "available": bool(vulkan and ctypes.util.find_library("vulkan")),
            "icd_manifests": vulkan,
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
