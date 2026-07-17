import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware import (discover_hardware, environment_for_activity,
                      environment_for_backend, parse_vulkan_summary,
                      plan_ai_workloads, select_backend)


VULKAN_RTX = """
Devices:
========
GPU0:
    apiVersion         = 1.4.341
    deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName         = NVIDIA GeForce RTX 3070
    driverName         = NVIDIA
    driverInfo         = 610.62
"""


class Capture:
    def __init__(self, responses):
        self.responses = responses

    def __call__(self, command):
        return self.responses.get(tuple(command), "")


class HardwareTest(unittest.TestCase):
    def test_vulkan_parser_distinguishes_hardware_and_software(self):
        devices = parse_vulkan_summary(VULKAN_RTX + """
GPU1:
    deviceType         = PHYSICAL_DEVICE_TYPE_CPU
    deviceName         = llvmpipe (LLVM 18.1)
    driverName         = llvmpipe
""")
        self.assertEqual(devices[0]["name"], "NVIDIA GeForce RTX 3070")
        self.assertFalse(devices[0]["software"])
        self.assertTrue(devices[1]["software"])

    def test_windows_inventory_merges_display_and_native_vulkan(self):
        powershell = json.dumps({
            "Name": "NVIDIA GeForce RTX 3070", "AdapterCompatibility": "NVIDIA",
            "DriverVersion": "32.0.16.1062", "Status": "OK", "AdapterRAM": 4293918720,
            "PNPDeviceID": "PCI\\VEN_10DE&DEV_2488",
        })
        capture = Capture({
            ("vulkaninfo", "--summary"): VULKAN_RTX,
            ("powershell", "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,DriverVersion,Status,AdapterRAM,PNPDeviceID | ConvertTo-Json -Compress"): powershell,
        })
        inventory = discover_hardware("Windows", capture,
                                      {"available": False, "devices": []})
        self.assertEqual(len(inventory["gpus"]), 1)
        self.assertIn("vulkan", inventory["gpus"][0]["backends"])
        selection = select_backend(inventory, {"cpu": True, "vulkan": True,
                                               "openvino": False, "metal": False})
        self.assertEqual(selection["backend"], "vulkan")
        self.assertEqual(selection["device"], "0")

    def test_linux_openvino_gpu_is_selected_without_vulkan(self):
        capture = Capture({("vulkaninfo", "--summary"): "",
                           ("lspci", "-D"): "0000:00:02.0 VGA compatible controller: Intel Corporation Arc Graphics\n"})
        openvino = {"available": True, "devices": [
            {"id": "CPU", "name": "Intel CPU", "type": "cpu", "vendor": "Intel",
             "compute": True, "software": False},
            {"id": "GPU.0", "name": "Intel Arc Graphics", "type": "gpu", "vendor": "Intel",
             "compute": True, "software": False},
        ]}
        inventory = discover_hardware("Linux", capture, openvino)
        selection = select_backend(inventory, {"cpu": True, "vulkan": False,
                                               "openvino": True, "metal": False})
        self.assertEqual(selection["backend"], "openvino")
        self.assertEqual(selection["device"], "GPU.0")

    def test_macos_prefers_metal(self):
        profiler = json.dumps({"SPDisplaysDataType": [
            {"sppci_model": "Apple M5 Max", "spdisplays_metal": "Supported, Metal 4"}
        ]})
        capture = Capture({("vulkaninfo", "--summary"): "",
                           ("system_profiler", "SPDisplaysDataType", "-json"): profiler})
        inventory = discover_hardware("Darwin", capture, {"available": False, "devices": []})
        selection = select_backend(inventory, {"cpu": True, "vulkan": False,
                                               "openvino": False, "metal": True})
        self.assertEqual(selection["backend"], "metal")

    def test_compiled_capabilities_prevent_false_acceleration_claim(self):
        capture = Capture({("vulkaninfo", "--summary"): VULKAN_RTX,
                           ("lspci", "-D"): ""})
        inventory = discover_hardware("Linux", capture, {"available": False, "devices": []})
        selection = select_backend(inventory, {"cpu": True, "vulkan": False,
                                               "openvino": False, "metal": False})
        self.assertEqual(selection["backend"], "cpu")
        self.assertTrue(selection["fallback"])

    def test_full_lifecycle_plan_and_utilization_controls(self):
        capture = Capture({("vulkaninfo", "--summary"): VULKAN_RTX,
                           ("lspci", "-D"): ""})
        inventory = discover_hardware("Linux", capture, {"available": False, "devices": []})
        inference = select_backend(inventory, {"cpu": True, "vulkan": True,
                                               "openvino": False, "metal": False})
        frameworks = {"torch": {"installed": True, "accelerators": [
            {"type": "cuda", "index": 0, "name": "fixture GPU"}
        ]}, "jax": {"installed": False, "accelerators": []},
                      "tensorflow": {"installed": False, "accelerators": []},
                      "sklearn": {"installed": True, "accelerators": []}}
        plan = plan_ai_workloads(inventory, frameworks, inference, 16, "full")
        self.assertEqual(plan["activities"]["inference"]["target"], "vulkan")
        self.assertEqual(plan["activities"]["training"]["target"], "cuda")
        self.assertEqual(plan["activities"]["image-generation"]["target"], "cuda")
        self.assertEqual(plan["activities"]["video-generation"]["target"], "cuda")
        self.assertEqual(plan["activities"]["quantization"]["target"], "cuda")
        self.assertEqual(plan["limits"]["cpu_threads"], 16)
        self.assertEqual(plan["limits"]["ram_fraction"], 0.95)
        env = environment_for_activity(plan, "training", {})
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
        backend_env = environment_for_backend(inference, 16, "adaptive", {})
        self.assertEqual(backend_env["COLI_BACKEND"], "vulkan")
        self.assertEqual(backend_env["OMP_NUM_THREADS"], "4")

    def test_explicit_unavailable_backend_fails(self):
        capture = Capture({("vulkaninfo", "--summary"): "", ("lspci", "-D"): ""})
        inventory = discover_hardware("Linux", capture, {"available": False, "devices": []})
        with self.assertRaisesRegex(ValueError, "no compatible"):
            select_backend(inventory, {"cpu": True, "vulkan": True,
                                       "openvino": False, "metal": False}, "vulkan")


if __name__ == "__main__":
    unittest.main()
