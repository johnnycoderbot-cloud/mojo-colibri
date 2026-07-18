import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_router import (inspect_model, load_route_cache, record_failure,
                          record_measurement, route_model, save_route_cache)


INVENTORY = {
    "os": {"system": "Windows", "release": "fixture"},
    "cpu": {"logical_cores": 32},
    "gpus": [{"name": "fixture GPU", "vendor": "fixture",
              "backends": ["vulkan"]}],
}


def ort_adapter(provider, score):
    key = provider.removesuffix("ExecutionProvider").lower()
    return {
        "id": f"onnxruntime:{key}:fixture", "runtime": "onnxruntime",
        "provider": provider, "python": sys.executable, "base_score": score,
    }


class ModelRouterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.onnx = self.root / "tiny.onnx"
        self.onnx.write_bytes(b"fixture")
        self.model = inspect_model(self.onnx)
        self.adapters = [ort_adapter("DmlExecutionProvider", 105),
                         ort_adapter("CPUExecutionProvider", 45)]

    def tearDown(self):
        self.temp.cleanup()

    def test_inspects_artifact_and_colibri_directory(self):
        self.assertEqual(self.model["kind"], "onnx")
        converted = self.root / "converted"
        converted.mkdir()
        (converted / "colibri_config.json").write_text(
            '{"architecture":"olmoe"}', encoding="utf-8"
        )
        inspected = inspect_model(converted)
        self.assertEqual(inspected["kind"], "colibri")
        self.assertEqual(inspected["container_config"]["architecture"], "olmoe")

    def test_colibri_architecture_and_task_are_fail_closed(self):
        converted = self.root / "converted"
        converted.mkdir()
        (converted / "colibri_config.json").write_text(
            '{"architecture":"olmoe"}', encoding="utf-8"
        )
        model = inspect_model(converted)
        glm = {"id": "colibri", "runtime": "colibri", "architectures": ["glm"],
               "tasks": ["generate", "serve", "evaluate"], "base_score": 120}
        oracle = {"id": "colibri:olmoe-oracle", "runtime": "colibri",
                  "architectures": ["olmoe"], "tasks": ["evaluate"],
                  "base_score": 110}
        with self.assertRaisesRegex(ValueError, "no installed compatible"):
            route_model(model, [glm, oracle], INVENTORY, "generate")
        route = route_model(model, [glm, oracle], INVENTORY, "evaluate")
        self.assertEqual(route["selected"]["id"], "colibri:olmoe-oracle")

    def test_capability_policy_requests_calibration(self):
        route = route_model(self.model, self.adapters, INVENTORY, "infer")
        self.assertEqual(route["selected"]["provider"], "DmlExecutionProvider")
        self.assertTrue(route["calibration_needed"])

    def test_measured_cpu_can_beat_accelerator_heuristic(self):
        cache = {"measurements": {}, "failures": {}}
        record_measurement(cache, self.model, INVENTORY, "infer",
                           self.adapters[0]["id"], "onnx_runs_per_second", 60)
        record_measurement(cache, self.model, INVENTORY, "infer",
                           self.adapters[1]["id"], "onnx_runs_per_second", 200)
        route = route_model(self.model, self.adapters, INVENTORY, "infer", cache=cache)
        self.assertEqual(route["selected"]["provider"], "CPUExecutionProvider")
        self.assertFalse(route["calibration_needed"])

    def test_recent_failure_forces_fallback(self):
        cache = {"measurements": {}, "failures": {}}
        record_measurement(cache, self.model, INVENTORY, "infer",
                           self.adapters[0]["id"], "onnx_runs_per_second", 500)
        record_measurement(cache, self.model, INVENTORY, "infer",
                           self.adapters[1]["id"], "onnx_runs_per_second", 100)
        record_failure(cache, self.model, INVENTORY, "infer",
                       self.adapters[0]["id"], "fixture launch failure")
        route = route_model(self.model, self.adapters, INVENTORY, "infer", cache=cache)
        self.assertEqual(route["selected"]["provider"], "CPUExecutionProvider")

    def test_manual_runtime_and_incompatible_format_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "no installed compatible"):
            route_model(self.model, self.adapters, INVENTORY, "generate",
                        requested="onnxruntime")
        with self.assertRaisesRegex(ValueError, "runtime must be"):
            route_model(self.model, self.adapters, INVENTORY, "infer",
                        requested="mystery")

    def test_fable_variant_is_rejected_outside_linux_cuda(self):
        gguf = self.root / "tiny.gguf"
        gguf.write_bytes(b"fixture")
        adapter = {"id": "llama.cpp:fable:fixture", "runtime": "llama.cpp",
                   "variant": "fable-moe", "accelerators": ["vulkan"],
                   "base_score": 92}
        with patch("model_router.platform.system", return_value="Windows"):
            with self.assertRaisesRegex(ValueError, "no installed compatible"):
                route_model(inspect_model(gguf), [adapter], INVENTORY, "generate")

    def test_cache_round_trip(self):
        path = self.root / "cache" / "routes.json"
        cache = {"schema_version": 1, "measurements": {"a": {"value": 1}},
                 "failures": {}}
        save_route_cache(cache, path)
        self.assertEqual(load_route_cache(path), cache)


if __name__ == "__main__":
    unittest.main()
