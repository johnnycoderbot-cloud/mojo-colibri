import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HAS_ONNX_STACK = all(importlib.util.find_spec(name) for name in
                     ("numpy", "onnx", "onnxruntime"))
ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(HAS_ONNX_STACK, "optional ONNX runtime test stack is not installed")
class OnnxRuntimeAdapterTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        self.temp = tempfile.TemporaryDirectory()
        self.model = Path(self.temp.name) / "matmul.onnx"
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [64, 64])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [64, 64])
        weight = numpy_helper.from_array(
            np.random.default_rng(7).normal(size=(64, 64)).astype(np.float32), "weight"
        )
        node = helper.make_node("MatMul", ["x", "weight"], ["y"])
        graph = helper.make_graph([node], "adapter-test", [x], [y], [weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        onnx.checker.check_model(model)
        onnx.save(model, self.model)

    def tearDown(self):
        self.temp.cleanup()

    def run_adapter(self, provider, *extra):
        command = [sys.executable, str(ROOT / "scripts" / "run-onnx.py"),
                   "--model", str(self.model), "--provider", provider, *extra]
        completed = subprocess.run(command, capture_output=True, text=True,
                                   check=False, timeout=45)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def test_cpu_inference(self):
        report = self.run_adapter("CPUExecutionProvider")
        self.assertEqual(report["provider"], "CPUExecutionProvider")
        self.assertIn("y", report["outputs"])
        self.assertFalse(report["correctness"]["checked"])

    def test_directml_benchmark_matches_cpu_when_available(self):
        import onnxruntime as ort
        if "DmlExecutionProvider" not in ort.get_available_providers():
            self.skipTest("DirectML provider is not installed")
        report = self.run_adapter("DmlExecutionProvider", "--benchmark",
                                  "--warmup", "2", "--repetitions", "4")
        self.assertTrue(report["correctness"]["checked"])
        self.assertTrue(report["correctness"]["ok"])
        self.assertGreater(report["metrics"]["runs_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
