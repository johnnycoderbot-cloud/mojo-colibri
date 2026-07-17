import importlib.util
import unittest
from pathlib import Path


try:
    import torch
except ImportError:  # The base runtime intentionally does not require PyTorch.
    torch = None


@unittest.skipIf(torch is None, "converter-only PyTorch dependency is not installed")
class OlmoeConverterFormatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parent.parent / "tools" / "convert_olmoe.py"
        spec = importlib.util.spec_from_file_location("convert_olmoe", path)
        cls.converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.converter)

    def test_int4_is_packed_low_nibble_first(self):
        weights = torch.tensor([[-7.0, -1.0, 0.0, 1.0, 7.0]])
        packed, scales = self.converter.quantize_expert(weights, "int4")
        self.assertEqual(tuple(packed.shape), (1, 3))
        self.assertEqual(packed.tolist(), [[0x71, 0x98, 0x8F]])
        self.assertEqual(scales.tolist(), [1.0])

    def test_int8_is_not_aliased_to_int4(self):
        weights = torch.arange(-8, 8, dtype=torch.float32).reshape(2, 8)
        int8, _ = self.converter.quantize_expert(weights, "int8")
        int4, _ = self.converter.quantize_expert(weights, "int4")
        self.assertEqual(int8.numel(), 16)
        self.assertEqual(int4.numel(), 8)

    def test_fp4_e2m1_codes_and_decode(self):
        values = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]])
        packed, scales = self.converter.quantize_expert(values, "fp4-e2m1")
        self.assertEqual(packed.tolist(), [[0x10, 0x32, 0x54, 0x76]])
        self.assertEqual(scales.tolist(), [1.0])
        codes = torch.arange(16, dtype=torch.uint8)
        decoded = self.converter.decode_fp4_e2m1(codes)
        self.assertEqual(decoded[:8].tolist(), list(self.converter.FP4_E2M1_VALUES))
        self.assertEqual(decoded[8:].tolist(), [-v for v in self.converter.FP4_E2M1_VALUES])


if __name__ == "__main__":
    unittest.main()
