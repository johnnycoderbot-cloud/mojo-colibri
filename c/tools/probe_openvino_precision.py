#!/usr/bin/env python3
"""Compare OpenVINO CPU precision modes on Colibri's quantized MatMul graph."""

from __future__ import annotations

import statistics
import time

import numpy as np
import openvino as ov
from openvino import opset13 as ops
from openvino.properties import hint


def build_model(weights: np.ndarray, scales: np.ndarray, width: int) -> ov.Model:
    source = ops.parameter([-1, width], np.float32, name="input")
    quantized = ops.constant(weights)
    converted = ops.convert(quantized, np.float32)
    scaled = ops.multiply(converted, ops.constant(scales[:, None]))
    output = ops.matmul(source, scaled, False, True)
    return ov.Model([output], [source])


def run_mode(name: str, config: dict, model: ov.Model, x: np.ndarray,
             expected: np.ndarray) -> None:
    core = ov.Core()
    start = time.perf_counter()
    compiled = core.compile_model(model, "CPU", config)
    compile_ms = (time.perf_counter() - start) * 1000
    request = compiled.create_infer_request()
    actual = request.infer({0: x})[0]
    max_abs = float(np.max(np.abs(actual - expected)))
    max_ref = float(np.max(np.abs(expected)))
    samples = []
    for _ in range(500):
        start = time.perf_counter()
        request.infer({0: x})
        samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    try:
        precision = str(compiled.get_property(hint.inference_precision))
    except RuntimeError:
        precision = "unreported"
    print(
        f"PRECISION mode={name} reported={precision} compile_ms={compile_ms:.3f} "
        f"max_abs={max_abs:.7g} max_rel={max_abs / max(max_ref, 1e-9):.7g} "
        f"p50_ms={statistics.median(samples):.4f} p95_ms={samples[474]:.4f}"
    )


def main() -> None:
    rng = np.random.default_rng(42)
    rows, width, batch = 129, 128, 2
    weights = rng.integers(-127, 128, size=(rows, width), dtype=np.int8)
    scales = (0.0025 * (1 + np.arange(rows) % 13)).astype(np.float32)
    x = rng.normal(size=(batch, width)).astype(np.float32)
    expected = x @ (weights.astype(np.float32) * scales[:, None]).T
    model = build_model(weights, scales, width)
    modes = {
        "default": {},
        "accuracy": {hint.execution_mode: hint.ExecutionMode.ACCURACY},
        "f32": {hint.inference_precision: ov.Type.f32},
    }
    for name, config in modes.items():
        run_mode(name, config, model, x, expected)


if __name__ == "__main__":
    main()
