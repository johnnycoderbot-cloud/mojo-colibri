#!/usr/bin/env python3
"""Run or benchmark an ONNX graph through an explicit execution provider."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


DTYPES = {
    "tensor(float)": np.float32, "tensor(float16)": np.float16,
    "tensor(double)": np.float64, "tensor(int64)": np.int64,
    "tensor(int32)": np.int32, "tensor(int16)": np.int16,
    "tensor(int8)": np.int8, "tensor(uint8)": np.uint8,
    "tensor(bool)": np.bool_,
}


def session_options(provider):
    options = ort.SessionOptions()
    if provider == "DmlExecutionProvider":
        # Required by the DirectML EP.  Do not silently enable ORT settings
        # that DirectML documents as unsupported.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return options


def create_session(model, provider):
    available = ort.get_available_providers()
    if provider == "auto":
        priorities = (
            "DmlExecutionProvider", "OpenVINOExecutionProvider", "QNNExecutionProvider",
            "MIGraphXExecutionProvider", "CoreMLExecutionProvider",
            "ROCMExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider",
        )
        provider = next((item for item in priorities if item in available), None)
    if not provider or provider not in available:
        raise RuntimeError(f"execution provider {provider!r} is unavailable; found {available}")
    providers = [provider]
    if provider != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    session = ort.InferenceSession(str(model), sess_options=session_options(provider),
                                   providers=providers)
    return session, provider


def synthetic_inputs(session, dynamic_size=8, seed=20260717):
    rng = np.random.default_rng(seed)
    result = {}
    for spec in session.get_inputs():
        dtype = DTYPES.get(spec.type)
        if dtype is None:
            raise TypeError(f"cannot synthesize input {spec.name!r} with type {spec.type}")
        shape = []
        for index, dimension in enumerate(spec.shape):
            if isinstance(dimension, int) and dimension > 0:
                shape.append(dimension)
            else:
                name = str(dimension or "").lower()
                shape.append(1 if index == 0 or "batch" in name else dynamic_size)
        if np.issubdtype(dtype, np.floating):
            value = rng.normal(0.0, 0.5, size=shape).astype(dtype)
        elif np.issubdtype(dtype, np.bool_):
            value = np.ones(shape, dtype=dtype)
        else:
            value = rng.integers(0, 8, size=shape, dtype=dtype)
        result[spec.name] = value
    return result


def load_inputs(path, session):
    if not path:
        return synthetic_inputs(session)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = {item.name: item for item in session.get_inputs()}
    missing = sorted(set(specs) - set(raw))
    if missing:
        raise ValueError(f"input JSON is missing: {', '.join(missing)}")
    result = {}
    for name, value in raw.items():
        if name not in specs:
            raise ValueError(f"unknown model input: {name}")
        dtype = DTYPES.get(specs[name].type)
        if dtype is None:
            raise TypeError(f"unsupported input type {specs[name].type} for {name}")
        result[name] = np.asarray(value, dtype=dtype)
    return result


def outputs_close(actual, expected, rtol=2e-3, atol=2e-4):
    if len(actual) != len(expected):
        return False, "output count differs"
    worst = 0.0
    for index, (left, right) in enumerate(zip(actual, expected)):
        if left.shape != right.shape:
            return False, f"output {index} shape differs: {left.shape} != {right.shape}"
        if np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number):
            delta = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
            worst = max(worst, delta)
            if not np.allclose(left, right, rtol=rtol, atol=atol, equal_nan=True):
                return False, f"output {index} differs; max absolute error {delta}"
        elif not np.array_equal(left, right):
            return False, f"output {index} differs"
    return True, f"outputs match CPU reference; max absolute error {worst}"


def benchmark(session, inputs, warmup, repetitions):
    for _ in range(max(0, warmup)):
        session.run(None, inputs)
    samples = []
    outputs = None
    for _ in range(max(1, repetitions)):
        started = time.perf_counter()
        outputs = session.run(None, inputs)
        samples.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(samples)
    mean = sum(samples) / len(samples)
    p50 = ordered[len(ordered) // 2]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return outputs, {"mean_latency_ms": mean, "p50_latency_ms": p50,
                     "p95_latency_ms": p95, "runs_per_second": 1000.0 / mean,
                     "repetitions": len(samples)}


def serializable_outputs(session, values):
    return {spec.name: value.tolist() for spec, value in zip(session.get_outputs(), values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--inputs", help="JSON object mapping input names to arrays")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--compare-cpu", action="store_true",
                        help="compare numerical outputs with the CPU execution provider")
    parser.add_argument("--no-compare-cpu", action="store_true")
    args = parser.parse_args()

    session, provider = create_session(args.model, args.provider)
    inputs = load_inputs(args.inputs, session)
    if args.benchmark:
        outputs, metrics = benchmark(session, inputs, args.warmup, args.repetitions)
    else:
        outputs = session.run(None, inputs)
        metrics = None

    correctness = {"checked": False, "ok": None, "detail": "not requested"}
    if (args.benchmark or args.compare_cpu) and not args.no_compare_cpu and \
            provider != "CPUExecutionProvider" and \
            "CPUExecutionProvider" in ort.get_available_providers():
        cpu, _ = create_session(args.model, "CPUExecutionProvider")
        reference = cpu.run(None, inputs)
        ok, detail = outputs_close(outputs, reference)
        correctness = {"checked": True, "ok": ok, "detail": detail}
        if not ok:
            raise RuntimeError(f"provider correctness check failed: {detail}")

    report = {
        "schema_version": 1, "model": str(args.model.resolve()), "provider": provider,
        "registered_providers": session.get_providers(), "correctness": correctness,
        "metrics": metrics,
    }
    if not args.benchmark:
        report["outputs"] = serializable_outputs(session, outputs)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
