#!/usr/bin/env python3
"""Stress the installed adapters for every AI pipeline activity."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "c"))

from hardware import (discover_frameworks, discover_hardware, engine_capabilities,
                      plan_ai_workloads, select_backend)
from model_router import project_python_candidates
from resource_plan import memory_available, memory_total, physical_cpu_count


def torch_device(target):
    import torch
    if target == "directml":
        import torch_directml
        return torch_directml.device()
    if target in ("cuda", "rocm"):
        return torch.device("cuda")
    if target == "xpu":
        return torch.device("xpu")
    if target == "mps":
        return torch.device("mps")
    return torch.device("cpu")


def timed_loop(seconds, operation):
    count = 0
    started = time.perf_counter()
    while count < 2 or time.perf_counter() - started < seconds:
        operation()
        count += 1
    elapsed = time.perf_counter() - started
    return count, elapsed


def stress_torch(plan, seconds):
    import torch
    placement = plan["activities"]["training"]
    if placement.get("framework") != "torch":
        return {"status": "skip", "reason": "PyTorch is not installed"}
    device = torch_device(placement["target"])
    torch.manual_seed(7)
    x = torch.randn(256, 128).to(device)
    target = torch.randn(256, 32).to(device)
    model = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.GELU(),
                                torch.nn.Linear(256, 32)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    losses = []

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    steps, elapsed = timed_loop(seconds, step)
    finite = all(math.isfinite(value) for value in losses)
    training_ok = finite and min(losses[-min(5, len(losses)):]) <= losses[0]

    # Low-rank adapter update is representative of parameter-efficient fine-tuning.
    base = torch.randn(128, 128).to(device)
    left = torch.randn(128, 8, device=device, requires_grad=True)
    right = torch.randn(8, 128, device=device, requires_grad=True)
    tune_optimizer = torch.optim.SGD((left, right), lr=0.001)
    tune_losses = []
    for _ in range(max(3, min(20, steps))):
        tune_optimizer.zero_grad(set_to_none=True)
        output = x @ (base + left @ right)
        loss = output.square().mean()
        loss.backward()
        tune_optimizer.step()
        tune_losses.append(float(loss.detach().cpu()))
    finetune_ok = all(math.isfinite(value) for value in tune_losses)

    with torch.no_grad():
        calls, inference_elapsed = timed_loop(seconds, lambda: model(x))
        evaluation = float(torch.nn.functional.mse_loss(model(x), target).cpu())
    return {
        "status": "pass" if training_ok and finetune_ok and math.isfinite(evaluation) else "fail",
        "device": str(device), "training_steps": steps,
        "training_steps_per_s": steps / elapsed, "initial_loss": losses[0],
        "final_loss": losses[-1], "fine_tuning_steps": len(tune_losses),
        "inference_calls_per_s": calls / inference_elapsed, "evaluation_loss": evaluation,
    }


def stress_quantization(plan, seconds):
    if not importlib.util.find_spec("torch") or not importlib.util.find_spec("safetensors"):
        return {"status": "skip", "reason": "torch and safetensors are required"}
    import torch
    converter_path = ROOT / "c" / "tools" / "convert_olmoe.py"
    spec = importlib.util.spec_from_file_location("convert_olmoe_stress", converter_path)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    placement = plan["activities"]["quantization"]
    device = torch_device(placement["target"])
    source = torch.randn(512, 1024).to(device)
    results = {}
    for fmt in ("int8", "int4", "fp4-e2m1"):
        group = 0 if fmt == "int8" else 128
        count = 0
        started = time.perf_counter()
        encoded = scales = None
        while count < 2 or time.perf_counter() - started < seconds:
            encoded, scales = converter.quantize_expert_safe(source, fmt, group)
            count += 1
        elapsed = time.perf_counter() - started
        results[fmt] = {"calls": count, "calls_per_s": count / elapsed,
                        "encoded_bytes": encoded.numel() * encoded.element_size(),
                        "scale_bytes": scales.numel() * scales.element_size(),
                        "finite_scales": bool(torch.isfinite(scales.cpu()).all())}
    ok = all(item["finite_scales"] for item in results.values())
    return {"status": "pass" if ok else "fail", "requested_device": str(device),
            "formats": results}


def stress_generative_media(plan, seconds):
    placement = plan["activities"]["image-generation"]
    if placement.get("framework") != "torch":
        return {"status": "skip", "reason": "a PyTorch media adapter is not installed"}
    import torch
    device = torch_device(placement["target"])
    torch.manual_seed(17)
    # These are the core operator shapes used repeatedly by diffusion/image
    # decoders and frame-batched video denoisers. Copying one scalar back each
    # iteration synchronizes asynchronous device queues for honest timing.
    denoiser = torch.nn.Sequential(
        torch.nn.Conv2d(4, 16, 3, padding=1), torch.nn.SiLU(),
        torch.nn.Conv2d(16, 4, 3, padding=1),
    ).to(device).eval()
    latent = torch.randn(2, 4, 64, 64).to(device)
    frames = torch.randn(8, 4, 64, 64).to(device)
    image_checks = []
    video_checks = []

    def image_step():
        with torch.no_grad():
            image_checks.append(float(denoiser(latent).mean().cpu()))

    def video_step():
        with torch.no_grad():
            decoded = denoiser(frames)
            temporally_blended = (decoded[1:] + decoded[:-1]) * 0.5
            video_checks.append(float(temporally_blended.mean().cpu()))

    image_calls, image_elapsed = timed_loop(seconds, image_step)
    video_calls, video_elapsed = timed_loop(seconds, video_step)
    finite = all(math.isfinite(value) for value in image_checks + video_checks)
    return {
        "status": "pass" if finite else "fail", "device": str(device),
        "image_batches_per_s": image_calls / image_elapsed,
        "image_pixels_per_s": image_calls * 2 * 64 * 64 / image_elapsed,
        "video_frame_batches_per_s": video_calls / video_elapsed,
        "video_frames_per_s": video_calls * 8 / video_elapsed,
        "finite_outputs": finite,
    }


def stress_data_path(seconds):
    block = bytearray(64 * 1024 * 1024)
    view = memoryview(block)
    target = bytearray(len(block))
    target_view = memoryview(target)
    count, elapsed = timed_loop(seconds, lambda: target_view.__setitem__(slice(None), view))
    gib = len(block) * count / elapsed / (1024 ** 3)
    return {"status": "pass" if gib > 0 else "fail", "ram_copy_gib_per_s": gib,
            "working_set_bytes": len(block) * 2}


def max_status(frameworks):
    if not frameworks.get("max", {}).get("installed"):
        return {"status": "skip", "reason": "MAX is not installed on this operating system/environment"}
    try:
        output = subprocess.run(["max", "--version"], text=True, capture_output=True,
                                timeout=15, check=True).stdout.strip()
        return {"status": "pass", "version": output}
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "fail", "reason": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--utilization", choices=("efficient", "adaptive", "full"), default="adaptive")
    parser.add_argument("--engine", default=str(ROOT / "c" / ("glm.exe" if sys.platform == "win32" else "glm")))
    args = parser.parse_args()
    preferred_python = project_python_candidates(ROOT)[-1]
    if (os.path.normcase(str(Path(preferred_python).resolve())) !=
            os.path.normcase(str(Path(sys.executable).resolve())) and
            not os.environ.get("COLI_STRESS_REEXEC")):
        env = dict(os.environ, COLI_STRESS_REEXEC="1")
        return subprocess.call(
            [preferred_python, str(Path(__file__).resolve()), *sys.argv[1:]], env=env
        )
    inventory = discover_hardware()
    frameworks = discover_frameworks(deep=True)
    inference = select_backend(inventory, engine_capabilities(args.engine), "auto")
    plan = plan_ai_workloads(inventory, frameworks, inference, physical_cpu_count(), args.utilization)
    tests = {
        "data-preparation": stress_data_path(args.seconds),
        "machine-learning-training-fine-tuning-inference-evaluation": stress_torch(plan, args.seconds),
        "image-video-generation": stress_generative_media(plan, args.seconds),
        "quantization": stress_quantization(plan, args.seconds),
        "max-graph-inference": max_status(frameworks),
    }
    failures = [name for name, result in tests.items() if result["status"] == "fail"]
    report = {"schema_version": 1, "status": "fail" if failures else "pass",
              "utilization": args.utilization,
              "memory": {"total_bytes": memory_total(), "available_bytes": memory_available()},
              "plan": plan, "tests": tests, "failures": failures}
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
