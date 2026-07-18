#!/usr/bin/env python3
"""Validate a converted OLMoE container against its source tensors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from convert_olmoe import decode_fp4_e2m1, is_expert_weight


def unpack_nibbles(packed: torch.Tensor, width: int) -> torch.Tensor:
    result = torch.empty(
        (packed.shape[0], packed.shape[1] * 2), dtype=torch.uint8
    )
    result[:, 0::2] = packed & 15
    result[:, 1::2] = packed >> 4
    return result[:, :width]


def dequantize(encoded: torch.Tensor, scales: torch.Tensor, width: int,
               expert_format: str, group_size: int) -> torch.Tensor:
    if expert_format == "int8":
        return encoded.float() * scales.float().reshape(-1, 1)
    codes = unpack_nibbles(encoded, width)
    values = (codes.to(torch.int16) - 8).float() if expert_format == "int4" \
        else decode_fp4_e2m1(codes)
    if group_size:
        expanded = scales.float().repeat_interleave(group_size, dim=1)[:, :width]
    else:
        expanded = scales.float().reshape(-1, 1)
    return values * expanded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--converted", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--expert-format", choices=("int8", "int4", "fp4-e2m1"),
                        help="required only to inspect a legacy container with no completion marker")
    parser.add_argument("--group-size", type=int, default=0,
                        help="group size for --expert-format on a legacy container")
    parser.add_argument("--max-relative-rmse", type=float)
    parser.add_argument("--max-absolute-error", type=float)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    marker = args.converted / "colibri_config.json"
    if marker.is_file():
        config = json.loads(marker.read_text())
        expert_format = config["expert_format"]
        group_size = int(config.get("expert_group_size", 0))
    elif args.expert_format:
        expert_format = args.expert_format
        group_size = args.group_size if expert_format != "int8" else 0
    else:
        raise SystemExit("conversion has no completion marker; pass --expert-format only for explicit legacy inspection")
    source_shards = sorted(args.source.glob("*.safetensors"))
    if not source_shards:
        raise SystemExit("no source safetensor shards found")
    quota = max(1, math.ceil(args.limit / len(source_shards)))
    checked = expected_experts = converted_experts = 0
    squared_error = squared_source = maximum = 0.0
    values = 0
    for source_shard in source_shards:
        converted_shard = args.converted / source_shard.name
        if not converted_shard.is_file():
            raise SystemExit(f"missing converted shard: {converted_shard}")
        with safe_open(source_shard, framework="pt", device="cpu") as source, \
             safe_open(converted_shard, framework="pt", device="cpu") as converted:
            source_keys = set(source.keys())
            converted_keys = set(converted.keys())
            expert_names = sorted(name for name in source_keys if is_expert_weight(name))
            expected_experts += len(expert_names)
            converted_experts += sum(name in converted_keys and name + ".qs" in converted_keys
                                     for name in expert_names)
            missing_dense = sorted(name for name in source_keys
                                   if not is_expert_weight(name) and name not in converted_keys)
            missing_experts = sorted(name for name in expert_names
                                     if name not in converted_keys or name + ".qs" not in converted_keys)
            if missing_dense or missing_experts:
                missing = (missing_dense + missing_experts)[:5]
                raise SystemExit("converted shard is structurally incomplete: " + ", ".join(missing))
            step = max(1, len(expert_names) // quota)
            sampled = expert_names[::step][:quota]
            for name in sampled:
                if checked >= args.limit:
                    break
                original = source.get_tensor(name).float()
                encoded = converted.get_tensor(name)
                scales = converted.get_tensor(name + ".qs")
                reconstructed = dequantize(
                    encoded, scales, original.shape[1], expert_format, group_size
                )
                difference = reconstructed - original
                squared_error += float(torch.sum(difference * difference))
                squared_source += float(torch.sum(original * original))
                maximum = max(maximum, float(torch.max(torch.abs(difference))))
                values += original.numel()
                checked += 1
                del original, encoded, scales, reconstructed, difference
    if not checked:
        raise SystemExit("no expert tensors found")
    rmse = math.sqrt(squared_error / values)
    relative_rmse = math.sqrt(squared_error / max(squared_source, 1e-30))
    failures = []
    if args.max_relative_rmse is not None and relative_rmse > args.max_relative_rmse:
        failures.append(f"relative_rmse {relative_rmse} exceeds {args.max_relative_rmse}")
    if args.max_absolute_error is not None and maximum > args.max_absolute_error:
        failures.append(f"max_abs_error {maximum} exceeds {args.max_absolute_error}")
    print(json.dumps({
        "status": "fail" if failures else "pass",
        "expert_format": expert_format,
        "group_size": group_size,
        "tensors": checked,
        "source_shards": len(source_shards),
        "expected_expert_tensors": expected_experts,
        "complete_expert_tensors": converted_experts,
        "values": values,
        "rmse": rmse,
        "relative_rmse": relative_rmse,
        "max_abs_error": maximum,
        "failures": failures,
    }, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
