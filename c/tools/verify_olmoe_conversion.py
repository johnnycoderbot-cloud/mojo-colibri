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
    args = parser.parse_args()

    config = json.loads((args.converted / "colibri_config.json").read_text())
    expert_format = config["expert_format"]
    group_size = int(config.get("expert_group_size", 0))
    checked = 0
    squared_error = squared_source = maximum = 0.0
    values = 0
    for source_shard in sorted(args.source.glob("*.safetensors")):
        converted_shard = args.converted / source_shard.name
        if not converted_shard.is_file():
            raise SystemExit(f"missing converted shard: {converted_shard}")
        with safe_open(source_shard, framework="pt", device="cpu") as source, \
             safe_open(converted_shard, framework="pt", device="cpu") as converted:
            for name in source.keys():
                if not is_expert_weight(name):
                    continue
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
                if checked >= args.limit:
                    break
        if checked >= args.limit:
            break
    if not checked:
        raise SystemExit("no expert tensors found")
    rmse = math.sqrt(squared_error / values)
    relative_rmse = math.sqrt(squared_error / max(squared_source, 1e-30))
    print(json.dumps({
        "expert_format": expert_format,
        "group_size": group_size,
        "tensors": checked,
        "values": values,
        "rmse": rmse,
        "relative_rmse": relative_rmse,
        "max_abs_error": maximum,
    }, indent=2))


if __name__ == "__main__":
    main()
