#!/usr/bin/env python3
"""Convert an OLMoE HuggingFace checkpoint to a Colibri expert format.

Downloads or converts a local OLMoE checkpoint (e.g., allenai/OLMoE-1B-7B-0125-Instruct).
Dense weights stay as-is (engine reads BF16/F16 → F32 on load).
Expert weights can use row-wise INT8, packed INT4, or packed FP4 E2M1 with
float32 row scales. INT4 and FP4 are distinct encodings and are never relabeled.

Usage:
  python tools/convert_olmoe.py --repo allenai/OLMoE-1B-7B-0125-Instruct --out ./olmoe_i4 --expert-format int4
  python tools/convert_olmoe.py --model ./OLMoE-1B-7B-0125-Instruct --out ./olmoe_fp4 --expert-format fp4-e2m1
"""

import argparse, importlib.util, json, math, os, struct, sys
from pathlib import Path

# Windows: force UTF-8 output
if sys.platform == "win32":
    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding="utf-8")
        except (AttributeError, OSError): pass

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError as exc:
    sys.exit(f"Missing dependencies: {exc}. Install: pip install torch safetensors")


EXPERT_KEY_RE = r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight"


FP4_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_DEVICE_FALLBACK_WARNED = False


def _pack_nibbles(codes: torch.Tensor, zero_code: int) -> torch.Tensor:
    """Pack uint4 codes row-wise, low nibble first, padding odd rows safely."""
    if codes.shape[1] & 1:
        padding = torch.full(
            (codes.shape[0], 1), zero_code, dtype=torch.uint8, device=codes.device
        )
        codes = torch.cat((codes, padding), dim=1)
    low = codes[:, 0::2]
    # Arithmetic packing avoids backend-specific uint8 bit-shift fallbacks
    # (notably DirectML) while remaining exactly equivalent for 4-bit codes.
    high = codes[:, 1::2] * 16
    return (low + high).contiguous()


def quantize_expert(
    w: torch.Tensor, expert_format: str, group_size: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return encoded weights and float32 per-row scales for one expert matrix."""
    w_f32 = w.float()
    if expert_format == "int8":
        row_max = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        scales = row_max / 127.0
        encoded = (w_f32 / scales).round().clamp(-127, 127).to(torch.int8)
        return encoded, scales.squeeze(1).float()
    if expert_format not in ("int4", "fp4-e2m1"):
        raise ValueError(f"unsupported expert format: {expert_format}")

    width = w_f32.shape[1]
    per_row = group_size == 0
    if group_size and (group_size < 2 or group_size & 1):
        raise ValueError("4-bit group size must be zero or a positive even integer")
    group_size = group_size or width
    codes = torch.empty_like(w_f32, dtype=torch.uint8)
    group_scales = []
    thresholds = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    for start in range(0, width, group_size):
        stop = min(start + group_size, width)
        group = w_f32[:, start:stop]
        maximum = group.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        scale = maximum / (7.0 if expert_format == "int4" else 6.0)
        normalized = group / scale
        if expert_format == "int4":
            q = normalized.round().clamp(-8, 7).to(torch.int16)
            codes[:, start:stop] = (q + 8).to(torch.uint8)
        else:
            # Comparisons and FP32 adds are implemented on more framework
            # adapters than bucketize (DirectML otherwise falls back to CPU).
            absolute = normalized.abs()
            magnitude_f32 = torch.zeros_like(absolute)
            for threshold in thresholds:
                magnitude_f32 += (absolute >= threshold).float()
            magnitude = magnitude_f32.to(torch.uint8)
            sign = ((normalized < 0) & (magnitude != 0)).to(torch.uint8) * 8
            codes[:, start:stop] = magnitude + sign
        group_scales.append(scale)
    encoded = _pack_nibbles(codes, zero_code=8 if expert_format == "int4" else 0)
    scales = torch.cat(group_scales, dim=1).float()
    return encoded, scales.squeeze(1) if per_row else scales


def quantize_expert_safe(
    w: torch.Tensor, expert_format: str, group_size: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize on the selected device, retrying unsupported operators on CPU."""
    global _DEVICE_FALLBACK_WARNED
    try:
        return quantize_expert(w, expert_format, group_size)
    except RuntimeError as error:
        if w.device.type == "cpu":
            raise
        if not _DEVICE_FALLBACK_WARNED:
            print(f"WARNING: {w.device} lacks a required quantization operator; "
                  f"falling back to CPU for affected tensors ({error})", file=sys.stderr)
            _DEVICE_FALLBACK_WARNED = True
        return quantize_expert(w.cpu(), expert_format, group_size)


def decode_fp4_e2m1(code: torch.Tensor) -> torch.Tensor:
    """Decode unpacked FP4 E2M1 nibbles; useful for converter verification."""
    values = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32, device=code.device)
    magnitude = values[(code & 7).long()]
    return torch.where((code & 8) != 0, -magnitude, magnitude)


def is_expert_weight(name: str) -> bool:
    import re
    return bool(re.search(EXPERT_KEY_RE, name))


def resolve_device(requested: str) -> torch.device:
    """Select an installed PyTorch accelerator without requiring a vendor package."""
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif getattr(torch, "xpu", None) and torch.xpu.is_available():
            requested = "xpu"
        elif (getattr(getattr(torch, "backends", None), "mps", None) and
              torch.backends.mps.is_available()):
            requested = "mps"
        elif importlib.util.find_spec("torch_directml") is not None:
            requested = "directml"
        else:
            requested = "cpu"
    directml = None
    if requested == "directml":
        try:
            import torch_directml
            directml = torch_directml.device()
        except (ImportError, RuntimeError):
            directml = None
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "xpu": bool(getattr(torch, "xpu", None) and torch.xpu.is_available()),
        "mps": bool(getattr(getattr(torch, "backends", None), "mps", None) and
                    torch.backends.mps.is_available()),
        "directml": directml is not None,
    }
    if not available.get(requested, False):
        raise ValueError(f"PyTorch device {requested} is not available")
    return directml if requested == "directml" else torch.device(requested)


def main():
    ap = argparse.ArgumentParser(description="Convert OLMoE HF checkpoint for Colibri")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="HuggingFace repo ID")
    src.add_argument("--model", help="Local HF checkpoint directory")
    ap.add_argument("--out", required=True, help="Output model directory")
    ap.add_argument(
        "--expert-format", choices=("int8", "int4", "fp4-e2m1"),
        help="Expert storage/compute format (default: int8, exact-mode baseline)",
    )
    ap.add_argument(
        "--ebits", type=int, choices=(4, 8),
        help="Compatibility alias: 4 selects int4 and 8 selects int8",
    )
    ap.add_argument(
        "--group-size", type=int, default=128,
        help="Values per scale for 4-bit formats; 0 uses one scale per row (default: 128)",
    )
    ap.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "xpu", "mps", "directml"), default="auto",
        help="PyTorch device for quantization math; output is staged back to RAM per shard",
    )
    args = ap.parse_args()
    expert_format = args.expert_format or (f"int{args.ebits}" if args.ebits else "int8")
    if args.expert_format and args.ebits and args.expert_format != f"int{args.ebits}":
        ap.error("--expert-format and --ebits select different formats")
    if args.group_size < 0 or (args.group_size and (args.group_size < 2 or args.group_size & 1)):
        ap.error("--group-size must be zero or a positive even integer")
    group_size = args.group_size if expert_format != "int8" else 0
    try:
        device = resolve_device(args.device)
    except ValueError as error:
        ap.error(str(error))
    print(f"Quantization compute device: {device}")

    if args.repo:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        print(f"Downloading {args.repo}...")
        try:
            src_dir = snapshot_download(args.repo, local_files_only=True, max_workers=4)
        except LocalEntryNotFoundError:
            src_dir = None
        if src_dir is None or not any(Path(src_dir).glob("*.safetensors")):
            print("Downloading safetensors...")
            src_dir = snapshot_download(args.repo, max_workers=4)
    else:
        src_dir = args.model

    src = Path(src_dir)
    if not src.is_dir():
        sys.exit(f"Model directory not found: {src}")
    if not (src / "config.json").is_file():
        sys.exit(f"config.json missing in {src}")
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        sys.exit(f"No safetensors found in {src}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # A completed marker is the router's trust boundary. Remove it before any
    # shard is replaced and publish it atomically only after every shard has
    # been written. An interrupted conversion is therefore never runnable.
    import shutil
    marker = out / "colibri_config.json"
    incomplete = out / "colibri_conversion_incomplete.json"
    marker.unlink(missing_ok=True)
    incomplete.write_text(json.dumps({"status": "incomplete",
                                      "expert_format": expert_format,
                                      "expert_group_size": group_size}, indent=2) + "\n",
                          encoding="utf-8")
    config_temporary = out / "config.json.partial"
    shutil.copy2(src / "config.json", config_temporary)
    os.replace(config_temporary, out / "config.json")
    completed_config = {
        "format_version": 1,
        "architecture": "olmoe",
        "expert_format": expert_format,
        "expert_group_size": group_size,
        "accumulator": "int32" if expert_format.startswith("int") else "fp32",
        "status": "complete",
    }
    print(f"config.json -> {out}")

    # Process safetensors
    expert_count = 0
    total_expert_f32 = total_expert_q = 0

    for si, shard in enumerate(shards, 1):
        print(f"[{si}/{len(shards)}] {shard.name}...", end=" ", flush=True)
        tensors = load_file(str(shard))
        out_tensors = {}
        for name, tensor in tensors.items():
            if is_expert_weight(name):
                expert_count += 1
                q, scales = quantize_expert_safe(tensor.to(device), expert_format, group_size)
                total_expert_f32 += tensor.numel() * tensor.element_size()
                total_expert_q += q.numel() * 1 + scales.numel() * 4
                out_tensors[name] = q.cpu().contiguous()
                out_tensors[name + ".qs"] = scales.cpu().contiguous()
            else:
                out_tensors[name] = tensor

        out_shard = out / shard.name
        temporary_shard = out / f"{shard.name}.partial"
        save_file(
            out_tensors, str(temporary_shard),
            metadata={
                "colibri.format_version": "1",
                "colibri.architecture": "olmoe",
                "colibri.expert_format": expert_format,
                "colibri.expert_group_size": str(group_size),
            },
        )
        os.replace(temporary_shard, out_shard)
        ratio = total_expert_q / max(total_expert_f32, 1) * 100
        print(f"ok")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "xpu":
            torch.xpu.empty_cache()

    marker_temporary = out / "colibri_config.json.partial"
    marker_temporary.write_text(json.dumps(completed_config, indent=2) + "\n",
                                encoding="utf-8")
    os.replace(marker_temporary, marker)
    incomplete.unlink(missing_ok=True)
    print(f"\nDone. {expert_count} expert tensors encoded as {expert_format}.")
    print(f"Expert storage: {total_expert_f32/1e9:.1f} GB -> {total_expert_q/1e9:.1f} GB ({ratio:.0f}%)")
    print(f"Model ready at: {out}")
    if expert_format != "int8":
        print("WARNING: 4-bit output is opt-in; validate it against a token or quality oracle before deployment.")
    print(f"\nRun: SNAP={out} ./olmoe 32 {expert_format} ref.json")


if __name__ == "__main__":
    main()
