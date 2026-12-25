"""Determinism check on a chosen device: one fixed input through a fixed transformer-like stack, many passes.

The device-aware form of ``scripts/check_cpu_determinism.py`` (same stack, same sizes, so CPU numbers
are comparable with ``docs/cpu-nondeterminism_2026-12-09.md``). Every pass is compared with the
first; on correct hardware at a fixed thread count all passes are bit-identical::

    python scripts/check_determinism.py --device cpu --threads 8 --passes 120
    python scripts/check_determinism.py --device cuda --json-out det.json

On CUDA it first applies ``torch.use_deterministic_algorithms(True)``,
``CUBLAS_WORKSPACE_CONFIG=:4096:8`` and ``torch.backends.cudnn.benchmark = False``
(:func:`efe_picbreeder.device.configure_cuda_determinism`). BF16 is skipped on a GPU without native
BF16 support. A pass with a NaN or an infinity counts as differing, and if the first pass has one, every
repeat pass does. Prints one JSON object; exit code 0 when no repeat pass differs from the first, 1
otherwise, 2 when a cell ran no repeat pass (inconclusive).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

D_MODEL, N_LAYERS, BATCH, SEQ, HEADS, VOCAB = 1152, 12, 16, 48, 4, 32000


def build_stack(device: str, seed: int = 0) -> dict[str, Any]:
    """Fixed weights and input drawn in FP32 on the CPU from ``seed``, then moved to ``device``."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    d = D_MODEL

    def rn(*shape: int) -> "torch.Tensor":
        return torch.randn(*shape, generator=g)

    stack = {
        "Wq": [rn(d, d) / d**0.5 for _ in range(N_LAYERS)],
        "Wv": [rn(d, d) / d**0.5 for _ in range(N_LAYERS)],
        "W1": [rn(4 * d, d) / d**0.5 for _ in range(N_LAYERS)],
        "W2": [rn(d, 4 * d) / (4 * d) ** 0.5 for _ in range(N_LAYERS)],
        "head": rn(VOCAB, d) / d**0.5,
        "x0": rn(BATCH, SEQ, d),
    }
    return {k: ([t.to(device) for t in v] if isinstance(v, list) else v.to(device)) for k, v in stack.items()}


def forward(stack: dict[str, Any], dtype: Any) -> Any:
    """Attention and MLP blocks with RMS normalization, then a vocabulary head on the last 4 positions."""
    import torch
    import torch.nn.functional as F

    d = D_MODEL
    with torch.no_grad():
        x = stack["x0"].to(dtype)  # (B, S, d)
        for i in range(N_LAYERS):
            q = (x @ stack["Wq"][i].to(dtype).T).view(BATCH, SEQ, HEADS, d // HEADS).transpose(1, 2)  # (B, H, S, d/H)
            v = (x @ stack["Wv"][i].to(dtype).T).view(BATCH, SEQ, HEADS, d // HEADS).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, q, v, is_causal=True).transpose(1, 2).reshape(BATCH, SEQ, d)
            x = x + a
            x = x + F.gelu(x @ stack["W1"][i].to(dtype).T) @ stack["W2"][i].to(dtype).T
            x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype)
        return (x[:, -4:] @ stack["head"].to(dtype).T).float()  # (B, 4, V)


def run_cell(stack: dict[str, Any], dtype_name: str, passes: int, time_budget_s: float) -> dict[str, Any]:
    """Run ``passes`` forward passes (or until the time budget ends) and compare each with the first.

    A comparison with a non-finite value counts as a difference (``inf``): the difference would be NaN, which no
    threshold below would count.
    """
    import torch

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    ref = forward(stack, dtype)
    ref_finite = bool(torch.isfinite(ref).all())
    diffs: list[float] = []
    t0 = time.perf_counter()
    while len(diffs) < passes - 1 and (time.perf_counter() - t0) < time_budget_s:
        cur = forward(stack, dtype)
        finite = ref_finite and bool(torch.isfinite(cur).all())
        diffs.append(float((cur - ref).abs().max()) if finite else float("inf"))
    elapsed = time.perf_counter() - t0
    return {
        "dtype": dtype_name,
        "repeat_passes": len(diffs),
        "ref_max_abs": float(ref.abs().max()),
        "ref_finite": ref_finite,
        "n_nonzero": sum(x > 0 for x in diffs),
        "n_gt_1e-3": sum(x > 1e-3 for x in diffs),
        "n_gt_1": sum(x > 1 for x in diffs),
        "max_diff": max(diffs) if diffs else 0.0,
        "sec_per_pass": round(elapsed / max(1, len(diffs)), 4),
    }


def run_check(
    device: str,
    threads: int,
    passes: int,
    dtypes: list[str],
    time_budget_s: float,
    *,
    warn_only: bool = False,
) -> dict[str, Any]:
    """Run the check and return the result record (``passed`` is True only for zero differing passes)."""
    import torch

    from efe_picbreeder.device import configure_cuda_determinism, cuda_has_native_bf16, describe_runtime

    torch.set_num_threads(int(threads))
    det_settings: dict[str, Any] | None = None
    skipped: list[dict[str, str]] = []
    if device == "cuda":
        det_settings = configure_cuda_determinism(warn_only=warn_only)
        if "bf16" in dtypes and not cuda_has_native_bf16():
            dtypes = [d for d in dtypes if d != "bf16"]
            skipped.append({"dtype": "bf16", "reason": "GPU has no native BF16 support"})
    stack = build_stack(device, seed=0)
    cells = [run_cell(stack, name, passes, time_budget_s) for name in dtypes]
    differing = sum(int(c["n_nonzero"]) for c in cells)
    inconclusive = any(int(c["repeat_passes"]) == 0 for c in cells) or not cells
    return {
        "check": "check_determinism",
        "device": device,
        "threads": int(threads),
        "passes_requested": int(passes),
        "time_budget_s": float(time_budget_s),
        "cuda_determinism": det_settings,
        "skipped": skipped,
        "runtime": describe_runtime(device),
        "cells": cells,
        "repeat_passes": sum(int(c["repeat_passes"]) for c in cells),
        "differing_passes": differing,
        "inconclusive": bool(inconclusive),
        "passed": bool(differing == 0 and not inconclusive),
    }


def main(argv: list[str] | None = None) -> int:
    from efe_picbreeder.device import DEVICE_CHOICES, resolve_device_choice

    ap = argparse.ArgumentParser(description="Pass-to-pass determinism check on CPU or CUDA.")
    ap.add_argument("--device", choices=DEVICE_CHOICES, default=None, help="Default: $EFE_DEVICE, else cpu.")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--passes", type=int, default=120)
    ap.add_argument("--dtypes", nargs="+", choices=("fp32", "bf16"), default=["fp32", "bf16"])
    ap.add_argument("--time-budget-s", type=float, default=300.0, help="Per-dtype time limit (slow BF16 CPUs).")
    ap.add_argument("--warn-only", action="store_true", help="CUDA: warn instead of raising on nondeterministic ops.")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args(argv)

    device = resolve_device_choice(args.device)
    out = run_check(device, args.threads, args.passes, list(args.dtypes), args.time_budget_s, warn_only=args.warn_only)
    text = json.dumps(out)
    print(text, flush=True)
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if out["inconclusive"]:
        return 2
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
