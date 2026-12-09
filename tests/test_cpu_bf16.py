"""Tests for CPU BF16 autocast fidelity, V=1 spatial jitter, and overnight CPU runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from efe_picbreeder.config import load_config
from efe_picbreeder.encoder import DINOv2Encoder

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_cpu_bf16_dinov2_cosine_fidelity_and_unit_norm() -> None:
    """CPU BF16 autocast on DINOv2-S/14 must match FP32 with cosine > 0.999 and return float32 unit vectors."""
    enc_fp32 = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=False)
    enc_bf16 = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)

    gen = torch.Generator(device="cpu").manual_seed(42)
    imgs = torch.rand((8, 3, 112, 112), generator=gen, dtype=torch.float32)

    z32 = enc_fp32.encode(imgs)
    z16 = enc_bf16.encode(imgs)

    assert z16.shape == (8, 384)
    assert z16.dtype == torch.float32
    assert torch.isfinite(z16).all()
    assert torch.allclose(z16.norm(p=2, dim=-1), torch.ones(8), atol=1e-5)

    cos = (z32 * z16).sum(dim=-1)
    assert float(cos.mean().item()) > 0.999, f"Mean cosine {cos.mean().item():.6f} <= 0.999"
    assert float(cos.min().item()) > 0.998, f"Min cosine {cos.min().item():.6f} <= 0.998"


@pytest.mark.slow
def test_jitter_views_1_aliasing_vs_smooth() -> None:
    """jitter_views=1 (base + 1 shifted view) must yield positive variance on aliasing/noise and ~0 on smooth."""
    enc = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)

    # Smooth solid image vs. high-frequency Nyquist checkerboard / white noise
    solid = torch.full((1, 3, 112, 112), 0.5, dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.arange(112), torch.arange(112), indexing="ij")
    checker = ((xx + yy) % 2).float().view(1, 1, 112, 112).expand(1, 3, 112, 112).contiguous()
    gen = torch.Generator(device="cpu").manual_seed(7)
    noise = torch.rand((1, 3, 112, 112), generator=gen, dtype=torch.float32)

    imgs = torch.cat([solid, checker, noise], dim=0)
    batch = enc.encode_with_jitter(imgs, num_views=1, max_shift_px=1.0)

    assert batch.embeddings.shape == (3, 384)
    assert batch.view_embeddings is not None
    assert batch.view_embeddings.shape == (3, 2, 384)
    assert batch.jitter_var is not None
    assert batch.jitter_var.shape == (3,)
    assert torch.isfinite(batch.jitter_var).all()

    solid_var = float(batch.jitter_var[0].item())
    checker_var = float(batch.jitter_var[1].item())
    noise_var = float(batch.jitter_var[2].item())

    assert solid_var < 1e-4, f"Expected near-zero jitter on solid image, got {solid_var}"
    assert checker_var > 5.0 * max(solid_var, 1e-5), f"Expected high jitter on checkerboard, got {checker_var}"
    assert noise_var > 5.0 * max(solid_var, 1e-5), f"Expected high jitter on white noise, got {noise_var}"

    # Disabled jitter when max_shift_px=0.0
    disabled = enc.encode_with_jitter(imgs, num_views=1, max_shift_px=0.0)
    assert disabled.jitter_var is None
    assert disabled.view_embeddings is None


def test_overnight_cpu_config_loads() -> None:
    """configs/cpu_overnight_rff_hsv.yaml must load with expected Zen 5 CPU scale-up defaults."""
    cfg = load_config(REPO_ROOT / "configs" / "cpu_overnight_rff_hsv.yaml")
    assert cfg.evolution.pop_size == 48
    assert cfg.evolution.generations == 500
    assert cfg.cppn.render_size == 112
    assert cfg.cppn.color_mode == "hsv"
    assert cfg.selection.num_parents == 12
    assert cfg.encoder.cpu_bf16 is True
    assert cfg.encoder.jitter_views == 1
    assert cfg.observer.kind == "rff_blr"


def test_run_overnight_cpu_dry_run_cli() -> None:
    """scripts/run_overnight_cpu.py --dry-run must exit 0 and print the ETA plan."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_overnight_cpu.py"),
            "--seeds",
            "42",
            "137",
            "--generations",
            "500",
            "--render-size",
            "112",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Overnight CPU Scale-Up Plan" in proc.stdout
    assert "Estimated total evolution wall-time" in proc.stdout
