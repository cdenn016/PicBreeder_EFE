"""Phase 3 Mandatory Sanity Checks for EFE-Picbreeder.

Validates both online Bayesian observers (``RffBlrObserver`` and
``RndEnsembleObserver``) with real frozen ``facebook/dinov2-small`` embeddings
against the two mandatory invariants from ARCHITECTURE.md Section 6.1:

1. **White Noise & Blank Trap Test:**
   - Probe batch (64 images): 16 IID Gaussian white noise, 16 solid-color blanks,
     16 high-frequency aliasing checkerboards/sinusoids, 16 diverse structured CPPNs.
   - Pre-expose observer to 8 noise + 8 blank stimuli.
   - Pass criteria:
     * median(I_t(structured)) > 2.0 * median(I_t(white_noise))
     * median(I_t(structured)) > 2.0 * median(I_t(blank))
     * With spatial jitter (alpha_jit > 0):
       median(sigma^2_alea(aliasing)) > 1.5 * median(sigma^2_alea(structured))
     * Zero white-noise or blank images in top-8 winners.

2. **Decay & Repulsion (Boredom) Test:**
   - Fixed batch A (16 structured CPPNs) and novel batch B (16 structured CPPNs).
   - Update observer for T=10 steps on A, then T=10 steps on B.
   - Pass criteria:
     * Mean score on A drops by >= 70% from t=0 to t=10
       (and strictly monotonically I_{t+1}(A) <= I_t(A) for RFF-BLR).
     * At t=10, mean(I_10(B)) > 2.0 * mean(I_10(A)).
     * At t=20 (after 10 updates on B), mean(I_20(A)) < 0.5 * mean(I_0(A))
       (no catastrophic forgetting / limit cycles).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import CPPNConfig, NEATConfig, resolve_device, seed_everything
from efe_picbreeder.cppn import (
    CPPNRenderer,
    InnovationTracker,
    create_initial_genome,
    mutate_genome,
)
from efe_picbreeder.encoder import BaseEncoder, DINOv2Encoder, EncodedBatch
from efe_picbreeder.observer import RffBlrObserver, RndEnsembleObserver


def generate_structured_cppn_images(
    count: int,
    render_size: int = 112,
    seed: int = 0,
    mutation_rounds: int = 8,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Render ``count`` diverse multi-layer structured CPPN images in ``[0, 1]``."""
    rng = random.Random(seed)
    cppn_cfg = CPPNConfig(render_size=render_size, color_mode="rgb", init_hidden_nodes=3)
    neat_cfg = NEATConfig(
        add_node_rate=0.45,
        add_conn_rate=0.55,
        activation_mutate_rate=0.35,
        weight_mutate_rate=0.9,
        weight_mutate_power=0.8,
    )
    tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    genomes = []
    # Keep only non-degenerate images (non-trivial spatial variance)
    attempts = 0
    while len(genomes) < count and attempts < count * 8:
        attempts += 1
        g = create_initial_genome(cppn_cfg, tracker, rng)
        for _ in range(mutation_rounds):
            mutate_genome(g, neat_cfg, cppn_cfg, tracker, rng)
        img = renderer.render_batch([g])[0]
        if float(img.std().item()) > 0.08:
            genomes.append(g)

    while len(genomes) < count:
        g = create_initial_genome(cppn_cfg, tracker, rng)
        for _ in range(mutation_rounds):
            mutate_genome(g, neat_cfg, cppn_cfg, tracker, rng)
        genomes.append(g)

    return renderer.render_batch(genomes)


def build_white_noise_trap_probe(
    render_size: int = 112,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Build the 64-image diagnostic probe + 16-image pre-exposure set.

    Returns dict with keys:
        - ``preseed_noise``: (8, 3, H, W)
        - ``preseed_blank``: (8, 3, H, W)
        - ``noise``: (16, 3, H, W) IID Gaussian white noise
        - ``blank``: (16, 3, H, W) uniform/solid colors
        - ``aliasing``: (16, 3, H, W) high-frequency checkerboards & Nyquist sinusoids
        - ``structured``: (16, 3, H, W) diverse multi-layer structured CPPNs
    """
    dev = torch.device(device)
    h = w = int(render_size)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _make_noise(n: int) -> torch.Tensor:
        return (0.5 + 0.25 * torch.randn((n, 3, h, w), generator=gen, dtype=torch.float32)).clamp(0.0, 1.0)

    def _make_blanks(n: int) -> torch.Tensor:
        colors = torch.rand((n, 3, 1, 1), generator=gen, dtype=torch.float32)
        return colors.expand(n, 3, h, w).clone()

    def _make_aliasing(n: int) -> torch.Tensor:
        imgs = []
        iy = torch.arange(h, dtype=torch.float32).view(h, 1)
        ix = torch.arange(w, dtype=torch.float32).view(1, w)
        for k in range(n):
            if k < n // 2:
                # 1-px or 2-px checkerboards with varying RGB contrast
                stride = 1 if k % 2 == 0 else 2
                pat = (((iy // stride) + (ix // stride)) % 2).float()
                c1 = torch.rand((3, 1, 1), generator=gen) * 0.25
                c2 = 0.75 + torch.rand((3, 1, 1), generator=gen) * 0.25
                img = c1 * (1.0 - pat.unsqueeze(0)) + c2 * pat.unsqueeze(0)
            else:
                # Near-Nyquist high-frequency 2D sinusoids (period ~ 2.0-2.5 px)
                fx = float(torch.empty(1).uniform_(2.3, 3.1, generator=gen).item())
                fy = float(torch.empty(1).uniform_(2.3, 3.1, generator=gen).item())
                phase = float(torch.empty(1).uniform_(0.0, 6.28, generator=gen).item())
                wave = 0.5 + 0.5 * torch.sin(fx * ix + fy * iy + phase)
                wave2 = 0.5 + 0.5 * torch.cos(fy * ix - fx * iy + phase)
                wave3 = 0.5 + 0.5 * torch.sin((fx + 0.3) * ix - (fy - 0.2) * iy)
                img = torch.stack((wave, wave2, wave3), dim=0)
            imgs.append(img.clamp(0.0, 1.0))
        return torch.stack(imgs, dim=0)

    preseed_noise = _make_noise(8).to(dev)
    preseed_blank = _make_blanks(8).to(dev)
    noise = _make_noise(16).to(dev)
    blank = _make_blanks(16).to(dev)
    aliasing = _make_aliasing(16).to(dev)
    structured = generate_structured_cppn_images(
        count=16, render_size=render_size, seed=seed + 100, device=dev
    )

    return {
        "preseed_noise": preseed_noise,
        "preseed_blank": preseed_blank,
        "noise": noise,
        "blank": blank,
        "aliasing": aliasing,
        "structured": structured,
    }


def run_white_noise_trap_check(
    observer_name: str,
    observer: RffBlrObserver | RndEnsembleObserver,
    encoder: BaseEncoder,
    probe: dict[str, torch.Tensor],
    preseed_steps: int = 3,
) -> dict[str, Any]:
    """Run Sanity Check 1 (White Noise & Blank Trap Test) on a given observer."""
    preseed_imgs = torch.cat([probe["preseed_noise"], probe["preseed_blank"]], dim=0)
    preseed_batch = encoder.encode_with_jitter(preseed_imgs, num_views=2, max_shift_px=1.0)

    if isinstance(observer, RffBlrObserver):
        observer.preseed(preseed_batch)
    else:
        for step in range(preseed_steps):
            observer.update(preseed_batch, selected_indices=None, generation=step)

    probe_imgs = torch.cat(
        [probe["noise"], probe["blank"], probe["aliasing"], probe["structured"]],
        dim=0,
    )
    probe_batch = encoder.encode_with_jitter(probe_imgs, num_views=2, max_shift_px=1.0)
    scores = observer.score(probe_batch)

    bald = scores.score.detach().float().cpu()
    alea = scores.aleatoric.detach().float().cpu()

    bald_noise = bald[0:16]
    bald_blank = bald[16:32]
    bald_alias = bald[32:48]
    bald_struct = bald[48:64]

    alea_alias = alea[32:48]
    alea_struct = alea[48:64]

    med_noise = float(bald_noise.median().item())
    med_blank = float(bald_blank.median().item())
    med_alias = float(bald_alias.median().item())
    med_struct = float(bald_struct.median().item())

    med_alea_alias = float(alea_alias.median().item())
    med_alea_struct = float(alea_struct.median().item())

    top8_idx = torch.topk(bald, k=8).indices.tolist()
    top8_noise_or_blank = sum(1 for i in top8_idx if i < 32)
    top8_structured = sum(1 for i in top8_idx if i >= 48)

    ratio_struct_vs_noise = med_struct / max(med_noise, 1e-12)
    ratio_struct_vs_blank = med_struct / max(med_blank, 1e-12)
    ratio_alea_alias_vs_struct = med_alea_alias / max(med_alea_struct, 1e-12)

    checks = {
        "struct_gt_2x_noise": med_struct > 2.0 * med_noise,
        "struct_gt_2x_blank": med_struct > 2.0 * med_blank,
        "alea_alias_gt_1.5x_struct": med_alea_alias > 1.5 * med_alea_struct,
        "zero_noise_or_blank_in_top8": top8_noise_or_blank == 0,
    }

    return {
        "observer": observer_name,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "median_bald_structured": med_struct,
            "median_bald_noise": med_noise,
            "median_bald_blank": med_blank,
            "median_bald_aliasing": med_alias,
            "ratio_struct_vs_noise": ratio_struct_vs_noise,
            "ratio_struct_vs_blank": ratio_struct_vs_blank,
            "median_alea_aliasing": med_alea_alias,
            "median_alea_structured": med_alea_struct,
            "ratio_alea_alias_vs_struct": ratio_alea_alias_vs_struct,
            "top8_noise_or_blank_count": top8_noise_or_blank,
            "top8_structured_count": top8_structured,
        },
    }


def run_decay_repulsion_check(
    observer_name: str,
    observer: RffBlrObserver | RndEnsembleObserver,
    batch_a: EncodedBatch,
    batch_b: EncodedBatch,
    steps_per_phase: int = 10,
) -> dict[str, Any]:
    """Run Sanity Check 2 (Decay, Repulsion & No-Catastrophic-Forgetting Test)."""
    mean_a_trace: list[float] = []
    mean_b_trace: list[float] = []

    def _eval() -> tuple[float, float]:
        sa = float(observer.score(batch_a).score.detach().float().mean().item())
        sb = float(observer.score(batch_b).score.detach().float().mean().item())
        mean_a_trace.append(sa)
        mean_b_trace.append(sb)
        return sa, sb

    # t = 0 (initial)
    a0, b0 = _eval()

    # Phase 1: T = 10 updates on batch A
    for t in range(steps_per_phase):
        observer.update(batch_a, selected_indices=None, generation=t)
        _eval()

    a10 = mean_a_trace[steps_per_phase]
    b10 = mean_b_trace[steps_per_phase]

    # Phase 2: T = 10 updates on batch B (forgetting / limit-cycle check)
    for t in range(steps_per_phase):
        observer.update(batch_b, selected_indices=None, generation=steps_per_phase + t)
        _eval()

    a20 = mean_a_trace[2 * steps_per_phase]
    b20 = mean_b_trace[2 * steps_per_phase]

    decay_fraction = 1.0 - (a10 / max(a0, 1e-12))
    repulsion_ratio = b10 / max(a10, 1e-12)
    retention_ratio = a20 / max(a0, 1e-12)

    is_rff = isinstance(observer, RffBlrObserver)
    monotone_a = all(
        mean_a_trace[t + 1] <= mean_a_trace[t] + 1e-9
        for t in range(steps_per_phase)
    )

    checks = {
        "decay_ge_70pct": decay_fraction >= 0.70,
        "repulsion_b10_gt_2x_a10": b10 > 2.0 * a10,
        "no_forgetting_a20_lt_0.5_a0": a20 < 0.5 * a0,
    }
    if is_rff:
        checks["rff_strict_monotonic_decay"] = monotone_a

    return {
        "observer": observer_name,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "mean_a_t0": a0,
            "mean_a_t10": a10,
            "mean_b_t10": b10,
            "mean_a_t20": a20,
            "mean_b_t20": b20,
            "decay_fraction_t0_to_t10": decay_fraction,
            "repulsion_ratio_b10_over_a10": repulsion_ratio,
            "forgetting_ratio_a20_over_a0": retention_ratio,
            "monotone_a_phase1": monotone_a,
        },
        "traces": {
            "mean_a": mean_a_trace,
            "mean_b": mean_b_trace,
        },
    }


def run_all_sanity_checks(
    device: str = "auto",
    render_size: int = 112,
    seed: int = 0,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute both Phase 3 sanity checks for RFF-BLR and RND Ensemble using real DINOv2."""
    seed_everything(seed)
    dev = resolve_device(device)
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=dev)

    # Shared probe for Sanity Check 1
    probe = build_white_noise_trap_probe(render_size=render_size, seed=seed + 42, device=dev)

    # Shared A / B structured CPPN batches for Sanity Check 2
    imgs_a = generate_structured_cppn_images(count=16, render_size=render_size, seed=seed + 201, device=dev)
    imgs_b = generate_structured_cppn_images(count=16, render_size=render_size, seed=seed + 301, device=dev)
    batch_a = encoder.encode_with_jitter(imgs_a, num_views=2, max_shift_px=1.0)
    batch_b = encoder.encode_with_jitter(imgs_b, num_views=2, max_shift_px=1.0)

    results: dict[str, Any] = {"device": str(dev), "render_size": render_size, "observers": {}}

    # 1. RFF-BLR
    rff_check1 = RffBlrObserver(
        embed_dim=encoder.dim,
        num_features=1024,
        lengthscales=(0.4, 0.8, 1.4),
        prior_precision=1.0,
        sigma0_sq=0.05,
        alpha_jit=2.0,
        seed=seed,
        device=dev,
    )
    rff_check2 = RffBlrObserver(
        embed_dim=encoder.dim,
        num_features=1024,
        lengthscales=(0.4, 0.8, 1.4),
        prior_precision=1.0,
        sigma0_sq=0.05,
        alpha_jit=2.0,
        seed=seed,
        device=dev,
    )
    results["observers"]["rff_blr"] = {
        "white_noise_trap": run_white_noise_trap_check("rff_blr", rff_check1, encoder, probe),
        "decay_repulsion": run_decay_repulsion_check("rff_blr", rff_check2, batch_a, batch_b),
    }

    # 2. Anchored Heteroscedastic RND Ensemble (+ Stratified Replay)
    rnd_check1 = RndEnsembleObserver(
        embed_dim=encoder.dim,
        hidden_dim=256,
        out_dim=64,
        ensemble_size=5,
        alpha_prior=1.0,
        beta_nll=0.5,
        lambda_anc=1e-3,
        sigma_min_sq=1e-2,
        sigma_max_sq=10.0,
        alpha_jit=2.0,
        lr=2e-3,
        update_steps=20,
        batch_size=32,
        use_replay=True,
        seed=seed,
        device=dev,
    )
    rnd_check2 = RndEnsembleObserver(
        embed_dim=encoder.dim,
        hidden_dim=256,
        out_dim=64,
        ensemble_size=5,
        alpha_prior=1.0,
        beta_nll=0.5,
        lambda_anc=1e-3,
        sigma_min_sq=1e-2,
        sigma_max_sq=10.0,
        alpha_jit=2.0,
        lr=2e-3,
        update_steps=20,
        batch_size=32,
        use_replay=True,
        seed=seed,
        device=dev,
    )
    results["observers"]["rnd_ensemble"] = {
        "white_noise_trap": run_white_noise_trap_check("rnd_ensemble", rnd_check1, encoder, probe),
        "decay_repulsion": run_decay_repulsion_check("rnd_ensemble", rnd_check2, batch_a, batch_b),
    }

    all_passed = all(
        obs_res["white_noise_trap"]["passed"] and obs_res["decay_repulsion"]["passed"]
        for obs_res in results["observers"].values()
    )
    results["all_passed"] = all_passed

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "sanity_report.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


def _print_report(results: dict[str, Any]) -> None:
    print(f"=== Phase 3 Sanity Checks (DINOv2-S/14, {results['render_size']}x{results['render_size']}, device={results['device']}) ===")
    for name, res in results["observers"].items():
        c1 = res["white_noise_trap"]
        m1 = c1["metrics"]
        print(f"\n[{name}] Check 1 — White Noise & Blank Trap: {'PASS' if c1['passed'] else 'FAIL'}")
        print(
            f"  median BALD: struct={m1['median_bald_structured']:.4f}, "
            f"noise={m1['median_bald_noise']:.4f} ({m1['ratio_struct_vs_noise']:.2f}x), "
            f"blank={m1['median_bald_blank']:.4f} ({m1['ratio_struct_vs_blank']:.2f}x), "
            f"alias={m1['median_bald_aliasing']:.4f}"
        )
        print(
            f"  median aleatoric: alias={m1['median_alea_aliasing']:.4f}, "
            f"struct={m1['median_alea_structured']:.4f} ({m1['ratio_alea_alias_vs_struct']:.2f}x) | "
            f"top-8 noise/blank={m1['top8_noise_or_blank_count']}/8, struct={m1['top8_structured_count']}/8"
        )
        for k, v in c1["checks"].items():
            if not v:
                print(f"    FAILED criterion: {k}")

        c2 = res["decay_repulsion"]
        m2 = c2["metrics"]
        print(f"[{name}] Check 2 — Decay & Repulsion: {'PASS' if c2['passed'] else 'FAIL'}")
        print(
            f"  A(t=0)={m2['mean_a_t0']:.4f} -> A(t=10)={m2['mean_a_t10']:.4f} "
            f"(decay={m2['decay_fraction_t0_to_t10']*100:.1f}%, monotone={m2['monotone_a_phase1']})"
        )
        print(
            f"  B(t=10)={m2['mean_b_t10']:.4f} ({m2['repulsion_ratio_b10_over_a10']:.2f}x A10) | "
            f"A(t=20)={m2['mean_a_t20']:.4f} ({m2['forgetting_ratio_a20_over_a0']*100:.1f}% of A0)"
        )
        for k, v in c2["checks"].items():
            if not v:
                print(f"    FAILED criterion: {k}")

    print(f"\nOVERALL PHASE 3 SANITY CHECKS: {'ALL PASSED' if results['all_passed'] else 'FAILED'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 mandatory EFE-Picbreeder sanity checks.")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--render-size", type=int, default=112, help="CPPN render resolution.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--save-dir", type=str, default="runs/sanity_checks", help="Directory for JSON report.")
    args = parser.parse_args()

    results = run_all_sanity_checks(
        device=args.device,
        render_size=args.render_size,
        seed=args.seed,
        save_dir=args.save_dir,
    )
    _print_report(results)
    if not results["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
