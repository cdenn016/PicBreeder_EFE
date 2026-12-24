"""Tests for scripts/replot_paper4_figures.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import pytest  # noqa: E402
import replot_paper4_figures as rp4  # noqa: E402


def _stat(val: float, sd: float = 0.01) -> dict[str, float]:
    return {"n": 5.0, "mean": val, "sd_ddof1": sd}


def _make_synthetic_summary(layer_tag: str, d_model: int, offset: float = 0.0) -> dict[str, Any]:
    c1_arms: dict[str, Any] = {}
    for idx, k in enumerate(
        [
            "p3_ufr_adam",
            "p3_loreft_r4",
            "p3_continual_olora_qv",
            "p3_continual_lora_qv",
            "l1_radius_only_k8_rho100",
            "dyn_sae_m16",
            "dyn_sae_m64",
            "dyn_sae_m256",
            f"kv_free_r1_{layer_tag}",
            f"kv_free_r4_{layer_tag}",
            "dyn_sae_m256_decay",
            "kv_free_r4_decay",
            "grace_codebook",
            "wise_dual_memory",
        ]
    ):
        c1_arms[k] = {
            "final_avg_top1_t1_t6": _stat(0.22 + 0.01 * idx + offset, 0.005),
            "final_forget_kl_t0_t5": _stat(0.001 * (idx + 1), 0.0002),
            "avg_current_lift_t1_t6": _stat(0.5 - 0.1 * idx + offset, 0.05),
        }

    def _dm_block(scale: float) -> dict[str, Any]:
        return {
            "by_m": {
                str(m): {
                    "cos_psi": _stat(min(1.0, scale * (m / d_model) ** 0.5), 0.005),
                    "null_cos": _stat((m / d_model) ** 0.5, 0.0),
                }
                for m in (8, 16, 64, 256)
            }
        }

    dark_matter: dict[str, Any] = {
        "dyn_sae_m256": _dm_block(2.0),
        f"kv_free_r4_{layer_tag}": _dm_block(1.1),
    }
    if layer_tag == "l20":
        dark_matter["kv_free_r4_vs_gs1_16k_l0_38"] = _dm_block(1.08)
        dark_matter["kv_free_r4_vs_gs1_16k_l0_71"] = _dm_block(1.05)

    blind_arms = ["base", "dyn_sae_m256", "dyn_sae_m256_decay", f"kv_free_r4_{layer_tag}", "kv_free_r4_decay"]
    blind_block = {
        k: {"rep3_on": _stat(0.2 + 0.03 * i), "blind_fluency_pass_rate": _stat(0.4 + 0.05 * i)}
        for i, k in enumerate(blind_arms)
    }

    c2_arms: dict[str, Any] = {}
    for idx, k in enumerate(
        [
            "dyn_sae_m256_hybrid",
            "dyn_sae_m256_hybrid_decay",
            "kv_free_r4_hybrid",
            "kv_free_r4_hybrid_decay",
            "pure_sae_soft_key",
            "pure_lda_key",
            "grace_tight_key",
            "grace_loose_key",
            "grace_codebook",
            "grace_codebook_loose",
            "wise_dual_memory",
            "loreft_r4",
            "continual_olora_qv",
            "continual_lora_qv",
        ]
    ):
        entry: dict[str, Any] = {
            "final_avg_top1_t1_t12": _stat(0.18 + 0.008 * idx + offset, 0.005),
            "para_top1": _stat(0.15 + 0.006 * idx + offset, 0.004),
            "near_miss_kl": _stat(0.0 if k == "grace_codebook" else 0.03 * (idx + 1), 0.002),
        }
        if k in {"pure_sae_soft_key", "pure_lda_key", "grace_tight_key", "grace_loose_key", "grace_codebook_loose"}:
            entry["router_swap_kl_vs_hybrid_diag"] = _stat(0.4 + 0.1 * idx, 0.02)
        else:
            entry["final_forget_kl_t1_t11"] = _stat(0.3 + 0.1 * idx, 0.02)
        c2_arms[k] = entry

    routers = {
        rk: {
            nk: {"para_route_recall": 0.5 + 0.02 * i + 0.01 * j, "near_miss_fp": 0.04 + 0.02 * i + 0.005 * j}
            for j, nk in enumerate(("N6", "N12", "N16"))
        }
        for i, rk in enumerate(("hybrid_t0", "pure_sae_soft", "pure_lda_t0", "grace_tight", "grace_loose"))
    }

    c3_arms = {
        k: {
            "final_avg_top1_t1_t6": _stat(0.20 + 0.02 * i + offset, 0.01),
            "final_forget_kl_t0_t5": _stat(0.4 + 0.5 * i, 0.05),
            "final_bwt_top1_t0_t5": _stat(-0.22 + 0.02 * i, 0.01),
        }
        for i, k in enumerate(
            [
                "shared_ufr_adam",
                "shared_ufr_bridge5_adam",
                "shared_randsparse_adam",
                "shared_dense_adam",
                "shared_ufr_momsgd",
                "shared_randsparse_momsgd",
                "shared_dense_momsgd",
            ]
        )
    }

    return {
        "suite_c1": {
            "arms": c1_arms,
            "dark_matter": dark_matter,
            "blind_generation": {"aggregated": {"pythia_160m": blind_block, "gpt2": blind_block}},
        },
        "suite_c2": {"arms": c2_arms, "n16_scaling_probe": {"routers": routers}},
        "suite_c3": {"arms": c3_arms},
    }


def test_replot_paper4_all_five_figures_and_31_arm_matching(tmp_path: Path) -> None:
    g3_dir = tmp_path / "g3"
    g2_dir = tmp_path / "g2"
    out_dir = tmp_path / "figs"
    g3_dir.mkdir()
    g2_dir.mkdir()
    (g3_dir / "summary.json").write_text(json.dumps(_make_synthetic_summary("l17", 1152, 0.0)), encoding="utf-8")
    (g2_dir / "summary.json").write_text(json.dumps(_make_synthetic_summary("l20", 2304, 0.01)), encoding="utf-8")

    paths, stats = rp4.replot_all(g3_dir, g2_dir, out_dir)
    expected = {
        "fig_c1_frontier.png",
        "fig_c1_darkmatter.png",
        "fig_c2_stress.png",
        "fig_c3_sharedbank.png",
        "fig_cross_model.png",
    }
    assert {p.name for p in paths} == expected
    for p in paths:
        assert p.exists() and p.stat().st_size > 10_000
    assert stats["n_arms"] == 31.0
    assert stats["acc_spearman_rho"] > 0.99
    assert stats["fkl_spearman_rho"] > 0.99


def test_rank_correlations_without_the_exchanged_keys_and_per_suite(tmp_path: Path) -> None:
    g3, g2 = _make_synthetic_summary("l17", 1152, 0.0), _make_synthetic_summary("l20", 2304, 0.01)
    _, stats = rp4.plot_fig_cross_model(g3, g2, tmp_path / "a.png")
    assert (stats["n_arms"], stats["n_arms_own_kl"], stats["n_arms_c1"], stats["n_arms_c2"], stats["n_arms_c3"]) == (31, 26, 12, 7, 7)
    # The KL of an arm with exchanged keys is another quantity: turning its order around moves the pooled value only.
    exchanged = [k for k, a in g2["suite_c2"]["arms"].items() if "router_swap_kl_vs_hybrid_diag" in a]
    kls = [g2["suite_c2"]["arms"][k]["router_swap_kl_vs_hybrid_diag"] for k in exchanged]
    for k, v in zip(exchanged, reversed(kls)):
        g2["suite_c2"]["arms"][k]["router_swap_kl_vs_hybrid_diag"] = v
    _, turned = rp4.plot_fig_cross_model(g3, g2, tmp_path / "b.png")
    assert turned["fkl_spearman_rho"] < stats["fkl_spearman_rho"] and turned["fkl_spearman_rho_own_kl"] == stats["fkl_spearman_rho_own_kl"]
    assert not any(k.endswith("_p") for k in stats)


def test_axes_grow_where_a_value_lies_outside_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert rp4._limits(0.02, 2.7, [0.0275, 1.0], log=True) == (0.02, 2.7)  # the limits of the registered runs stay
    low, high = rp4._limits(0.02, 2.7, [0.004, 1.0], log=True)
    assert low < 0.004 and high == 2.7
    assert rp4._limits(18.0, 46.0, [50.0]) == (18.0, 50.0 + 0.05 * 32.0)
    g3, g2 = _make_synthetic_summary("l17", 1152, 0.0), _make_synthetic_summary("l20", 2304, 0.01)
    g3["suite_c2"]["arms"]["pure_lda_key"]["near_miss_kl"]["mean"] = 0.003
    g3["suite_c1"]["arms"]["dyn_sae_m256"]["final_avg_top1_t1_t6"]["mean"] = 0.62
    close, figs = rp4.plt.close, []
    monkeypatch.setattr(rp4.plt, "close", figs.append)
    rp4.plot_fig_c1_frontier(g3, g2, tmp_path / "c1.png")
    rp4.plot_fig_c2_stress(g3, g2, tmp_path / "c2.png")
    assert figs[0].axes[0].get_ylim()[1] > 62.0 and figs[0].axes[1].get_ylim()[1] > 62.0
    assert figs[1].axes[1].get_xlim()[0] < 0.003
    for f in figs:
        close(f)


def test_arms_with_exchanged_keys_are_hollow_and_named_in_the_legend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g3, g2 = _make_synthetic_summary("l17", 1152, 0.0), _make_synthetic_summary("l20", 2304, 0.01)
    rows = rp4.collect_cross_model_arms(g3, g2)
    assert {r["arm_g3"] for r in rows if r.get("exchanged")} == {
        "pure_sae_soft_key", "pure_lda_key", "grace_tight_key", "grace_loose_key", "grace_codebook_loose",
    }  # fmt: skip
    close, figs = rp4.plt.close, []
    monkeypatch.setattr(rp4.plt, "close", figs.append)
    rp4.plot_fig_cross_model(g3, g2, tmp_path / "fig_cross_model.png")
    for ax in figs[0].axes:
        hollow = [c for c in ax.collections if c.get_facecolor().tolist() == [[1.0, 1.0, 1.0, 1.0]]]
        assert [len(c.get_offsets()) for c in hollow] == [5] and sum(len(c.get_offsets()) for c in ax.collections) == 31
    assert "Twelve-task stress, keys exchanged" in [x.get_text() for x in figs[0].axes[0].get_legend().get_texts()]
    close(figs[0])
