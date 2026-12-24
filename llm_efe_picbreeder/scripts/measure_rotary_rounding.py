"""Size of the rounding of the rotary frequencies in the bfloat16 teacher of Paper 2, on stored texts.

``LLMTeacherSAEEncoder`` converts the whole model to bfloat16, the inverse frequencies of the rotary position encoding
included, which the released model keeps in float32. Every stored run was made this way. The script scores the recorded
best texts of a finished run of Phase 3 behind the two search wrappers with three models: as in the runs (``as_run``),
in bfloat16 with float32 frequencies (``float32_rotary``), and in float32 throughout (``float32_model``). The third shows
how large the rounding of the weights alone is. No text is evolved and no stored file is changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_phase3_sae_eot_ablation as p3  # noqa: E402

DEFAULT_CONFIG = p3.PKG_ROOT / "configs" / "phase3_sae_eot_ablation_corrected.yaml"
DEFAULT_OUT = p3.REPO_ROOT / "llm_efe_picbreeder" / "outputs" / "paper2" / "rotary_rounding" / "rotary_rounding.json"
MAX_THREADS = 8


def set_float32_rotary(model: torch.nn.Module) -> int:
    """Give every rotary embedding of ``model`` the float32 frequencies of its own configuration; return their number."""
    found = [m for m in model.modules() if hasattr(m, "inv_freq") and hasattr(m, "rope_init_fn")]
    for m in found:
        m.register_buffer("inv_freq", m.rope_init_fn(m.config, m.inv_freq.device)[0].float(), persistent=False)
    return len(found)


def stored_texts(runs_dir: Path) -> list[str]:
    """The distinct recorded best texts of every arm and seed."""
    files = sorted(runs_dir.glob("*_seed*.json"))
    return sorted({e["realized_text"] for f in files for e in json.loads(f.read_text(encoding="utf-8")).get("top_elites", [])})


@torch.inference_mode()
def score(encoder: Any, bank: Any, whitening: Any, texts: list[str], cfg: dict[str, Any], batch_size: int = 48) -> dict[str, torch.Tensor]:
    """Residuals ``(N, 2, d)``, margins ``(N, M)`` of all concepts, best concept and likelihood under the current model."""
    encoder._prefix_cache.clear()  # the cached wrappers belong to the frequencies they were computed with
    t = cfg["teacher"]
    eot = p3.MultiWrapperDiscreteEoT(encoder, p3.DEFAULT_EOT_WRAPPERS_V2, naturalness_config=p3.NaturalnessConfig(**cfg["naturalness"]))
    cache = p3.SharedCuratedTeacherCache(eot, bank, whitening, tau=float(t["tau"]), top_q=float(t["top_q"]), max_length=int(t["max_length"]))
    out: dict[str, list[torch.Tensor]] = {"residual": [], "margin": [], "concept": [], "nll": []}
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        ev = cache.evaluate_curated(chunk)
        views = ev["u_detail_views"]  # (b, 2, M)
        out["residual"].append(ev["raw_residuals"].float())
        out["margin"].append(p3.compute_u_eot_sd(views.permute(0, 2, 1).reshape(-1, views.shape[1]))["u_eot"].reshape(len(chunk), -1).float())
        out["concept"].append(ev["best_concept_idx"])
        out["nll"].append(ev["tail_nll_fn"](range(len(chunk))).float())
    return {k: torch.cat(v) for k, v in out.items()}


def compare(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, float]:
    """Differences of ``a`` from ``b``. The margin is that of the best concept under ``b``."""
    row = torch.arange(len(b["concept"]))
    margin_a, margin_b = a["margin"][row, b["concept"]], b["margin"][row, b["concept"]]
    parts = {
        "residual_relative": (a["residual"] - b["residual"]).norm(dim=-1).div(b["residual"].norm(dim=-1)).reshape(-1),
        "margin_abs": (margin_a - margin_b).abs(),
        "nll_abs": (a["nll"] - b["nll"]).abs(),
    }
    out = {f"{k}_{name}": float(f(v)) for k, v in parts.items() for name, f in (("median", torch.median), ("max", torch.max))}
    out["best_concept_changed"] = int((a["concept"] != b["concept"]).sum())
    out["margin_sign_changed"] = int(((margin_a > 0) != (margin_b > 0)).sum())
    return out


def load_encoder(cfg: dict[str, Any], dtype: torch.dtype, num_threads: int) -> Any:
    t = cfg["teacher"]
    sae = p3.load_gemma_scope2_sae(repo_id=t["sae_repo_id"], layer=int(t["hook_layer"]), width=t["width"], l0=t["l0"], site=t["hook_site"], dtype=dtype,
                                   local_files_only=True)
    return p3.LLMTeacherSAEEncoder.from_pretrained(t["model_id"], sae=sae, hook_layer=int(t["hook_layer"]), hook_site=t["hook_site"], dtype=dtype,
                                                   local_files_only=True, num_threads=num_threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Configuration of the finished run whose texts are scored.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="New JSON file.")
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.num_threads <= MAX_THREADS:
        parser.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    if args.out.exists():
        raise SystemExit(f"{args.out.name} exists; give another --out")
    torch.set_num_threads(args.num_threads)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    texts = stored_texts(p3.REPO_ROOT / cfg["experiment"]["output_dir"] / "runs")
    if not texts:
        raise SystemExit("no recorded texts in the run folder of the configuration")
    whitening, bank, _ = p3.load_phase0_whitening_and_bank(p3.REPO_ROOT / cfg["teacher"]["whitening_and_concepts_pt"])

    encoder = load_encoder(cfg, torch.bfloat16, args.num_threads)
    scores = {"as_run": score(encoder, bank, whitening, texts, cfg)}
    replaced = set_float32_rotary(encoder.model)
    if replaced == 0:
        raise SystemExit("the model has no rotary embedding whose frequencies could be replaced")
    scores["float32_rotary"] = score(encoder, bank, whitening, texts, cfg)
    del encoder
    scores["float32_model"] = score(load_encoder(cfg, torch.float32, args.num_threads), bank, whitening, texts, cfg)

    pairs = (("as_run", "float32_rotary"), ("as_run", "float32_model"), ("float32_rotary", "float32_model"))
    result = {
        "config": p3.to_repo_rel_posix(args.config),
        "num_texts": len(texts),
        "rotary_embeddings_replaced": replaced,
        "differences": {f"{a}_minus_{b}": compare(scores[a], scores[b]) for a, b in pairs},
    }
    p3.atomic_write_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
