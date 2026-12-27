r"""Test lift per skill of each SAE atom of Suite A when it is added to every prompt, in float32.

In ``eval_suite_a_fp32.py`` the equal blend of the eight atom decoders, which is told nothing about a prompt, lifts more
than the clamp that is told the skill. This script reports, at strength $\rho_{cal}$, the test lift per skill of the
labeled clamp, of the equal blend, and of each atom alone. It was written after those results were seen and changes no
reading of them. Nothing is evolved or trained.

Usage::

    python llm_efe_picbreeder/scripts/run_suite_a_atom_breakdown.py --paper3-root <folder with p3_suite_a_*>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_suite_a_fp32 as ev  # noqa: E402  (sets the thread variables and the import paths)
import torch  # noqa: E402


def per_skill(lifts: torch.Tensor, skills: torch.Tensor, n_skills: int) -> dict[str, Any]:
    """Mean lift over all prompts and over the prompts of each skill."""
    return {"all": float(lifts.mean()), "by_skill": [float(lifts[skills == k].mean()) for k in range(n_skills)]}


def breakdown(model: str, paper3_root: Path, num_threads: int) -> dict[str, Any]:
    """Labeled clamp, equal blend and single atoms of one model on the 128 single-skill test prompts."""
    proto = ev.proto_mod
    spec, protocol = ev.MODELS[model], ev.load_protocol(model)
    files = ev.stored_files(paper3_root, model, [42])  # the atoms and rho_cal do not depend on the seed
    art = torch.load(files["phase0"], map_location="cpu", weights_only=False)
    bank = proto.CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = proto.FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    rho_cal = float(torch.load(files["seed_42"], map_location="cpu", weights_only=False)["rho_cal"])
    ds = proto.build_suite_a_dataset(seed=42, use_wikitext=True, paraphrase_items=protocol.paraphrase_items)
    runner = proto.CachedTailRunner.from_pretrained(
        spec.model_id, hook_layer=int(art["hook_layer"]), hook_site=str(art["hook_site"]), deeper_layer=int(art["deeper_layer"]),
        dtype=torch.float32, local_files_only=True, num_threads=num_threads, **({"exact": True} if protocol.exact_model else {}),
    )
    items = [it for split in (ds.test_std, ds.test_para) for s in proto.SKILL_NAMES for it in split[s]]
    pack = proto.cache_prompt_continuation_split(runner, w_hook, items, max_length=proto.MAX_LEN_PROMPT_PACK,
                                                 max_target_tokens=proto.MAX_TARGET_TOKENS, deeper_layer=int(art["deeper_layer"]))
    steer = ev.StaticSteeringBaseline(bank.decoder_atoms.detach().clone(), rho=rho_cal, cap_mode="smooth", method_name="clamp")
    n = int(steer.num_skills)

    def read(grafted: torch.Tensor) -> dict[str, Any]:
        c = pack["cache"]
        out = runner.forward_tail(grafted, c, position_indices=pack["pp"])
        lifts = proto.compute_continuation_metrics(c.base_logits, out.logits, pack["tgt"], pack["pv"])["per_prompt_lift"]
        return per_skill(lifts, pack["skills"], n)

    with torch.no_grad():
        return {
            "model": model,
            "strength": 1.0,
            "rho_cal": rho_cal,
            "labeled": read(ev.static_apply(steer, "clamp_labeled", pack)),
            "blend": read(ev.static_apply(steer, "clamp_blend", pack)),
            "atoms": [read(ev.static_apply(steer, "caa_best", pack, vector=k)) for k in range(n)],
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper3-root", type=Path, default=ev.PKG_ROOT / "outputs" / "paper3", help="folder with p3_suite_a_* and p3_phase0_sanity")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <paper3-root>/p3_suite_a_fp32_labelfree")
    parser.add_argument("--models", nargs="+", choices=sorted(ev.MODELS), default=["gemma3_1b", "gemma2_2b"])
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.num_threads <= ev.MAX_THREADS:
        parser.error(f"--num-threads must lie between 1 and {ev.MAX_THREADS}")
    root = args.paper3_root.resolve()
    out_dir = (args.output_dir or root / "p3_suite_a_fp32_labelfree").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.num_threads)
    for model in args.models:
        result = breakdown(model, root, args.num_threads)
        (out_dir / f"atom_breakdown_{model}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        rows = [("told the skill", result["labeled"]), ("equal blend", result["blend"])]
        rows += [(f"atom {k + 1} alone", r) for k, r in enumerate(result["atoms"])]
        for name, r in rows:
            print(f"[{model}] {name:<15s} {r['all']:+.4f} | by skill " + " ".join(f"{v:+.3f}" for v in r["by_skill"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
