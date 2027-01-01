r"""Numbers of the editing study that rest on the per-seed files of the equal-steps runs. No model is run.

Run from the repository root::

    python llm_efe_picbreeder/scripts/summarize_equal_steps_runs.py --out llm_efe_picbreeder/outputs/paper4/equal_steps_per_seed

Stored files read: ``llm_efe_picbreeder/outputs/paper4/p4_{gemma3_1b,gemma2_2b}/runs/{c1,c2}_seed_{seed}.json`` for
the seeds 42, 137, 256, 512 and 1024. One file, ``summary.json``, is written to ``--out``.

The factor with the task as unit is $\exp(\overline{\ell})$ with $\ell_i = \log(a^{\mathrm{unconfined}}_i /
a^{\mathrm{span}}_i)$, where $a_i$ is the change on the base skills that task $i$ adds (mean over seeds), averaged over
the two models for each task on which an arm adds more than $10^{-3}$ nats.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics as st
from pathlib import Path
from typing import Any, Sequence

from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
P4 = REPO_ROOT / "llm_efe_picbreeder" / "outputs" / "paper4"
SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)
LAYERS: dict[str, int] = {"gemma3_1b": 17, "gemma2_2b": 20}


def runs(model: str, suite: str) -> list[dict[str, Any]]:
    return [json.loads((P4 / f"p4_{model}" / "runs" / f"{suite}_seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]


def sign_flip(differences: Sequence[float]) -> float:
    """Exact two-sided sign-flip p-value of the sum of paired differences."""
    observed = abs(sum(differences))
    signs = itertools.product((1, -1), repeat=len(differences))
    return sum(abs(sum(s * d for s, d in zip(sg, differences))) >= observed - 1e-12 for sg in signs) / 2 ** len(differences)


def section_4() -> dict[str, Any]:
    """Section 4 and Table 1: six tasks in order."""
    out: dict[str, Any] = {}
    by_task: dict[int, list[float]] = {}
    for model, layer in LAYERS.items():
        free, span, olora = f"kv_free_r4_l{layer}", "dyn_sae_m64", "p3_continual_olora_qv"
        arms = [r["arms"] for r in runs(model, "c1")]
        entry: dict[str, Any] = {}
        for arm in (span, free, olora):
            entry[arm] = {
                "final_training_loss": None if arm == olora else st.mean(
                    t["train_info"]["train_ce_end"] for a in arms for t in a[arm]["steps"][1:]),
                "gain_after_each_task_nats_table_1": st.mean(a[arm]["summary"]["avg_current_lift_t1_t6"] for a in arms),
                "gain_after_sixth_task_nats": st.mean(a[arm]["summary"]["final_avg_lift_t1_t6"] for a in arms),
                "change_t0_by_seed": [a[arm]["summary"]["final_forget_kl_t0"] for a in arms]}
        entry["change_t0_unconfined_over_span_by_seed"] = [
            a[free]["summary"]["final_forget_kl_t0"] / a[span]["summary"]["final_forget_kl_t0"] for a in arms]
        out[model] = entry
        for task in range(1, 7):
            added = [st.mean(a[n]["steps"][task]["t0_forget_kl"] - a[n]["steps"][task - 1]["t0_forget_kl"] for a in arms)
                     for n in (free, span)]
            if max(added) > 1e-3 and min(added) > 0:
                by_task.setdefault(task, []).append(math.log(added[0] / added[1]))
    logs = [st.mean(v) for v in by_task.values()]
    half = float(stats.t.ppf(0.975, len(logs) - 1)) * st.stdev(logs) / math.sqrt(len(logs))
    out["factor_with_the_task_as_unit"] = {
        "tasks": sorted(by_task), "factor": math.exp(st.mean(logs)),
        "ci95": [math.exp(st.mean(logs) - half), math.exp(st.mean(logs) + half)],
        "tasks_above_one": sum(v > 0 for v in logs), "sign_flip_p": sign_flip(logs)}
    return out


def table_7() -> dict[str, Any]:
    """Appendix A, Table 7: twelve further tasks in order."""
    out: dict[str, Any] = {}
    for model in LAYERS:
        data = runs(model, "c2")
        span, free = "dyn_sae_m256_hybrid", "kv_free_r4_hybrid"
        base = data[0]["base_ungrafted"]["per_task_top1"]
        entry: dict[str, Any] = {}
        for arm in (span, free):
            entry[arm] = {
                "accuracy": st.mean(r["arms"][arm]["summary"]["final_avg_top1_t1_t12"] for r in data),
                "lift_nats": st.mean(r["arms"][arm]["summary"]["final_avg_lift_t1_t12"] for r in data),
                "change": st.mean(r["arms"][arm]["summary"]["final_forget_kl_t1_t11"] for r in data),
                "change_by_seed": [r["arms"][arm]["summary"]["final_forget_kl_t1_t11"] for r in data],
                "accuracy_gain_over_unedited_by_task_points": [
                    100.0 * (st.mean(r["arms"][arm]["t12_acc_row"][t] for r in data) - base[t]) for t in range(12)]}
        for key in ("final_forget_kl_t1_t11", "final_avg_top1_t1_t12"):
            diff = [r["arms"][free]["summary"][key] - r["arms"][span]["summary"][key] for r in data]
            entry[f"unconfined_minus_span_{key}"] = {"by_seed": diff, "sign_flip_p": sign_flip(diff)}
        entry["task_ids"] = [s["task_id"] for s in data[0]["arms"][span]["steps"]]
        out[model] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--out", type=str, default="llm_efe_picbreeder/outputs/paper4/equal_steps_per_seed")
    args = parser.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    summary = {"source": "p4_{model}/runs/{c1,c2}_seed_{seed}.json", "seeds": list(SEEDS),
               "section_4": section_4(), "table_7": table_7()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("wrote summary.json")


if __name__ == "__main__":
    main()
