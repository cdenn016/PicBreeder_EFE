r"""How often are the gradient-attributed SAE atoms active on the tokens of their task?

Cited by ``docs/reading-rules_2026-12-29_e3.md``. For every task of Suite C1 at split seed 42, the 64 atoms of
experiment E1 are chosen as the runner chooses them, and the unedited hook activations of the task's training
prompts are encoded. Printed per model: the mean and median number of those atoms that are active on a content
token, and the share of content tokens on which none is. Nothing is trained and nothing is saved.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # before torch and NumPy are imported
os.environ.setdefault("USE_TF", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p4_equal_gain as run  # noqa: E402

import torch  # noqa: E402

DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_attribution_{m}.yaml" for m in ("gemma3_1b", "gemma2_2b")]


def activity(config: str, threads: int) -> tuple[torch.Tensor, str, int]:
    """Number of attributed atoms active on each content token of the Suite C1 training prompts, ``(n_tokens,)``."""
    cfg = run.load_config(config)
    exp, mcfg = cfg["experiment"], cfg["model"]
    suite_a = run.build_suite_a_dataset(seed=42, use_wikitext=bool(exp["use_wikitext"]))
    streams = run.with_answer_openings(cfg, run.build_streams(suite_a, 42, 42))
    runner = run.CachedTailRunner.from_pretrained(
        str(mcfg["model_id"]),
        hook_layer=int(mcfg["hook_layer"]),
        hook_site=str(mcfg["hook_site"]),
        deeper_layer=int(mcfg["deeper_layer"]),
        cpu_bf16=bool(exp["cpu_bf16"]),
        local_files_only=True,
        num_threads=threads,
    )
    saes, _ = run.core.load_model_saes_from_cfg(cfg, need_multilayer=False, need_controls=False)
    sae = saes[int(mcfg["hook_layer"])]
    bench = run.Bench(cfg, runner, sae, suite_a)
    counts: list[torch.Tensor] = []
    for task in streams.tasks("c1"):
        train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="train")
        grad = run.task_loss_gradient(runner, train)
        idx = run.recruit_attributed_sae_atoms(bench.bg, sae, grad, top_m=int(cfg["equal_gain"]["span_atoms"]))[0]
        h = train["cache"].hidden_at_hook[train["cache"].content_mask.bool()].float()  # (n_tokens, d)
        counts.append((sae.encode(h).float()[:, idx] > 0).float().sum(dim=1))  # (n_tokens,)
    return torch.cat(counts), str(sae.kind), int(sae.d_sae)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--num-threads", type=int, default=4, help="at most 8")
    args = ap.parse_args(argv)
    if not 1 <= args.num_threads <= 8:
        raise SystemExit(f"--num-threads must lie between 1 and 8, got {args.num_threads}")
    torch.set_num_threads(args.num_threads)
    for config in args.configs:
        a, kind, d_sae = activity(config, args.num_threads)
        print(
            f"{Path(config).stem}: of the 64 attributed atoms, {a.mean():.2f} active per token in the mean, {a.median():.0f} in the "
            f"median, none on {(a == 0).float().mean():.0%} of {a.numel()} tokens ({kind} SAE, {d_sae} latents)",
            flush=True,
        )


if __name__ == "__main__":
    main()
