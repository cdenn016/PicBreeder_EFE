"""Download every Hugging Face model, SAE file and dataset the stage 3 re-runs load, into ``$HF_HOME``.

Several scripts load with ``local_files_only=True`` (and ``scripts/run_all_reruns.py`` sets
``HF_HUB_OFFLINE=1`` for the steps), so the cache must be filled first::

    python scripts/prefetch_assets.py --list        # print the asset list; no network
    HF_TOKEN=... python scripts/prefetch_assets.py  # download into $HF_HOME (default ~/.cache/huggingface)

Every asset is fetched at revision ``main`` (that is what the scripts load, and it writes the
``refs/main`` pointer that offline loads need). ``expected_commit`` is the snapshot the workstation
cache held on 2026-12-09; a different commit on the Hub is reported, and ``--strict-revisions``
turns that into an error.

The Gemma models are gated. The token is read from ``HF_TOKEN`` by ``huggingface_hub`` and is never
printed. Before running, accept the license on each gated model page while logged in with the
account the token belongs to.

The asset list was built from the loaders the manifest scripts call (``from_pretrained``,
``hf_hub_download`` in ``teacher/pure_sae.py``, ``load_dataset``) and the ``model_id``/``repo_id``
keys of their YAML configs, cross-checked against the workstation's cache.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

GATED_HELP = (
    "Access to {repo} was refused for the token in HF_TOKEN. Open https://huggingface.co/{repo} while logged in "
    "with the account that owns the token, accept the license, wait for approval if the page says so, and rerun."
)


@dataclass(frozen=True)
class Asset:
    """One Hugging Face repository and the files the scripts read from it."""

    repo_id: str
    used_by: str
    repo_type: str = "model"
    allow_patterns: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    expected_commit: str | None = None
    gated: bool = False
    note: str = ""


def _gs2(layer: int) -> tuple[str, str]:
    sub = f"resid_post/layer_{layer}_width_16k_l0_medium"
    return (f"{sub}/config.json", f"{sub}/params.safetensors")


ASSETS: tuple[Asset, ...] = (
    # Paper 1 image encoders (transformers.from_pretrained, no local_files_only).
    Asset("facebook/dinov2-small", "Paper 1 (DINOv2-S/14 encoder)", allow_patterns=("*.json", "*.safetensors"),
          expected_commit="ed25f3a31f01632728cabb09d1542f84ab7b0056"),
    Asset("openai/clip-vit-base-patch32", "Paper 1 (CLIP ViT-B/32 image and text)",
          allow_patterns=("*.json", "*.txt", "*.safetensors", "pytorch_model.bin"),
          expected_commit="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
          note="main has pytorch_model.bin only; transformers loads it offline"),
    Asset("openai/clip-vit-base-patch16", "Paper 1 (CLIP ViT-B/16 image and text)",
          allow_patterns=("*.json", "*.txt", "*.safetensors", "pytorch_model.bin"),
          expected_commit="57c216476eefef5ab752ec549e440a49ae4ae5f3",
          note="main has pytorch_model.bin only; transformers loads it offline"),
    # Language models.
    Asset("google/gemma-3-1b-pt", "Papers 2, 3, 4 (primary model)", allow_patterns=("*.json", "*.safetensors", "tokenizer.model"),
          expected_commit="fcf18a2a879aab110ca39f8bffbccd5d49d8eb29", gated=True),
    Asset("google/gemma-2-2b", "Paper 2 phases 1 and 5b, Papers 3, 4 (cross-family model)",
          allow_patterns=("*.json", "*.safetensors", "tokenizer.model"),
          expected_commit="c5ebcd40d208330abc697524c919956e692655cf", gated=True),
    Asset("google/gemma-3-270m", "Paper 2 phases 3b and 5b (mutator), Phase 0 probe",
          allow_patterns=("*.json", "*.safetensors", "tokenizer.model"),
          expected_commit="9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1", gated=True),
    Asset("EleutherAI/pythia-160m", "Papers 2, 3, 4 (blind cross-family auditor, L8)",
          allow_patterns=("*.json", "model.safetensors"), expected_commit="50f5173d932e8e61f858120bcb800b97af589f46"),
    Asset("openai-community/gpt2", "Phase 0 GPT-2 tier, Papers 2, 3, 4 (auditor, L8)",
          allow_patterns=("*.json", "*.txt", "model.safetensors"), expected_commit="607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    # SAEs (teacher/pure_sae.py: hf_hub_download of the exact files below).
    Asset("google/gemma-scope-2-1b-pt", "Papers 2, 3, 4 (Gemma Scope 2, L17 primary; L13 and L22 for the Paper 4 multi-layer arms)",
          files=(*_gs2(13), *_gs2(17), *_gs2(22)), expected_commit="b738dc06961818c011fb2e44a316352ca0f4e873",
          note="treated as possibly gated; the script reports a refusal clearly"),
    Asset("chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40", "Paper 2 phases 1 and 5b, Papers 3, 4 (Gemma-2-2B L20)",
          files=("standard/blocks.20.hook_resid_post/cfg.json", "standard/blocks.20.hook_resid_post/sae_weights.safetensors",
                 "snap/blocks.20.hook_resid_post/cfg.json"),
          expected_commit="4c28e790b0213430d52dd8e5a09f681a53f5b79d"),
    Asset("google/gemma-scope-2b-pt-res", "Paper 2 phase 5b, Paper 4 Gemma-2 (Gemma Scope 1 JumpReLU L20)",
          files=("layer_20/width_16k/average_l0_38/params.npz", "layer_20/width_16k/average_l0_71/params.npz"),
          expected_commit="fd571b47c1c64851e9b1989792367b9babb4af63"),
    Asset("jbloom/GPT2-Small-SAEs-Reformatted", "Phase 0 GPT-2 tier, Paper 2 phase 1 (GPT-2 L8 SAE)",
          files=("blocks.8.hook_resid_pre/cfg.json", "blocks.8.hook_resid_pre/sae_weights.safetensors"),
          expected_commit="57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"),
    Asset("google/gemma-scope-2-270m-pt", "Phase 0 access probe only",
          files=("resid_post/layer_12_width_16k_l0_medium/config.json",),
          expected_commit="b218cd5d69dc2fa71cff448b68d625e6c9702d49"),
    # Dataset (load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", download_mode="reuse_dataset_if_exists")).
    Asset("Salesforce/wikitext", "Phase 0, Paper 2 corpora, Papers 3 and 4 off-topic pools", repo_type="dataset",
          allow_patterns=("wikitext-2-raw-v1/*", "README.md"), expected_commit="b08601e04326c79dfdd32d625aee71d232d685c3",
          note="config wikitext-2-raw-v1; the datasets cache is built afterwards unless --no-datasets-cache"),
)


def format_list(assets: Sequence[Asset]) -> str:
    lines = [f"{len(assets)} assets (revision main; expected commit = workstation snapshot of 2026-12-09)", ""]
    for a in assets:
        what = ", ".join(a.files) if a.files else "patterns " + ", ".join(a.allow_patterns)
        lines.append(f"- {a.repo_type}:{a.repo_id}{'  [gated]' if a.gated else ''}")
        lines.append(f"    used by: {a.used_by}")
        lines.append(f"    files: {what}")
        lines.append(f"    expected commit: {a.expected_commit}")
        if a.note:
            lines.append(f"    note: {a.note}")
    return "\n".join(lines)


def _hf_home() -> str:
    try:
        from huggingface_hub import constants

        return str(constants.HF_HOME)
    except Exception:  # noqa: BLE001
        return os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))


def _is_access_error(exc: BaseException) -> bool:
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    if isinstance(exc, (GatedRepoError, RepositoryNotFoundError)):
        return True
    if isinstance(exc, HfHubHTTPError):
        resp = getattr(exc, "response", None)
        return getattr(resp, "status_code", None) in (401, 403)
    return False


def fetch(asset: Asset) -> str:
    """Download one asset at ``main`` and return the resolved commit."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if asset.files:
        commit = None
        for fn in asset.files:
            path = Path(hf_hub_download(repo_id=asset.repo_id, filename=fn, repo_type=asset.repo_type, revision="main"))
            commit = _commit_from_path(path, fn)
        return commit or "unknown"
    path = Path(snapshot_download(repo_id=asset.repo_id, repo_type=asset.repo_type, revision="main",
                                  allow_patterns=list(asset.allow_patterns)))
    return path.name


def _commit_from_path(path: Path, filename: str) -> str:
    """``.../snapshots/<commit>/<filename>`` -> ``<commit>``."""
    p = path
    for _ in Path(filename).parts:
        p = p.parent
    return p.name


def build_datasets_cache() -> None:
    """Prepare the ``datasets`` Arrow cache for the WikiText config the scripts load."""
    from datasets import load_dataset

    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prefetch the stage 3 re-run assets into $HF_HOME.")
    ap.add_argument("--list", action="store_true", help="Print the asset list and exit (no network).")
    ap.add_argument("--skip-gated", action="store_true", help="Skip gated repositories (for a run without Gemma access).")
    ap.add_argument("--strict-revisions", action="store_true", help="Fail when the Hub's main differs from the expected commit.")
    ap.add_argument("--no-datasets-cache", action="store_true", help="Do not build the datasets Arrow cache.")
    ap.add_argument("--only", nargs="+", default=None, metavar="REPO_ID")
    args = ap.parse_args(argv)

    assets = [a for a in ASSETS if not args.only or a.repo_id in set(args.only)]
    if args.list:
        print(format_list(assets))
        return 0
    if args.skip_gated:
        assets = [a for a in assets if not a.gated]

    if os.environ.get("HF_HUB_OFFLINE", "0") not in ("", "0"):
        print("HF_HUB_OFFLINE is set; unset it for the prefetch.", file=sys.stderr)
        return 2
    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    print(f"HF_HOME: {_hf_home()}")
    print(f"HF_TOKEN: {'set' if has_token else 'not set'}")
    if any(a.gated for a in assets) and not has_token:
        print("The gated Gemma models need a token: set HF_TOKEN (Colab: the HF_TOKEN secret) after accepting the "
              "licenses, or pass --skip-gated.", file=sys.stderr)
        return 2

    problems: list[str] = []
    drift: list[str] = []
    for a in assets:
        print(f"[fetch] {a.repo_type}:{a.repo_id} ...", flush=True)
        try:
            commit = fetch(a)
        except Exception as exc:  # noqa: BLE001
            if _is_access_error(exc):
                problems.append(GATED_HELP.format(repo=a.repo_id))
            else:
                problems.append(f"{a.repo_id}: {type(exc).__name__}: {exc}")
            print(f"  FAILED: {problems[-1]}", flush=True)
            continue
        same = a.expected_commit is None or commit == a.expected_commit
        print(f"  ok at {commit}" + ("" if same else f" (workstation had {a.expected_commit})"), flush=True)
        if not same:
            drift.append(f"{a.repo_id}: main is {commit}, workstation had {a.expected_commit}")

    if not args.no_datasets_cache and any(a.repo_type == "dataset" for a in assets) and not problems:
        print("[datasets] building the wikitext-2-raw-v1 cache ...", flush=True)
        try:
            build_datasets_cache()
        except Exception as exc:  # noqa: BLE001
            problems.append(f"datasets cache: {type(exc).__name__}: {exc}")

    if drift:
        print("\nRevisions that differ from the workstation snapshot (the re-runs will use the new ones):")
        for d in drift:
            print(f"  {d}")
    if problems:
        print("\nPrefetch incomplete:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    if drift and args.strict_revisions:
        return 3
    print("\nAll assets are in the cache.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
