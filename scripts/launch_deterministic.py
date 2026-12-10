"""Run an experiment script with CUDA determinism switched on, without editing the script.

``scripts/run_all_reruns.py`` uses this for steps that run on CUDA::

    python scripts/launch_deterministic.py [--warn-only] -- scripts/run_ablations.py --device cuda ...

It applies :func:`efe_picbreeder.device.configure_cuda_determinism` in this process and then executes
the target script as ``__main__`` with its own ``sys.argv`` and ``sys.path[0]``, so the script runs
exactly as ``python <script> ...`` would. CPU steps are launched directly and never pass through here.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "llm_efe_picbreeder" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw:
        raise SystemExit("usage: launch_deterministic.py [--warn-only] -- SCRIPT [ARGS...]")
    split = raw.index("--")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warn-only", action="store_true", help="Warn instead of raising on ops without a deterministic kernel.")
    opts = ap.parse_args(raw[:split])
    target = raw[split + 1 :]
    if not target:
        raise SystemExit("launch_deterministic.py: no script given after --")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from efe_picbreeder.device import configure_cuda_determinism

    settings = configure_cuda_determinism(warn_only=opts.warn_only)
    print(f"[launch_deterministic] {settings}", flush=True)

    script = Path(target[0]).resolve()
    sys.argv = [str(script), *target[1:]]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
