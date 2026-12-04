"""CLI entry point to launch the EFE-Picbreeder Interactive Local Web Explorer (Phase 7B).

Usage:
    python scripts/launch_explorer.py --host 127.0.0.1 --port 8765
    python scripts/launch_explorer.py --host 127.0.0.1 --port 8765 --no-browser
    python scripts/launch_explorer.py --encoder pixel --no-browser
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

# Ensure src/ is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from efe_picbreeder.app.server import create_server  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the EFE-Picbreeder Interactive Local Web Explorer (Phase 7B)."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the explorer URL in the default browser.",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="dinov2",
        choices=("dinov2", "pixel"),
        help="Perceptual encoder backend for Tab 2 Hybrid EFE session (default: dinov2, lazy-loaded).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=str(_REPO_ROOT),
        help="Path to EFE_Picbreeder repo root containing outputs/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        project_root=args.project_root,
        encoder_backend=args.encoder,
        device=args.device,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"EFE-Picbreeder Interactive Explorer running at {url}")
    print(f"  Project root : {server.explorer_state.project_root}")
    print(f"  Device       : {server.explorer_state.device}")
    print(f"  Encoder      : {server.explorer_state.encoder_backend} (lazy-loaded on Tab 2)")
    print("Press Ctrl+C to stop.")

    browser_timer: threading.Timer | None = None
    if not args.no_browser:
        browser_timer = threading.Timer(0.6, lambda: webbrowser.open(url))
        browser_timer.daemon = True
        browser_timer.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down EFE-Picbreeder Explorer...")
    finally:
        if browser_timer is not None:
            browser_timer.cancel()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
