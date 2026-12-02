"""Zero-dependency local HTTP server for the EFE-Picbreeder Interactive Explorer (Phase 7B).

Uses Python's stdlib ``http.server.ThreadingHTTPServer`` to serve:
- Static dark-mode SPA frontend (``static/index.html``)
- Tab 1: Live Weight-Space Articulator (``/api/checkpoints``, ``/api/checkpoint/info``, ``/api/render_weight``)
- Tab 2: Hybrid Human + EFE Picbreeder (``/api/hybrid/state``, ``/api/hybrid/star``, ``/api/hybrid/lambda``,
         ``/api/hybrid/evolve``, ``/api/hybrid/image``, ``/api/hybrid/clear_prefs``, ``/api/hybrid/reset``)
- Tab 3: Gallery & Ablations Viewer (``/api/gallery``, ``/api/artifact``)
"""

from __future__ import annotations

import base64
import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import torch

from efe_picbreeder.app.hybrid_efe import HybridEfeSession, tensor_to_png_bytes
from efe_picbreeder.config import CPPNConfig, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome, NodeKind
from efe_picbreeder.cppn.activations import ACTIVATION_NAMES
from efe_picbreeder.diagnostics.weight_space import get_sorted_enabled_connections
from efe_picbreeder.encoder.base import BaseEncoder

STATIC_DIR = Path(__file__).resolve().parent / "static"

_INPUT_LABELS = {0: "x", 1: "y", 2: "d", 3: "bias"}
_OUTPUT_LABELS_RGB = {4: "R", 5: "G", 6: "B"}
_OUTPUT_LABELS_HSV = {4: "H", 5: "S", 6: "V"}

CURATED_GALLERY: list[dict[str, str]] = [
    {
        "id": "hero_stepping_stones",
        "title": "Hero Stepping Stones (512px)",
        "category": "Hero Run",
        "rel_path": "hero_run/hero_stepping_stones_512.png",
        "description": "High-resolution 512x512 showcase of open-ended CPPN stepping stones evolved autonomously under exact RFF-BLR BALD.",
    },
    {
        "id": "phylogeny_tree",
        "title": "Phylogenetic Lineage Tree",
        "category": "Hero Run",
        "rel_path": "hero_run/phylogeny_tree.png",
        "description": "Branching NEAT phylogenetic tree tracing visual ancestors and morphological innovations across 200 generations.",
    },
    {
        "id": "evolution_timelapse",
        "title": "200-Generation Evolution Timelapse",
        "category": "Hero Run",
        "rel_path": "hero_run/evolution_timelapse.gif",
        "description": "Animated timelapse of epistemic winners evolving from simple geometric primitives into complex structured art.",
    },
    {
        "id": "efe_vs_sgd_weight_sweep",
        "title": "EFE vs. SGD Weight-Space Sweep",
        "category": "Weight-Space Disentanglement",
        "rel_path": "weight_space/efe_vs_sgd_weight_sweep.png",
        "description": "Single-weight sweep comparison: EFE-evolved CPPNs articulate smooth, factorized semantic axes while exact-topology SGD twins fracture.",
    },
    {
        "id": "hero_weight_articulation",
        "title": "Hero Weight Articulation Animation",
        "category": "Weight-Space Disentanglement",
        "rel_path": "weight_space/hero_weight_articulation.gif",
        "description": "Animated single-weight sweeps showing continuous, structured phenotypic articulation along individual CPPN connections.",
    },
    {
        "id": "ablation_curves",
        "title": "Phase 4 Ablation Curves",
        "category": "Ablations & Benchmarks",
        "rel_path": "ablations/figures/ablation_curves.png",
        "description": "Quantitative comparison of RFF-BLR, Anchored RND Ensemble, k-NN Novelty, No-Replay, and Pixel Surprisal across coverage, revisit rate, and complexity.",
    },
    {
        "id": "phase5_comparison",
        "title": "Phase 5 Multi-Backbone & HSV/Jitter Comparison",
        "category": "Ablations & Benchmarks",
        "rel_path": "phase5/figures/phase5_comparison.png",
        "description": "Comparison of DINOv2+CLIP multi-backbone fusion, HSV color space, and spatial-jitter aleatoric noise weighting.",
    },
    {
        "id": "weight_space_metrics",
        "title": "Weight-Space Disentanglement Metrics",
        "category": "Weight-Space Disentanglement",
        "rel_path": "weight_space/weight_space_metrics.png",
        "description": "Semantic range, path straightness, mid-sweep jitter, and axis effective rank across EFE vs. SGD vs. Random CPPNs.",
    },
]


def _default_project_root() -> Path:
    # src/efe_picbreeder/app/server.py -> parents[3] == repo root
    return Path(__file__).resolve().parents[3]


def _format_node_label(genome: Genome, node_id: int, color_mode: str) -> str:
    node = genome.nodes.get(node_id)
    if node is None:
        return f"n{node_id}"
    if node.kind == NodeKind.INPUT:
        return _INPUT_LABELS.get(node_id, f"in{node_id}")
    if node.kind == NodeKind.OUTPUT:
        labels = _OUTPUT_LABELS_HSV if color_mode == "hsv" else _OUTPUT_LABELS_RGB
        return labels.get(node_id, f"out{node_id}")
    act = ACTIVATION_NAMES[node.activation_id] if 0 <= node.activation_id < len(ACTIVATION_NAMES) else "?"
    return f"h{node_id}({act})"


class ExplorerState:
    """Thread-safe shared backend state for the EFE-Picbreeder Web Explorer."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        encoder_backend: str = "dinov2",
        device: str = "auto",
        hybrid_pop_size: int = 12,
        hybrid_render_size: int = 112,
        hybrid_seed: int = 42,
        encoder: BaseEncoder | None = None,
    ) -> None:
        self.project_root = (
            Path(project_root).resolve() if project_root is not None else _default_project_root()
        )
        self.outputs_dir = (self.project_root / "outputs").resolve()
        self.device = resolve_device(device)
        self.encoder_backend = str(encoder_backend).lower()

        self.session = HybridEfeSession(
            pop_size=hybrid_pop_size,
            num_parents=min(4, hybrid_pop_size),
            render_size=hybrid_render_size,
            encoder_backend=self.encoder_backend,
            device=str(self.device),
            seed=hybrid_seed,
            encoder=encoder,
        )

        self._lock = threading.Lock()
        self._ckpt_cache: dict[str, dict[str, Any]] = {}
        self._weight_info_cache: dict[tuple[str, int], dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Tab 1: Checkpoints & Live Weight-Space Articulator
    # ------------------------------------------------------------------
    def list_checkpoints(self) -> list[dict[str, Any]]:
        """Discover saved ``.pt`` checkpoints under ``outputs/``, hero_run gen_0199 first."""
        if not self.outputs_dir.exists():
            return []

        found: list[tuple[int, str, Path, str]] = []
        for pt_path in self.outputs_dir.rglob("*.pt"):
            if pt_path.name == "winner_archive.pt":
                continue
            try:
                rel = pt_path.relative_to(self.outputs_dir).as_posix()
            except ValueError:
                continue

            if rel == "hero_run/checkpoints/gen_0199.pt":
                priority = 0
                group = "Hero Run"
                label = "Hero Run — Gen 199 (Recommended)"
            elif rel.startswith("hero_run/checkpoints/"):
                priority = 1
                group = "Hero Run"
                label = f"Hero Run — {pt_path.stem}"
            elif rel.startswith("ablations/runs/"):
                priority = 2
                group = "Ablations"
                parts = rel.split("/")
                run_name = parts[2] if len(parts) > 2 else pt_path.parent.name
                label = f"Ablation: {run_name} ({pt_path.stem})"
            elif rel.startswith("phase5/runs/"):
                priority = 3
                group = "Phase 5"
                parts = rel.split("/")
                run_name = parts[2] if len(parts) > 2 else pt_path.parent.name
                label = f"Phase 5: {run_name} ({pt_path.stem})"
            else:
                priority = 4
                group = "Other"
                label = rel

            found.append((priority, rel, pt_path, f"{group}||{label}"))

        # Sort hero_run descending by generation within priority 1, ascending otherwise
        found.sort(key=lambda item: (item[0], item[1]))
        result: list[dict[str, Any]] = []
        for _, rel, _, meta in found:
            group, label = meta.split("||", 1)
            result.append(
                {
                    "id": rel,
                    "label": label,
                    "group": group,
                    "path": f"outputs/{rel}",
                }
            )
        return result

    def _resolve_checkpoint_path(self, ckpt_id: str) -> Path:
        if not ckpt_id:
            raise ValueError("Checkpoint id is required.")
        candidate = (self.outputs_dir / ckpt_id).resolve()
        try:
            candidate.relative_to(self.outputs_dir)
        except ValueError as exc:
            raise PermissionError("Invalid checkpoint path outside outputs directory.") from exc
        if not candidate.exists() or candidate.suffix.lower() != ".pt":
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_id}")
        return candidate

    def _load_checkpoint(self, ckpt_id: str) -> dict[str, Any]:
        if ckpt_id in self._ckpt_cache:
            return self._ckpt_cache[ckpt_id]

        path = self._resolve_checkpoint_path(ckpt_id)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        population: list[Genome] = list(payload.get("population", []))
        if not population:
            raise ValueError(f"Checkpoint {ckpt_id} has an empty population.")

        cfg_dict = payload.get("config", {})
        cppn_dict = cfg_dict.get("cppn", {}) if isinstance(cfg_dict, dict) else {}
        color_mode = str(cppn_dict.get("color_mode", "rgb"))
        cppn_cfg = CPPNConfig(render_size=256, color_mode=color_mode)
        renderer = CPPNRenderer(cppn_cfg, device=self.device)

        # Default genome: highest enabled connection count for richest articulation
        default_genome_idx = max(
            range(len(population)),
            key=lambda i: (len(population[i].enabled_connections()), len(population[i].nodes)),
        )

        entry = {
            "id": ckpt_id,
            "generation": int(payload.get("generation", 0)),
            "color_mode": color_mode,
            "population": population,
            "renderer": renderer,
            "default_genome_idx": default_genome_idx,
        }
        self._ckpt_cache[ckpt_id] = entry
        return entry

    def get_checkpoint_info(
        self,
        ckpt_id: str,
        genome_idx: int | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Return genome metadata and top-k most sensitive enabled weights for sliders."""
        with self._lock:
            entry = self._load_checkpoint(ckpt_id)
            population: list[Genome] = entry["population"]
            idx = entry["default_genome_idx"] if genome_idx is None else int(genome_idx)
            if idx < 0 or idx >= len(population):
                raise IndexError(f"genome_idx {idx} out of range [0, {len(population) - 1}].")

            cache_key = (ckpt_id, idx)
            if cache_key in self._weight_info_cache:
                return self._weight_info_cache[cache_key]

            genome = population[idx]
            renderer: CPPNRenderer = entry["renderer"]
            color_mode: str = entry["color_mode"]
            enabled = get_sorted_enabled_connections(genome)

            # Fast batched endpoint sensitivity screen at 64x64: ||img(+2) - img(-2)||_1
            endpoint_genomes: list[Genome] = []
            for conn in enabled:
                g_lo = genome.clone()
                g_lo.connections[conn.innovation_id].weight = conn.weight - 2.0
                g_hi = genome.clone()
                g_hi.connections[conn.innovation_id].weight = conn.weight + 2.0
                endpoint_genomes.append(g_lo)
                endpoint_genomes.append(g_hi)

            sensitivities: list[tuple[float, int]] = []
            if endpoint_genomes:
                imgs = renderer.render_batch(endpoint_genomes, render_size=64).detach().cpu()
                imgs_pair = imgs.view(len(enabled), 2, 3, 64, 64)
                diffs = (imgs_pair[:, 1] - imgs_pair[:, 0]).abs().mean(dim=(1, 2, 3))
                for c_idx, val in enumerate(diffs.tolist()):
                    sensitivities.append((float(val), c_idx))

            sensitivities.sort(key=lambda item: item[0], reverse=True)
            top_items = sensitivities[: min(top_k, len(sensitivities))]

            weights_meta: list[dict[str, Any]] = []
            for sens, c_idx in top_items:
                conn = enabled[c_idx]
                src_lbl = _format_node_label(genome, conn.in_id, color_mode)
                dst_lbl = _format_node_label(genome, conn.out_id, color_mode)
                weights_meta.append(
                    {
                        "conn_idx": c_idx,
                        "innovation_id": int(conn.innovation_id),
                        "in_id": int(conn.in_id),
                        "out_id": int(conn.out_id),
                        "base_weight": round(float(conn.weight), 4),
                        "sensitivity": round(float(sens), 4),
                        "label": f"#{conn.innovation_id}: {src_lbl} → {dst_lbl}",
                    }
                )

            info = {
                "id": ckpt_id,
                "generation": entry["generation"],
                "color_mode": color_mode,
                "num_genomes": len(population),
                "genome_idx": idx,
                "default_genome_idx": entry["default_genome_idx"],
                "genome_id": int(genome.genome_id),
                "num_nodes": len(genome.nodes),
                "num_enabled_conns": len(enabled),
                "top_weights": weights_meta,
            }
            self._weight_info_cache[cache_key] = info
            return info

    def render_weight_png(
        self,
        ckpt_id: str,
        deltas: dict[int, float] | None = None,
        genome_idx: int | None = None,
        size: int = 256,
    ) -> bytes:
        """Render a checkpoint genome with live weight deltas applied to PNG bytes."""
        render_size = max(32, min(512, int(size)))
        with self._lock:
            entry = self._load_checkpoint(ckpt_id)
            population: list[Genome] = entry["population"]
            idx = entry["default_genome_idx"] if genome_idx is None else int(genome_idx)
            if idx < 0 or idx >= len(population):
                raise IndexError(f"genome_idx {idx} out of range [0, {len(population) - 1}].")

            genome = population[idx].clone()
            enabled = get_sorted_enabled_connections(genome)
            if deltas:
                for c_idx, delta in deltas.items():
                    if 0 <= c_idx < len(enabled):
                        innov = enabled[c_idx].innovation_id
                        d_clamped = max(-5.0, min(5.0, float(delta)))
                        genome.connections[innov].weight += d_clamped

            renderer: CPPNRenderer = entry["renderer"]
            img = renderer.render_batch([genome], render_size=render_size)[0]
            return tensor_to_png_bytes(img)

    # ------------------------------------------------------------------
    # Tab 2: Hybrid Human + EFE Picbreeder
    # ------------------------------------------------------------------
    def _hybrid_state_with_images(self) -> dict[str, Any]:
        summary = self.session.get_state_summary()
        for cand in summary["candidates"]:
            png_bytes = self.session.render_candidate_png(cand["index"])
            b64 = base64.b64encode(png_bytes).decode("ascii")
            cand["image_b64"] = f"data:image/png;base64,{b64}"
        return summary

    def get_hybrid_state(self) -> dict[str, Any]:
        with self._lock:
            return self._hybrid_state_with_images()

    def hybrid_toggle_star(self, index: int) -> dict[str, Any]:
        with self._lock:
            self.session.toggle_star(int(index))
            return self._hybrid_state_with_images()

    def hybrid_set_lambda(self, lambda_prag: float) -> dict[str, Any]:
        with self._lock:
            self.session.set_lambda_prag(float(lambda_prag))
            return self._hybrid_state_with_images()

    def hybrid_evolve(
        self,
        starred_indices: list[int] | None = None,
        lambda_prag: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.session.step(starred_indices=starred_indices, lambda_prag=lambda_prag)
            return self._hybrid_state_with_images()

    def hybrid_clear_prefs(self) -> dict[str, Any]:
        with self._lock:
            self.session.clear_preferences()
            return self._hybrid_state_with_images()

    def hybrid_reset(self, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.session.reset(seed=seed)
            return self._hybrid_state_with_images()

    def hybrid_candidate_png(self, index: int, size: int = 256) -> bytes:
        render_size = max(32, min(512, int(size)))
        with self._lock:
            return self.session.render_candidate_png(int(index), size=render_size)

    # ------------------------------------------------------------------
    # Tab 3: Gallery & Ablations Viewer
    # ------------------------------------------------------------------
    def list_gallery(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for entry in CURATED_GALLERY:
            full_path = self.outputs_dir / entry["rel_path"]
            exists = full_path.exists() and full_path.is_file()
            items.append(
                {
                    **entry,
                    "exists": exists,
                    "url": f"/api/artifact?path={entry['rel_path']}",
                    "size_kb": round(full_path.stat().st_size / 1024.0, 1) if exists else 0.0,
                }
            )
        return items

    def read_artifact(self, rel_path: str) -> tuple[bytes, str]:
        if not rel_path:
            raise ValueError("Missing 'path' query parameter.")
        candidate = (self.outputs_dir / rel_path).resolve()
        try:
            candidate.relative_to(self.outputs_dir)
        except ValueError as exc:
            raise PermissionError("Path traversal outside outputs/ is forbidden.") from exc
        if candidate.suffix.lower() not in {".png", ".gif", ".jpg", ".jpeg", ".webp"}:
            raise PermissionError("Only image artifacts (.png, .gif, .jpg, .webp) may be served.")
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Artifact not found: {rel_path}")
        ctype, _ = mimetypes.guess_type(str(candidate))
        return candidate.read_bytes(), (ctype or "application/octet-stream")


def _parse_deltas_query(raw: str | None) -> dict[int, float]:
    """Parse ``deltas`` query param formatted as JSON or ``idx:val,idx:val``."""
    if not raw:
        return {}
    s = raw.strip()
    if not s:
        return {}
    if s.startswith("{"):
        parsed = json.loads(s)
        return {int(k): float(v) for k, v in parsed.items()}
    result: dict[int, float] = {}
    for pair in s.split(","):
        if ":" not in pair:
            continue
        k_str, v_str = pair.split(":", 1)
        result[int(k_str.strip())] = float(v_str.strip())
    return result


def make_handler_class(state: ExplorerState) -> type[BaseHTTPRequestHandler]:
    """Bind an ``ExplorerState`` instance to a ``BaseHTTPRequestHandler`` subclass."""

    class ExplorerRequestHandler(BaseHTTPRequestHandler):
        server_version = "EFEPicbreederExplorer/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Suppress noisy per-request stderr logs during tests and slider drags
            return

        def _send_bytes(
            self,
            payload: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            data = json.dumps(obj).encode("utf-8")
            self._send_bytes(data, "application/json; charset=utf-8", status=status)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            if not raw:
                return {}
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object.")
            return parsed

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, PermissionError):
                self._send_json({"error": str(exc)}, status=HTTPStatus.FORBIDDEN)
            elif isinstance(exc, FileNotFoundError):
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            elif isinstance(exc, (ValueError, IndexError, KeyError, json.JSONDecodeError)):
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            else:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    html_path = STATIC_DIR / "index.html"
                    self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                    return

                if path == "/api/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "device": str(state.device),
                            "encoder_backend": state.encoder_backend,
                            "hybrid_initialized": state.session.initialized,
                        }
                    )
                    return

                if path == "/api/checkpoints":
                    self._send_json({"checkpoints": state.list_checkpoints()})
                    return

                if path == "/api/checkpoint/info":
                    ckpt_id = qs.get("id", [""])[0]
                    g_raw = qs.get("genome_idx", [None])[0]
                    genome_idx = int(g_raw) if g_raw is not None and g_raw != "" else None
                    info = state.get_checkpoint_info(ckpt_id=ckpt_id, genome_idx=genome_idx)
                    self._send_json(info)
                    return

                if path == "/api/render_weight":
                    ckpt_id = qs.get("id", [""])[0]
                    g_raw = qs.get("genome_idx", [None])[0]
                    genome_idx = int(g_raw) if g_raw is not None and g_raw != "" else None
                    size = int(qs.get("size", ["256"])[0])
                    deltas = _parse_deltas_query(qs.get("deltas", [""])[0])
                    png_bytes = state.render_weight_png(
                        ckpt_id=ckpt_id,
                        deltas=deltas,
                        genome_idx=genome_idx,
                        size=size,
                    )
                    self._send_bytes(png_bytes, "image/png")
                    return

                if path == "/api/hybrid/state":
                    self._send_json(state.get_hybrid_state())
                    return

                if path == "/api/hybrid/image":
                    idx = int(qs.get("idx", ["0"])[0])
                    size = int(qs.get("size", ["256"])[0])
                    png_bytes = state.hybrid_candidate_png(index=idx, size=size)
                    self._send_bytes(png_bytes, "image/png")
                    return

                if path == "/api/gallery":
                    self._send_json({"items": state.list_gallery()})
                    return

                if path == "/api/artifact":
                    rel_path = qs.get("path", [""])[0]
                    data, ctype = state.read_artifact(rel_path)
                    self._send_bytes(data, ctype, cache_control="public, max-age=300")
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()

                if path == "/api/render_weight":
                    ckpt_id = str(body.get("id", ""))
                    g_raw = body.get("genome_idx", None)
                    genome_idx = int(g_raw) if g_raw is not None else None
                    size = int(body.get("size", 256))
                    raw_deltas = body.get("deltas", {}) or {}
                    deltas = {int(k): float(v) for k, v in raw_deltas.items()}
                    png_bytes = state.render_weight_png(
                        ckpt_id=ckpt_id,
                        deltas=deltas,
                        genome_idx=genome_idx,
                        size=size,
                    )
                    self._send_bytes(png_bytes, "image/png")
                    return

                if path == "/api/hybrid/star":
                    if "index" not in body:
                        raise ValueError("Missing 'index' field.")
                    self._send_json(state.hybrid_toggle_star(int(body["index"])))
                    return

                if path == "/api/hybrid/lambda":
                    if "lambda_prag" not in body:
                        raise ValueError("Missing 'lambda_prag' field.")
                    self._send_json(state.hybrid_set_lambda(float(body["lambda_prag"])))
                    return

                if path == "/api/hybrid/evolve":
                    starred = body.get("starred_indices", None)
                    lam = body.get("lambda_prag", None)
                    starred_list = [int(i) for i in starred] if starred is not None else None
                    lam_val = float(lam) if lam is not None else None
                    self._send_json(
                        state.hybrid_evolve(starred_indices=starred_list, lambda_prag=lam_val)
                    )
                    return

                if path == "/api/hybrid/clear_prefs":
                    self._send_json(state.hybrid_clear_prefs())
                    return

                if path == "/api/hybrid/reset":
                    seed = body.get("seed", None)
                    seed_val = int(seed) if seed is not None else None
                    self._send_json(state.hybrid_reset(seed=seed_val))
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

    return ExplorerRequestHandler


class ExplorerHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that attaches its ``ExplorerState`` for clean inspection."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        state: ExplorerState,
    ) -> None:
        self.explorer_state = state
        super().__init__(server_address, make_handler_class(state))


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    project_root: str | Path | None = None,
    encoder_backend: str = "dinov2",
    device: str = "auto",
    hybrid_pop_size: int = 12,
    hybrid_render_size: int = 112,
    hybrid_seed: int = 42,
    encoder: BaseEncoder | None = None,
) -> ExplorerHTTPServer:
    """Create a configured ``ExplorerHTTPServer`` ready for ``serve_forever()``."""
    state = ExplorerState(
        project_root=project_root,
        encoder_backend=encoder_backend,
        device=device,
        hybrid_pop_size=hybrid_pop_size,
        hybrid_render_size=hybrid_render_size,
        hybrid_seed=hybrid_seed,
        encoder=encoder,
    )
    return ExplorerHTTPServer((host, int(port)), state)
