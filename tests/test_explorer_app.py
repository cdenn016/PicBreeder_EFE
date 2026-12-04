"""Unit and HTTP integration tests for the Phase 7B Interactive Web Explorer."""

from __future__ import annotations

import io
import json
import random
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from efe_picbreeder.app.hybrid_efe import HybridEfeSession, compute_hybrid_scores
from efe_picbreeder.app.server import ExplorerState, _format_node_label, create_server
from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn import CPPNRenderer, InnovationTracker, create_initial_genome, mutate_genome
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID


# ---------------------------------------------------------------------------
# 1. Hybrid Active Inference scoring math tests
# ---------------------------------------------------------------------------
def test_compute_hybrid_scores_pure_epistemic_when_lambda_zero() -> None:
    bald = torch.tensor([0.1, 0.4, 0.9, 0.2], dtype=torch.float32)
    embs = torch.eye(4, dtype=torch.float32)
    prefs = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    out = compute_hybrid_scores(bald, embs, prefs, lambda_prag=0.0)
    assert torch.allclose(out.hybrid_score, out.bald_z, atol=1e-6)
    assert out.lambda_prag == 0.0
    assert abs(float(out.bald_z.mean().item())) < 1e-5


def test_compute_hybrid_scores_empty_preferences_zero_pragmatic() -> None:
    bald = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)
    embs = torch.eye(3, dtype=torch.float32)

    out = compute_hybrid_scores(bald, embs, None, lambda_prag=2.5)
    assert torch.allclose(out.pragmatic_raw, torch.zeros(3))
    assert torch.allclose(out.pragmatic_z, torch.zeros(3))
    assert torch.allclose(out.hybrid_score, out.bald_z, atol=1e-6)


def test_compute_hybrid_scores_boosts_preferred_embedding_and_clamps_lambda() -> None:
    # Candidate 0 has lowest BALD, but matches the user preference exactly
    bald = torch.tensor([0.1, 0.5, 0.6, 0.7], dtype=torch.float32)
    embs = torch.eye(4, dtype=torch.float32)
    prefs = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    out = compute_hybrid_scores(bald, embs, prefs, lambda_prag=5.0, agg="max")
    assert out.lambda_prag == 3.0  # finite value clamped to [0, 3]
    assert int(out.hybrid_score.argmax().item()) == 0
    assert abs(float(out.pragmatic_raw[0].item()) - 1.0) < 1e-6

    out_mean = compute_hybrid_scores(
        bald,
        embs,
        torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        lambda_prag=1.5,
        agg="mean",
    )
    assert abs(float(out_mean.pragmatic_raw[0].item()) - 0.5) < 1e-6
    assert abs(float(out_mean.pragmatic_raw[2].item()) - 0.0) < 1e-6


def test_compute_hybrid_scores_and_session_reject_non_finite_lambda() -> None:
    bald = torch.tensor([0.1, 0.5, 0.6], dtype=torch.float32)
    embs = torch.eye(3, dtype=torch.float32)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            compute_hybrid_scores(bald, embs, None, lambda_prag=bad)

    session = HybridEfeSession(pop_size=6, num_parents=2, render_size=16, encoder_backend="pixel", device="cpu")
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            session.set_lambda_prag(bad)


# ---------------------------------------------------------------------------
# 2. HybridEfeSession stepping tests (fast pixel backend)
# ---------------------------------------------------------------------------
def test_hybrid_session_lazy_init_and_evolution_step() -> None:
    session = HybridEfeSession(
        pop_size=12,
        num_parents=4,
        render_size=32,
        encoder_backend="pixel",
        device="cpu",
        seed=7,
        preseed_trivial=True,
        rff_dim=128,
    )
    assert not session.initialized

    state0 = session.get_state_summary()
    assert session.initialized
    assert state0["generation"] == 0
    assert len(state0["candidates"]) == 12
    assert state0["preference_count"] == 0

    assert session.toggle_star(2) is True
    assert session.toggle_star(5) is True
    assert session.toggle_star(2) is False
    assert session.starred_indices == {5}

    assert session.set_lambda_prag(2.25) == pytest.approx(2.25)
    obs_before = session.observer.num_updates  # type: ignore[union-attr]

    state1 = session.step()
    assert state1["generation"] == 1
    assert state1["preference_count"] == 1  # candidate 5 committed into C
    assert state1["starred_indices"] == []
    assert session.observer.num_updates == obs_before + 1  # type: ignore[union-attr]
    assert len(state1["history"]) == 1

    session.clear_preferences()
    assert session.get_state_summary()["preference_count"] == 0

    state_reset = session.reset(seed=99)
    assert state_reset["generation"] == 0
    assert state_reset["preference_count"] == 0
    assert state_reset["history"] == []


# ---------------------------------------------------------------------------
# 3. Synthetic fresh-clone workspace + HTTP Server end-to-end API tests
# ---------------------------------------------------------------------------
def _make_population(cfg: CPPNConfig, seed: int, count: int = 3) -> list[Any]:
    rng = random.Random(seed)
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    neat_cfg = NEATConfig(add_node_rate=0.4, add_conn_rate=0.4)
    pop = []
    for _ in range(count):
        g = create_initial_genome(cfg, tracker, rng)
        for _ in range(3):
            mutate_genome(g, neat_cfg, cfg, tracker, rng)
        pop.append(g)
    return pop


@pytest.fixture(scope="module")
def synthetic_project_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a self-contained outputs/ tree so tests pass on a fresh clone with empty outputs/."""
    root = tmp_path_factory.mktemp("explorer_fresh_clone")
    outputs = root / "outputs"

    # 1. Valid Hero Run checkpoints (priority 0: gen_0199, priority 1: gen_0149 & gen_0049)
    hero_ckpts = outputs / "hero_run" / "checkpoints"
    hero_ckpts.mkdir(parents=True, exist_ok=True)
    hsv_cfg = CPPNConfig(render_size=64, color_mode="hsv", init_hidden_nodes=3)
    for gen, seed in ((49, 10), (149, 20), (199, 30)):
        pop = _make_population(hsv_cfg, seed=seed, count=3)
        torch.save(
            {
                "generation": gen,
                "population": pop,
                "config": {
                    "cppn": {
                        "render_size": 64,
                        "color_mode": "hsv",
                        "activation_preset": "default",
                        "radial_scale": 1.0,
                        "init_hidden_nodes": 3,
                    }
                },
            },
            hero_ckpts / f"gen_{gen:04d}.pt",
        )

    # 2. Valid Picbreeder-exact checkpoint (picbreeder_hsv, preset="picbreeder", radial_scale=1.4)
    pb_ckpts = outputs / "phase12_picbreeder_basis" / "checkpoints"
    pb_ckpts.mkdir(parents=True, exist_ok=True)
    pb_cfg = CPPNConfig(
        render_size=64,
        color_mode="picbreeder_hsv",
        activation_preset="picbreeder",
        radial_scale=1.4,
        activations=["gaussian", "sin", "cos", "tanh", "sigmoid", "identity"],
        init_hidden_nodes=3,
    )
    pb_pop = _make_population(pb_cfg, seed=77, count=2)
    for hid, act_name in zip(pb_pop[0].hidden_ids(), ("gaussian", "sin", "sigmoid")):
        pb_pop[0].nodes[hid].activation_id = ACTIVATION_NAME_TO_ID[act_name]
    torch.save(
        {
            "generation": 299,
            "population": pb_pop,
            "config": {
                "cppn": {
                    "render_size": 64,
                    "color_mode": "picbreeder_hsv",
                    "activation_preset": "picbreeder",
                    "radial_scale": 1.4,
                    "activations": ["gaussian", "sin", "cos", "tanh", "sigmoid", "identity"],
                    "init_hidden_nodes": 3,
                    "legacy_unknown_key": "must_be_ignored",
                }
            },
        },
        pb_ckpts / "gen_0299.pt",
    )

    # 3. Non-loadable .pt files that list_checkpoints() MUST exclude
    torch.save({"version": 1, "records": []}, outputs / "hero_run" / "winner_archive.pt")
    models_dir = outputs / "kumar_alignment" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {"w": torch.zeros(2, 2)}, "info": {}}, models_dir / "seed_42_relu_mlp.pt")
    bursts_dir = outputs / "phase11_exaptation" / "bursts"
    bursts_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"not_a_population": True}, bursts_dir / "apple.pt")
    empty_ckpt_dir = outputs / "bad_run" / "checkpoints"
    empty_ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"generation": 0, "population": []}, empty_ckpt_dir / "gen_0000.pt")

    # 4. Synthetic curated gallery PNG artifact
    img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8), mode="RGB")
    img.save(outputs / "hero_run" / "hero_stepping_stones_512.png", format="PNG")

    return root


@pytest.fixture(scope="module")
def explorer_base_url(synthetic_project_root: Path) -> str:
    server = create_server(
        host="127.0.0.1",
        port=0,
        project_root=synthetic_project_root,
        encoder_backend="pixel",
        device="cpu",
        hybrid_pop_size=12,
        hybrid_render_size=32,
        hybrid_seed=123,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _http_get(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def _http_post_raw(url: str, raw_bytes: bytes) -> tuple[int, str, bytes]:
    req = urllib.request.Request(
        url,
        data=raw_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def _http_post_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, str, bytes]:
    data = json.dumps(payload or {}).encode("utf-8")
    return _http_post_raw(url, data)


def test_http_root_and_health(explorer_base_url: str) -> None:
    status, ctype, body = _http_get(f"{explorer_base_url}/")
    assert status == 200
    assert "text/html" in ctype
    html = body.decode("utf-8")
    assert "Weight-Space Articulator" in html
    assert "Hybrid Human + EFE" in html
    assert "Gallery &amp; Ablations" in html
    assert "function escapeHtml(" in html

    status, ctype, body = _http_get(f"{explorer_base_url}/api/health")
    assert status == 200
    assert "application/json" in ctype
    health = json.loads(body.decode("utf-8"))
    assert health["status"] == "ok"
    assert health["encoder_backend"] == "pixel"


def test_http_tab1_checkpoints_filtering_sorting_and_live_render(explorer_base_url: str) -> None:
    status, _, body = _http_get(f"{explorer_base_url}/api/checkpoints")
    assert status == 200
    ckpts = json.loads(body.decode("utf-8"))["checkpoints"]
    ids = [c["id"] for c in ckpts]

    # Invalid .pt files (winner_archive, models, bursts, empty population) MUST be excluded
    assert ids == [
        "hero_run/checkpoints/gen_0199.pt",
        "hero_run/checkpoints/gen_0149.pt",
        "hero_run/checkpoints/gen_0049.pt",
        "phase12_picbreeder_basis/checkpoints/gen_0299.pt",
    ]

    first_id = ids[0]
    q = urllib.parse.urlencode({"id": first_id})
    status, _, body = _http_get(f"{explorer_base_url}/api/checkpoint/info?{q}")
    assert status == 200
    info = json.loads(body.decode("utf-8"))
    assert info["id"] == first_id
    assert 1 <= len(info["top_weights"]) <= 8
    top_conn_idx = info["top_weights"][0]["conn_idx"]

    # Cache respects top_k
    q_k3 = urllib.parse.urlencode({"id": first_id, "genome_idx": info["genome_idx"], "top_k": 3})
    status, _, body_k3 = _http_get(f"{explorer_base_url}/api/checkpoint/info?{q_k3}")
    assert status == 200
    assert len(json.loads(body_k3.decode("utf-8"))["top_weights"]) <= 3

    # Base render via GET
    q_base = urllib.parse.urlencode({"id": first_id, "genome_idx": info["genome_idx"], "size": 256})
    status, ctype, png_base = _http_get(f"{explorer_base_url}/api/render_weight?{q_base}")
    assert status == 200
    assert ctype == "image/png"
    assert png_base.startswith(b"\x89PNG\r\n\x1a\n")
    im_base = Image.open(io.BytesIO(png_base))
    assert im_base.size == (256, 256)

    # Perturbed render via POST
    status, ctype, png_mod = _http_post_json(
        f"{explorer_base_url}/api/render_weight",
        {
            "id": first_id,
            "genome_idx": info["genome_idx"],
            "size": 256,
            "deltas": {str(top_conn_idx): 1.75},
        },
    )
    assert status == 200
    assert ctype == "image/png"
    assert png_mod.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_mod != png_base


def test_http_picbreeder_hsv_checkpoint_loading_and_labeling(
    explorer_base_url: str,
    synthetic_project_root: Path,
) -> None:
    """Regression: picbreeder_hsv checkpoints preserve activation_preset/radial_scale and use H/S/V labels."""
    pb_id = "phase12_picbreeder_basis/checkpoints/gen_0299.pt"
    q = urllib.parse.urlencode({"id": pb_id, "genome_idx": 0})
    status, _, body = _http_get(f"{explorer_base_url}/api/checkpoint/info?{q}")
    assert status == 200
    info = json.loads(body.decode("utf-8"))
    assert info["color_mode"] == "picbreeder_hsv"
    assert info["activation_preset"] == "picbreeder"
    assert info["radial_scale"] == pytest.approx(1.4)

    # Verify _format_node_label maps outputs 4,5,6 -> H,S,V for picbreeder_hsv (not R,G,B)
    state = ExplorerState(project_root=synthetic_project_root, encoder_backend="pixel", device="cpu")
    entry = state._load_checkpoint(pb_id)
    genome0 = entry["population"][0]
    assert _format_node_label(genome0, 4, "picbreeder_hsv") == "H"
    assert _format_node_label(genome0, 5, "picbreeder_hsv") == "S"
    assert _format_node_label(genome0, 6, "picbreeder_hsv") == "V"

    # Rendered PNG must match a direct Picbreeder-preset CPPNRenderer (not default preset)
    q_img = urllib.parse.urlencode({"id": pb_id, "genome_idx": 0, "size": 64})
    status, _, png_bytes = _http_get(f"{explorer_base_url}/api/render_weight?{q_img}")
    assert status == 200
    rendered_arr = np.array(Image.open(io.BytesIO(png_bytes)), dtype=np.float32) / 255.0

    expected_cfg = CPPNConfig(
        render_size=64,
        color_mode="picbreeder_hsv",
        activation_preset="picbreeder",
        radial_scale=1.4,
        activations=["gaussian", "sin", "cos", "tanh", "sigmoid", "identity"],
    )
    expected_img = CPPNRenderer(expected_cfg, device=torch.device("cpu")).render_batch([genome0], render_size=64)[0]
    expected_arr = expected_img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    assert float(np.abs(rendered_arr - expected_arr).max()) <= (1.0 / 255.0 + 1e-4)


def test_http_input_validation_nan_inf_and_bad_types(explorer_base_url: str) -> None:
    """Regression: NaN/Inf floats and wrong JSON container types must return HTTP 400 (never 500 or clamp)."""
    ckpt_id = "hero_run/checkpoints/gen_0199.pt"

    # 1. GET /api/render_weight with NaN / Inf delta -> 400
    for bad_delta in ("0:NaN", "0:inf", "0:-inf"):
        q = urllib.parse.urlencode({"id": ckpt_id, "deltas": bad_delta})
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_get(f"{explorer_base_url}/api/render_weight?{q}")
        assert exc_info.value.code == 400

    # 2. POST /api/render_weight with non-dict deltas -> 400
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _http_post_json(f"{explorer_base_url}/api/render_weight", {"id": ckpt_id, "deltas": [1.0, 2.0]})
    assert exc_info.value.code == 400

    # 3. POST /api/render_weight with raw JSON NaN -> 400
    raw_nan = f'{{"id": "{ckpt_id}", "deltas": {{"0": NaN}}}}'.encode("utf-8")
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _http_post_raw(f"{explorer_base_url}/api/render_weight", raw_nan)
    assert exc_info.value.code == 400

    # 4. POST /api/hybrid/lambda with NaN / Infinity -> 400
    for raw_lam in (b'{"lambda_prag": NaN}', b'{"lambda_prag": Infinity}', b'{"lambda_prag": "nan"}'):
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_post_raw(f"{explorer_base_url}/api/hybrid/lambda", raw_lam)
        assert exc_info.value.code == 400

    # 5. POST /api/hybrid/evolve with non-list starred_indices -> 400
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _http_post_json(f"{explorer_base_url}/api/hybrid/evolve", {"starred_indices": 123})
    assert exc_info.value.code == 400

    # 6. Oversized body (> 1 MB) -> 413
    huge = b'{"pad": "' + (b"a" * (1024 * 1024 + 64)) + b'"}'
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _http_post_raw(f"{explorer_base_url}/api/hybrid/lambda", huge)
    assert exc_info.value.code == 413


def test_http_tab2_hybrid_endpoints(explorer_base_url: str) -> None:
    status, _, body = _http_get(f"{explorer_base_url}/api/hybrid/state")
    assert status == 200
    state = json.loads(body.decode("utf-8"))
    assert state["generation"] == 0
    assert len(state["candidates"]) == 12
    assert state["candidates"][0]["image_b64"].startswith("data:image/png;base64,")

    # Star candidate 0
    status, _, body = _http_post_json(f"{explorer_base_url}/api/hybrid/star", {"index": 0})
    assert status == 200
    state = json.loads(body.decode("utf-8"))
    assert state["starred_indices"] == [0]

    # Adjust lambda_prag
    status, _, body = _http_post_json(f"{explorer_base_url}/api/hybrid/lambda", {"lambda_prag": 2.0})
    assert status == 200
    state = json.loads(body.decode("utf-8"))
    assert state["lambda_prag"] == pytest.approx(2.0)

    # Evolve next generation
    status, _, body = _http_post_json(f"{explorer_base_url}/api/hybrid/evolve", {"lambda_prag": 2.0})
    assert status == 200
    state = json.loads(body.decode("utf-8"))
    assert state["generation"] == 1
    assert state["preference_count"] == 1
    assert state["observer_updates"] >= 1

    # Single candidate PNG endpoint
    status, ctype, png_bytes = _http_get(f"{explorer_base_url}/api/hybrid/image?idx=0&size=128")
    assert status == 200
    assert ctype == "image/png"
    assert Image.open(io.BytesIO(png_bytes)).size == (128, 128)

    # Clear preferences & reset
    status, _, body = _http_post_json(f"{explorer_base_url}/api/hybrid/clear_prefs")
    assert status == 200
    assert json.loads(body.decode("utf-8"))["preference_count"] == 0

    status, _, body = _http_post_json(f"{explorer_base_url}/api/hybrid/reset", {"seed": 55})
    assert status == 200
    assert json.loads(body.decode("utf-8"))["generation"] == 0


def test_http_tab3_gallery_and_artifact_security(explorer_base_url: str) -> None:
    status, _, body = _http_get(f"{explorer_base_url}/api/gallery")
    assert status == 200
    items = json.loads(body.decode("utf-8"))["items"]
    expected_ids = {
        "hero_stepping_stones",
        "phylogeny_tree",
        "evolution_timelapse",
        "efe_vs_sgd_weight_sweep",
        "hero_weight_articulation",
        "ablation_curves",
        "phase5_comparison",
    }
    assert expected_ids.issubset({item["id"] for item in items})

    existing = [item for item in items if item["exists"]]
    assert len(existing) >= 1
    status, ctype, img_bytes = _http_get(f"{explorer_base_url}{existing[0]['url']}")
    assert status == 200
    assert ctype in ("image/png", "image/gif")
    assert len(img_bytes) > 100

    # Path traversal must be rejected with 403
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _http_get(f"{explorer_base_url}/api/artifact?path=../README.md")
    assert exc_info.value.code == 403
