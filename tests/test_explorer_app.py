"""Unit and HTTP integration tests for the Phase 7B Interactive Web Explorer."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from efe_picbreeder.app.hybrid_efe import HybridEfeSession, compute_hybrid_scores
from efe_picbreeder.app.server import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    assert out.lambda_prag == 3.0  # clamped to [0, 3]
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
# 3. HTTP Server end-to-end API tests (ephemeral port 0, clean teardown)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def explorer_base_url() -> str:
    server = create_server(
        host="127.0.0.1",
        port=0,
        project_root=REPO_ROOT,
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


def _http_post_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, str, bytes]:
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def test_http_root_and_health(explorer_base_url: str) -> None:
    status, ctype, body = _http_get(f"{explorer_base_url}/")
    assert status == 200
    assert "text/html" in ctype
    html = body.decode("utf-8")
    assert "Weight-Space Articulator" in html
    assert "Hybrid Human + EFE" in html
    assert "Gallery &amp; Ablations" in html

    status, ctype, body = _http_get(f"{explorer_base_url}/api/health")
    assert status == 200
    assert "application/json" in ctype
    health = json.loads(body.decode("utf-8"))
    assert health["status"] == "ok"
    assert health["encoder_backend"] == "pixel"


def test_http_tab1_checkpoints_and_live_render_weight(explorer_base_url: str) -> None:
    status, _, body = _http_get(f"{explorer_base_url}/api/checkpoints")
    assert status == 200
    ckpts = json.loads(body.decode("utf-8"))["checkpoints"]
    assert len(ckpts) >= 1
    first_id = ckpts[0]["id"]
    if (REPO_ROOT / "outputs" / "hero_run" / "checkpoints" / "gen_0199.pt").exists():
        assert first_id == "hero_run/checkpoints/gen_0199.pt"

    q = urllib.parse.urlencode({"id": first_id})
    status, _, body = _http_get(f"{explorer_base_url}/api/checkpoint/info?{q}")
    assert status == 200
    info = json.loads(body.decode("utf-8"))
    assert info["id"] == first_id
    assert 1 <= len(info["top_weights"]) <= 8
    top_conn_idx = info["top_weights"][0]["conn_idx"]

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
