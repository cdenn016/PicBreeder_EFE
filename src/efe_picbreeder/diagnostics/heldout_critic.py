r"""Held-out detail critic that no refinement burst optimizes (stage 2 control 4a, Paper 1).

The cascading headline ``u_detail_eot`` is the bursts' own inner-loop objective, scored by the same
CLIP checkpoint, prompt templates and two deterministic views that the bursts optimize. This critic
differs in all three: a different image/text checkpoint (passed by name), prompt templates and
negatives that appear nowhere in :mod:`efe_picbreeder.engine.exaptation`, and sub-pixel view offsets
from :func:`heldout_jitter_offsets`. For an image with held-out views $v = 1, \dots, V$, unit image
embeddings $z_v$, positive text embeddings $t^+_p$ for the concept and negatives $t^-_n$,

.. math::

    m_v = \frac{1}{P} \sum_p \langle z_v, t^+_p \rangle - \max_n \langle z_v, t^-_n \rangle,
    \qquad
    m = \frac{1}{V} \sum_v m_v, \quad m_{\min} = \min_v m_v .

$m > 0$ means the concept prompts beat every generic-pattern negative on average over the views.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.encoder.base import BaseEncoder, encode_views_at_offsets, heldout_jitter_offsets

HELDOUT_POSITIVE_TEMPLATES: tuple[str, ...] = (
    "a picture in which a {concept} is easy to identify",
    "an image of a {concept} showing its characteristic features",
    "a close-up view of a {concept}",
    "a sketch of a {concept} with visible details",
)
HELDOUT_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a repeating geometric texture",
    "concentric rings of color",
    "a featureless dark shape",
    "a fuzzy smear of paint",
    "television snow",
    "a wallpaper of wavy lines",
    "an empty uniform background",
    "a mirror-symmetric ink blot",
)


class HeldOutDetailCritic:
    """Concept-margin critic on held-out views with its own encoder, templates and negatives."""

    def __init__(
        self,
        image_encoder: BaseEncoder,
        text_encode: Callable[[Sequence[str]], torch.Tensor],
        *,
        model_name: str,
        view_offsets: Sequence[tuple[float, float]],
        positive_templates: Sequence[str] = HELDOUT_POSITIVE_TEMPLATES,
        negative_prompts: Sequence[str] = HELDOUT_NEGATIVE_PROMPTS,
    ) -> None:
        if not view_offsets:
            raise ValueError("view_offsets must be non-empty")
        self.image_encoder = image_encoder
        self.text_encode = text_encode
        self.model_name = str(model_name)
        self.view_offsets = [(float(dx), float(dy)) for dx, dy in view_offsets]
        self.positive_templates = tuple(positive_templates)
        self.negative_prompts = tuple(negative_prompts)
        self._neg = F.normalize(self.text_encode(self.negative_prompts).float().cpu(), p=2, dim=-1)  # (N, D)
        self._pos_cache: dict[str, torch.Tensor] = {}

    @classmethod
    def from_clip(
        cls,
        model_name: str,
        *,
        device: torch.device | str = "cpu",
        num_views: int = 4,
        view_seed: int = 8819,
        max_shift_px: float = 1.0,
        cpu_bf16: bool = True,
    ) -> "HeldOutDetailCritic":
        """Load image and text towers of ``model_name`` (downloads unless cached)."""
        from efe_picbreeder.encoder import CLIPEncoder
        from efe_picbreeder.observer.semantic_efe import CLIPTextEncoderCache

        image_encoder = CLIPEncoder(model_name=model_name, device=device, cpu_bf16=cpu_bf16)
        text_cache = CLIPTextEncoderCache(model_name=model_name, device="cpu")
        return cls(
            image_encoder,
            text_cache.encode_texts,
            model_name=model_name,
            view_offsets=heldout_jitter_offsets(num_views, max_shift_px, view_seed),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "view_offsets": [list(o) for o in self.view_offsets],
            "positive_templates": list(self.positive_templates),
            "negative_prompts": list(self.negative_prompts),
        }

    def _positive(self, concept: str) -> torch.Tensor:
        if concept not in self._pos_cache:
            prompts = [t.format(concept=concept) for t in self.positive_templates]
            self._pos_cache[concept] = F.normalize(self.text_encode(prompts).float().cpu(), p=2, dim=-1)
        return self._pos_cache[concept]  # (P, D)

    @torch.no_grad()
    def score_images(self, images: torch.Tensor, concepts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Per-image held-out margin ``m`` and worst-view margin ``m_min``, each shape ``(B,)``."""
        if images.shape[0] != len(concepts):
            raise ValueError("one concept label per image is required")
        enc = encode_views_at_offsets(self.image_encoder, images, self.view_offsets)
        z = F.normalize(enc.view_embeddings.float().cpu(), p=2, dim=-1)  # (B, V, D)
        neg_max = (z @ self._neg.T).amax(dim=-1)  # (B, V)
        pos = torch.stack(
            [(z[i] @ self._positive(str(c)).T).mean(dim=-1) for i, c in enumerate(concepts)], dim=0
        )  # (B, V)
        margins = pos - neg_max  # (B, V)
        return {"heldout_margin": margins.mean(dim=-1), "heldout_margin_min": margins.amin(dim=-1)}

    @torch.no_grad()
    def score_names(self, images: torch.Tensor, names: Sequence[str]) -> torch.Tensor:
        r"""Held-out margin of every name for every image, shape ``(B, K)``.

        $m_{ik} = \frac{1}{V} \sum_v \big( \frac{1}{P} \sum_p \langle z_{iv}, t^+_{kp} \rangle - \max_n \langle z_{iv}, t^-_n \rangle \big)$.
        The term with the negatives does not depend on $k$, so names rank by their positive term alone. Column
        ``k`` equals ``heldout_margin`` of :meth:`score_images` for the label ``names[k]`` up to rounding.
        """
        enc = encode_views_at_offsets(self.image_encoder, images, self.view_offsets)
        z = F.normalize(enc.view_embeddings.float().cpu(), p=2, dim=-1)  # (B, V, D)
        neg_max = (z @ self._neg.T).amax(dim=-1)  # (B, V)
        pos = torch.stack([(z @ self._positive(str(n)).T).mean(dim=-1) for n in names], dim=-1)  # (B, V, K)
        return (pos - neg_max.unsqueeze(-1)).mean(dim=1)  # (B, K)


@torch.no_grad()
def evaluate_archive_heldout(
    archive: Any,
    renderer: CPPNRenderer,
    critic: HeldOutDetailCritic,
    *,
    treatment_ranking: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    render_size: int = 112,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Score every niche's top elite under the held-out critic for its own niche concept.

    ``treatment_ranking`` maps a name (for example ``"top8_by_detail"``) to the treatment's ranked
    per-niche rows (each with ``concept_label``); the held-out mean over those concepts is reported
    beside the ranking by the held-out critic itself, so selection on ``u_detail_eot`` and scoring on
    the held-out critic can be separated.
    """
    concepts = sorted(c for c, bucket in archive.niches.items() if bucket)
    genomes: list[Genome] = [archive.niches[c][0].genome for c in concepts]
    margins: list[float] = []
    margins_min: list[float] = []
    for start in range(0, len(genomes), batch_size):
        chunk = genomes[start : start + batch_size]
        imgs = renderer.render_batch(chunk, render_size=render_size)
        out = critic.score_images(imgs, concepts[start : start + batch_size])
        margins.extend(out["heldout_margin"].tolist())
        margins_min.extend(out["heldout_margin_min"].tolist())
    per_niche = [
        {"concept_label": c, "genome_id": int(g.genome_id), "heldout_margin": float(m), "heldout_margin_min": float(mm)}
        for c, g, m, mm in zip(concepts, genomes, margins, margins_min)
    ]
    by_c = {d["concept_label"]: d for d in per_niche}
    ranked = sorted(per_niche, key=lambda d: d["heldout_margin"], reverse=True)
    arr = np.asarray(margins, dtype=np.float64)

    def _mean(rows: Sequence[Mapping[str, Any]]) -> float:
        return float(np.mean([r["heldout_margin"] for r in rows])) if rows else 0.0

    result: dict[str, Any] = {
        "critic": critic.describe(),
        "num_niches": len(per_niche),
        "num_niches_heldout_positive": int((arr > 0.0).sum()) if arr.size else 0,
        "archive_mean_heldout_margin": float(arr.mean()) if arr.size else 0.0,
        "archive_max_heldout_margin": float(arr.max()) if arr.size else 0.0,
        "top8_by_heldout_mean_heldout_margin": _mean(ranked[:8]),
        "top16_by_heldout_mean_heldout_margin": _mean(ranked[:16]),
        "per_niche": per_niche,
    }
    for name, rows in (treatment_ranking or {}).items():
        picked = [by_c[str(r["concept_label"])] for r in rows if str(r["concept_label"]) in by_c]
        result[f"{name}_mean_heldout_margin"] = _mean(picked)
    return result
