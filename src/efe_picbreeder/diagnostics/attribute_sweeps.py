r"""Single-weight sweeps scored along text-defined attribute directions of a joint embedding.

Kumar et al. (2025) report that sweeping one weight of a Picbreeder network changes one meaningful
attribute of its picture smoothly. The statistics here put that description in numbers. A sweep is a
sequence of unit image embeddings $e_0, \dots, e_G$, with $e_0$ the unmodified picture. An attribute
$a$ is a pair of phrases with text embeddings $t_a^+$ and $t_a^-$ and direction
$d_a = (t_a^+ - t_a^-)/\lVert t_a^+ - t_a^- \rVert$. The standardized displacement of frame $j$ along
attribute $a$ is

$$ u_{a,j} = \frac{\langle e_j - e_0, d_a \rangle}{\sigma_a} , $$

with $\sigma_a$ the standard deviation of $\langle e, d_a \rangle$ over a reference pool of pictures.
Writing $a^\star = \arg\max_a |u_{a,G}|$ for the attribute the sweep moves most, the per-sweep
statistics are the following.

``monotone_fraction``    share of the $G$ increments $u_{a^\star,j+1} - u_{a^\star,j}$ that have the
                         sign of $u_{a^\star,G}$ (one for a monotone sweep).
``selectivity``          $u_{a^\star,G}^2 / \sum_a u_{a,G}^2$, the share of the attribute change carried
                         by the leading attribute (at least $1/A$).
``semantic_share``       $\lVert P_T (e_G - e_0) \rVert^2 / \lVert e_G - e_0 \rVert^2$ with $P_T$ the
                         projector onto the span of the attribute directions.
``identity``             $\langle e_G, e_0 \rangle$, the cosine between the distal frame and the origin.
``straightness``         $\lVert e_G - e_0 \rVert / \sum_j \lVert e_{j+1} - e_j \rVert$ (one for a straight path).
``amplitude``            $|u_{a^\star,G}|$.

The leading attribute is chosen from the same frames that the monotone fraction is computed on, so
the fraction is biased upward; the bias is the same for every group of networks scored with the
same attribute list.

Reference: A. Kumar, J. Clune, J. Lehman and K. O. Stanley, "Questioning Representational Optimism in
Deep Learning: The Fractured Entangled Representation Hypothesis", arXiv:2505.11581 (2025).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

__all__ = [
    "ATTRIBUTE_PAIRS",
    "SWEEP_STATISTICS",
    "attribute_directions",
    "attribute_scale",
    "summarize_sweeps",
    "sweep_attribute_statistics",
]

# (name, positive phrase, negative phrase); every phrase is embedded as "a picture of <phrase>".
ATTRIBUTE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("size", "a large object", "a small object"),
    ("width", "a wide object", "a narrow object"),
    ("height", "a tall object", "a short object"),
    ("thickness", "an object with thick lines", "an object with thin lines"),
    ("roundness", "a round object", "an angular object"),
    ("openness", "something open", "something closed"),
    ("brightness", "a bright image", "a dark image"),
    ("saturation", "a colorful image", "a gray image"),
    ("warmth", "an image in warm colors", "an image in cool colors"),
    ("contrast", "a high-contrast image", "a low-contrast image"),
    ("symmetry", "a symmetric object", "an asymmetric object"),
    ("smoothness", "a smooth surface", "a rough surface"),
    ("complexity", "a complex pattern", "a simple pattern"),
    ("sharpness", "a sharp image", "a blurry image"),
    ("stripes", "a striped pattern", "a plain surface"),
    ("spots", "a spotted pattern", "a plain surface"),
    ("curvature", "curved lines", "straight lines"),
    ("solidity", "a hollow object", "a solid object"),
    ("count", "many objects", "a single object"),
    ("position", "an object in the center", "an object at the edge"),
    ("tilt", "a tilted object", "an upright object"),
    ("expression", "a smiling face", "a frowning face"),
    ("eyes", "a face with open eyes", "a face with closed eyes"),
    ("mouth", "a face with an open mouth", "a face with a closed mouth"),
)
PROMPT_TEMPLATE: str = "a picture of {}"

SWEEP_STATISTICS: tuple[str, ...] = (
    "monotone_fraction", "selectivity", "semantic_share", "identity", "straightness", "amplitude",
)


def attribute_directions(
    text_embeddings_pos: torch.Tensor,
    text_embeddings_neg: torch.Tensor,
) -> torch.Tensor:
    r"""Unit directions $d_a$ from unit text embeddings of the positive and negative phrases.

    Args:
        text_embeddings_pos: ``(A, d)``.
        text_embeddings_neg: ``(A, d)``.

    Returns:
        ``(A, d)`` float64 unit vectors.
    """
    diff = text_embeddings_pos.double() - text_embeddings_neg.double()  # (A, d)
    norm = diff.norm(dim=-1, keepdim=True)
    if bool((norm <= 1e-12).any()):
        raise ValueError("an attribute pair has identical text embeddings")
    return diff / norm


def attribute_scale(reference_embeddings: torch.Tensor, directions: torch.Tensor, floor: float = 1e-6) -> torch.Tensor:
    r"""$\sigma_a$: sample standard deviation of $\langle e, d_a \rangle$ over the reference pictures.

    Args:
        reference_embeddings: ``(N, d)`` unit image embeddings, ``N >= 2``.
        directions: ``(A, d)``.

    Returns:
        ``(A,)`` float64, floored at ``floor``.
    """
    if reference_embeddings.shape[0] < 2:
        raise ValueError("the reference pool needs at least two pictures")
    proj = reference_embeddings.double() @ directions.double().T  # (N, A)
    return proj.std(dim=0, unbiased=True).clamp_min(floor)


def sweep_attribute_statistics(
    embeddings: torch.Tensor,
    directions: torch.Tensor,
    scale: torch.Tensor,
) -> dict[str, torch.Tensor]:
    r"""Per-sweep attribute statistics.

    Args:
        embeddings: ``(S, G + 1, d)`` unit image embeddings, frame 0 the origin.
        directions: ``(A, d)`` unit attribute directions.
        scale: ``(A,)`` reference standard deviations $\sigma_a$.

    Returns:
        A dict of ``(S,)`` float64 tensors for every name in ``SWEEP_STATISTICS`` and
        ``leading_attribute`` (long). A sweep whose embeddings do not move at all gets ``nan`` in
        the ratios that divide by its displacement.
    """
    if embeddings.dim() != 3 or embeddings.shape[1] < 2:
        raise ValueError("embeddings must have shape (S, G + 1, d) with G >= 1")
    e = embeddings.double()
    d_a = directions.double()
    num_grad = int(e.shape[1]) - 1

    disp = e - e[:, :1, :]  # (S, G + 1, d)
    u = (disp @ d_a.T) / scale.double()  # (S, G + 1, A)
    end = u[:, -1, :]  # (S, A)
    lead = end.abs().argmax(dim=-1)  # (S,)
    u_lead = torch.gather(u, 2, lead.view(-1, 1, 1).expand(-1, num_grad + 1, 1)).squeeze(-1)  # (S, G + 1)
    end_lead = u_lead[:, -1]  # (S,)
    inc = u_lead[:, 1:] - u_lead[:, :-1]  # (S, G)
    same_sign = (torch.sign(inc) == torch.sign(end_lead).unsqueeze(-1)) & (inc != 0.0)
    monotone_fraction = same_sign.double().mean(dim=-1)

    end_sq = end**2
    total_sq = end_sq.sum(dim=-1)
    selectivity = torch.where(total_sq > 0.0, end_lead**2 / total_sq.clamp_min(1e-300), torch.full_like(total_sq, float("nan")))

    q, _ = torch.linalg.qr(d_a.T)  # (d, A) orthonormal basis of the attribute span
    delta = disp[:, -1, :]  # (S, d)
    delta_sq = (delta**2).sum(dim=-1)
    in_span = ((delta @ q) ** 2).sum(dim=-1)
    semantic_share = torch.where(delta_sq > 0.0, in_span / delta_sq.clamp_min(1e-300), torch.full_like(delta_sq, float("nan")))

    identity = (e[:, -1, :] * e[:, 0, :]).sum(dim=-1)
    path = (e[:, 1:, :] - e[:, :-1, :]).norm(dim=-1).sum(dim=-1)  # (S,)
    straightness = torch.where(path > 0.0, delta_sq.sqrt() / path.clamp_min(1e-300), torch.full_like(path, float("nan")))

    return {
        "monotone_fraction": monotone_fraction,
        "selectivity": selectivity,
        "semantic_share": semantic_share,
        "identity": identity,
        "straightness": straightness,
        "amplitude": end_lead.abs(),
        "leading_attribute": lead,
    }


def summarize_sweeps(
    stats: Mapping[str, torch.Tensor],
    visible: torch.Tensor,
    attribute_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Means of the per-sweep statistics over the visible sweeps of one network.

    Args:
        stats: Output of :func:`sweep_attribute_statistics`.
        visible: ``(S,)`` boolean, true where the sweep changes the picture.

    Returns:
        ``{"num_sweeps", "num_visible", "visible_fraction", "strictly_monotone_fraction",
        "<statistic>": mean over visible sweeps, "leading_attribute_counts"}``; the means are ``nan``
        when no sweep is visible.
    """
    vis = visible.bool()
    n_vis = int(vis.sum().item())
    out: dict[str, Any] = {
        "num_sweeps": int(vis.numel()),
        "num_visible": n_vis,
        "visible_fraction": n_vis / float(max(int(vis.numel()), 1)),
    }
    for name in SWEEP_STATISTICS:
        vals = stats[name][vis]
        vals = vals[torch.isfinite(vals)]
        out[name] = float(vals.mean().item()) if vals.numel() else float("nan")
    mono = stats["monotone_fraction"][vis]
    out["strictly_monotone_fraction"] = float((mono >= 1.0 - 1e-12).double().mean().item()) if n_vis else float("nan")
    if attribute_names is not None:
        lead = stats["leading_attribute"][vis].tolist()
        counts: dict[str, int] = {}
        for idx in lead:
            counts[attribute_names[int(idx)]] = counts.get(attribute_names[int(idx)], 0) + 1
        out["leading_attribute_counts"] = counts
    return out
