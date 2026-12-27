"""Complete Track-1 Kumar (2025) & Lehman-Stanley (2026) UFR Weight-Space Audit Suite.

Implements all 4 quantitative weight-space criteria from ``00_MASTER_RESEARCH_PLAN.md``
(§2.2, §4.2, §5.2–5.3) and ``04_math_theory_and_ufr_metrics.md`` (§4.2, §5):

1. **Novel Internal Maps Fraction (``|rho| <= 0.98``):**
   Counts genuinely novel non-constant hidden-unit activation maps across layers
   ``1 .. L-1`` after seeding the seen bank with non-constant input coordinates.
2. **Orthonormal PCA Factorization / Symmetry Energy ``L_G^{PCA}`` (Eq. 4.2):**
   Rotation-invariant SVD/PCA projection of each hidden layer's activation matrix
   evaluated under coordinate reflections ``G_coord`` (or exact algebraic permutations
   ``G_perm``), plus PCA-basis Concept-Factorization Purity.
3. **Active Paired Column-Sweep Smoothness, Jitter & Validity-Conditioned Monotonic
   SAE Axis Sparsity ``Fact(r)`` (Eq. M9 / Eq. 4.5):**
   Paired ``(layer_idx, col_idx, u)`` sweeps shared identically across Layerized EFE,
   Dense SGD Twin, and Dense ReLU Twin; strictly active-filtered; computes path
   straightness, local curvature ``kappa_sweep``, split-corpus RKHS EoT jitter
   ``V_jit``, min identity retention, and exact ``Fact(r) in [0, 1]``.
4. **4-Way Adam & Vanilla-SGD ``UFR+X`` Continual-Edit Forgetting Double-Dissociation:**
   Compares ``sparse_dag`` vs. ``dense_ufr_x`` vs. ``dense_sgd_twin`` vs.
   ``dense_relu_twin`` under BOTH Adam and vanilla SGD on:
   - **Compatible localized concept/factor edit** (``compat_concept``);
   - **Incompatible entangled cross-axis XOR control edit** (``incompat_xor``);
   while directly logging Proposition 6's Step-1 ``W^{(L)}`` & Step-2 ``W^{(L-1)}``
   off-support weight awakening!
5. **Exact Paired Statistical Protocol over Seeds (``paired_seed_stats``):**
   Sample SD (``ddof=1``), raw-float ratios, paired ``k/n`` win counts, exact
   ``2^n`` sign-flip permutation p-values, and paired Student-t 95% CIs on ``a - b``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.stats import paired_t_interval, sign_flip_pvalues

from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
    ReLUDAG,
    _map_output,
    compute_field_psnr,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TeacherConceptDataset,
    Track1FieldScorer,
)
from llm_efe_picbreeder.teacher.discrete_eot import compute_rkhs_eot_variance


# ---------------------------------------------------------------------------
# 1. Deduplicated Novel Internal Maps & Orthonormal PCA Symmetry Energy L_G^PCA
# ---------------------------------------------------------------------------


@dataclass
class HiddenMapsPCAReport:
    """Criterion 2 report: novel hidden maps (|rho|<=0.98) & orthonormal PCA L_G^PCA."""

    layer_widths: list[int]
    num_hidden_layers: int
    total_hidden_neurons: int
    num_active_hidden_neurons: int
    num_structural_novel: int
    num_novel_maps: int
    novel_map_fraction: float
    num_novel_pca_maps: int
    raw_active_sym_energy: float
    pca_active_sym_energy: float
    pca_weighted_sym_energy: float
    output_sym_energy: float
    pca_concept_purity: float
    per_layer_novel_counts: list[int]
    per_layer_pca_sym: list[float]
    num_active_pca_components: int = 0
    # Novel maps over the structural units alone, the pass-through copies left out of count and denominator.
    novel_map_fraction_no_pass_through: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_widths": self.layer_widths,
            "num_hidden_layers": self.num_hidden_layers,
            "total_hidden_neurons": self.total_hidden_neurons,
            "num_active_hidden_neurons": self.num_active_hidden_neurons,
            "num_structural_novel": self.num_structural_novel,
            "num_novel_maps": self.num_novel_maps,
            "novel_map_fraction": self.novel_map_fraction,
            "num_novel_pca_maps": self.num_novel_pca_maps,
            "raw_active_sym_energy": self.raw_active_sym_energy,
            "pca_active_sym_energy": self.pca_active_sym_energy,
            "pca_weighted_sym_energy": self.pca_weighted_sym_energy,
            "output_sym_energy": self.output_sym_energy,
            "pca_concept_purity": self.pca_concept_purity,
            "per_layer_novel_counts": self.per_layer_novel_counts,
            "per_layer_pca_sym": self.per_layer_pca_sym,
            "num_active_pca_components": self.num_active_pca_components,
            "novel_map_fraction_no_pass_through": self.novel_map_fraction_no_pass_through,
        }


def _deduplicate_novel_vectors(
    layer_mats: list[torch.Tensor],
    seed_inputs: torch.Tensor,
    *,
    corr_threshold: float = 0.98,
    const_std_eps: float = 1e-4,
) -> tuple[int, list[int]]:
    """Count novel non-constant hidden maps across layers ``(N, w_l)`` with ``|rho| <= corr_threshold``."""
    n_pts = int(seed_inputs.shape[0])
    max_k = int(seed_inputs.shape[1]) + sum(int(h.shape[1]) for h in layer_mats)
    seen = torch.empty((max_k, n_pts), dtype=torch.float32)
    n_seen = 0

    def _norm(vec: torch.Tensor) -> torch.Tensor | None:
        v = vec.detach().cpu().float().reshape(-1)
        if float(v.std(unbiased=False).item()) <= const_std_eps:
            return None
        vc = v - v.mean()
        nrm = float(torch.linalg.vector_norm(vc).item())
        if nrm <= 1e-12:
            return None
        return vc / nrm

    for c in range(int(seed_inputs.shape[1])):
        nv = _norm(seed_inputs[:, c])
        if nv is not None:
            seen[n_seen].copy_(nv)
            n_seen += 1

    per_layer: list[int] = []
    total_novel = 0
    for h in layer_mats:
        cnt = 0
        for j in range(int(h.shape[1])):
            nv = _norm(h[:, j])
            if nv is None:
                continue
            max_rho = float((seen[:n_seen] @ nv).abs().max().item()) if n_seen > 0 else 0.0
            if max_rho <= corr_threshold:
                seen[n_seen].copy_(nv)
                n_seen += 1
                cnt += 1
                total_novel += 1
        per_layer.append(cnt)
    return total_novel, per_layer


def _unit_sym_energy_eq42(
    z_base: torch.Tensor,
    z_transformed_list: Sequence[torch.Tensor],
    eps: float = 1e-6,
    *,
    center_even_part: bool = False,
) -> float:
    r"""Eq. (4.2) even/odd group-symmetry energy of a 1D map ``z_base (N,)``.

    A map $z$ that is odd under $g$ up to a constant $c$ has $z + gz = 2c$. With ``center_even_part`` the mean of
    $z + gz$ is subtracted, so that such a map has energy 0, as an even one has. Without it the constant
    counts as a breaking of the symmetry; that is right only for maps that are centered already.
    """
    v = z_base.double()
    var_v = float(v.var(unbiased=False).item())
    if not z_transformed_list:
        return 0.0
    vals: list[float] = []
    for zt in z_transformed_list:
        vt = zt.double()
        e_even = float((v - vt).pow(2).mean().item())
        even = v + vt
        e_odd = float((even - even.mean() if center_even_part else even).pow(2).mean().item())
        vals.append(min(e_even, e_odd) / (var_v + eps))
    return float(sum(vals) / len(vals))


@torch.no_grad()
def analyze_hidden_maps_and_pca(
    model: LayerizedDAG | ReLUDAG,
    coords: torch.Tensor,
    *,
    concept_fields: torch.Tensor | None = None,
    symmetry_flip_axes: Sequence[int] = (0, 1, 2, 3),
    symmetry_perms: Sequence[torch.Tensor] | None = None,
    corr_threshold: float = 0.98,
    const_std_eps: float = 1e-4,
    active_var_eps: float = 1e-6,
    eps: float = 1e-6,
    center_even_part: bool = True,
    undefined_as_nan: bool = True,
) -> HiddenMapsPCAReport:
    """Compute Criterion 2: deduplicated novel maps, orthonormal PCA ``L_G^{PCA}``, and concept purity.

    Supports either:
      - Coordinate-reflection group ``G_coord`` (flips ``coords[:, ax] -> -coords[:, ax]``
        for each ``ax in symmetry_flip_axes`` and evaluates the model on the flipped inputs), OR
      - Exact index-permutation group ``G_perm`` (``symmetry_perms``, e.g. Z_p x Z_p swap/negation).

    Orthonormal PCA ``L_G^{PCA}`` is strictly invariant to any hidden-layer orthogonal
    basis rotation ``H -> H Q`` (``Q in O(w_l)``)!

    ``center_even_part`` applies to ``raw_active_sym_energy`` and ``output_sym_energy``, whose maps are not
    centered; ``False`` repeats the values of the stored runs. The PCA energies are the same either way: their
    components are centered on the group orbit before the projection and are not centered again.

    A network without an active hidden unit has no symmetry energy and no concept purity. With
    ``undefined_as_nan`` these means are NaN, which seed means and paired tests drop; ``False`` gives 0.0, the
    best possible energy, as in the stored runs.
    """
    none = float("nan") if undefined_as_nan else 0.0

    def _mean(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else none

    x = coords.detach().cpu().float()
    raw_h_dev, _, out_dev = model.forward_with_activations(x.to(model.device))
    raw_layers = [h.detach().cpu().float() for h in raw_h_dev]  # each (N, w_l)
    out_base = out_dev.detach().cpu().float()[:, 0]  # (N,)

    # Evaluate transformed hidden activations under group G_dom
    trans_layers_per_g: list[list[torch.Tensor]] = []
    trans_out_per_g: list[torch.Tensor] = []

    if symmetry_perms is not None and len(symmetry_perms) > 0:
        for perm in symmetry_perms:
            p_idx = perm.detach().cpu().long()
            trans_layers_per_g.append([h.index_select(0, p_idx) for h in raw_layers])
            trans_out_per_g.append(out_base.index_select(0, p_idx))
        # Permutation group acts by bijection on X, so X is already G-invariant!
        orbit_layers_per_el: list[list[torch.Tensor]] = [raw_layers] + trans_layers_per_g
    else:
        for ax in symmetry_flip_axes:
            x_flip = x.clone()
            x_flip[:, int(ax)] = -x_flip[:, int(ax)]
            fh_dev, _, fo_dev = model.forward_with_activations(x_flip.to(model.device))
            trans_layers_per_g.append([h.detach().cpu().float() for h in fh_dev])
            trans_out_per_g.append(fo_dev.detach().cpu().float()[:, 0])

        # Build full Z_2^k coordinate-reflection orbit (at most 16 elements for k<=4) so the
        # centered covariance operator commutes exactly with every g in G_dom (Schur's Lemma:
        # prevents finite-sample noise from mixing even and odd irreps while preserving 100%
        # invariance to hidden-layer orthogonal rotations H -> H Q!).
        flip_axes = [int(a) for a in symmetry_flip_axes]
        if 1 <= len(flip_axes) <= 4:
            orbit_layers_per_el = []
            for bits in range(1 << len(flip_axes)):
                if bits == 0:
                    orbit_layers_per_el.append(raw_layers)
                else:
                    x_s = x.clone()
                    for b_i, ax in enumerate(flip_axes):
                        if (bits >> b_i) & 1:
                            x_s[:, ax] = -x_s[:, ax]
                    oh_dev, _, _ = model.forward_with_activations(x_s.to(model.device))
                    orbit_layers_per_el.append([h.detach().cpu().float() for h in oh_dev])
        else:
            orbit_layers_per_el = [raw_layers] + trans_layers_per_g

    # Pre-normalize concept fields for PCA concept-factorization purity
    c_norm: torch.Tensor | None = None
    if concept_fields is not None and int(concept_fields.shape[1]) > 0:
        cf = concept_fields.detach().cpu().float()
        cfc = cf - cf.mean(dim=0, keepdim=True)
        c_norm = F.normalize(cfc, p=2, dim=0, eps=1e-8)

    pca_layers: list[torch.Tensor] = []
    raw_active_syms: list[float] = []
    pca_active_syms: list[float] = []
    pca_weighted_layer_syms: list[float] = []
    per_layer_pca_sym: list[float] = []
    pca_purities: list[float] = []

    for l_idx, h_base in enumerate(raw_layers):
        w_l = int(h_base.shape[1])
        h_trans_l = [tg[l_idx] for tg in trans_layers_per_g]

        # Raw neuron symmetry energy
        for j in range(w_l):
            hj = h_base[:, j]
            if float(hj.var(unbiased=False).item()) > active_var_eps:
                raw_active_syms.append(
                    _unit_sym_energy_eq42(hj, [ht[:, j] for ht in h_trans_l], eps=eps, center_even_part=center_even_part)
                )

        # G-symmetrized orthonormal PCA via eigendecomposition in float64 (exact O(w_l) rotation invariance!)
        orbit_mats = [el[l_idx].double() for el in orbit_layers_per_el]
        mean_l = torch.stack([m.mean(dim=0) for m in orbit_mats], dim=0).mean(dim=0, keepdim=True)
        cov_l = torch.zeros((w_l, w_l), dtype=torch.float64)
        for m in orbit_mats:
            mc = m - mean_l
            cov_l = cov_l + (mc.T @ mc) / float(max(1, int(m.shape[0])))
        cov_l = 0.5 * (cov_l + cov_l.T) / float(len(orbit_mats))
        _eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov_l)
        v_basis = torch.flip(eigvecs_asc, dims=(1,))  # (w_l, w_l) orthonormal descending PCs

        z_base = ((h_base.double() - mean_l) @ v_basis).float()  # (N, w_l)
        z_trans = [((ht.double() - mean_l) @ v_basis).float() for ht in h_trans_l]
        pca_layers.append(z_base)

        l_pca_vals: list[float] = []
        w_num = 0.0
        w_den = 0.0
        for j in range(int(z_base.shape[1])):
            zj = z_base[:, j]
            var_j = float(zj.var(unbiased=False).item())
            if var_j > active_var_eps:
                es_j = _unit_sym_energy_eq42(zj, [zt[:, j] for zt in z_trans], eps=eps)
                pca_active_syms.append(es_j)
                l_pca_vals.append(es_j)
                w_num += var_j * es_j
                w_den += var_j

                if c_norm is not None:
                    zc = zj - zj.mean()
                    zn = zc / torch.linalg.vector_norm(zc).clamp_min(1e-8)
                    max_r2 = float(((zn @ c_norm).pow(2)).max().item())
                    pca_purities.append(max_r2)

        per_layer_pca_sym.append(_mean(l_pca_vals))
        if w_den > 0.0:
            pca_weighted_layer_syms.append(float(w_num / w_den))

    num_novel, per_layer_novel = _deduplicate_novel_vectors(
        raw_layers, x, corr_threshold=corr_threshold, const_std_eps=const_std_eps
    )
    num_novel_pca, _ = _deduplicate_novel_vectors(
        pca_layers, x, corr_threshold=corr_threshold, const_std_eps=const_std_eps
    )

    total_hidden = sum(int(h.shape[1]) for h in raw_layers)
    num_struct_novel = sum(int(m.sum().item()) for m in model.hidden_is_novel_masks)
    out_sym = _unit_sym_energy_eq42(out_base, trans_out_per_g, eps=eps, center_even_part=center_even_part)
    masks = [m.detach().cpu().bool() for m in model.hidden_is_novel_masks]
    num_novel_struct, _ = _deduplicate_novel_vectors(
        [h[:, m] for h, m in zip(raw_layers, masks)], x, corr_threshold=corr_threshold, const_std_eps=const_std_eps
    )

    return HiddenMapsPCAReport(
        layer_widths=list(model.layer_widths),
        num_hidden_layers=len(raw_layers),
        total_hidden_neurons=total_hidden,
        num_active_hidden_neurons=len(raw_active_syms),
        num_structural_novel=num_struct_novel,
        num_novel_maps=num_novel,
        novel_map_fraction=float(num_novel / max(1, total_hidden)),
        num_novel_pca_maps=num_novel_pca,
        raw_active_sym_energy=_mean(raw_active_syms),
        pca_active_sym_energy=_mean(pca_active_syms),
        pca_weighted_sym_energy=_mean(pca_weighted_layer_syms),
        output_sym_energy=float(out_sym),
        pca_concept_purity=_mean(pca_purities),
        per_layer_novel_counts=per_layer_novel,
        per_layer_pca_sym=per_layer_pca_sym,
        num_active_pca_components=len(pca_active_syms),
        novel_map_fraction_no_pass_through=float(num_novel_struct / max(1, num_struct_novel)),
    )


# ---------------------------------------------------------------------------
# 2. Active Paired Column Sweeps & Validity-Conditioned Fact(r) (Eq. M9)
# ---------------------------------------------------------------------------


def compute_fact_r(
    sae_traj: torch.Tensor,
    r_nat_traj: torch.Tensor,
    *,
    eps_nat: float = 0.05,
    eps_sae: float = 1e-3,
) -> tuple[float, float, float, bool]:
    """Compute exact Validity-Conditioned Monotonic SAE Axis Sparsity ``Fact(r)`` (Eq. M9).

    Args:
        sae_traj: ``(S, M)`` calibrated SAE alignment trajectory across sweep steps.
        r_nat_traj: ``(S,)`` execution-validity floor along sweep steps (``<= 0``).

    Returns:
        ``(fact_r, hoyer_sparsity, dominance_monotonicity, is_valid)`` with ``fact_r in [0, 1]``.
    """
    if sae_traj.ndim != 2 or int(sae_traj.shape[0]) < 2:
        raise ValueError(f"Expected sae_traj (S>=2, M), got {tuple(sae_traj.shape)}")
    s_len, m = int(sae_traj.shape[0]), int(sae_traj.shape[1])
    if m < 2:
        return 0.0, 0.0, 0.0, False

    min_rnat = float(r_nat_traj.min().item())
    delta = (sae_traj[-1] - sae_traj[0]).double()  # (M,)
    l2 = float(torch.linalg.vector_norm(delta, ord=2).item())
    is_valid = bool(min_rnat >= -float(eps_nat) and l2 > float(eps_sae))
    if not is_valid:
        return 0.0, 0.0, 0.0, False

    l1 = float(torch.linalg.vector_norm(delta, ord=1).item())
    sqrt_m = math.sqrt(float(m))
    hoyer = (sqrt_m - (l1 / max(l2, 1e-12))) / max(sqrt_m - 1.0, 1e-12)
    hoyer = max(0.0, min(1.0, hoyer))

    k_star = int(torch.argmax(delta.abs()).item())
    y = sae_traj[:, k_star].double()
    net = float(abs(y[-1].item() - y[0].item()))
    tv = float(torch.abs(y[1:] - y[:-1]).sum().item())
    mono = net / (tv + 1e-12)
    mono = max(0.0, min(1.0, mono))

    fact = max(0.0, min(1.0, hoyer * mono))
    return float(fact), float(hoyer), float(mono), True


def sample_layer_column_specs(
    layer_widths: Sequence[int],
    num_sweeps: int = 16,
    seed: int = 42,
) -> list[tuple[int, int, torch.Tensor]]:
    """Deterministically sample paired ``(layer_idx, col_idx, unit_vec_u)`` tuples."""
    num_layers = len(layer_widths) - 1
    if num_layers < 1:
        raise ValueError("layer_widths must have at least 2 entries.")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_cols = sum(int(layer_widths[l]) for l in range(num_layers))
    chosen: set[tuple[int, int]] = set()
    specs: list[tuple[int, int, torch.Tensor]] = []
    while len(specs) < num_sweeps:
        layer_idx = int(torch.randint(0, num_layers, (1,), generator=gen).item())
        in_dim = int(layer_widths[layer_idx])
        out_dim = int(layer_widths[layer_idx + 1])
        col_idx = int(torch.randint(0, in_dim, (1,), generator=gen).item())
        key = (layer_idx, col_idx)
        if len(chosen) < total_cols and key in chosen:
            continue
        chosen.add(key)
        raw_u = torch.randn((out_dim,), generator=gen, dtype=torch.float32)
        nrm = float(torch.linalg.vector_norm(raw_u).item())
        if nrm <= 1e-12:
            raw_u = torch.zeros((out_dim,), dtype=torch.float32)
            raw_u[0] = 1.0
            nrm = 1.0
        specs.append((layer_idx, col_idx, raw_u / nrm))
    return specs


@torch.no_grad()
def _sweep_layer_column_fields(
    model: LayerizedDAG | ReLUDAG,
    coords: torch.Tensor,
    layer_idx: int,
    col_idx: int,
    direction: torch.Tensor,
    deltas: torch.Tensor,
) -> torch.Tensor:
    """Non-mutating prefix-cached batched column sweep returning ``(S, N)`` mapped fields."""
    is_layerized = isinstance(model, LayerizedDAG)
    dev = model.device
    h = coords.to(device=dev, dtype=torch.float32)
    n_pts = int(h.shape[0])

    # Prefix layers 0 .. layer_idx - 1 ONCE
    for idx in range(layer_idx):
        pre = model.layers[idx](h)
        h = model._apply_layer_activation(idx, pre) if is_layerized else F.relu(pre)

    layer = model.layers[layer_idx]
    assert isinstance(layer, nn.Linear)
    out_dim, in_dim = int(layer.weight.shape[0]), int(layer.weight.shape[1])
    base_w = layer.weight.detach()
    orig_col = base_w[:, col_idx]
    bias_row = layer.bias.detach().view(1, 1, out_dim)
    u = direction.to(device=dev, dtype=torch.float32).reshape(1, out_dim)
    d_t = deltas.to(device=dev, dtype=torch.float32).reshape(-1)
    s_steps = int(d_t.shape[0])

    # Exact perturbed weight batch W_batch[s] = W + delta_s * u e_col^T
    w_batch = base_w.unsqueeze(0).expand(s_steps, out_dim, in_dim).clone()
    w_batch[:, :, col_idx] = orig_col.unsqueeze(0) + d_t.unsqueeze(1) * u
    h_exp = h.unsqueeze(0).expand(s_steps, n_pts, in_dim)
    pre_s = torch.bmm(h_exp, w_batch.transpose(1, 2)) + bias_row  # (S, N, out_dim)
    hs = pre_s.reshape(s_steps * n_pts, out_dim)

    if is_layerized:
        hs = model._apply_layer_activation(layer_idx, hs)
    elif layer_idx < model.num_layers - 1:
        hs = F.relu(hs)

    for idx in range(layer_idx + 1, model.num_layers):
        hs = model.layers[idx](hs)
        if is_layerized:
            hs = model._apply_layer_activation(idx, hs)
        elif idx < model.num_layers - 1:
            hs = F.relu(hs)

    raw_out = hs.reshape(s_steps, n_pts, model.num_outputs)
    mapped = _map_output(raw_out, model.output_mode)
    return mapped[:, :, 0].detach().cpu()  # (S, N)


@dataclass
class ColumnSweepReport:
    """Aggregated active paired column-sweep report including Fact(r) (Eq. M9)."""

    num_sweeps: int
    num_active_sweeps: int
    active_semantic_range: float
    active_path_straightness: float
    active_local_curvature: float
    active_mid_sweep_jitter: float
    active_min_identity_retention: float
    active_fact_r: float
    active_hoyer_sparsity: float
    active_monotonicity: float
    valid_fact_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_sweeps": self.num_sweeps,
            "num_active_sweeps": self.num_active_sweeps,
            "active_semantic_range": self.active_semantic_range,
            "active_path_straightness": self.active_path_straightness,
            "active_local_curvature": self.active_local_curvature,
            "active_mid_sweep_jitter": self.active_mid_sweep_jitter,
            "active_min_identity_retention": self.active_min_identity_retention,
            "active_fact_r": self.active_fact_r,
            "active_hoyer_sparsity": self.active_hoyer_sparsity,
            "active_monotonicity": self.active_monotonicity,
            "valid_fact_fraction": self.valid_fact_fraction,
        }


@torch.no_grad()
def run_active_column_sweeps(
    model: LayerizedDAG | ReLUDAG,
    dataset: TeacherConceptDataset,
    *,
    scorer: Track1FieldScorer | None = None,
    specs: list[tuple[int, int, torch.Tensor]] | None = None,
    num_sweeps: int = 16,
    delta_radius: float = 1.5,
    num_steps: int = 17,
    active_field_eps: float = 1e-5,
    seed: int = 42,
    undefined_as_nan: bool = True,
) -> ColumnSweepReport:
    """Execute paired basis-agnostic column sweeps and compute smoothness, jitter & Fact(r).

    Without an active sweep no mean is defined. With ``undefined_as_nan`` they are NaN; ``False`` gives 0.0, for
    the jitter the best possible value, as in the stored runs.
    """
    sc_obj = scorer or Track1FieldScorer(dataset, device=model.device)
    sampled = (
        specs
        if specs is not None
        else sample_layer_column_specs(model.layer_widths, num_sweeps=num_sweeps, seed=seed)
    )
    deltas = torch.linspace(-float(delta_radius), float(delta_radius), steps=int(num_steps))

    base_field = model(dataset.coords)[:, 0].detach().cpu()  # (N,)
    base_scored = sc_obj.score_fields(base_field.unsqueeze(0))
    z0 = F.normalize(base_scored.z_mean[0].float().cpu(), p=2, dim=-1, eps=1e-12)

    # Fixed frozen RFF map for split-corpus RKHS EoT jitter V_jit
    gen_rff = torch.Generator(device="cpu").manual_seed(1337)
    d_epi = dataset.epi_dim
    p_rff = 256
    omega = torch.randn((d_epi, p_rff), generator=gen_rff, dtype=torch.float64) / 0.8
    phase = torch.rand((p_rff,), generator=gen_rff, dtype=torch.float64) * (2.0 * math.pi)
    scale_rff = math.sqrt(2.0 / p_rff)

    ranges: list[float] = []
    straights: list[float] = []
    curvs: list[float] = []
    jits: list[float] = []
    id_rets: list[float] = []
    facts: list[float] = []
    hoyers: list[float] = []
    monos: list[float] = []
    valid_cnt = 0

    for layer_idx, col_idx, u in sampled:
        sweep_fields = _sweep_layer_column_fields(
            model, dataset.coords, layer_idx, col_idx, u, deltas
        )  # (S, N)
        end_diff = float((sweep_fields[-1] - sweep_fields[0]).abs().mean().item())
        max_diff = float((sweep_fields - base_field.unsqueeze(0)).abs().mean(dim=1).max().item())
        if max(end_diff, max_diff) <= active_field_eps:
            continue  # Strictly exclude dead/inactive sweeps!

        scored = sc_obj.score_fields(sweep_fields)
        z_traj = F.normalize(scored.z_mean.float().cpu(), p=2, dim=-1, eps=1e-12)  # (S, d_epi)
        # Path straightness & semantic range (Eq. 4.3)
        chord = float(torch.linalg.vector_norm(z_traj[-1] - z_traj[0]).item())
        step_vecs = z_traj[1:] - z_traj[:-1]  # (S-1, d)
        step_norms = torch.linalg.vector_norm(step_vecs, dim=-1)  # (S-1,)
        arc = float(step_norms.sum().item())
        straight = chord / max(arc, 1e-8)

        # Local curvature kappa_sweep (mean normalized second difference, Eq. 4.3)
        if int(z_traj.shape[0]) >= 3:
            sec_diff = torch.linalg.vector_norm(z_traj[2:] - 2.0 * z_traj[1:-1] + z_traj[:-2], dim=-1)
            denom = step_norms[1:] + step_norms[:-1] + 1e-8
            curv = float((sec_diff / denom).mean().item())
        else:
            curv = 0.0

        # Split-corpus RKHS mid-sweep EoT jitter V_jit
        zv = scored.z_views.detach().cpu().double()  # (S, 2, d_epi)
        psi_v = scale_rff * torch.cos(torch.matmul(zv, omega) + phase)  # (S, 2, p_rff)
        v_jit = float(compute_rkhs_eot_variance(psi_v).mean().item())

        min_id = float((z_traj @ z0).clamp(-1.0, 1.0).min().item())

        # Exact Eq. M9 Fact(r) over full-corpus calibrated SAE alignment profile
        sae_traj = sc_obj.compute_sae_profile(sweep_fields).cpu()  # (S, M)
        fact_r, hoyer, mono, is_val = compute_fact_r(sae_traj, scored.r_nat.cpu())
        if is_val:
            valid_cnt += 1
            hoyers.append(hoyer)
            monos.append(mono)

        ranges.append(chord)
        straights.append(straight)
        curvs.append(curv)
        jits.append(v_jit)
        id_rets.append(min_id)
        facts.append(fact_r)

    n_act = len(facts)
    none = float("nan") if undefined_as_nan else 0.0

    def _avg(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else none

    return ColumnSweepReport(
        num_sweeps=len(sampled),
        num_active_sweeps=n_act,
        active_semantic_range=_avg(ranges),
        active_path_straightness=_avg(straights),
        active_local_curvature=_avg(curvs),
        active_mid_sweep_jitter=_avg(jits),
        active_min_identity_retention=_avg(id_rets),
        active_fact_r=_avg(facts),
        active_hoyer_sparsity=_avg(hoyers) if hoyers else float("nan"),
        active_monotonicity=_avg(monos) if monos else float("nan"),
        valid_fact_fraction=float(valid_cnt / n_act) if n_act else none,
    )


# ---------------------------------------------------------------------------
# 3. 4-Way Adam & Vanilla-SGD UFR+X Continual-Edit Double-Dissociation
# ---------------------------------------------------------------------------


@dataclass
class ForgettingConditionResult:
    """Single-condition result inside the 4-way x 2-optimizer x 2-edit UFR+X test."""

    model_kind: str  # sparse_dag | dense_ufr_x | dense_sgd_twin | dense_relu_twin
    optimizer: str  # adam | sgd
    edit_kind: str  # compat_concept | incompat_xor
    num_parameters: int
    in_mask_mse_initial: float
    in_mask_mse_final: float
    in_mask_adaptation_ratio: float
    held_out_mse: float
    held_out_psnr: float
    teacher_cosine_drift: float
    unrelated_sae_drift: float
    # Proposition 6 off-support awakening diagnostics (populated on dense_ufr_x).
    #
    # Despite the ``wL`` / ``wprev`` in their names, ``step1_wL_awaken_frac``,
    # ``step1_wL_median_jump`` and ``step2_wprev_awaken_frac`` are computed over the
    # off-support weights of ALL dense layers pooled (not only W^(L) or W^(L-1)).
    # The keys are kept for downstream report compatibility.
    #
    # ``*_awaken_frac`` uses the threshold |w_t - w_0| > 0.5 * lr, which is
    # optimizer-dependent: Adam's first step is lr * g / (|g| + eps), about lr for any
    # nonzero g, so under Adam the fraction is about the nonzero-gradient fraction by
    # construction; under SGD the same threshold tests |g_clipped| > 0.5. Do not compare
    # it across optimizers. ``*_grad_support_frac`` is the optimizer-independent
    # companion: the fraction of the same pooled off-support weights with
    # |dL/dw| > 1e-12 (after clipping, which rescales but does not zero) at that step.
    step1_wL_awaken_frac: float = 0.0
    step1_wL_median_jump: float = 0.0
    step2_wprev_awaken_frac: float = 0.0
    held_out_mse_vs_evolved: float = 0.0
    step1_wL_grad_support_frac: float = 0.0
    step2_wprev_grad_support_frac: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_kind": self.model_kind,
            "optimizer": self.optimizer,
            "edit_kind": self.edit_kind,
            "num_parameters": self.num_parameters,
            "in_mask_mse_initial": self.in_mask_mse_initial,
            "in_mask_mse_final": self.in_mask_mse_final,
            "in_mask_adaptation_ratio": self.in_mask_adaptation_ratio,
            "held_out_mse": self.held_out_mse,
            "held_out_mse_vs_evolved": self.held_out_mse_vs_evolved,
            "held_out_psnr": self.held_out_psnr,
            "teacher_cosine_drift": self.teacher_cosine_drift,
            "unrelated_sae_drift": self.unrelated_sae_drift,
            "step1_wL_awaken_frac": self.step1_wL_awaken_frac,
            "step1_wL_median_jump": self.step1_wL_median_jump,
            "step2_wprev_awaken_frac": self.step2_wprev_awaken_frac,
            "step1_wL_grad_support_frac": self.step1_wL_grad_support_frac,
            "step2_wprev_grad_support_frac": self.step2_wprev_grad_support_frac,
        }


def _off_support_grad_support_frac(
    layers: Sequence[nn.Module],
    off_masks: Sequence[torch.Tensor],
    *,
    tol: float = 1e-12,
) -> float:
    r"""Optimizer-independent off-support gradient support fraction.

    Returns $\frac{1}{|\mathcal{O}|}\sum_{(l,i,j) \in \mathcal{O}} \mathbf{1}[|\partial L / \partial W^{(l)}_{ij}| > \mathrm{tol}]$,
    where $\mathcal{O}$ pools the off-support entries of every layer whose mask is
    nonempty. Layers with no ``.weight.grad`` contribute zeros. Returns 0.0 when
    $\mathcal{O}$ is empty.
    """
    parts: list[torch.Tensor] = []
    for lyr, off_m in zip(layers, off_masks):
        if not bool(off_m.any().item()):
            continue
        w = lyr.weight
        g = w.grad if w.grad is not None else torch.zeros_like(w)
        parts.append((g.detach().abs()[off_m] > float(tol)).float())
    if not parts:
        return 0.0
    return float(torch.cat(parts, dim=0).mean().item())


@dataclass
class ForgettingComparisonReport:
    """Complete 4-way x 2-optimizer x 2-edit continual-edit double-dissociation report."""

    target_concept_idx: int
    compat_mask_frac: float
    incompat_mask_frac: float
    results: dict[str, ForgettingConditionResult]  # keyed by "{edit}_{opt}_{model}"

    def get(self, edit: str, opt: str, model: str) -> ForgettingConditionResult:
        return self.results[f"{edit}_{opt}_{model}"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_concept_idx": self.target_concept_idx,
            "compat_mask_frac": self.compat_mask_frac,
            "incompat_mask_frac": self.incompat_mask_frac,
            "results": {k: v.to_dict() for k, v in self.results.items()},
        }


def make_track1_edit_masks_and_targets(
    coords: torch.Tensor,
    base_field: torch.Tensor,
    target_concept_field: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Construct paired UFR-compatible localized edit & UFR-incompatible XOR control edit.

    1. ``compat_concept`` (UFR-Compatible Localized Concept-Region Edit):
       Selects the actual active corpus region of the frozen Teacher SAE concept
       ``target_concept_field`` (top ~30% most active corpus points, strictly defined
       by the frozen teacher — never peeking at student weights — automatically
       respecting the concept's true geometry & symmetry!), applying a smooth coherent
       shift ``clamp(0.85 * f_0 + 0.14, 0.02, 0.98)`` inside the concept region while
       holding out all remaining unrelated corpus points (~70%) completely unsupervised.
    2. ``incompat_xor`` (UFR-Incompatible Entangled Control Edit):
       Selects an entangled cross-axis XOR checkerboard region ``(x_0 * x_1 > 0)`` (~50%)
       with an opposing 4-axis parity shift ``clamp(f_0 + 0.22 * sign(x_2 * x_3), 0.02, 0.98)``
       cutting orthogonally across every factored single-axis/radial/concept module.
    """
    x = coords.detach().cpu().float()
    f0 = base_field.detach().cpu().float().reshape(-1)
    tc = target_concept_field.detach().cpu().float().reshape(-1)
    n_ax = min(4, max(1, int(x.shape[1]) - 1))

    # Compatible mask: frozen Teacher SAE concept's active support (15%..40% of corpus)
    nz_mask = (tc > 0.05).float()
    nz_frac = float(nz_mask.mean().item())
    if 0.12 <= nz_frac <= 0.45:
        m_compat = nz_mask
    elif nz_frac > 0.45:
        thresh = float(torch.quantile(tc, 0.70).item())
        m_compat = (tc >= thresh).float()
    else:
        # Sparse SAE concept firing on <12% of docs: expand smoothly to top-25% in corpus
        # by ranking on teacher concept + smoothed nearest manifold neighborhood (dominant axis)
        tc_c = tc - tc.mean()
        tc_n = tc_c / torch.linalg.vector_norm(tc_c).clamp_min(1e-8)
        # Project tc onto quadratic+linear manifold features of coords[:, :n_ax] to form smooth basin
        xc = x[:, :n_ax]
        feats = torch.cat([xc, xc.pow(2) - 1.0, x[:, n_ax : n_ax + 1]], dim=1)
        fc = feats - feats.mean(dim=0, keepdim=True)
        fn = F.normalize(fc, p=2, dim=0, eps=1e-8)
        w_lin = fn.T @ tc_n
        basin = fn @ w_lin + 2.0 * tc
        thresh = float(torch.quantile(basin, 0.72).item())
        m_compat = (basin >= thresh).float()

    # Safety clamp ensuring strictly non-empty interior & exterior
    if float(m_compat.mean().item()) < 0.08 or float(m_compat.mean().item()) > 0.85:
        m_compat = (x[:, 0] > float(x[:, 0].median().item())).float()

    y_compat_in = (0.85 * f0 + 0.14).clamp(0.02, 0.98)
    y_compat = m_compat * y_compat_in + (1.0 - m_compat) * f0

    # Incompatible entangled cross-axis XOR/parity edit
    ax0 = x[:, 0]
    ax1 = x[:, min(1, n_ax - 1)]
    ax2 = x[:, min(2, n_ax - 1)]
    ax3 = x[:, min(3, n_ax - 1)]
    m_incompat = ((ax0 * ax1) > 0.0).float()
    if float(m_incompat.mean().item()) < 0.15 or float(m_incompat.mean().item()) > 0.85:
        m_incompat = (((ax0 - ax0.median()) * (ax1 - ax1.median())) > 0.0).float()
    parity_sgn = torch.where((ax2 * ax3) >= 0.0, torch.ones_like(f0), -torch.ones_like(f0))
    y_incompat_in = (f0 + 0.22 * parity_sgn).clamp(0.02, 0.98)
    y_incompat = m_incompat * y_incompat_in + (1.0 - m_incompat) * f0

    return {
        "compat_concept": (m_compat, y_compat),
        "incompat_xor": (m_incompat, y_incompat),
    }


def _finetune_single_condition(
    model: nn.Module,
    coords: torch.Tensor,
    base_field: torch.Tensor,
    mask: torch.Tensor,
    target_field: torch.Tensor,
    *,
    dataset: TeacherConceptDataset,
    scorer: Track1FieldScorer,
    target_concept_idx: int,
    model_kind: str,
    optimizer_kind: Literal["adam", "sgd"],
    edit_kind: str,
    steps: int,
    lr: float,
    grad_clip_norm: float = 5.0,
) -> ForgettingConditionResult:
    dev = next(model.parameters()).device
    x_dev = coords.detach().to(device=dev, dtype=torch.float32).clone()
    f0_dev = base_field.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1).clone()
    m_dev = mask.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1).clone()
    inv_m_dev = 1.0 - m_dev
    y_dev = target_field.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1).clone()
    m_denom = float(m_dev.sum().item())
    inv_denom = float(inv_m_dev.sum().item())

    with torch.no_grad():
        init_pred = model(x_dev).reshape(-1, 1)
        in_mse_init = float((((init_pred - y_dev) ** 2) * m_dev).sum().item() / max(1.0, m_denom))
        # Evaluate teacher-space embedding & unrelated-concept SAE activations before edit
        # strictly on held-out mask (~M) plus full-corpus SAE profile!
        z_before = F.normalize(scorer.score_fields(init_pred.squeeze(-1).unsqueeze(0)).z_mean[0].cpu(), dim=-1)
        sae_before = scorer.compute_sae_profile(init_pred.squeeze(-1).unsqueeze(0))[0].cpu()

    if optimizer_kind == "adam":
        opt: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr)

    # Track Proposition 6 Step-1 / Step-2 off-support weight awakening across ALL dense layers
    # (note: for d_out == 1, the output row W^(L) has 0 off-support zeros because every layer-(L-1)
    # unit feeds the single output; off-support zeros reside across layers 0 .. L-2 and awaken on
    # Step 1 & Step 2 via backpropagated active-path gradients!).
    track_prop6 = isinstance(model, LayerizedDAG) and model_kind == "dense_ufr_x"
    step1_awaken = 0.0
    step1_med_jump = 0.0
    step2_awaken = 0.0
    step1_grad_support = 0.0
    step2_grad_support = 0.0
    if track_prop6:
        assert isinstance(model, LayerizedDAG)
        w_init_all = [lyr.weight.detach().clone() for lyr in model.layers]
        off_masks_all = [~m.to(dev) for m in model.support_masks]

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = model(x_dev).reshape(-1, 1)
        loss = (((pred - y_dev) ** 2) * m_dev).sum() / max(1.0, m_denom)
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        opt.step()

        if track_prop6 and step in (0, 1):
            # .grad is still populated after opt.step(); same pooled off-support set.
            with torch.no_grad():
                gs = _off_support_grad_support_frac(model.layers, off_masks_all)
            if step == 0:
                step1_grad_support = gs
            else:
                step2_grad_support = gs
        if track_prop6 and step == 0:
            with torch.no_grad():
                dws = [
                    (lyr.weight.detach() - w0).abs()[off_m]
                    for lyr, w0, off_m in zip(model.layers, w_init_all, off_masks_all)
                    if bool(off_m.any().item())
                ]
                if dws:
                    cat_dw = torch.cat(dws, dim=0)
                    step1_awaken = float((cat_dw > 0.5 * lr).float().mean().item())
                    step1_med_jump = float(cat_dw.median().item())
        if track_prop6 and step == 1:
            with torch.no_grad():
                dws2 = [
                    (lyr.weight.detach() - w0).abs()[off_m]
                    for lyr, w0, off_m in zip(model.layers, w_init_all, off_masks_all)
                    if bool(off_m.any().item())
                ]
                if dws2:
                    cat_dw2 = torch.cat(dws2, dim=0)
                    step2_awaken = float((cat_dw2 > 0.5 * lr).float().mean().item())

    with torch.no_grad():
        after_pred = model(x_dev).reshape(-1, 1)
        in_mse_final = float((((after_pred - y_dev) ** 2) * m_dev).sum().item() / max(1.0, m_denom))
        # Measure held-out forgetting strictly against THIS model's own pre-edit field (init_pred)
        # so twin distillation residuals are never charged as forgetting at step 0!
        held_out_mse = float((((after_pred - init_pred) ** 2) * inv_m_dev).sum().item() / max(1.0, inv_denom))
        held_out_mse_vs_evolved = float(
            (((after_pred - f0_dev) ** 2) * inv_m_dev).sum().item() / max(1.0, inv_denom)
        )
        held_out_psnr = float(10.0 * math.log10(1.0 / max(held_out_mse, 1e-10)))

        # Held-out teacher cosine drift & unrelated-concept SAE drift (against init_pred)
        after_held_only = m_dev * init_pred + inv_m_dev * after_pred
        z_after = F.normalize(
            scorer.score_fields(after_held_only.squeeze(-1).unsqueeze(0)).z_mean[0].cpu(), dim=-1
        )
        cos_drift = float(1.0 - torch.dot(z_before, z_after).clamp(-1.0, 1.0).item())

        sae_after = scorer.compute_sae_profile(after_held_only.squeeze(-1).unsqueeze(0))[0].cpu()
        sae_diff = (sae_after - sae_before).abs()
        if int(sae_diff.numel()) > 1:
            unrel_mask = torch.ones_like(sae_diff, dtype=torch.bool)
            if 0 <= target_concept_idx < int(sae_diff.numel()):
                unrel_mask[target_concept_idx] = False
            unrel_sae_drift = float(sae_diff[unrel_mask].max().item())
        else:
            unrel_sae_drift = float(sae_diff.max().item())

    adapt_ratio = in_mse_final / max(in_mse_init, 1e-12)
    return ForgettingConditionResult(
        model_kind=model_kind,
        optimizer=optimizer_kind,
        edit_kind=edit_kind,
        num_parameters=sum(int(p.numel()) for p in model.parameters()),
        in_mask_mse_initial=in_mse_init,
        in_mask_mse_final=in_mse_final,
        in_mask_adaptation_ratio=float(adapt_ratio),
        held_out_mse=held_out_mse,
        held_out_psnr=held_out_psnr,
        teacher_cosine_drift=cos_drift,
        unrelated_sae_drift=unrel_sae_drift,
        step1_wL_awaken_frac=step1_awaken,
        step1_wL_median_jump=step1_med_jump,
        step2_wprev_awaken_frac=step2_awaken,
        held_out_mse_vs_evolved=held_out_mse_vs_evolved,
        step1_wL_grad_support_frac=step1_grad_support,
        step2_wprev_grad_support_frac=step2_grad_support,
    )


def run_ufr_x_forgetting_suite(
    genome: Genome,
    layerized_evolved: LayerizedDAG,
    dense_sgd_twin: LayerizedDAG,
    dense_relu_twin: ReLUDAG,
    dataset: TeacherConceptDataset,
    *,
    target_concept_idx: int,
    scorer: Track1FieldScorer | None = None,
    steps: int = 120,
    lr_adam: float = 5e-3,
    lr_sgd: float = 8e-2,
) -> ForgettingComparisonReport:
    """Run the full 4-way x 2-optimizer x 2-edit continual-edit double-dissociation suite."""
    sc_obj = scorer or Track1FieldScorer(dataset, device=layerized_evolved.device)
    with torch.no_grad():
        base_field = layerized_evolved(dataset.coords)[:, 0].detach().cpu()

    tc_field = dataset.concept_fields[:, target_concept_idx]
    edits = make_track1_edit_masks_and_targets(dataset.coords, base_field, tc_field)

    results: dict[str, ForgettingConditionResult] = {}
    for edit_kind, (mask, target_field) in edits.items():
        for opt_kind, lr in (("adam", lr_adam), ("sgd", lr_sgd)):
            model_builders: list[tuple[str, nn.Module]] = [
                (
                    "sparse_dag",
                    DifferentiableDAG(
                        genome,
                        output_mode=layerized_evolved.output_mode,
                        device=layerized_evolved.device,
                    ),
                ),
                ("dense_ufr_x", layerized_evolved.clone_model()),
                ("dense_sgd_twin", dense_sgd_twin.clone_model()),
                ("dense_relu_twin", dense_relu_twin.clone_model()),
            ]
            for m_kind, work_model in model_builders:
                res = _finetune_single_condition(
                    work_model,
                    dataset.coords,
                    base_field,
                    mask,
                    target_field,
                    dataset=dataset,
                    scorer=sc_obj,
                    target_concept_idx=target_concept_idx,
                    model_kind=m_kind,
                    optimizer_kind=opt_kind,
                    edit_kind=edit_kind,
                    steps=steps,
                    lr=lr,
                )
                results[f"{edit_kind}_{opt_kind}_{m_kind}"] = res

    return ForgettingComparisonReport(
        target_concept_idx=int(target_concept_idx),
        compat_mask_frac=float(edits["compat_concept"][0].mean().item()),
        incompat_mask_frac=float(edits["incompat_xor"][0].mean().item()),
        results=results,
    )


def _masked_edit_trajectory(
    model: nn.Module,
    coords: torch.Tensor,
    mask: torch.Tensor,
    target_field: torch.Tensor,
    *,
    optimizer_kind: Literal["adam", "sgd"],
    lr: float,
    record_steps: Sequence[int],
    grad_clip_norm: float = 5.0,
) -> list[dict[str, float]]:
    r"""Run one continual edit and record target adaptation and off-target interference along the way.

    The loss and update are those of :func:`_finetune_single_condition` (masked MSE, gradient
    clipping at ``grad_clip_norm``, constant learning rate). Because neither optimizer has a
    schedule, the state after $k$ steps of a long run equals the state of a run of $k$ steps, so one
    trajectory gives every step count in ``record_steps``. At each recorded step,
    $a = 1 - \mathrm{MSE}_{\text{mask}}(t)/\mathrm{MSE}_{\text{mask}}(0)$ and the interference is
    $\frac{1}{|\bar M|}\sum_{x \notin M} (f_t(x) - f_0(x))^2$ against the model's own pre-edit field.
    """
    dev = next(model.parameters()).device
    x_dev = coords.detach().to(device=dev, dtype=torch.float32)
    m_dev = mask.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1)
    inv_m = 1.0 - m_dev
    y_dev = target_field.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1)
    m_den = max(1.0, float(m_dev.sum().item()))
    inv_den = max(1.0, float(inv_m.sum().item()))
    rec = sorted({int(s) for s in record_steps if int(s) >= 1})
    with torch.no_grad():
        f0 = model(x_dev).reshape(-1, 1).detach().clone()
        mse0 = float((((f0 - y_dev) ** 2) * m_dev).sum().item() / m_den)
    opt: torch.optim.Optimizer = (
        torch.optim.Adam(model.parameters(), lr=float(lr))
        if optimizer_kind == "adam"
        else torch.optim.SGD(model.parameters(), lr=float(lr))
    )
    out: list[dict[str, float]] = []
    for step in range(1, (rec[-1] if rec else 0) + 1):
        opt.zero_grad(set_to_none=True)
        pred = model(x_dev).reshape(-1, 1)
        loss = (((pred - y_dev) ** 2) * m_dev).sum() / m_den
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        opt.step()
        if step in rec:
            with torch.no_grad():
                ft = model(x_dev).reshape(-1, 1)
                mse_t = float((((ft - y_dev) ** 2) * m_dev).sum().item() / m_den)
                interf = float((((ft - f0) ** 2) * inv_m).sum().item() / inv_den)
            out.append(
                {
                    "steps": int(step),
                    "in_mask_mse_initial": mse0,
                    "in_mask_mse": mse_t,
                    "adaptation": float(1.0 - mse_t / max(mse0, 1e-12)),
                    "interference": interf,
                }
            )
    return out


def run_track1_adaptation_sweep(
    genome: Genome,
    layerized_evolved: LayerizedDAG,
    dense_sgd_twin: LayerizedDAG,
    dense_relu_twin: ReLUDAG,
    dataset: TeacherConceptDataset,
    *,
    target_concept_idx: int,
    lrs_adam: Sequence[float],
    lrs_sgd: Sequence[float],
    step_grid: Sequence[int],
    edit_kinds: Sequence[str] = ("compat_concept",),
    grad_clip_norm: float = 5.0,
) -> dict[str, Any]:
    """Learning-rate by step-count sweep of the Track-1 continual edits for all four models.

    Every model (``sparse_dag``, ``dense_ufr_x``, ``dense_sgd_twin``, ``dense_relu_twin``) gets the
    same learning-rate grid per optimizer, so forgetting can be compared at matched target
    adaptation (``diagnostics.stage2_controls.matched_adaptation_comparison``) instead of at one
    learning rate. Edits are those of :func:`run_ufr_x_forgetting_suite`. Returns flat points with
    keys ``edit, optimizer, model_kind, lr, steps, adaptation, interference``.
    """
    with torch.no_grad():
        base_field = layerized_evolved(dataset.coords)[:, 0].detach().cpu()
    edits = make_track1_edit_masks_and_targets(
        dataset.coords, base_field, dataset.concept_fields[:, target_concept_idx]
    )
    points: list[dict[str, Any]] = []
    for edit_kind in edit_kinds:
        mask, target_field = edits[edit_kind]
        for opt_kind, lrs in (("adam", lrs_adam), ("sgd", lrs_sgd)):
            for lr in lrs:
                builders: list[tuple[str, nn.Module]] = [
                    (
                        "sparse_dag",
                        DifferentiableDAG(genome, output_mode=layerized_evolved.output_mode, device=layerized_evolved.device),
                    ),
                    ("dense_ufr_x", layerized_evolved.clone_model()),
                    ("dense_sgd_twin", dense_sgd_twin.clone_model()),
                    ("dense_relu_twin", dense_relu_twin.clone_model()),
                ]
                for m_kind, model in builders:
                    traj = _masked_edit_trajectory(
                        model,
                        dataset.coords,
                        mask,
                        target_field,
                        optimizer_kind=opt_kind,  # type: ignore[arg-type]
                        lr=float(lr),
                        record_steps=step_grid,
                        grad_clip_norm=grad_clip_norm,
                    )
                    for p in traj:
                        points.append({"edit": edit_kind, "optimizer": opt_kind, "model_kind": m_kind, "lr": float(lr), **p})
    return {
        "target_concept_idx": int(target_concept_idx),
        "lrs_adam": [float(x) for x in lrs_adam],
        "lrs_sgd": [float(x) for x in lrs_sgd],
        "step_grid": sorted({int(s) for s in step_grid}),
        "edit_kinds": list(edit_kinds),
        "points": points,
    }


# ---------------------------------------------------------------------------
# 4. Exact Paired Statistical Protocol over n Seeds (ddof=1, 2^n Sign-Flip, Paired t CI)
# ---------------------------------------------------------------------------


@dataclass
class PairedSeedStats:
    """Exact paired multi-seed summary following locked EFE_Picbreeder protocol."""

    n: int
    a_mean: float
    a_sd: float  # sample SD (ddof=1)
    b_mean: float
    b_sd: float  # sample SD (ddof=1)
    diff_mean: float  # mean(a - b)
    diff_sd: float  # sample SD of (a - b), ddof=1
    ratio_a_over_b: float  # exact raw-float mean(a) / mean(b)
    ratio_b_over_a: float  # exact raw-float mean(b) / mean(a)
    a_wins: int  # count where a beats b (according to higher_is_better)
    ties: int
    p_two_sided: float  # exact 2^n sign-flip permutation p-value
    p_one_sided: float
    ci95_diff_lo: float  # paired Student-t 95% CI on mean(a - b); NaN for n < 2
    ci95_diff_hi: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "a_mean": self.a_mean,
            "a_sd": self.a_sd,
            "b_mean": self.b_mean,
            "b_sd": self.b_sd,
            "diff_mean": self.diff_mean,
            "diff_sd": self.diff_sd,
            "ratio_a_over_b": self.ratio_a_over_b,
            "ratio_b_over_a": self.ratio_b_over_a,
            "a_wins": self.a_wins,
            "ties": self.ties,
            "p_two_sided": self.p_two_sided,
            "p_one_sided": self.p_one_sided,
            "ci95_diff_lo": self.ci95_diff_lo,
            "ci95_diff_hi": self.ci95_diff_hi,
        }


def _sample_mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return float(m), 0.0
    var = sum((x - m) ** 2 for x in vals) / (n - 1)  # mandatory ddof=1 across seeds!
    return float(m), float(math.sqrt(max(0.0, var)))


def paired_seed_stats(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_bootstrap: int = 10_000,
    max_exact_n: int = 16,
    n_mc_perms: int = 10_000,
    seed: int = 42,
) -> PairedSeedStats:
    r"""Compute exact ddof=1 SDs, raw-float ratios, k/n wins, sign-flip p, and a paired t CI.

    ``ci95_diff_lo``/``ci95_diff_hi`` are the paired Student-t interval
    $\bar d \pm t_{n-1, 0.975} s_d / \sqrt{n}$ on $d = a - b$
    (``efe_picbreeder.stats.paired_t_interval``), NaN for $n < 2$. ``n_bootstrap`` is
    accepted for backward compatibility and ignored; ``seed`` only seeds the Monte Carlo
    sign-flip fallback for $n >$ ``max_exact_n``.
    """
    a = [float(x) for x in vals_a]
    b = [float(x) for x in vals_b]
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Expected non-empty equal-length sequences, got {len(a)} vs {len(b)}.")
    n = len(a)
    has_non_finite = any((not math.isfinite(x)) or (not math.isfinite(y)) for x, y in zip(a, b))
    if has_non_finite:
        nan = float("nan")
        return PairedSeedStats(
            n=n,
            a_mean=nan,
            a_sd=nan,
            b_mean=nan,
            b_sd=nan,
            diff_mean=nan,
            diff_sd=nan,
            ratio_a_over_b=nan,
            ratio_b_over_a=nan,
            a_wins=0,
            ties=0,
            p_two_sided=nan,
            p_one_sided=nan,
            ci95_diff_lo=nan,
            ci95_diff_hi=nan,
        )

    diffs = [x - y for x, y in zip(a, b)]
    a_mean, a_sd = _sample_mean_sd(a)
    b_mean, b_sd = _sample_mean_sd(b)
    d_mean, d_sd = _sample_mean_sd(diffs)

    # Wins according to direction
    eps = 1e-12
    if higher_is_better:
        a_wins = sum(1 for d in diffs if d > eps)
        ties = sum(1 for d in diffs if abs(d) <= eps)
    else:
        a_wins = sum(1 for d in diffs if d < -eps)
        ties = sum(1 for d in diffs if abs(d) <= eps)

    # Exact 2^n sign-flip permutation test for n <= max_exact_n; deterministic Monte Carlo fallback
    obs_abs = abs(d_mean)
    obs_dir = d_mean if higher_is_better else -d_mean
    d_t = torch.tensor(diffs, dtype=torch.float64)
    if n <= int(max_exact_n):
        p_two, _p_gt, _p_lt = sign_flip_pvalues(diffs)
        p_one = _p_gt if higher_is_better else _p_lt
    else:
        gen_mc = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        mc_n = max(1, int(n_mc_perms))
        signs_mc = torch.randint(0, 2, (mc_n, n), generator=gen_mc).double() * 2.0 - 1.0
        perm_means = (signs_mc * d_t.unsqueeze(0)).mean(dim=1)
        perm_dirs = perm_means if higher_is_better else -perm_means
        p_two = float(((perm_means.abs() >= obs_abs - 1e-15).sum().item() + 1) / (mc_n + 1))
        p_one = float(((perm_dirs >= obs_dir - 1e-15).sum().item() + 1) / (mc_n + 1))

    # Paired Student-t 95% CI on mean(a - b); (nan, nan) for n < 2. The percentile bootstrap
    # previously used here undercovers at n = 5 (excludes zero in ~16% of null samples).
    ci_lo, ci_hi = paired_t_interval(diffs, confidence=0.95)

    def _safe_ratio(num: float, den: float) -> float:
        if abs(den) <= 1e-15:
            if abs(num) <= 1e-15:
                return 1.0
            return float("inf") if num > 0.0 else float("-inf")
        return float(num / den)

    ratio_ab = _safe_ratio(a_mean, b_mean)
    ratio_ba = _safe_ratio(b_mean, a_mean)

    return PairedSeedStats(
        n=n,
        a_mean=a_mean,
        a_sd=a_sd,
        b_mean=b_mean,
        b_sd=b_sd,
        diff_mean=d_mean,
        diff_sd=d_sd,
        ratio_a_over_b=ratio_ab,
        ratio_b_over_a=ratio_ba,
        a_wins=a_wins,
        ties=ties,
        p_two_sided=p_two,
        p_one_sided=p_one,
        ci95_diff_lo=ci_lo,
        ci95_diff_hi=ci_hi,
    )
