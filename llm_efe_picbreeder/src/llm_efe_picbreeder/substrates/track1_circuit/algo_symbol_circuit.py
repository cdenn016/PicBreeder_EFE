"""Controlled Modular Algorithmic & Boolean-Arithmetic Symbol-Circuit Companion.

Provides a compact, corpus-independent weight-space UFR verification domain
(connecting directly to the grokking 'Clock vs. Pizza' literature, Nanda 2023 &
Zhong 2023, per ``00_MASTER_RESEARCH_PLAN.md`` §2.2 & §5.2):

- Domain: ``Z_p x Z_p`` (``p = 17``, ``N = 289`` grid points) embedded onto the
  exact algebraic torus ``(cos(2pi a/p), sin(2pi a/p), cos(2pi b/p), sin(2pi b/p),
  cos(2pi(a-b)/p), 1.0) in R^{289 x 6}``.
- Exact Algebraic Symmetry Group ``G_algo``:
  1. Commutative input swap ``(a, b) -> (b, a)``;
  2. Modular negation ``(a, b) -> (-a mod p, -b mod p)``;
  3. Simultaneous swap + negation ``(a, b) -> (-b mod p, -a mod p)``.
- Concept Bank (``M = 16``): Commutative modular-sum harmonics ``cos(2pi k(a+b)/p)``,
  modular-difference harmonics ``cos(2pi k(a-b)/p)``, single-axis periodic concepts
  ``cos(2pi k a/p)``, ``cos(2pi k b/p)``, and Boolean threshold/parity gates, calibrated
  into ``[0, 1)`` identically to Teacher SAE concept fields so the EXACT same
  ``Track1FieldScorer``, ``LayerizedDAG``, and ``ufr_suite`` apply with zero custom
  exceptions!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TeacherConceptDataset,
    _build_neg_control_fields,
    _make_disjoint_splits,
)


@dataclass
class AlgoSymmetryPermutations:
    """Exact index permutations on ``Z_p x Z_p`` for the algebraic group ``G_algo``."""

    modulus: int
    swap_perm: torch.Tensor  # (a, b) -> (b, a)
    neg_perm: torch.Tensor  # (a, b) -> (-a mod p, -b mod p)
    swap_neg_perm: torch.Tensor  # (a, b) -> (-b mod p, -a mod p)

    def as_list(self) -> list[torch.Tensor]:
        return [self.swap_perm, self.neg_perm, self.swap_neg_perm]


def build_algo_symbol_dataset(
    modulus: int = 17,
    d_epi: int = 24,
    seed: int = 42,
) -> tuple[TeacherConceptDataset, AlgoSymmetryPermutations]:
    """Build the controlled ``Z_p x Z_p`` modular-arithmetic & Boolean concept dataset."""
    p = int(modulus)
    if p < 5:
        raise ValueError(f"modulus must be >= 5, got {p}")
    n_pts = p * p

    aa = torch.arange(p, dtype=torch.long).repeat_interleave(p)  # (p*p,)
    bb = torch.arange(p, dtype=torch.long).repeat(p)  # (p*p,)
    ang_a = (2.0 * math.pi / p) * aa.float()
    ang_b = (2.0 * math.pi / p) * bb.float()
    ang_diff = (2.0 * math.pi / p) * ((aa - bb) % p).float()

    # Exact 6D torus coordinates matching r=6 Track-1 input contract
    coords = torch.stack(
        [
            torch.cos(ang_a),
            torch.sin(ang_a),
            torch.cos(ang_b),
            torch.sin(ang_b),
            torch.cos(ang_diff),
            torch.ones(n_pts, dtype=torch.float32),
        ],
        dim=1,
    )  # (N, 6)

    # Exact index permutations for G_algo
    swap_perm = bb * p + aa
    neg_a = (-aa) % p
    neg_b = (-bb) % p
    neg_perm = neg_a * p + neg_b
    swap_neg_perm = neg_b * p + neg_a
    sym_perms = AlgoSymmetryPermutations(
        modulus=p,
        swap_perm=swap_perm,
        neg_perm=neg_perm,
        swap_neg_perm=swap_neg_perm,
    )

    # M = 16 exact G_algo-invariant algebraic & Boolean-arithmetic concept fields in [0, 1)
    # Every concept is invariant (even or odd) under swap (a,b)->(b,a) AND negation (a,b)->(-a,-b)
    raw_specs: list[tuple[str, torch.Tensor]] = []
    for k in (1, 2, 3, 4):
        ang_sum_k = (2.0 * math.pi * k / p) * ((aa + bb) % p).float()
        ang_dif_k = (2.0 * math.pi * k / p) * ((aa - bb) % p).float()
        raw_specs.append((f"mod_sum_cos_k{k}", F.relu(torch.cos(ang_sum_k) - 0.15)))
        raw_specs.append((f"mod_diff_cos_k{k}", F.relu(torch.cos(ang_dif_k) - 0.15)))

    for k in (1, 2):
        raw_specs.append((f"sym_add_cos_k{k}", F.relu(0.5 * (torch.cos(k * ang_a) + torch.cos(k * ang_b)) - 0.15)))
        raw_specs.append((f"sym_mul_cos_k{k}", F.relu(torch.cos(k * ang_a) * torch.cos(k * ang_b) - 0.15)))

    # Commutative Boolean / threshold algebraic relations (all exact G_algo invariants!)
    raw_specs.append(("bool_quad_pos", ((torch.cos(ang_a) > 0.2) & (torch.cos(ang_b) > 0.2)).float()))
    raw_specs.append(("bool_quad_neg", ((torch.cos(ang_a) < -0.2) & (torch.cos(ang_b) < -0.2)).float()))
    raw_specs.append(("bool_diag_band", (torch.cos(ang_diff) > 0.55).float()))
    raw_specs.append(("bool_antidiag_band", (torch.cos(ang_a + ang_b) > 0.55).float()))

    fields: list[torch.Tensor] = []
    labels: list[str] = []
    for lbl, act in raw_specs:
        pos = act[act > 0]
        scale = float(torch.quantile(pos, 0.75).item()) if int(pos.numel()) >= 4 else 1.0
        fields.append(torch.tanh(act / max(1e-4, scale)))
        labels.append(lbl)

    concept_fields = torch.stack(fields, dim=1)  # (N, 16)
    neg_fields = _build_neg_control_fields(concept_fields, None, num_random_controls=6, seed=seed)

    # Orthonormal functional basis spanning algebraic concept + torus subspace
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    basis_src = torch.cat([concept_fields, coords[:, :5], torch.randn((n_pts, d_epi), generator=gen)], dim=1)
    bc = basis_src - basis_src.mean(dim=0, keepdim=True)
    u_svd, _, _ = torch.linalg.svd(bc.double(), full_matrices=False)
    eff_d = min(int(d_epi), int(u_svd.shape[1]))
    func_basis = u_svd[:, :eff_d].float().contiguous()

    split_0, split_1 = _make_disjoint_splits(n_pts, seed=seed)
    dataset = TeacherConceptDataset(
        teacher_name=f"algo_mod_p{p}",
        model_id=f"algorithmic/z{p}_torus",
        sae_id="algorithmic/exact_harmonic_bank_16",
        corpus_source=f"exact_Z{p}_x_Z{p}_torus",
        coords=coords,
        concept_fields=concept_fields,
        neg_fields=neg_fields,
        concept_labels=labels,
        concept_sae_indices=torch.arange(len(labels), dtype=torch.long),
        func_basis=func_basis,
        split_indices=(split_0, split_1),
        symmetry_flip_axes=(1, 3),  # sin(a), sin(b) flip sign under modular negation
        metadata={"modulus": p, "n_docs": n_pts, "m_concepts": len(labels), "d_epi": eff_d},
    )
    return dataset, sym_perms
