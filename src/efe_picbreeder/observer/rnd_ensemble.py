"""Anchored Heteroscedastic RND Ensemble Observer (Neural Ablation Variant).

Implements Option B from RESEARCH_NOTES.md & ARCHITECTURE.md:
- Fixed frozen random target network f*: R^d -> R^m.
- K independent ensemble members with frozen randomized prior functions p_k(z)
  and trainable heteroscedastic predictors f_{theta_k}(z):
      mu_k(z) = delta_mu_k(z) + alpha_prior * p_k(z)
      sigma^2_k(z) in [sigma^2_min, sigma^2_max] = [1e-2, 10.0]
- Moment-matched Gaussian BALD upper bound (avoids log(K) MC saturation):
      I_t^UB(o_i; theta) = 0.5 * sum_{j=1}^m [
          log(sigma^2_{epi,j}(z_i) + sigma^2_{alea,j}(z_i))
          - (1/K) * sum_{k=1}^K log(sigma^2_{k,j}(z_i))
      ]
  where sigma^2_{epi,j} uses population variance (unbiased=False) per the Law of
  Total Variance.
- Online updates minimize anchored beta-NLL (beta_nll = 0.5, per-dimension
  stop-gradient) with configurable 50/50 stratified archive replay (`use_replay`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn as nn

from efe_picbreeder.observer.base import BaseObserver, ObserverScores
from efe_picbreeder.observer.replay import StratifiedReplayBuffer

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


class _ScaleInput(nn.Module):
    """Constant coordinate rescaling so unit-sphere inputs have O(1) per-dim variance."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def _make_frozen_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    gen: torch.Generator,
) -> nn.Sequential:
    scale_in = _ScaleInput(math.sqrt(max(1, int(in_dim))))
    l1 = nn.Linear(in_dim, hidden_dim)
    l2 = nn.Linear(hidden_dim, out_dim)
    # Match row norm across in_dim vs hidden_dim so unit-sphere inputs yield O(1) output variance
    l1_gain = math.sqrt(2.0 * max(1.0, float(hidden_dim) / float(max(1, in_dim))))
    l2_gain = math.sqrt(max(1.0, float(out_dim) / float(max(1, hidden_dim))))
    with torch.no_grad():
        nn.init.orthogonal_(l1.weight, gain=l1_gain, generator=gen)
        nn.init.zeros_(l1.bias)
        nn.init.orthogonal_(l2.weight, gain=l2_gain, generator=gen)
        nn.init.zeros_(l2.bias)
    net = nn.Sequential(scale_in, l1, nn.GELU(), l2)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class _HeteroscedasticMember(nn.Module):
    """Single ensemble member with frozen randomized prior + anchored weights."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        alpha_prior: float,
        log_var_min: float,
        log_var_max: float,
        gen: torch.Generator,
        init_log_var: float = math.log(0.05),
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.alpha_prior = float(alpha_prior)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

        self.prior = _make_frozen_mlp(in_dim, hidden_dim, out_dim, gen)

        scale_in = _ScaleInput(math.sqrt(max(1, int(in_dim))))
        l1 = nn.Linear(in_dim, hidden_dim)
        l2 = nn.Linear(hidden_dim, hidden_dim)
        head = nn.Linear(hidden_dim, 2 * out_dim)
        l1_gain = math.sqrt(2.0 * max(1.0, float(hidden_dim) / float(max(1, in_dim))))
        with torch.no_grad():
            nn.init.orthogonal_(l1.weight, gain=l1_gain, generator=gen)
            nn.init.zeros_(l1.bias)
            nn.init.orthogonal_(l2.weight, gain=math.sqrt(2.0), generator=gen)
            nn.init.zeros_(l2.bias)
            nn.init.orthogonal_(head.weight, gain=0.1, generator=gen)
            nn.init.zeros_(head.bias)
            # Initialize smooth sigmoid log-variance bias to match init_log_var
            span = self.log_var_max - self.log_var_min
            if span > 1e-8:
                p_init = (float(init_log_var) - self.log_var_min) / span
                p_init = max(1e-4, min(1.0 - 1e-4, p_init))
                raw_init = math.log(p_init / (1.0 - p_init))
            else:
                raw_init = 0.0
            head.bias[out_dim:].fill_(raw_init)

        self.net = nn.Sequential(scale_in, l1, nn.GELU(), l2, nn.GELU(), head)

        # Store frozen anchor snapshot theta_{k,0}
        self._anchor_names: list[str] = []
        for idx, p in enumerate(self.net.parameters()):
            buf_name = f"anchor_{idx}"
            self.register_buffer(buf_name, p.detach().clone())
            self._anchor_names.append(buf_name)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(z)
        delta_mu, raw_log_var = out.split(self.out_dim, dim=-1)
        with torch.no_grad():
            prior_mu = self.prior(z)
        mu = delta_mu + self.alpha_prior * prior_mu
        # Smooth bounded log-variance avoids zero-gradient dead zones of hard clamp()
        log_var = self.log_var_min + (self.log_var_max - self.log_var_min) * torch.sigmoid(
            raw_log_var
        )
        return mu, log_var

    def anchor_penalty(self) -> torch.Tensor:
        penalty = torch.zeros((), device=next(self.net.parameters()).device)
        for p, buf_name in zip(self.net.parameters(), self._anchor_names):
            anchor = getattr(self, buf_name)
            penalty = penalty + ((p - anchor) ** 2).sum()
        return penalty


class RndEnsembleObserver(BaseObserver):
    """Anchored Heteroscedastic RND Ensemble with optional Stratified Replay."""

    def __init__(
        self,
        embed_dim: int = 384,
        hidden_dim: int = 256,
        out_dim: int = 64,
        ensemble_size: int = 5,
        alpha_prior: float = 1.0,
        beta_nll: float = 0.5,
        lambda_anc: float = 1e-4,
        sigma_min_sq: float = 1e-2,
        sigma_max_sq: float = 10.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 0.0,
        lr: float = 1e-3,
        update_steps: int = 15,
        batch_size: int = 32,
        use_replay: bool = True,
        max_archive_size: int = 10_000,
        new_fraction: float = 0.5,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        if ensemble_size < 2:
            raise ValueError(f"ensemble_size must be >= 2, got {ensemble_size}")
        if sigma0_sq <= 0.0:
            raise ValueError(f"sigma0_sq must be positive, got {sigma0_sq}")
        if sigma_min_sq <= 0.0 or sigma_max_sq < sigma_min_sq:
            raise ValueError(
                f"Expected 0 < sigma_min_sq <= sigma_max_sq, got ({sigma_min_sq}, {sigma_max_sq})"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.ensemble_size = int(ensemble_size)
        self.alpha_prior = float(alpha_prior)
        self.beta_nll = float(beta_nll)
        self.lambda_anc = float(lambda_anc)
        self.sigma_min_sq = float(sigma_min_sq)
        self.sigma_max_sq = float(sigma_max_sq)
        self.sigma0_sq = float(sigma0_sq)
        self.log_var_min = math.log(self.sigma_min_sq)
        self.log_var_max = math.log(self.sigma_max_sq)
        self.alpha_jit = float(alpha_jit)
        self.lr = float(lr)
        self.update_steps = int(update_steps)
        self.batch_size = int(batch_size)
        self.use_replay = bool(use_replay)
        self.new_fraction = float(new_fraction)
        self.seed = int(seed)
        self.device = torch.device(device)

        gen = torch.Generator().manual_seed(self.seed)
        self._sample_gen = torch.Generator().manual_seed(self.seed + 1337)

        self.target_net = _make_frozen_mlp(
            self.embed_dim, self.hidden_dim, self.out_dim, gen
        ).to(self.device)

        init_log_var = math.log(self.sigma0_sq)
        self.members = nn.ModuleList(
            [
                _HeteroscedasticMember(
                    in_dim=self.embed_dim,
                    hidden_dim=self.hidden_dim,
                    out_dim=self.out_dim,
                    alpha_prior=self.alpha_prior,
                    log_var_min=self.log_var_min,
                    log_var_max=self.log_var_max,
                    gen=gen,
                    init_log_var=init_log_var,
                )
                for _ in range(self.ensemble_size)
            ]
        ).to(self.device)

        self.optimizers = [
            torch.optim.Adam(m.net.parameters(), lr=self.lr)
            for m in self.members
        ]

        self.replay = StratifiedReplayBuffer(
            max_size=max_archive_size,
            seed=self.seed + 7,
        )
        self.num_updates: int = 0

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Compute moment-matched Gaussian BALD upper bound I_t^UB(o_i; theta)."""
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype
        z_raw = batch.embeddings.to(device=self.device, dtype=torch.float32)
        valid_mask = torch.isfinite(z_raw).all(dim=-1)
        z = torch.where(valid_mask.unsqueeze(-1), z_raw, torch.zeros_like(z_raw))

        jv_clean: torch.Tensor | None = None
        if self.alpha_jit > 0.0 and batch.jitter_var is not None:
            jv_raw = batch.jitter_var.to(device=self.device, dtype=torch.float32)
            valid_jv = torch.isfinite(jv_raw)
            valid_mask = valid_mask & valid_jv
            jv_clean = torch.where(valid_jv, jv_raw, torch.ones_like(jv_raw)).clamp_min(0.0)

        means_list: list[torch.Tensor] = []
        vars_list: list[torch.Tensor] = []
        for member in self.members:
            member.eval()
            mu_k, log_var_k = member(z)
            means_list.append(mu_k)
            vars_list.append(torch.exp(log_var_k))

        means = torch.stack(means_list, dim=0)  # (K, B, m)
        variances = torch.stack(vars_list, dim=0)  # (K, B, m)

        if jv_clean is not None:
            # With sqrt(in_dim) input scaling, per-output-dim jitter variance matches
            # empirical jv = mean_v ||z_v - z_bar||_2^2 in O(1) units without double-counting.
            variances = variances + self.alpha_jit * jv_clean.view(1, -1, 1)

        # Law of Total Variance requires population variance (unbiased=False, 1/K)
        epi_var = means.var(dim=0, unbiased=False)  # (B, m)
        alea_var = variances.mean(dim=0)            # (B, m)
        mean_log_var = torch.log(variances.clamp_min(1e-12)).mean(dim=0)  # (B, m)

        # Moment-matched BALD upper bound:
        # 0.5 * sum_j [ log(sigma^2_{epi,j} + sigma^2_{alea,j}) - (1/K) sum_k log(sigma^2_{k,j}) ]
        bald_per_dim = 0.5 * (torch.log((epi_var + alea_var).clamp_min(1e-12)) - mean_log_var)
        bald = bald_per_dim.sum(dim=-1).clamp_min(0.0)  # (B,)
        epi_mean = epi_var.mean(dim=-1)
        alea_mean = alea_var.mean(dim=-1)

        if not bool(valid_mask.all().item()):
            bald = torch.where(valid_mask, bald, torch.full_like(bald, float("-inf")))
            epi_mean = torch.where(valid_mask, epi_mean, torch.zeros_like(epi_mean))
            alea_mean = torch.where(
                valid_mask, alea_mean, torch.full_like(alea_mean, self.sigma_max_sq)
            )

        return ObserverScores(
            score=bald.to(device=out_device, dtype=out_dtype),
            epistemic=epi_mean.to(device=out_device, dtype=out_dtype),
            aleatoric=alea_mean.to(device=out_device, dtype=out_dtype),
        )

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Run online anchored beta-NLL updates with optional 50/50 stratified replay."""
        selected, gen_idx = self._resolve_update_args(batch, selected_indices, generation)
        if selected.embeddings.shape[0] == 0:
            return {"ensemble_loss": 0.0, "replay_size": float(len(self.replay))}

        raw_z = selected.embeddings.detach()
        raw_views = (
            selected.view_embeddings.detach()
            if selected.view_embeddings is not None
            else None
        )

        # VC-05: Filter non-finite inputs before training and before replay.add()
        valid_mask = torch.isfinite(raw_z).all(dim=-1)
        if raw_views is not None:
            valid_mask = valid_mask & torch.isfinite(raw_views).reshape(raw_views.shape[0], -1).all(dim=-1)
        if not bool(valid_mask.all().item()):
            new_z = raw_z[valid_mask]
            new_views = raw_views[valid_mask] if raw_views is not None else None
        else:
            new_z = raw_z
            new_views = raw_views

        if new_z.shape[0] == 0:
            return {"ensemble_loss": 0.0, "replay_size": float(len(self.replay))}

        # VC-02: Avoid double-counting spatial jitter between update() and score().
        # When alpha_jit > 0, explicit empirical jitter variance is added in score(),
        # so members train cleanly against base/mean embeddings f*(z_bar).
        # When alpha_jit == 0, members learn heteroscedastic view noise from random views.
        use_view_targets = (self.alpha_jit <= 0.0) and (new_views is not None)

        # VC-18: Pre-stage new winners once outside the update_steps loop to eliminate
        # redundant per-step GPU->CPU->GPU transfers.
        can_sample_on_device = (not self.use_replay) or (len(self.replay) == 0)
        if can_sample_on_device:
            new_z_dev = new_z.to(device=self.device, dtype=torch.float32)
            new_views_dev = (
                new_views.to(device=self.device, dtype=torch.float32)
                if (use_view_targets and new_views is not None)
                else None
            )
            new_z_cpu = None
            new_views_cpu = None
        else:
            new_z_dev = None
            new_views_dev = None
            new_z_cpu = new_z.to(device="cpu", dtype=torch.float32)
            new_views_cpu = (
                new_views.to(device="cpu", dtype=torch.float32)
                if (use_view_targets and new_views is not None)
                else None
            )

        total_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
        valid_member_steps = 0
        for member in self.members:
            member.train()

        for _ in range(self.update_steps):
            if can_sample_on_device:
                assert new_z_dev is not None
                idx_new = torch.randint(
                    0, new_z_dev.shape[0], (self.batch_size,), generator=self._sample_gen
                ).to(self.device)
                mb_z = new_z_dev.index_select(0, idx_new)
                mb_views = (
                    new_views_dev.index_select(0, idx_new)
                    if new_views_dev is not None
                    else None
                )
            else:
                assert new_z_cpu is not None
                mb_z, mb_views = self.replay.sample_stratified(
                    new_embeddings=new_z_cpu,
                    new_view_embeddings=new_views_cpu,
                    batch_size=self.batch_size,
                    new_fraction=self.new_fraction,
                    device=self.device,
                )
                mb_z = mb_z.to(device=self.device, dtype=torch.float32)

            # Construct RND target y = f*(target_in)
            with torch.no_grad():
                if use_view_targets and mb_views is not None:
                    mb_views_f = mb_views.to(device=self.device, dtype=torch.float32)
                    num_views = mb_views_f.shape[1]
                    v_idx = torch.randint(
                        0, num_views, (mb_views_f.shape[0],), generator=self._sample_gen
                    ).to(self.device)
                    target_in = mb_views_f[
                        torch.arange(mb_views_f.shape[0], device=self.device), v_idx
                    ]
                else:
                    target_in = mb_z
                y_target = self.target_net(target_in)  # (B_mb, m)

            # Compute per-member losses and guard optimizer.step() on finiteness (VC-05, VC-18)
            losses: list[torch.Tensor] = []
            for member in self.members:
                mu, log_var = member(mb_z)
                var = torch.exp(log_var)

                # Per-dimension stop-gradient beta-NLL (Seitzer et al., 2022)
                weight = var.detach().pow(self.beta_nll)
                nll_per_dim = 0.5 * weight * (
                    ((y_target - mu) ** 2) / var + log_var
                )
                loss = nll_per_dim.sum(dim=-1).mean()
                if self.lambda_anc > 0.0:
                    loss = loss + self.lambda_anc * member.anchor_penalty()
                losses.append(loss)

            loss_stack = torch.stack(losses)
            if bool(torch.isfinite(loss_stack).all().item()):
                for member, opt, loss in zip(self.members, self.optimizers, losses):
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(member.net.parameters(), max_norm=10.0)
                    opt.step()
                total_loss_t = total_loss_t + loss_stack.detach().sum()
                valid_member_steps += self.ensemble_size
            else:
                for member, opt, loss in zip(self.members, self.optimizers, losses):
                    if bool(torch.isfinite(loss).item()):
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(member.net.parameters(), max_norm=10.0)
                        opt.step()
                        total_loss_t = total_loss_t + loss.detach()
                        valid_member_steps += 1

        if self.use_replay:
            self.replay.add(
                new_z,
                view_embeddings=new_views if use_view_targets else None,
                generation=gen_idx,
            )

        self.num_updates += 1
        mean_loss = (
            float(total_loss_t.item()) / float(valid_member_steps)
            if valid_member_steps > 0
            else 0.0
        )
        return {
            "ensemble_loss": mean_loss,
            "replay_size": float(len(self.replay)),
            "ensemble_num_updates": float(self.num_updates),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_net": self.target_net.state_dict(),
            "members": self.members.state_dict(),
            "optimizers": [opt.state_dict() for opt in self.optimizers],
            "replay": self.replay.state_dict(),
            "num_updates": self.num_updates,
            "sample_gen_state": self._sample_gen.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.target_net.load_state_dict(state["target_net"])
        self.members.load_state_dict(state["members"])
        for opt, opt_state in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(opt_state)
        self.replay.load_state_dict(state["replay"])
        self.num_updates = int(state["num_updates"])
        self._sample_gen.set_state(
            state["sample_gen_state"].to(device="cpu", dtype=torch.uint8)
        )
