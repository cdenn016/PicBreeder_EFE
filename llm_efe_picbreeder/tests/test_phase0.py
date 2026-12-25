"""Comprehensive Phase 0 unit tests for ``llm_efe_picbreeder``."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
)

from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    fit_diffmean_probes,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_ngram_repetition,
    compute_r_nat,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import (
    LLMTeacherSAEEncoder,
    trimmed_top_q_pool,
)
from llm_efe_picbreeder.teacher.pure_sae import (
    PureTorchSAE,
    load_gemma_scope2_sae,
    load_jbloom_gpt2_sae,
)
from llm_efe_picbreeder.teacher.whitening import (
    FrozenWhiteningProjection,
    compute_isoscore,
    compute_isotropy_diagnostics,
)


# ---------------------------------------------------------------------------
# 1. PureTorchSAE tests
# ---------------------------------------------------------------------------


def test_pure_sae_guards_and_apply_b_dec_distinction() -> None:
    torch.manual_seed(0)
    d_model, d_sae = 16, 64
    W_enc = torch.randn(d_model, d_sae)
    W_dec = F.normalize(torch.randn(d_sae, d_model), dim=-1)
    b_enc = torch.randn(d_sae) * 0.1
    b_dec = torch.randn(d_model) * 2.0
    thr = torch.full((d_sae,), 0.25)

    # Missing explicit apply_b_dec_to_input must fail
    with pytest.raises(TypeError):
        PureTorchSAE(W_enc, b_enc, b_dec, kind="relu")  # type: ignore[call-arg]

    # Non-bool apply_b_dec_to_input must fail
    with pytest.raises(TypeError):
        PureTorchSAE(W_enc, b_enc, b_dec, kind="relu", apply_b_dec_to_input=1)  # type: ignore[arg-type]

    # Transposed W_enc [d_sae, d_model] must raise orientation ValueError
    with pytest.raises(ValueError, match="Orientation mismatch"):
        PureTorchSAE(W_enc.T, b_enc, b_dec, kind="relu", apply_b_dec_to_input=False)

    # JumpReLU requires threshold
    with pytest.raises(ValueError, match="threshold"):
        PureTorchSAE(W_enc, b_enc, b_dec, kind="jumprelu", apply_b_dec_to_input=False)

    sae_true = PureTorchSAE(
        W_enc, b_enc, b_dec, W_dec=W_dec, threshold=thr, kind="jumprelu", apply_b_dec_to_input=True
    )
    sae_false = PureTorchSAE(
        W_enc, b_enc, b_dec, W_dec=W_dec, threshold=thr, kind="jumprelu", apply_b_dec_to_input=False
    )
    x = torch.randn(8, 5, d_model)
    a_true = sae_true.encode(x)
    a_false = sae_false.encode(x)
    assert float((a_true - a_false).abs().max().item()) > 0.5


def test_pure_sae_column_slice_parity_and_kinds() -> None:
    torch.manual_seed(7)
    d_model, d_sae = 32, 128
    W_enc = torch.randn(d_model, d_sae) * 0.3
    W_dec = F.normalize(torch.randn(d_sae, d_model), dim=-1)
    b_enc = torch.randn(d_sae) * 0.1
    b_dec = torch.randn(d_model) * 0.5
    thr = torch.rand(d_sae) * 0.4 + 0.05
    x = torch.randn(4, 10, d_model)
    idx = torch.tensor([0, 7, 15, 31, 64, 127], dtype=torch.long)

    for kind in ("jumprelu", "relu"):
        for apply_b_dec in (True, False):
            for center_mean in (False, True):
                sae = PureTorchSAE(
                    W_enc,
                    b_enc,
                    b_dec,
                    W_dec=W_dec,
                    threshold=thr if kind == "jumprelu" else None,
                    kind=kind,
                    apply_b_dec_to_input=apply_b_dec,
                    center_input_mean=center_mean,
                )
                full_acts = sae.encode(x)
                sliced_acts = sae.encode_concepts(x, idx)
                max_diff = float((full_acts[..., idx] - sliced_acts).abs().max().item())
                assert max_diff < 1e-5, (
                    f"Slice parity failed for {kind}, apply_b_dec={apply_b_dec}, "
                    f"center_mean={center_mean}: {max_diff}"
                )

    # TopK check
    sae_topk = PureTorchSAE(
        W_enc, b_enc, b_dec, W_dec=W_dec, kind="topk", k=8, apply_b_dec_to_input=False
    )
    with pytest.raises(ValueError, match="TopK"):
        sae_topk.encode(x, concept_idx=idx)
    topk_full = sae_topk.encode(x)
    assert int((topk_full > 0).sum(dim=-1).max().item()) <= 8
    topk_sub = sae_topk.encode_concepts(x, idx)
    assert float((topk_full[..., idx] - topk_sub).abs().max().item()) < 1e-6

    # Dark-matter ratio: exact 0 when reconstruction is identity
    eye = torch.eye(d_model)
    sae_id = PureTorchSAE(
        eye,
        torch.zeros(d_model),
        torch.zeros(d_model),
        W_dec=eye,
        kind="relu",
        apply_b_dec_to_input=False,
    )
    pos_x = torch.rand(6, d_model) + 0.1
    dm_zero = sae_id.dark_matter_ratio(pos_x)
    assert float(dm_zero.max().item()) < 1e-6
    neg_x = -pos_x  # ReLU zeroes all -> 100% dark matter
    dm_one = sae_id.dark_matter_ratio(neg_x)
    assert float((dm_one - 1.0).abs().max().item()) < 1e-6


@pytest.mark.slow
def test_real_cached_sae_loaders_jbloom_and_gs2() -> None:
    jb = load_jbloom_gpt2_sae(layer=8, local_files_only=True)
    assert jb.d_model == 768 and jb.d_sae == 24576
    assert jb.kind == "relu"
    assert jb.apply_b_dec_to_input is True
    assert jb.center_input_mean is True

    gs2 = load_gemma_scope2_sae(
        repo_id="google/gemma-scope-2-1b-pt",
        layer=17,
        width="16k",
        l0="medium",
        local_files_only=True,
    )
    assert gs2.d_model == 1152 and gs2.d_sae == 16384
    assert gs2.kind == "jumprelu"
    assert gs2.apply_b_dec_to_input is False
    assert gs2.center_input_mean is False
    torch.manual_seed(42)
    x = torch.randn(2, 4, 1152)
    idx = torch.arange(64)
    diff = float((gs2.encode(x)[..., idx] - gs2.encode_concepts(x, idx)).abs().max().item())
    assert diff < 1e-5


# ---------------------------------------------------------------------------
# 2. FrozenWhiteningProjection & Online-Whitening Counterexample
# ---------------------------------------------------------------------------


def _make_anisotropic_corpus(n: int = 600, d: int = 192, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    mu0 = torch.randn(d, generator=g, dtype=torch.float64)
    mu0 = mu0 / mu0.norm() * 25.0  # narrow cone centroid
    # 3 massive rogue dims
    rogue_dirs = torch.linalg.qr(torch.randn(d, 3, generator=g, dtype=torch.float64)).Q
    rogue_coeffs = torch.randn(n, 3, generator=g, dtype=torch.float64) * torch.tensor([14.0, 10.0, 7.0])
    # 96 isotropic semantic dims + tail noise
    sem = torch.randn(n, d, generator=g, dtype=torch.float64) * 0.5
    return mu0.unsqueeze(0) + rogue_coeffs @ rogue_dirs.T + sem


def test_frozen_whitening_immutability_and_isotropy() -> None:
    corpus = _make_anisotropic_corpus(n=600, d=192, seed=11)
    proj = FrozenWhiteningProjection(r_rogue=3, d_out=64, eta_shrinkage=0.10).fit(corpus)
    assert proj.is_frozen

    # Immutability guards
    with pytest.raises(RuntimeError, match="already frozen"):
        proj.fit(corpus)
    with pytest.raises(RuntimeError, match="strictly immutable"):
        proj._mu_ref = torch.zeros(192)
    with pytest.raises(RuntimeError, match="strictly immutable"):
        proj.foo = 123  # type: ignore[attr-defined]

    # Mutating returned defensive copies must NOT alter projection outputs
    z_before = proj.transform(corpus[:8])
    mu_copy = proj.mu_ref
    w_copy = proj.W_white
    mu_copy.zero_()
    w_copy.zero_()
    z_after = proj.transform(corpus[:8])
    assert float((z_before - z_after).abs().max().item()) == 0.0

    # State-dict roundtrip parity
    proj2 = FrozenWhiteningProjection.from_state_dict(proj.state_dict())
    assert float((proj2.transform(corpus[:8]) - z_before).abs().max().item()) < 1e-12

    # Isotropy recovery gate
    diags = proj.compute_isotropy_diagnostics(corpus)
    raw_d, white_d = diags["raw"], diags["whitened"]
    assert raw_d.mean_random_cos > 0.50
    assert -0.05 <= white_d.mean_random_cos <= 0.05
    assert white_d.iso_score > 0.70
    assert white_d.max_dim_var_share < 0.03
    assert white_d.gram_erank > 5.0 * raw_d.gram_erank

    # IsoScore sanity bounds: isotropic ~ 1.0, rank-1 == 0.0
    iso_g = torch.Generator().manual_seed(99)
    iso_pts = torch.randn(4000, 32, generator=iso_g, dtype=torch.float64)
    assert compute_isoscore(iso_pts) > 0.90
    rank1 = torch.randn(200, 1, generator=iso_g, dtype=torch.float64) @ torch.ones(1, 32, dtype=torch.float64)
    assert compute_isoscore(rank1) < 1e-6


def test_online_whitening_loewner_counterexample() -> None:
    """Theorem 3B: Online whitening refit causes a strict BALD jump on a suppressed winner."""
    corpus = _make_anisotropic_corpus(n=512, d=128, seed=21)
    frozen_proj = FrozenWhiteningProjection(r_rogue=3, d_out=64, eta_shrinkage=0.10).fit(corpus)
    obs = WhitenedBatchRffBlrObserver(frozen_proj, num_features=512, seed=0)

    # Thoroughly suppress a fixed winner o* with 40 repeated observations
    winner_raw = corpus[0:1]
    for _ in range(40):
        obs.update(winner_raw)
    bald_suppressed = float(obs.score(winner_raw).score.item())
    assert bald_suppressed < 0.08

    # Now simulate online whitening refit after a shifted cluster arrives
    g = torch.Generator().manual_seed(77)
    shift = torch.randn(1, 128, generator=g, dtype=torch.float64) * 6.0
    new_cluster = corpus[:128] + shift
    online_proj = FrozenWhiteningProjection(r_rogue=3, d_out=64, eta_shrinkage=0.10).fit(
        torch.cat([corpus, new_cluster], dim=0)
    )
    # Score the SAME winner_raw under the drifted whitening coordinate with the old Lambda_t
    z_drifted = online_proj.transform(winner_raw, dtype=torch.float64)
    bald_online_drifted = float(obs.score(z_drifted, already_whitened=True).score.item())

    # Strict monotonicity violation (BALD jumps dramatically!)
    assert bald_online_drifted > 5.0 * bald_suppressed


# ---------------------------------------------------------------------------
# 3. Discrete EoT u_EoT^sd (ddof=0) and Naturalness R_nat
# ---------------------------------------------------------------------------


def test_u_eot_sd_ddof0_identity_and_spike_cancellation() -> None:
    # V = 2 exact min(u1, u2) identity with correction=0 (ddof=0)
    u_v2 = torch.tensor(
        [
            [0.80, 0.20],
            [-0.10, 0.55],
            [0.42, 0.42],
            [1.30, -0.40],
        ],
        dtype=torch.float64,
    )
    res_v2 = compute_u_eot_sd(u_v2)  # default kappa_amb = 1/sqrt(1) = 1.0
    expected_min = u_v2.min(dim=-1).values
    assert float((res_v2["u_eot"] - expected_min).abs().max().item()) < 1e-12

    # Explicitly contrast against the WRONG PyTorch default correction=1 (ddof=1)
    wrong_sd = torch.std(u_v2, dim=-1, correction=1)
    wrong_u_eot = u_v2.mean(dim=-1) - 1.0 * wrong_sd
    # For non-equal views (indices 0, 1, 3), wrong correction=1 strictly over-penalizes below min!
    assert float((expected_min[0] - wrong_u_eot[0]).item()) > 0.10

    # Exact zero 1-view spike gain across V = 2, 3, 5 and arbitrary Delta > 0
    u_lo = 0.25
    for v_count in (2, 3, 5):
        for delta in (0.1, 0.75, 2.5, 5.0):
            views = torch.full((1, v_count), u_lo, dtype=torch.float64)
            views[0, 0] = u_lo + delta
            out = compute_u_eot_sd(views)
            gain = float(out["u_eot"].item()) - u_lo
            assert abs(gain) < 1e-12, f"Non-zero 1-view spike gain at V={v_count}, delta={delta}: {gain}"


def test_r_nat_zero_in_band_and_penalizes_all_degeneracies() -> None:
    cfg = NaturalnessConfig(
        nu_lo=1.5,
        nu_hi=6.0,
        r_0=0.15,
        len_min=6,
        len_max=64,
        tau_dm=0.60,
    )
    fluent_text = "Photosynthesis converts solar radiation into stable chemical energy inside plant chloroplasts."
    assert compute_ngram_repetition(fluent_text) == 0.0

    # Identically 0.0 on healthy in-band input
    r_ok = compute_r_nat(
        nll=torch.tensor([3.2]),
        texts=[fluent_text],
        lengths=torch.tensor([16]),
        dark_matter=torch.tensor([0.32]),
        config=cfg,
    )
    assert float(r_ok.item()) == 0.0

    # 1. High-NLL gibberish penalized strictly
    r_high_nll = compute_r_nat(nll=torch.tensor([11.5]), texts=[fluent_text], lengths=torch.tensor([16]), dark_matter=torch.tensor([0.32]), config=cfg)
    assert float(r_high_nll.item()) < -1.0

    # 2. Low-NLL verbatim loop penalized strictly
    r_low_nll = compute_r_nat(nll=torch.tensor([0.3]), texts=[fluent_text], lengths=torch.tensor([16]), dark_matter=torch.tensor([0.32]), config=cfg)
    assert float(r_low_nll.item()) < -0.3

    # 3. Keyword repetition spam penalized strictly
    spam_text = "ocean ocean ocean ocean ocean ocean ocean ocean"
    assert compute_ngram_repetition(spam_text) > 0.75
    r_spam = compute_r_nat(nll=torch.tensor([3.0]), texts=[spam_text], lengths=torch.tensor([12]), dark_matter=torch.tensor([0.30]), config=cfg)
    assert float(r_spam.item()) < -0.8

    # 4. Short & long length violations penalized strictly
    r_short = compute_r_nat(nll=torch.tensor([3.0]), texts=[fluent_text], lengths=torch.tensor([2]), dark_matter=torch.tensor([0.30]), config=cfg)
    r_long = compute_r_nat(nll=torch.tensor([3.0]), texts=[fluent_text], lengths=torch.tensor([200]), dark_matter=torch.tensor([0.30]), config=cfg)
    assert float(r_short.item()) < 0.0 and float(r_long.item()) < 0.0

    # 5. High dark-matter ratio penalized strictly
    r_dm = compute_r_nat(nll=torch.tensor([3.0]), texts=[fluent_text], lengths=torch.tensor([16]), dark_matter=torch.tensor([0.92]), config=cfg)
    assert float(r_dm.item()) < -0.2


# ---------------------------------------------------------------------------
# 4. WhitenedBatchRffBlrObserver (Loewner, Woodbury vs Cholesky, BatchBALD)
# ---------------------------------------------------------------------------


def test_rff_blr_batch_loewner_woodbury_and_batchbald_diversity() -> None:
    corpus = _make_anisotropic_corpus(n=400, d=128, seed=5)
    proj = FrozenWhiteningProjection(r_rogue=3, d_out=64, eta_shrinkage=0.10).fit(corpus)
    obs = WhitenedBatchRffBlrObserver(proj, num_features=512, cholesky_refresh_interval=100, seed=13)

    # Probe points to verify monotonic BALD decay
    probe = corpus[:16]
    prev_bald = obs.score(probe).score.clone()

    for step in range(20):
        cov_before = obs.covariance.clone()
        batch_slice = corpus[step * 8 : (step + 1) * 8]
        obs.update(batch_slice, generation=step)
        cov_after = obs.covariance

        # Exact Loewner contraction: Sigma_t - Sigma_{t+1} >= 0
        diff_eigs = torch.linalg.eigvalsh(0.5 * ((cov_before - cov_after) + (cov_before - cov_after).T))
        assert float(diff_eigs.min().item()) >= -1e-12

        cur_bald = obs.score(probe).score
        assert float((cur_bald - prev_bald).max().item()) <= 1e-12
        prev_bald = cur_bald

    # Exact Woodbury vs Cholesky refresh parity (< 1e-10)
    cov_woodbury = obs.covariance.clone()
    obs.refresh_covariance()
    cov_chol = obs.covariance.clone()
    assert float((cov_woodbury - cov_chol).abs().max().item()) < 1e-10

    # BatchBALD vs naive Top-M on clustered candidates:
    # Create 12 distinct directions; cluster 0 has 6 tight near-duplicates with slightly
    # lower jitter_var so naive Top-6 single-point BALD picks all 6 clones, whereas
    # sequential Woodbury BatchBALD picks 1 from cluster 0 + 5 distinct novel clusters!
    g = torch.Generator().manual_seed(123)
    obs_fresh = WhitenedBatchRffBlrObserver(proj, num_features=512, seed=7)
    base_dirs = F.normalize(torch.randn(12, 64, generator=g, dtype=torch.float64), dim=-1)
    clones = F.normalize(
        base_dirs[0:1].repeat(6, 1) + 0.015 * torch.randn(6, 64, generator=g, dtype=torch.float64),
        dim=-1,
    )
    pool = torch.cat([clones, base_dirs[1:]], dim=0)  # (17, 64)
    # Give clones slightly lower jitter_var (0.0) vs distinct directions (0.005)
    jv = torch.cat([torch.zeros(6, dtype=torch.float64), torch.full((11,), 0.005, dtype=torch.float64)])

    cov_snapshot = obs_fresh.covariance.clone()
    batch_res = obs_fresh.select_batch_parents(pool, m_parents=6, already_whitened=True, jitter_var=jv)
    # Selection must NOT mutate observer covariance
    assert float((obs_fresh.covariance - cov_snapshot).abs().max().item()) == 0.0

    # Independent exact log-det cross-check (NOT tautological):
    # Verify sequential Schur sum(step_bald_gains) == joint_batch_mi == independent slogdet MI!
    _, psi_pool, alea_pool = obs_fresh.compute_psi_and_aleatoric(pool, already_whitened=True, jitter_var=jv)
    sel_t = torch.tensor(batch_res.selected_indices, dtype=torch.long)
    indep_logdet_mi = obs_fresh.joint_batch_bald(psi_pool[sel_t], alea_pool[sel_t])
    assert abs(batch_res.joint_batch_mi - indep_logdet_mi) < 1e-10
    assert abs(sum(batch_res.step_bald_gains) - indep_logdet_mi) < 1e-10

    # Compare against naive Top-6 single-point BALD
    single_scores = obs_fresh.score(pool, already_whitened=True, jitter_var=jv)
    naive_idx = torch.topk(single_scores.score, k=6).indices
    naive_mi = obs_fresh.joint_batch_bald(psi_pool[naive_idx], alea_pool[naive_idx])
    naive_z = pool[naive_idx]
    naive_sim = naive_z @ naive_z.T
    naive_mean_cos = float(naive_sim[~torch.eye(6, dtype=torch.bool)].mean().item())

    # BatchBALD must achieve strictly higher joint MI and strictly lower pairwise cosine!
    assert batch_res.joint_batch_mi > naive_mi + 1.5
    assert batch_res.mean_pairwise_cos < naive_mean_cos - 0.50


def _full_size_batchbald_pool() -> tuple[WhitenedBatchRffBlrObserver, torch.Tensor, torch.Tensor]:
    """Observer with p=1024 features, a pool of B=48 whitened candidates and their pragmatic scores."""
    proj = FrozenWhiteningProjection(r_rogue=3, d_out=128, eta_shrinkage=0.10).fit(
        _make_anisotropic_corpus(n=400, d=192, seed=31)
    )
    obs = WhitenedBatchRffBlrObserver(proj, num_features=1024, seed=42)
    g = torch.Generator().manual_seed(88)
    pool_z = F.normalize(torch.randn(48, 128, generator=g, dtype=torch.float64), dim=-1)
    return obs, pool_z, torch.randn(48, generator=g, dtype=torch.float64)


def test_batchbald_selection_takes_a_fraction_of_a_second() -> None:
    """The best of five selections of 12 parents; the limit leaves room for a loaded machine."""
    obs, pool_z, prag = _full_size_batchbald_pool()
    times = [
        obs.select_batch_parents(pool_z, m_parents=12, already_whitened=True, pragmatic_scores=prag).elapsed_ms
        for _ in range(6)
    ]
    assert min(times[1:]) < 200.0, f"BatchBALD selection unexpectedly slow: {times}"


def test_batchbald_stochastic_draw_is_distinct_and_repeatable() -> None:
    obs, pool_z, prag = _full_size_batchbald_pool()

    # Stochastic Boltzmann/Gumbel-1 draw must return 12 unique indices reproducibly
    r1 = obs.select_batch_parents(
        pool_z, m_parents=12, already_whitened=True, pragmatic_scores=prag, stochastic=True, seed=123
    )
    r2 = obs.select_batch_parents(
        pool_z, m_parents=12, already_whitened=True, pragmatic_scores=prag, stochastic=True, seed=123
    )
    assert len(set(r1.selected_indices)) == 12
    assert r1.selected_indices == r2.selected_indices


@pytest.mark.slow
def test_concept_curator_7stage_on_gpt2_smoke() -> None:
    from llm_efe_picbreeder.teacher.concept_curator import CurationConfig, curate_concept_bank

    sae = load_jbloom_gpt2_sae(layer=8, dtype=torch.float32, local_files_only=True)
    enc = LLMTeacherSAEEncoder.from_pretrained(
        "openai-community/gpt2",
        sae=sae,
        cpu_bf16=False,
        dtype=torch.float32,
        local_files_only=True,
    )
    ref_texts = [
        "Quantum mechanics describes energy quantization and wave interference at subatomic scales.",
        "Photosynthesis converts sunlight and carbon dioxide into glucose inside plant chloroplasts.",
        "Volcanic eruptions expel molten magma, ash clouds, and sulfur gases from Earth's mantle.",
        "Symphony orchestras balance string harmonics, brass resonance, and woodwind counterpoint.",
        "Central banks adjust benchmark interest rates to stabilize inflation and credit markets.",
        "Coral reefs shelter tropical fish species while buffering coastlines against ocean storms.",
        "Gothic cathedrals feature pointed arches, ribbed vaults, and tall stained glass windows.",
        "Molecular biologists edit genetic sequences using programmable CRISPR Cas9 enzymes.",
        "Hurricanes intensify over warm tropical oceans through latent heat convection cycles.",
        "Suspension bridges transfer roadway deck tension across steel cables anchored to towers.",
        "Ancient Mesopotamian scribes pressed cuneiform wedges into wet river clay tablets.",
        "Glaciers carve deep U-shaped valleys while grinding bedrock into fine mineral sediment.",
        "Compiler optimizers transform abstract syntax trees into efficient machine instructions.",
        "Migratory birds navigate across continents using geomagnetic sensors and celestial cues.",
        "Immunology studies how adaptive antibodies recognize pathogens and form memory cells.",
        "Renaissance painters perfected linear perspective and chiaroscuro lighting in oil portraits.",
        "Semiconductor lithography etches nanometer transistor circuits onto purified silicon wafers.",
        "Ocean thermohaline currents transport equatorial heat toward high-latitude polar basins.",
        "Tectonic subduction zones recycle dense oceanic crust and trigger deep megathrust quakes.",
        "Constitutional courts interpret statutory clauses and balance competing legal precedents.",
        "Astronomers detect exoplanets by measuring periodic stellar dips during orbital transits.",
        "Fermentation transforms dietary sugars into organic acids via anaerobic yeast metabolism.",
        "Cryptography relies on elliptic curve arithmetic and trapdoor permutations for key exchange.",
        "Neuroplasticity strengthens synaptic connections during repeated skill acquisition and sleep.",
    ] * 2  # 48 docs for fast smoke test

    raw_res = enc.encode_batch(ref_texts, max_length=64).pooled_residual
    whitening = FrozenWhiteningProjection(r_rogue=2, d_out=16, eta_shrinkage=0.10).fit(raw_res)

    bank = curate_concept_bank(
        enc,
        whitening,
        ref_texts,
        degeneracy_examples={
            "spam": ["ocean ocean ocean ocean ocean ocean", "cat cat cat cat cat cat"],
            "gibberish": ["xq#9! zplk%% 88@vbnm //== wtrq^&", "mnbv!@ 44## zzqq// ??kk"],
        },
        config=CurationConfig(
            target_m=32,
            target_neg_sae=8,
            f_min=5e-4,
            f_max=0.15,
            min_semantic_token_frac=0.30,
            dedup_threshold=0.70,
            batch_size=16,
            max_length=64,
        ),
    )
    assert bank.num_pos_sae >= 8
    assert bank.total_neg_controls >= 2
    assert bank.neg_diffmean_probes is not None and len(bank.neg_diffmean_probes.names) == 2
    assert float(bank.pos_scales.min().item()) > 0.0
    # Verify Stage 6 deduplication invariant (m_c == 1): no pair of selected decoders >= 0.70
    if bank.num_pos_sae >= 2:
        dec = F.normalize(sae.W_dec.detach().cpu().float()[bank.pos_sae_indices], dim=-1)
        cos = (dec @ dec.T).abs()
        cos.fill_diagonal_(0.0)
        assert float(cos.max().item()) < 0.70 + 1e-5


# ---------------------------------------------------------------------------
# 5. Concept calibration & DiffMean gauge/scale invariance
# ---------------------------------------------------------------------------


def test_calibrated_sae_gauge_invariance_and_diffmean_calibration() -> None:
    torch.manual_seed(3)
    a_pos = torch.rand(10, 8) * 5.0
    a_neg = torch.rand(10, 4) * 5.0
    scales_pos = torch.rand(8) * 3.0 + 0.5
    scales_neg = torch.rand(4) * 3.0 + 0.5

    bank = CuratedConceptBank(
        pos_sae_indices=torch.arange(8),
        pos_scales=scales_pos,
        pos_frequencies=torch.full((8,), 0.01),
        pos_top_tokens=[["concept"]] * 8,
        neg_sae_indices=torch.arange(8, 12),
        neg_scales=scales_neg,
    )
    out1 = bank.score_calibrated(torch.cat([a_pos, a_neg], dim=-1))

    # Positive diagonal gauge rescaling c_k > 0
    c_pos = torch.rand(8) * 20.0 + 0.1
    c_neg = torch.rand(4) * 20.0 + 0.1
    bank_rescaled = CuratedConceptBank(
        pos_sae_indices=torch.arange(8),
        pos_scales=scales_pos * c_pos,
        pos_frequencies=torch.full((8,), 0.01),
        pos_top_tokens=[["concept"]] * 8,
        neg_sae_indices=torch.arange(8, 12),
        neg_scales=scales_neg * c_neg,
    )
    out2 = bank_rescaled.score_calibrated(torch.cat([a_pos * c_pos, a_neg * c_neg], dim=-1))
    assert float((out1["u_broad"] - out2["u_broad"]).abs().max().item()) < 1e-6

    # DiffMean calibration check: corpus null -> 0.05, +2.5 sigma -> tanh(1) ~ 0.7616
    g = torch.Generator().manual_seed(9)
    ref_z = F.normalize(torch.randn(500, 32, generator=g), dim=-1)
    pos_z = F.normalize(ref_z[:20] + 2.0 * F.one_hot(torch.tensor(0), 32).float(), dim=-1)
    probe_bank = fit_diffmean_probes({"test_concept": pos_z}, ref_z)
    v = probe_bank.directions[0]
    mu = float(probe_bank.null_means[0].item())
    sd = float(probe_bank.null_stds[0].item())

    # Construct unit vectors whose dot with v equals mu (0 sigma) and mu + 2.5*sd (+2.5 sigma)
    orth = F.normalize(torch.randn(32, generator=g) - torch.dot(torch.randn(32, generator=g), v) * v, dim=-1)
    orth = F.normalize(orth - torch.dot(orth, v) * v, dim=-1)
    z0 = mu * v + math.sqrt(max(0.0, 1.0 - mu * mu)) * orth
    t25 = min(0.999, mu + 2.5 * sd)
    z25 = t25 * v + math.sqrt(max(0.0, 1.0 - t25 * t25)) * orth
    sc = probe_bank.score(torch.stack([z0, z25], dim=0))[:, 0]
    assert abs(float(sc[0].item()) - 0.05) < 1e-3
    assert abs(float(sc[1].item()) - math.tanh(1.0)) < 1e-3


# ---------------------------------------------------------------------------
# 6. LLMTeacherSAEEncoder KV-cache & Tail-Continuation NLL parity (GPT-2 + Gemma3)
# ---------------------------------------------------------------------------


def test_trimmed_top_q_pool_repetition_invariance() -> None:
    # Exact sequence repetition o^(2) must leave top-q pooled activation invariant (Eq. M3)
    base = torch.tensor([[[0.0, 4.0], [1.0, 0.0], [5.0, 2.0], [2.0, 1.0], [0.5, 3.0]]])  # L=5
    rep2 = base.repeat(1, 2, 1)  # L=10
    p1 = trimmed_top_q_pool(base, torch.ones(1, 5, dtype=torch.bool), q=0.20)
    p2 = trimmed_top_q_pool(rep2, torch.ones(1, 10, dtype=torch.bool), q=0.20)
    assert float((p1 - p2).abs().max().item()) < 1e-6


@pytest.mark.slow
def test_gpt2_kv_cache_and_tail_nll_exact_parity_fp32() -> None:
    sae = load_jbloom_gpt2_sae(layer=8, dtype=torch.float32, local_files_only=True)
    enc = LLMTeacherSAEEncoder.from_pretrained(
        "openai-community/gpt2",
        sae=sae,
        cpu_bf16=False,
        dtype=torch.float32,
        local_files_only=True,
    )
    texts = [
        "Quantum entanglement links spatially separated particles in non-classical correlations.",
        "Photosynthesis converts sunlight into chemical energy inside plant cells.",
        "A volcanic eruption releases molten magma, ash, and pressurized gases.",
        "Short text here.",
    ]
    prefix = DEFAULT_EOT_WRAPPERS_V2[0]
    pkv = enc.precompute_prefix_kv(prefix)
    orig_k_shape = tuple(pkv.past_key_values.layers[0].keys.shape)

    # 1. KV-cached wrapped pass vs unmodified full-model reference
    ref_wrap = enc.compute_full_reference(texts, prefix_text=prefix)
    got_wrap = enc.encode_batch(
        texts,
        prefix_kv=pkv,
        return_hidden_at_hook=True,
        return_dark_matter=True,
    )
    # Prefix KV cache must remain unmutated!
    assert tuple(pkv.past_key_values.layers[0].keys.shape) == orig_k_shape

    # Check hidden-state parity on valid content tokens only (ignore padded tail)
    valid_mask = got_wrap.content_mask
    h_diff = (got_wrap.hidden_at_hook.cpu()[valid_mask] - ref_wrap["hidden_at_hook_suffix"][valid_mask]).abs().max().item()
    pooled_diff = (got_wrap.pooled_residual - ref_wrap["pooled_residual"]).abs().max().item()
    assert h_diff < 1e-4, f"GPT-2 KV-cache hidden max diff too large: {h_diff}"
    assert pooled_diff < 1e-4, f"GPT-2 KV-cache pooled max diff too large: {pooled_diff}"

    # Check Tail-Continuation NLL exact parity (both full batch and Top-2 slice!)
    tail_nll_all = enc.compute_tail_nll(got_wrap)
    nll_diff_all = float((tail_nll_all - ref_wrap["nll"]).abs().max().item())
    assert nll_diff_all < 1e-4, f"GPT-2 wrapped Tail-NLL max diff: {nll_diff_all}"

    sub_idx = [0, 2]
    tail_nll_sub = enc.compute_tail_nll(got_wrap, indices=sub_idx)
    nll_diff_sub = float((tail_nll_sub - ref_wrap["nll"][sub_idx]).abs().max().item())
    assert nll_diff_sub < 1e-4, f"GPT-2 sliced Tail-NLL max diff: {nll_diff_sub}"

    # 2. Unwrapped (prefix_kv=None) Tail-Continuation NLL exact parity
    ref_plain = enc.compute_full_reference(texts, prefix_text=None)
    got_plain = enc.encode_batch(texts, prefix_kv=None, return_hidden_at_hook=True, return_dark_matter=True)
    tail_nll_plain = enc.compute_tail_nll(got_plain)
    assert float((tail_nll_plain - ref_plain["nll"]).abs().max().item()) < 1e-4

    # 3. Verify jbloom L8 dark matter is realistic (< 0.40) under apply_b_dec=True + center_input_mean=True
    assert got_plain.dark_matter is not None
    assert float(got_plain.dark_matter.mean().item()) < 0.40

    # 4. MultiWrapperDiscreteEoT V=2 smoke check
    eot = MultiWrapperDiscreteEoT(enc, wrappers=DEFAULT_EOT_WRAPPERS_V2)
    mv = eot.encode_views(texts[:2], concept_idx=torch.arange(32), return_dark_matter=True)
    assert mv.pooled_residuals.shape == (2, 2, 768)
    assert mv.sae_pooled is not None and mv.sae_pooled.shape == (2, 2, 32)
    nll_v0 = eot.compute_top_k_tail_nll(mv, candidate_indices=[0, 1])
    assert float((nll_v0 - ref_wrap["nll"][:2]).abs().max().item()) < 1e-4


def test_gemma3_architecture_kv_cache_and_tail_nll_parity_fp32() -> None:
    """Verify Gemma-3 (sliding + global RoPE) truncated KV-cache & Tail-NLL parity without HF download."""
    torch.manual_seed(19)
    cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=32,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = Gemma3ForCausalLM(cfg).eval()

    class _ToyTokenizer:
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 200) for c in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    enc = LLMTeacherSAEEncoder(
        model=model,
        tokenizer=_ToyTokenizer(),
        sae=None,
        hook_layer=3,
        hook_site="resid_post",
        dtype=torch.float32,
    )
    texts = ["hello world gemma", "short", "testing sliding window causal parity"]
    prefix = "frame:"
    pkv = enc.precompute_prefix_kv(prefix)
    ref = enc.compute_full_reference(texts, prefix_text=prefix)
    got = enc.encode_batch(texts, prefix_kv=pkv, return_hidden_at_hook=True)

    valid = got.content_mask
    h_diff = float((got.hidden_at_hook.cpu()[valid] - ref["hidden_at_hook_suffix"][valid]).abs().max().item())
    nll_diff = float((enc.compute_tail_nll(got) - ref["nll"]).abs().max().item())
    assert h_diff < 1e-4, f"Gemma-3 KV-cache hidden max diff: {h_diff}"
    assert nll_diff < 1e-4, f"Gemma-3 Tail-NLL max diff: {nll_diff}"


def test_pure_sae_bf16_fused_slice_vs_fp32() -> None:
    """Verify BF16 fused concept-slice path matches FP32 reference for both guard configs."""
    torch.manual_seed(101)
    d_model, d_sae = 64, 256
    W_enc = torch.randn(d_model, d_sae) * 0.15
    b_enc = torch.randn(d_sae) * 0.05
    b_dec = torch.randn(d_model) * 0.4
    thr = torch.full((d_sae,), 0.25)
    # Keep pre-acts away from JumpReLU discontinuity via clean random batch
    x = torch.randn(4, 8, d_model)
    idx = torch.arange(0, 128, 2, dtype=torch.long)

    for kind in ("relu", "jumprelu"):
        for apply_b_dec, center_mean in ((True, True), (False, False)):
            sae_fp32 = PureTorchSAE(
                W_enc,
                b_enc,
                b_dec,
                threshold=thr if kind == "jumprelu" else None,
                kind=kind,
                apply_b_dec_to_input=apply_b_dec,
                center_input_mean=center_mean,
            )
            sae_bf16 = PureTorchSAE(
                W_enc.bfloat16(),
                b_enc.bfloat16(),
                b_dec.bfloat16(),
                threshold=thr.bfloat16() if kind == "jumprelu" else None,
                kind=kind,
                apply_b_dec_to_input=apply_b_dec,
                center_input_mean=center_mean,
            )
            ref = sae_fp32.encode(x)[..., idx]
            got_fused = sae_bf16.encode_concepts(x.bfloat16(), idx).float()
            # Check correlation & mean abs diff (robust to single BF16 threshold flips on JumpReLU)
            mean_abs_err = float((ref - got_fused).abs().mean().item())
            assert mean_abs_err < 1.5e-2, (
                f"BF16 fused slice drifted for {kind} ({apply_b_dec}, {center_mean}): {mean_abs_err}"
            )
            if kind == "relu":
                assert float((ref - got_fused).abs().max().item()) < 5e-2


def test_encoder_bos_mask_layer_hook_isolation_and_gemma2_parity() -> None:
    """Verify BOS/wrapper masking, strict prefix/tail layer isolation via forward hooks, and Gemma-2 parity."""
    torch.manual_seed(29)
    cfg = Gemma2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=32,
        final_logit_softcapping=30.0,
        attn_logit_softcapping=50.0,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = Gemma2ForCausalLM(cfg).eval()

    class _ToyTokenizer:
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 200) for c in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    enc = LLMTeacherSAEEncoder(
        model=model,
        tokenizer=_ToyTokenizer(),
        sae=None,
        hook_layer=3,
        hook_site="resid_post",
        dtype=torch.float32,
    )
    assert enc.num_prefix_layers == 4  # layers 0, 1, 2, 3; tail = layers 4, 5

    texts = ["gemma two softcap check", "tiny", "longer sequence testing variable pad mask"]
    prefix = "frame prefix:"
    pkv = enc.precompute_prefix_kv(prefix)

    # 1. BOS & wrapper masking checks
    unwrapped = enc.encode_batch(texts, prefix_kv=None, return_hidden_at_hook=True)
    assert not bool(unwrapped.content_mask[:, 0].any().item()), "Position 0 (BOS) must be excluded!"
    assert bool((unwrapped.suffix_input_ids[:, 0] == 2).all().item())
    assert (unwrapped.content_mask.sum(dim=1) == unwrapped.content_lengths).all()

    # 2. Forward-hook proof that encode_batch runs ONLY layers 0..3 and compute_tail_nll runs ONLY layers 4..5
    calls: list[int] = []
    handles = [
        layer.register_forward_hook(lambda _m, _inp, _out, idx=i: calls.append(idx))
        for i, layer in enumerate(enc._layers)
    ]
    try:
        calls.clear()
        got_wrap = enc.encode_batch(texts, prefix_kv=pkv, return_hidden_at_hook=True)
        assert sorted(set(calls)) == [0, 1, 2, 3], f"encode_batch must run only 0..3, got {calls}"
        assert (got_wrap.content_mask.sum(dim=1) == got_wrap.content_lengths).all()

        calls.clear()
        tail_nll = enc.compute_tail_nll(got_wrap)
        assert sorted(set(calls)) == [4, 5], f"compute_tail_nll must run only 4..5, got {calls}"
    finally:
        for h in handles:
            h.remove()

    # 3. Gemma-2 exact FP32 KV-cache hidden & Tail-NLL parity (including sqrt(d) scaling & softcapping!)
    ref_wrap = enc.compute_full_reference(texts, prefix_text=prefix)
    valid = got_wrap.content_mask
    h_diff = float((got_wrap.hidden_at_hook.cpu()[valid] - ref_wrap["hidden_at_hook_suffix"][valid]).abs().max().item())
    nll_diff = float((tail_nll - ref_wrap["nll"]).abs().max().item())
    assert h_diff < 1e-4, f"Gemma-2 KV-cache hidden max diff: {h_diff}"
    assert nll_diff < 1e-4, f"Gemma-2 Tail-NLL max diff: {nll_diff}"


def test_observer_r_nat_consistency_and_nan_safe_update() -> None:
    """Verify r_nat/alpha_nat consistency across score/select/update (even at alpha_jit=0) and NaN safety."""
    corpus = _make_anisotropic_corpus(n=300, d=128, seed=41)
    proj = FrozenWhiteningProjection(r_rogue=3, d_out=64, eta_shrinkage=0.10).fit(corpus)
    # Explicitly test alpha_jit == 0.0 so lossy division by alpha_jit would have silently failed!
    obs = WhitenedBatchRffBlrObserver(proj, num_features=256, alpha_jit=0.0, seed=55)

    x_batch = corpus[:6]
    r_nat = torch.tensor([0.0, -0.5, -2.0, 0.0, -1.2, -0.1], dtype=torch.float64)
    layer_var = torch.tensor([0.01, 0.02, 0.05, 0.0, 0.03, 0.04], dtype=torch.float64)

    sc = obs.score(x_batch, r_nat=r_nat, alpha_nat=1.5, layer_var=layer_var, alpha_layer=0.5)
    sel = obs.select_batch_parents(
        x_batch, m_parents=3, r_nat=r_nat, alpha_nat=1.5, layer_var=layer_var, alpha_layer=0.5
    )
    # First greedy step BALD must match max(sc.score) to machine precision!
    assert abs(sel.step_bald_gains[0] - float(sc.score.max().item())) < 1e-12
    # And independent exact log-det using the same alea must match joint_batch_mi
    _, psi_b, alea_b = obs.compute_psi_and_aleatoric(
        x_batch, r_nat=r_nat, alpha_nat=1.5, layer_var=layer_var, alpha_layer=0.5
    )
    assert float((alea_b - sc.aleatoric).abs().max().item()) < 1e-12
    indep_mi = obs.joint_batch_bald(psi_b[sel.selected_indices], alea_b[sel.selected_indices])
    assert abs(sel.joint_batch_mi - indep_mi) < 1e-10

    # Verify update() applies exact precision Lambda_0 + Psi^T diag(1/alea) Psi even at alpha_jit=0
    prec_before = obs.precision.clone()
    obs.update(
        x_batch,
        selected_indices=sel.selected_indices,
        r_nat=r_nat,
        alpha_nat=1.5,
        layer_var=layer_var,
        alpha_layer=0.5,
    )
    psi_sel = psi_b[sel.selected_indices]
    alea_sel = alea_b[sel.selected_indices]
    expected_prec = prec_before + psi_sel.T @ (psi_sel / alea_sel.unsqueeze(-1))
    assert float((obs.precision - expected_prec).abs().max().item()) < 1e-12

    # NaN-safe update guard on both 2D and 3D inputs: poisoned rows must be dropped cleanly
    obs_clean = WhitenedBatchRffBlrObserver(proj, num_features=256, alpha_jit=1.0, seed=77)
    obs_dirty = WhitenedBatchRffBlrObserver(proj, num_features=256, alpha_jit=1.0, seed=77)

    x_2d_dirty = corpus[10:14].clone()
    x_2d_dirty[1, 5] = float("nan")
    x_2d_dirty[3, 0] = float("inf")
    obs_clean.update(corpus[[10, 12]])
    obs_dirty.update(x_2d_dirty)
    assert bool(torch.isfinite(obs_dirty.precision).all().item())
    assert bool(torch.isfinite(obs_dirty.covariance).all().item())
    assert float((obs_dirty.precision - obs_clean.precision).abs().max().item()) < 1e-12
    assert obs_dirty.rff.num_observations == 2

    # 3D multi-view NaN guard
    x_3d_clean = torch.stack([corpus[20:23], corpus[23:26]], dim=1)  # (3, 2, 128)
    x_3d_dirty = x_3d_clean.clone()
    x_3d_dirty[1, 0, 3] = float("nan")
    obs_clean.update(x_3d_clean[[0, 2]])
    obs_dirty.update(x_3d_dirty)
    assert bool(torch.isfinite(obs_dirty.precision).all().item())
    assert bool(torch.isfinite(obs_dirty.covariance).all().item())
    assert float((obs_dirty.precision - obs_clean.precision).abs().max().item()) < 1e-12
    assert obs_dirty.rff.num_observations == 4

