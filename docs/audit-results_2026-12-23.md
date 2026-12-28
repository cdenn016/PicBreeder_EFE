# EFE_Picbreeder Ultra-Deep Codebase Audit (`0afb0d0`, 2026-12-23)

- **Audited Commit**: `0afb0d0` (repository `EFE_Picbreeder`, read-only audit; zero existing tracked or untracked repository files modified)
- **Date**: 2026-12-23
- **Baseline Comparison**: [audit-results_2026-12-22.md](audit-results_2026-12-22.md) (baseline audited at `e42caa9` with main at `0afb0d0`)
- **Companion Appendix (Verbatim Reports)**: [audit-results_2026-12-23_investigator-reports.md](audit-results_2026-12-23_investigator-reports.md) (contains all 2 Wave 3a verification reports and all 18 Wave 1 and Wave 2 investigator reports verbatim)
- **Repository Coverage (Raw vs. Unique)**:
  - **Domain-partitioned line-by-line reads (15 investigators)**: 264 unique assigned files totaling **174,604** physical lines (0 files skipped), covering **100% of all 203 production `.py` files** (`165,615` lines across `src/`, `scripts/`, `llm_efe_picbreeder/src/`, `llm_efe_picbreeder/scripts/`), all 53 YAML configs (`17` root + `36` LLM = `5,901` lines), both `pyproject.toml` files (`78` lines), 3 Colab notebooks (`1,374` lines), `scripts/launch_supplementary.ps1` (`188` lines), `src/efe_picbreeder/app/static/index.html` (`1,039` lines), and `scripts/naming_study_page.html` (`409` lines). Per-wave domain raw totals: Wave 1 = `141` files (`66,264` lines); Wave 2 = `123` files (`108,340` lines).
  - **Cross-cutting passes (3 Wave 1 investigators)**: `perf-optimizer` read `68` hot-path files directly (`88,209` lines) plus repo-wide sweeps; `arch-drift-auditor` compared `47` files directly (`60,851` lines) plus repo-wide sweeps over `400` non-output files; `test-static-qa` ran `py_compile`, `ast.parse`, custom AST checks, and `ruff` across all **288 `.py` files** (`197,206` lines) and executed live `pytest` across all **85 test files** (`31,591` lines; `1,158` executed tests).
  - **Combined unique repository footprint**: **349 unique files** (`206,195` physical lines: 264 domain-assigned files read line-by-line + 85 test files statically analyzed and executed live). Raw direct-read sum across the 17 static investigators = `379` file-reads (`323,664` line-reads), plus `288` `.py` static checks.
- **Verification Scope and Standing Adjudication Notice**: Every Critical and High finding reported below (all 190 raw Wave 1 and Wave 2 Critical/High filings plus every Critical/High and `PENDING` item from `docs/audit-results_2026-12-22.md`) was verified directly against live source code at `HEAD 0afb0d0` by two Wave 3a verifiers (`verify-p1-xcut` and `verify-p2-p3-p4`). **No formal adversarial skeptic/defender adjudication pass was run**; per standing policy, adversarial adjudication is a separate opt-in request. Medium and Low findings (except the 60 items downgraded from Critical/High during Wave 3a) reflect single-investigator static inspection and were not re-verified line-by-line.

## 1. Verdict and Executive Summary

Commit `0afb0d0` passes syntax verification cleanly (`288/288` Python files) and passes `1,157` of `1,158` executed non-slow/non-network unit tests (the sole live failure is a brittle `0.5 ms` wall-clock assertion in `llm_efe_picbreeder/tests/test_track2b_dsl.py`). Despite clean test health on synthetic fixtures, direct live-code verification confirms **130 globally distinct Critical and High issues (`12 CRITICAL`, `118 HIGH`)** active on `0afb0d0`, spanning campaign-blocking operational failures, published scientific-claim distortions across all four papers, CUDA-incompatibility crashes on GPU hosts, and large avoidable CPU/GPU compute and memory waste.

Between the 2026-12-22 audit (`e42caa9`) and `0afb0d0`, only **2** prior Critical/High items were resolved (`P1-S-SEM-1` in `c4d10f9` and `X-STATS-1` in `8c05267`, both in Paper 1 / shared statistics). **Zero** Paper 2, Paper 3, or Paper 4 Critical/High items were resolved on `0afb0d0`. Across 18 independent first-pass investigators, this audit uncovered **56 new Critical/High findings (`5 CRITICAL`, `51 HIGH`)** and **21 expanded findings (`3 CRITICAL`, `18 HIGH`)** beyond the 2026-12-22 baseline, while confirming **53 prior Critical/High findings (`4 CRITICAL`, `49 HIGH`)** still live on `0afb0d0` (`34` re-discovered independently by Waves 1 and 2, plus `19` carried forward via Wave 3a delta verification).

### 1.1 Pipeline Reconciliation (621 Raw Findings to 130 Live Critical/High and 489 Medium/Low)

| Pipeline Stage | Critical | High | C+H Subtotal | Medium | Low | M+L Subtotal | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Wave 1 filings (9 reports) | 6 | 81 | 87 | 127 | 95 | 222 | 309 |
| Raw Wave 2 filings (9 reports) | 9 | 94 | 103 | 142 | 67 | 209 | 312 |
| **Raw Combined (18 reports)** | **15** | **175** | **190** | **269** | **162** | **431** | **621** |
| Intra-wave C/H deduplication (`-6` W1, `-4` W2) | 0 | -10 | -10 | 0 | 0 | 0 | -10 |
| **Canonical Wave 1+2 C/H checked by Wave 3a** | **15** | **165** | **180** | 269 | 162 | 431 | 611 |
| Refuted on live `0afb0d0` code (`P2SUB1-02`, `P3SCR-28`) | 0 | -2 | -2 | 0 | 0 | 0 | -2 |
| Downgraded `C -> H` (6 in Wave 2) | -6 | +6 | 0 | 0 | 0 | 0 | 0 |
| Downgraded `H -> M` (`27` W1 + `28` W2) and `H -> L` (`4` W1 + `1` W2) | 0 | -60 | -60 | +55 | +5 | +60 | 0 |
| **Surviving Verified Wave 1+2 C/H (`50` W1 + `68` W2)** | **9** | **109** | **118** | 324 | 167 | 491 | 609 |
| Global cross-wave C/H deduplication (`-7` overlaps merged) | 0 | -7 | -7 | 0 | 0 | 0 | -7 |
| **Globally Unique Verified Wave 1+2 C/H** | **9** | **102** | **111** | 324 | 167 | 491 | 602 |
| 2026-12-22 delta carry-forwards (`17` missed + `2` restored from W2 Med) | +1 | +18 | +19 | -2 | 0 | -2 | +17 |
| Alignment of `P2SUB1-04` (`P2-T2A-1`) and `P2SUB2-01` (`P2-T2B-1`) to 2026-12-22 `CRITICAL` | +2 | -2 | 0 | 0 | 0 | 0 | 0 |
| **Final Verified `0afb0d0` Footprint (Sections 3 and 4)** | **12** | **118** | **130** | **322** | **167** | **489** | **619** |

Reconciliation notes:
1. Wave 3a confirmed `6` Wave 1 Criticals (`PERF-01,05,06,07,08,09`), `3` Wave 2 Criticals (`P3LIB-15,16`, `P4LIB-14`), and restored `P2-ENG-1` (`P2CORE-14` M) to Critical (`10` total). Aligning `P2SUB1-04` (`P2-T2A-1`) and `P2SUB2-01` (`P2-T2B-1`) to their 2026-12-22 `CRITICAL` severity (as marked in `verified-wave2.md` Section 4.1) gives **12 Critical + 118 High = 130**.
2. The 489 post-verification Medium/Low entries (`322` M, `167` L) reflect exact per-report totals after adding the 60 Wave 3a downgrades and removing the 2 Wave 2 Mediums promoted back to C/H (`P2CORE-14`, `P4LIB-20`). Documented overlaps between M/L entries and C/H entries (20 items) or sibling M/L entries (8 clusters) are explicitly tagged in Sections 3.0 and 4 so they are never double-counted during remediation.

### 1.2 Global Deduplicated Critical and High Counts by Scope, Category, and Delta

| Scope Group | Critical | High | Total | BUG | MATH/STATS | OPTIMIZATION | IMPROVEMENT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper 1 (`src/efe_picbreeder`, `scripts`) | 0 | 28 | **28** | 13 | 10 | 5 | 0 |
| Paper 2 (`llm_efe_picbreeder` core, substrates, scripts) | 5 | 35 | **40** | 22 | 11 | 7 | 0 |
| Paper 3 (grafting library and scripts) | 3 | 24 | **27** | 9 | 13 | 4 | 1 |
| Paper 4 (plasticity library and scripts) | 2 | 21 | **23** | 12 | 9 | 2 | 0 |
| Cross-Cutting (orchestrator, provenance, multi-paper perf/arch/QA) | 2 | 10 | **12** | 9 | 0 | 3 | 0 |
| **Global Total (`0afb0d0`)** | **12** | **118** | **130** | **65** | **43** | **21** | **1** |

| Delta Status vs. `docs/audit-results_2026-12-22.md` | Critical | High | Total | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `[NEW]` (newly discovered on `0afb0d0`) | 5 | 51 | **56** | 29 BUG, 13 MATH/STATS, 13 OPT, 1 IMP |
| `[OPEN-FROM-2026-12-22]` (re-discovered by Waves 1 and 2) | 3 | 31 | **34** | Includes 2026-12-22 M/L items confirmed High on live code |
| `[OPEN-FROM-2026-12-22; delta-verified]` (Wave 3a carry-forward) | 1 | 18 | **19** | 17 missed by Waves 1 and 2 + 2 restored from W2 Med (`P2-ENG-1`, `P4-LIB-2`) |
| `[EXPANDED]` (2026-12-22 item broadened with new mechanisms/files) | 3 | 18 | **21** | Includes `PERF-01`, `P3LIB-16`, `P4LIB-14`, `P1CORE-02`, `ARCH-01`, `ARCH-14` |
| **Active Live Total (`0afb0d0`)** | **12** | **118** | **130** | Exact sum of all entries in Sections 3.1 to 3.5 |
| `[RESOLVED]` since 2026-12-22 baseline (`e42caa9` to `0afb0d0`) | 0 | 2 | **2** | `P1-S-SEM-1` (`c4d10f9`) and `X-STATS-1` (`8c05267`); 0 resolved in P2/P3/P4 |

### 1.3 Live Test Suite and Static Analysis Headline

- **Syntax and AST (`288/288` `.py` files)**: `0` SyntaxErrors, `0` SyntaxWarnings, `0` bare `except`, `0` mutable default arguments, `0` duplicate dict keys. Custom AST checks found `15` `except Exception: pass` sites, `1` dead regression test with early bare `return` (`test_audit_round2_p2.py:57`), `1` library `except Exception: return 0` (`llm_efe_picbreeder/.../branching_archive.py:453`), and `34` test-only `Path.read_text`/`write_text` calls lacking `encoding=`.
- **Ruff (`0.14.7`)**: `492` default-rule diagnostics (`E402`: 289, `F401`: 80, `F841`: 30, `F821`: 21) and `838` extended diagnostics (`B905`: 448, `B023`: 91). Manual triage confirmed `19/21` `F821` hits are closure-before-`del` false positives; the remaining `2/21` (`llm_sae_encoder.py:125,387`, missing `Any` import) are genuine `typing.get_type_hints()` `NameError`s.
- **Live Pytest (`Python 3.13.3`, `torch 2.9.0+cpu`, `cuda=False`)**:
  - Root `tests/`: **`656 passed, 1 skipped, 4 deselected, 4 warnings`** in `371.43s`.
  - `llm_efe_picbreeder/tests/`: **`501 passed, 1 failed, 0 skipped, 4 deselected, 4 warnings`** in `395.72s` (only failure: `test_track2b_dsl.py::test_executor_speed_under_0p5ms_and_degenerate_detection` measured `0.541 ms` vs `0.5 ms` wall-clock cap before executing degeneracy assertions).
- **Environment packaging conflict (`TESTQA-03`)**: No installed interpreter on this host satisfies both `pyproject.toml` files simultaneously (`Python313` has `transformers 4.57.2`, explicitly barred by `llm_efe_picbreeder/pyproject.toml:13`; Anaconda has `pytest 7.4.4 < 8.0`; `Python314` lacks `transformers`).

## 2. Immediate Priority Queue ("Fix Before Next Run")

### 2.1 Operational and Campaign Blockers (Fix Before Launching Any Run or Human Study)

1. **`P4-CORE-1` [HIGH, BUG, `p4_runner_core.py:276-305`, `configs/p4_gemma*.yaml:9-12`]**: Do not launch Paper 4 with `--resume`. Output directory reorganization (`adc119d`) changed `p3_phase0_artifacts` and `p3_suite_b_runs_dir` paths, which are hashed in `p4_config_seed_fingerprint`. All 30 stored Paper 4 seed JSONs currently read as `"stale"`; `--resume` retrains and overwrites ~21 hours of work, and `--suite aggregate` raises `RuntimeError`. Back up both `runs/` folders and add those two path keys to `_VOLATILE_EXPERIMENT_KEYS`.
2. **`P1-ORCH-1` [HIGH, BUG, `scripts/run_all_reruns.py:976-986,992,1035,1404`]**: Both ten-seed presets (`dev5_plus_fresh5`, `fresh10`) abort with uncaught `ValueError` even when `p1_rff_vs_exact_gp` is skipped, because `owned_exclusions()` calls `step_outputs()` on every step in `all_steps`. Raise the refusal only when building a selected step's command.
3. **`P1INFRA-01`, `P1INFRA-02` (+`P3SCR-04`), `P1INFRA-03`, `P1INFRA-04`, `P1INFRA-05` [5 HIGH, BUG, `scripts/launch_supplementary.ps1`, `scripts/run_all_reruns.py`, `run_p3_suite_b_gemma3.py`]**: `launch_supplementary.ps1` unconditionally aborts at dry-run by scheduling refused `p1_rff_vs_exact_gp` under `dev5_plus_fresh5`; all four Paper 3 10-seed steps and two Paper 1 `control_only=True` steps overwrite registered 5-seed folders (`run_p3_suite_b_gemma3.py` also lacks `--output-dir`); refused sessions still run `mirror.mirror(delete_extraneous=True)` in `finally:`; `--deps-from-state` never checks commit/device/processor/provenance of external states.
4. **`P1CORE-02` (+`ARCH-04`, `X-RNG-1`) [HIGH, BUG, `src/efe_picbreeder/provenance.py:103`, `scripts/run_all_reruns.py:761,806`]**: `subprocess.run(..., text=True)` lacks `encoding="utf-8"`. On Windows cp1252, any uncommitted edit touching non-ASCII UTF-8 bytes crashes `build_provenance()` with `UnicodeDecodeError`/`AttributeError` (typically after multi-hour compute finishes) and causes cross-platform `code_diff_sha256` drift.
5. **`PENDING-1` [HIGH, BUG] + `P1SUFR-04` [MED, BUG] + `P1SUFR-05` (`PENDING-2`) [HIGH, BUG] [`scripts/build_naming_study.py`, `scripts/naming_study_page.html`]**: Fix all three before human rating begins. `singular("womens") -> "women" -> "woman"` is non-idempotent and crashes scoring (`PENDING-1`); JS accepts possessive-only `"'s"` that Python strips to `""` (`P1SUFR-04`); opening a second browser tab overwrites newer `localStorage` responses on `visibilitychange` (`P1SUFR-05`/`PENDING-2`).
6. **`P2SLATE-01` (+`P2SLATE-09`, `P2-S-5B-2`) [HIGH, BUG, `run_phase5b_tier2_and_horizon.py:2020-2024,3666-3672`]**: At 10 seeds, the union of top-12 passages across 3 SAEs (383 concepts from `n_ref=1024`) drops remaining null passages below `d_white=266`, crashing `FrozenWhiteningProjection.fit` after all evolution runs finish, with an identical dead-end fallback.
7. **`P3-LIB-1` + `P3LIB-03` [2 HIGH, BUG, `grafting/baselines_graft.py:929-1050`]**: `_RewiredGraphRouter` preserves in-degree only (disconnecting >50% of hidden units, ~28 live params vs ~61 evolved), applies `output_init_scale=0.05` only to the final layer (leaving shallow outputs 20x hotter), routes through carried output slots, and omits `num_trainable_parameters()` and `.to(device)`. Fix before the next Suite B run.
8. **`P1SUFR-01` [HIGH, BUG, `scripts/analyze_human_bred_forgetting.py:38,66-77`]**: Executes NumPy MKL `signs @ x` after importing `torch`, risking Windows `OMP: Error #15` process abort (move matmul to PyTorch matching sibling scripts).
9. **CUDA device crashes before any GPU run (`P1CORE-01`, `PERF-02`, `P2SUB1-06`, `P2SLATE-04`, `P3LIB-01`, `P4LIB-03`)**: Fix deterministic CUDA `index_add_` in `renderer.py:471`, non-BF16 GPU guard in `CLIPSemanticScorer`, and CPU-hardcoded tensors across `BaseLLMMutator`, `UnifiedBatchLLMMutator`, Paper 3 Suite A/B protocols, and Paper 4 plasticity modules.

### 2.2 Highest-Impact Result-Affecting Scientific Defects

1. **`P2-ENG-1` [CRITICAL, BUG]**: Zero-gain bursts receive a new `genome_id`, are rejected as `cos=1.0` copies, and are counted as lost (`H3` retention changes from `13/20` to `19/20`, `26/30` to `29/30`, Gemma-2 `80%` to `95%` and `60%` to `100%`). No rerun needed to recount; fix before next run.
2. **`P2SUB1-04` (`P2-T2A-1`) [CRITICAL] + `P2SUB1-05`, `P2-T2A-2`, `P2-T2A-3`, `P2SUB1-03` [4 HIGH]**: Track 2A realizer invents unrecorded nouns (`"magnet"` in 42/48 stored texts vs 1/48 leaf lists), `extract_leaf_texts` diverges from `realize()`, toggle prunes `MOD_OP` head nouns, and crossover disables fitter-parent edges via self-occupancy. Invalidates Phase 3 Gate 2 `Delta_comp = 0.61 vs 0.33`; requires rescore and operator fix before rerun.
3. **`P2SUB2-01` (`P2-T2B-1`) [CRITICAL] + `P2-T2B-2`, `P2SUB2-19` [2 HIGH]**: Track 2B clips programs at `max_length=128 < len_max=160` before length computation (71/95 evolved leaders truncated, 34-38 lose the entire execution trace, upper-length penalty 100% dead), crossover has the same self-occupancy bug (59/95 leaders missing an operand), and stride-2 compact rendering hides period-2 degeneracy. Requires fix and rerun before using Track 2B comparisons.
4. **`P3LIB-15` [CRITICAL] and `P4LIB-14` [CRITICAL]**: Boilerplate continuation prefixes (`"Therefore, by "` on 40/40 `T3`, `"a "`/`"an "` on 40/40 `T2`/`T4`, `"QED: "` on 32/32 `C2_T9`, `"historically "` on 32/32 `C2_T11`) yield a 35.7% constant-token majority floor on the 6-task stream and 75% on `C2_T9`, while C2 "conflicting" pairs use 100% disjoint surface entities/verbs.
5. **`P3LIB-16` [CRITICAL]**: `score_p3_h5` divides raw `cur_top1_t1_t6` with no lift-above-base check, and `score_h4_cell` never checks `ce_drop`, allowing a zero-learning dormant graft to score `VERDICT_GO` on both `P3-H4` and `P3-H5`.
6. **Paper 1 headline distortions (`P1CORE-20`, `P1CORE-21`, `P1-S-UFR-1`, `P1-S-FORGET-1`, `P1-EVAL-1`, `GAP-3-3`, `P1DIAG-12`, `P1DIAG-13`)**: `RandomObserver` constant `0.0` triggers 100% crossover ties inheriting the full union `|C1 u C2|` (`P1CORE-20`); `OffspringEfeObserver` mis-scales view noise by `1/V` on single-view embeddings (`P1CORE-21`); masked-forgetting edits diverge without convergence checks (`P1-S-UFR-1`); cyclic forgetting selects zero-weight links (`P1-S-FORGET-1`); selection-growth factorial ran RGB vs preregistered HSV (`P1-EVAL-1`); `recompute_text_numbers` subtracts pixel-space from DINOv2-space distances (`GAP-3-3`); `novel_map_fraction_active` exceeds `1.0` (`P1DIAG-12`); inactive sweeps reverse 3-regime straightness ranks (`P1DIAG-13`).
7. **Paper 2/3/4 protocol and reporting parity (`P2CORE-19`, `P2SEARLY-16,17,18`, `P3SCR-01,02`, `P3-SB-G2-1,2`, `P4-LIB-2`, `P4LIB-15`, `PERF-01`)**: Pass-through units and uncentered symmetry inflate Track-1 UFR (`P2CORE-19`); Panel E plots wrong `1.0` independent null vs `1 + Gini(p)` (`P2SEARLY-16`); D1/D2 selection-null leakage (`P2SEARLY-17`); 64 vs 768 archive cap bias (`P2SEARLY-18`); Gemma-3 Suite B lacks FP32 B1 eval and guarded B2 val scoring (`P3SCR-01,02`); LoRA `T_0` overfits without early stopping (`P3-SB-G2-1`); WISE recall collapses to 0.36-0.52 (`P4-LIB-2`); `min_train_gate=0.25` creates train/eval mismatch (`P4LIB-15`); uncached 2.36 GB FP32 `lm_head` casts + 2x-6x consensus tail passes dominate Paper 4 runtime (`PERF-01`).

## 3. Verified Critical and High Findings (130 Globally Deduplicated Entries)

### 3.0 Global Deduplication Map (Intra-Wave and Cross-Wave Merges)

All 17 Critical/High-to-Critical/High merges (`10` intra-wave + `7` global cross-wave) are recorded below so that zero issues are double-counted across the 130 entries in Sections 3.1 to 3.5.

| Merge Scope | Canonical ID | Absorbed C/H Alias(es) | Related Absorbed M/L Alias(es) | Shared Root Cause |
| :--- | :--- | :--- | :--- | :--- |
| Cross-wave (`-1`) | **`PERF-01`** (C) | `P4LIB-23` (H) | `P4-LIB-7`, `X-PERF-12` (12-22 L) | Uncached 1.21-2.36 GB FP32 `lm_head` cast per chunk + unconditional 2x-6x consensus tail passes in `dark_matter_audit.py`. |
| Cross-wave (`-1`) | **`PERF-06`** (C) | `P4LIB-24` (H) | none | Missing dormancy skip fast-path on `run_p3_suite_b_gemma3.py`, `run_p4_plasticity_diag.py`, and `p4_runner_core.py` (+ duplicate `t0_test` pass). |
| Cross-wave (`-1`) | **`PERF-12`** (H) | `P4LIB-25` (H) | `P3LIB-28` (M), `P3SCR-31` (M), `P4SCR-26` (M) | Cross-family blind audit runs 2-3x redundant `ext_model` passes, full 12 layers + `lm_head` for L8 probes, and reloads Pythia/GPT-2 per seed. |
| Cross-wave (`-1`) | **`P2SUB1-06`** + **`P2SLATE-04`** (H) | `PERF-03` (H, split) | none | `PERF-03` pt 1 = `BaseLLMMutator` CPU `p_tensor` (`P2SUB1-06`); pt 2 = `UnifiedBatchLLMMutator` CPU tensors + `.item()`/`torch.cat` (`P2SLATE-04`). |
| Cross-wave (`-1`) | **`P3SCR-01`** + **`P3SCR-02`** (H) | `ARCH-02` (H, split) | `P2SUB2-10` (M) | `ARCH-02` pt 1 = Gemma-3 missing FP32 B1 eval (`P3SCR-01`); pt 2 = Gemma-3 unguarded BF16 val closures (`P3SCR-02`). |
| Cross-wave (`-1`) | **`ARCH-19`** (H) | `P3SCR-33` (H) | none | 10,425-LOC diverging Suite B monoliths (`run_p3_suite_b_gemma2.py` vs `gemma3.py`). |
| Cross-wave (`-1`) | **`P1INFRA-02`** (H) | `P3SCR-04` (H), `P2SUB2-04` (pt 2) | `P1-ORCH-5` (12-22 M) | Paper 3 10-seed steps/configs overwrite registered 5-seed folders; `run_p3_suite_b_gemma3.py` lacks `--output-dir`. |
| Wave 1 (`-1`) | **`P1CORE-02`** (H) | `ARCH-04` (H) | `X-RNG-1` (12-22 H) | `subprocess.run(..., text=True)` without `encoding="utf-8"` in `provenance.py:103` and `run_all_reruns.py:761,806`. |
| Wave 1 (`-1`) | **`P1CORE-30`** (H) | `PERF-16` (H) | none | `OffspringEfeObserver` 2x `cholesky(1024)`, `cholesky_solve`, 4x unprotected MKL `eigh`/`eigvalsh(384)`, 3x `cat`+`quantile`. |
| Wave 1 (`-1`) | **`P1DIAG-23`** (H) | `PERF-14` (H) | `P1DIAG-09` (M, rel.) | `DifferentiableCPPN.forward` dense `O(L*P*N^2)` matmul + `7*L` `mask.any()` syncs per step. |
| Wave 1 (`-1`) | **`PERF-17`** (H) | `P1SUFR-32` (H) | `P1SUFR-35` (L) | `run_kumar_alignment.py` (+ P1 multiprocessing scripts) missing pre-import OMP/MKL caps, FP32 DINOv2, duplicate twin renders. |
| Wave 1 (`-1`) | **`ARCH-01`** (H) | `P1DIAG-01` (H) | `X-TYPES-1` (12-22 M) | Layerized twin mask parity failure in `LayerizedDAG` (`is_output`, `mark_all_hidden_units_trained`) and `LayerizedCPPN.clone_model()`. |
| Wave 1 (`-1`) | **`P1ENG-05`** (H->M) | `P1SEVO-03` (H->M) | `ARCH-16` (M, rel.) | `CascadingExaptationRunner` missing mid-run resume, lineage `load_state_dict()`, and incomplete seed fingerprint (downgraded to M). |
| Wave 2 (`-1`) | **`P2SUB2-01`** (C) | `P2SLATE-03` (H) | `P2CORE-33` (M, rel.) | Track 2B `max_length=128 < len_max=160` truncates before length check; upper-length penalty 100% dead. |
| Wave 2 (`-1`) | **`P2SEARLY-17`** (H) | `P2SLATE-21` (H) | none | Selection-null D1/D2 leakage (`RandomNoveltyObserver.score()` inherits real BALD; D2 retains pragmatic elitism). |
| Wave 2 (`-1`) | **`P2SLATE-01`** (H) | `P2SLATE-09` (H) | none | Phase 5B & Wave C cross-family null-ref pool drops `< 266` at 10 seeds, crashing whitening fit. |
| Wave 2 (`-1`) | **`P1INFRA-02`** + **`P3SCR-11`** (H->M) | `P2SUB2-04` (H, split) | none | `P2SUB2-04` combined `P3SCR-04` (merged into `P1INFRA-02`) and `P3SCR-11` (`p3_phase0_sanity.yaml` ignored blocks, downgraded to M). |

Additional C/H-to-M/L cross-wave absorptions (recorded as aliases on their canonical C/H entries): `P1CORE-14 (M)` -> `P1ENG-01`; `P1DIAG-30 (M)` -> `P1-S-UFR-1`; `P2CORE-28 (M)` -> `PERF-09`; `TESTQA-06 (M)` -> `P2CORE-06`; `P2CORE-29 (M)` & `P2CORE-32 (L)` -> `PERF-20`; `P2SUB1-17 (M)` -> `ARCH-03`; `ARCH-07 (M, pt 1)` & `P1INFRA-33 (L, pt 2)` -> `P2SUB2-03`; `P2SUB1-37 (M)` -> `PERF-13`; `P2SEARLY-02 (H->M)` & `P2SLATE-24 (M)` -> `ARCH-14`.

### 3.1 Paper 1 Verified Critical and High Findings (28 Findings: 0 Critical, 28 High)

#### `P1CORE-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/cppn/renderer.py:L467-L472` (`CPPNRenderer.render_weight_batch`); `src/efe_picbreeder/device.py:L76`
- **Verified Root Cause**: `w_d_flat.index_add_(1, flat_dest_idx, ...)` invokes `index_add_cuda_`, which lacks a deterministic CUDA kernel under `torch.use_deterministic_algorithms(True, warn_only=False)` configured by `configure_cuda_determinism` and `launch_deterministic.py`.
- **Impact**: Deterministic CUDA runs crash with `RuntimeError` whenever `render_weight_batch` is called (weight-space sweeps, `ufr_tests.py`, `app/server.py`).
- **Concrete Fix**: Replace `index_add_` with `index_copy_` when `flat_dest_idx` has unique indices (true for all standard NEAT DAGs), falling back to a scatter-matmul for duplicate edges.

#### `P1CORE-20`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/cppn/neat.py:L191-L199,L222-L237` (`crossover`)
- **Verified Root Cause**: `RandomObserver` (`configs/baseline_random.yaml`, `configs/uniform_random_dinov2.yaml`) assigns constant `0.0` fitness to every genome, producing 100% `tie=True` in `crossover()`. The `elif tie and c2 is not None:` branch inherits the full union `|C1 u C2|` of disjoint and excess genes, whereas continuous observers (`RffBlr`, `ExactGp`, `Knn`, `Rnd`) have ~0% ties and inherit single-parent `|C1|`.
- **Impact**: Directly confounds neutral-drift topological complexity comparisons by inflating edge and node growth exclusively in uniform-random baselines.
- **Concrete Fix**: On `tie == True`, inherit each disjoint/excess gene independently with probability `0.5` so expected child size stays `0.5 * (|C1| + |C2|)`, or drop the union branch since `p1`/`p2` are already randomly swapped on ties.

#### `P1CORE-21`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/observer/offspring_efe.py:L243-L246,L359,L385` (`content_spectrum`, `_perceive`, `score`); `src/efe_picbreeder/encoder/base.py:L302`
- **Verified Root Cause**: `batch.embeddings` is single unperturbed view 0 (measurement noise variance `sigma_a^2`), not the `V`-view mean (`sigma_a^2 / V`), yet `content_spectrum()` divides `2 * mean_view_noise()` by `self.num_views` (2x under-subtraction at `V=2`) and divides by the quadratic-form normalizer before subtracting measurement noise.
- **Impact**: Systematically overestimates latent content covariance eigenvalues and distorts expected free energy scoring in `OffspringEfeObserver`.
- **Concrete Fix**: Either subtract `2.0 * self.mean_view_noise()` before dividing by the precision-weighted normalizer on single-view embeddings, or average `batch.view_embeddings.mean(dim=1)` before updating displacements so the `1/V` factor matches the estimator.

#### `P1CORE-30` (+ `PERF-16`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/observer/offspring_efe.py:L197-L295,L407-L418` (`_cholesky`, `content_spectrum`, `absorb_pairs`, `score`, `mixture_scales`)
- **Verified Root Cause**: Executes 2 full `(1024, 1024)` FP64 Cholesky factorizations per generation, uses two-solve `cholesky_solve` instead of one-solve `solve_triangular`, runs 4 unprotected Windows/MKL `(384, 384)` eigendecompositions per generation (3 identical `eigvalsh` calls inside `score()`), and calls `torch.cat(scale_history)` + `torch.quantile` 3 times per generation.
- **Impact**: Static estimate: 4x to 8x avoidable slowdown in `OffspringEfeObserver` runs on DINOv2 (`d=384, p=1024`).
- **Concrete Fix**: Cache `_chol_cache`, `_cov_evals_cache`, and `_mixture_scales_cache` invalidated only in `absorb_pairs()` and `load_state_dict()`; use `solve_triangular`; wrap CPU `eigh`/`eigvalsh` with `_cpu_eigvalsh_fast`; replace list `scale_history` with a preallocated buffer.

#### `PERF-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/diagnostics/semantic_emergence.py:L270-L363` (`CLIPSemanticScorer.__init__`, `encode_images`)
- **Verified Root Cause**: Unconditionally enters `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with no `torch.cuda.is_bf16_supported()` FP16 fallback (unlike `CLIPEncoder` and `DINOv2Encoder`), and keeps the unused CLIP text tower resident on GPU after startup encoding.
- **Impact**: Crashes on non-BF16 CUDA GPUs (T4/V100/P100) and pins ~250-500 MB of unused text-encoder VRAM.
- **Concrete Fix**: Cache `_cuda_amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16` in `__init__`; offload text tower to CPU after initial prompt encoding.

#### `P1ENG-01` (+ `P1CORE-14 (M)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-ENG-1` M)
- **Location**: `src/efe_picbreeder/engine/branching_archive.py:L1103-L1168,L1540-L1567`; `src/efe_picbreeder/cppn/genome.py:L217-L240`; `src/efe_picbreeder/diagnostics/logger.py:L161-L168`
- **Verified Root Cause**: `serialize_population()` -> `Genome.to_dict()` drops dynamic attribute `_is_elitism_clone`, and checkpoints neither save nor restore `elite_copies_barred_total` or `elapsed_wall_time_s`.
- **Impact**: Resuming a `bar_elite_copies=True` run fails to bar unmutated elite copies on the first resumed generation (breaking trajectory parity against uninterrupted runs) and misreports barred counts.
- **Concrete Fix**: Persist `_is_elitism_clone` flags (in `Genome.to_dict()` or checkpoint metadata), `elite_copies_barred_total`, and `elapsed_wall_time_s`, restoring all three in `_try_resume()`.

#### `P1ENG-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/engine/branching_archive.py:L381-L387,L449-L455` (`MultiNicheBranchingArchive.insert`)
- **Verified Root Cause**: `frontier_pool` deduplicates strictly by `genome_id != gid` (no genotype signature or CLIP cosine check), while unmutated elitism clones receive fresh genome IDs every generation.
- **Impact**: Identical elitism clones can occupy multiple or all 64 slots of `frontier_pool`, evicting distinct stepping stones (especially when `lambda_epi == 0.0`).
- **Concrete Fix**: Apply `genotype_signature` and `dedup_cos_threshold` checks to `frontier_pool` insertion, replacing a matching twin only when the new `frontier_score` improves.

#### `P1ENG-06`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]` (adjacent to open `P1-ENG-3` M)
- **Location**: `src/efe_picbreeder/engine/matched_injection.py:L63-L66`; `src/efe_picbreeder/engine/cascading_exaptation.py:L1354-L1356`
- **Verified Root Cause**: `MatchedInjectionFlatRunner._run_and_integrate_burst` clones `stepping_entry.genome.clone()` keeping its archived `genome_id`, and `_inject_burst_elite_into_population` injects an exact copy with that same ID (also omitting `burst_target_concept` / `is_burst_refined` tags).
- **Impact**: Whenever the stepping stone still occupies an outer elitism slot, `next_pop` receives duplicate `genome_id` entries, violating unique-ID invariants in lineage records and archive updates.
- **Concrete Fix**: Clone with `new_genome_id=self.tracker.next_genome_id()` and `parent_ids=(stepping_entry.genome.genome_id,)`, and register through `self.lineage`.

#### `P1ENG-22`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/engine/branching_archive.py:L1238-L1249`; `src/efe_picbreeder/engine/cascading_exaptation.py:L1467-L1478` (`_reproduce_with_branching`)
- **Verified Root Cause**: Archived branch parents are assigned synthetic fitness `top_score + tie_break_step * (idx_b + 1)` strictly greater than the #1 current-generation winner.
- **Impact**: In `neat.py:crossover()`, the strictly higher-scoring parent supplies all disjoint/excess genes, so every cross-lineage hybrid discards 100% of the current winner's newly evolved disjoint/excess topology.
- **Concrete Fix**: Assign archived branch parents `top_score` (or their re-scored/median winner fitness) so crossover breaks ties symmetrically without suppressing current-generation topology.

#### `P1DIAG-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/diagnostics/selection_growth_factorial.py:L30-L99` (`random_sparse_dag`); `scripts/run_cyclic_forgetting.py:L299-L301`
- **Verified Root Cause**: `min_conns = 2 * num_hidden + n_out - 1` overestimates the mathematical minimum edges needed for a feedforward DAG covering `H` hidden nodes and `O` outputs (`H + O`, since hidden nodes share links across chains).
- **Impact**: Callers clamp `num_conns = max(n_conns, lo)`, systematically inflating edge counts of random-DAG null controls above size-matched evolved genomes (NEAT `add_node` adds only `+1` net edge per hidden node).
- **Concrete Fix**: Set `min_conns = num_hidden + n_out` and build a random input-to-output path cover of the `num_hidden` ordered nodes before adding remaining random edges.

#### `P1DIAG-12`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-EVAL-2` / `P1-UFR-2` H)
- **Location**: `src/efe_picbreeder/diagnostics/layerize.py:L1580,L1607,L1735,L1821` (`_deduplicate_novel_maps`, `extract_layer_maps_and_pca`)
- **Verified Root Cause**: Numerator `num_novel_maps` uses `std > 1e-4` (`var > 1e-8`), whereas denominator `num_active_hidden_units` uses `var > 1e-6` (`std > 1e-3`), a 10x std / 100x variance mismatch.
- **Impact**: `novel_map_fraction_active` exceeds `1.0` whenever hidden units fall in `1e-4 < std <= 1e-3` (2026-12-22 confirmed stored values `2.0` and `1.05`, biasing the factorial G-FG table).
- **Concrete Fix**: Align both thresholds (`const_std_eps = math.sqrt(active_var_eps)`) or compute `num_active_novel_maps` strictly over the `var_h > active_var_eps` subset, returning `NaN` when the denominator is zero.

#### `P1DIAG-13`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-UFR-1` / `GAP-5-1..3` M)
- **Location**: `src/efe_picbreeder/diagnostics/layerize.py:L1330-L1454`; `src/efe_picbreeder/diagnostics/selector_ufr.py:L316-L319`; `src/efe_picbreeder/diagnostics/factorial_ufr.py:L946-L947`
- **Verified Root Cause**: All-sweep `mean_*` metrics fold inactive/zero-effect sweeps into averages alongside `B=1` vs `B=64` BF16 `base_img` rounding drift.
- **Impact**: Biases straightness and curvature in opposite directions on dead ReLU/saturated units; confirmed rank-reversing in the three-regime straightness table (`GAP-5-1`).
- **Concrete Fix**: Use `active_mean_*` in `selector_ufr.py` and `factorial_ufr.py`, record `num_active_sweeps`, and encode `base_img` inside the same sweep batch (or skip inactive sweeps).

#### `P1DIAG-14`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/diagnostics/weight_space.py:L214-L265` (`compute_axis_disentanglement`)
- **Verified Root Cause**: Drops zero-chord axes (`norms <= eps`), normalizes by active count `k` instead of total `K`, returns optimal `mean_off_diag_cosine = 0.0` when `k <= 1`, and returns optimal `axis_effective_rank_norm = 1.0` when `k == 1`.
- **Impact**: Directly rewards degenerate or dead genomes with perfect disentanglement scores.
- **Concrete Fix**: Return `float("nan")` for `mean_off_diag_cosine` and `axis_effective_rank_norm` when `k < 2`, report `num_valid_axes = k`, and normalize effective rank by total axes `K`.

#### `P1DIAG-16`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/diagnostics/rank_fidelity.py:L189-L211` (`RankFidelityProbe.measure`)
- **Verified Root Cause**: Computes `e_rff / np.maximum(e_ex, 1e-300)` across candidates without masking clamped `e_ex == 0.0` entries (while non-finite candidates contribute `0.0`).
- **Impact**: A single saturated candidate with clamped `e_ex == 0.0` and `e_rff > 0` injects `~1e+294` (which passes `np.isfinite`), destroying the mean epistemic ratio for the generation.
- **Concrete Fix**: Mask ratio calculation to finite candidates with `e_ex > 1e-12` and report ratio of means / median ratio alongside per-candidate means.

#### `P1DIAG-23` (+ `PERF-14`, rel. `P1DIAG-09 (M)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-UFR-7` / `X-PERF-3` M)
- **Location**: `src/efe_picbreeder/diagnostics/weight_space.py:L500-L607` (`DifferentiableCPPN.forward`)
- **Verified Root Cause**: Executes `O(L * P * N^2)` dense matmuls, `7 * L` `mask.any()` GPU/CPU syncs, and full `(P, N)` activation copies (also evaluating inactive activations on unmasked columns, `P1DIAG-09`) on every SGD step of `train_sgd_twin`, `factorial_ufr`, and masked forgetting.
- **Impact**: Static estimate: 6x to 15x slower than active-node depth-blocked matmuls and ~10x larger autograd activation memory.
- **Concrete Fix**: Precompute per-depth `(src_slots_d, dst_slots_d, edge_ids_d, act_groups_d)` in `__init__` and execute one `(P, src_d) @ (src_d, k_d)` matmul + per-group column slicing per depth.

#### `PERF-15`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `src/efe_picbreeder/diagnostics/metrics.py:L84-L89,L499-L508` (`_koleo_from_unit`, `IncrementalArchiveStats.koleo_entropy`)
- **Verified Root Cause**: Recomputes the full `(n, n)` float64 Gram matrix `z @ z.T` from scratch on every generation (up to 3x per generation across DINOv2, CLIP, and `run_ablations`).
- **Impact**: Static estimate: `O(G * N_max^2 * d)` (~50 GB cumulative float64 allocation churn per 256-gen seed); maintaining exact incremental `_min_dsq` for `n <= 2048` gives an estimated 50x to 100x KoLeo speedup.
- **Concrete Fix**: Maintain a 1D `_min_dsq` float64 buffer updated via rectangular `(m, n)` cross-blocks in `append()` while `n <= max_samples`, falling back to `_koleo_from_unit` only after subsampling activates.

#### `P1-S-UFR-1` (+ `GAP-3-1`, `GAP-3-2`, `GAP-3-6`, part. `P1DIAG-30 (M)`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P1-S-UFR-1` H)
- **Location**: `src/efe_picbreeder/diagnostics/selector_ufr.py:L320-L322,L348-L350`; `scripts/run_picbreeder_positive_control.py:L83-L90`
- **Verified Root Cause**: Masked-forgetting evaluations train at `forget_lr=3e-3` and aggregate `held_out_mse` / `dinov2_drift` without checking that `in_mask_mse_final < in_mask_mse_initial`.
- **Impact**: Diverging edits are silently folded into forgetting statistics (2026-12-22 confirmed divergence on 7/10 uniform-random genomes, 7/30 pixel-surprisal twins, skull `0.035`, apple `0.313`).
- **Concrete Fix**: Gate forgetting aggregation on verified edit convergence (`in_mask_mse_final < in_mask_mse_initial`) and lower `forget_lr` (e.g., `1e-4` or adaptive grid) where divergence occurs.

#### `P1SEVO-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-S-CASC-4` / `GAP-8-4` M)
- **Location**: `scripts/run_cascading_exaptation.py:L2056-L2145,L3095-L3108` (`run_single_seed`, `main`)
- **Verified Root Cause**: Passing `--eval-only --flat-matched-injection` skips the guard and re-evolves `flat_matched_injection` from scratch on every seed, and top-level `summary.json` omits `stage2_controls`.
- **Impact**: Overwrites finished matched-injection runs and wastes hours of compute under `--eval-only`, while hiding Stage 2 controls from `summary.json`.
- **Concrete Fix**: Under `--eval-only`, load fingerprint-verified `inj_dir/checkpoints/gen_{matched_flat_gens-1:04d}.pt` and include `stage2_controls_summary` in `summary.json`.

#### `P1SEVO-25`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `scripts/run_picbreeder_basis_branching.py:L215-L221` (`_analyze_genome_optics_with_raw`)
- **Verified Root Cause**: Computes `(dh_x * mx.float()).mean()`, dividing masked hue total variation by total pixels instead of active chromatic edge count `mx.float().sum()`.
- **Impact**: Confounds `chromatic_hue_tv` with `chromatic_frac` across Default HSV vs Picbreeder-exact HSV comparisons (a mostly grayscale image with severe banding scores 10x smoother).
- **Concrete Fix**: Divide by `mx.float().sum().clamp_min(1.0)` (returning `0.0` when `mx.sum() == 0`), or separate `area_weighted_hue_tv` from conditional `chromatic_hue_tv`.

#### `P1SUFR-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `scripts/analyze_human_bred_forgetting.py:L38,L66-L77` (`random_sign_flip`)
- **Verified Root Cause**: Imports `torch` transitively via `factorial_ufr` at line 38, then runs NumPy MKL BLAS `signs @ x` (`(100_000, n) @ (n,)`).
- **Impact**: Triggers Windows duplicate-OpenMP abort (`OMP: Error #15`) when NumPy links MKL and PyTorch bundles `libiomp5md.dll`; all sibling scripts moved this exact matmul to PyTorch.
- **Concrete Fix**: Replace `signs @ x` with PyTorch `((2.0 * torch.from_numpy(signs).double() - 1.0) @ torch.from_numpy(x)).numpy()`, matching `run_human_bred_control.py:212-214`.

#### `P1SUFR-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-S-CTRL-3` / `TEST-P1-11` M)
- **Location**: `scripts/analyze_shift_penalty_control.py:L150-L154,L229-L234` (`archive_in_both_renderings`, `main`)
- **Verified Root Cause**: Unconditionally reuses `analysis_per_run_cache.json` and `archive_rerender_*.pt` (with no `--resume` opt-out) without validating `--aa-factor`, input checkpoint hashes, or git commit, then stamps fresh provenance on stale results.
- **Impact**: Changing `--aa-factor` or rerunning upstream controls silently recycles stale cached numbers under a fresh provenance sidecar.
- **Concrete Fix**: Fingerprint both caches with `aa_factor`, input file SHA-256s, and git commit; invalidate on mismatch and gate reuse behind an explicit `--resume` flag.

#### `P1SUFR-05` (+ `PENDING-2`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`PENDING-2` Blocker/M)
- **Location**: `scripts/naming_study_page.html:L161-L165,L355-L358` (`keepState`, `visibilitychange`)
- **Verified Root Cause**: Two open browser tabs share `storageKey` with no `storage` listener, revision counter, or progress check; `visibilitychange -> keepState()` unconditionally writes the tab's stale in-memory state.
- **Impact**: Switching away from an older tab silently overwrites and destroys newer human rater answers stored from another tab.
- **Concrete Fix**: In `keepState()`, read stored `answers.length` (or a monotonic revision counter) first, refuse to overwrite newer progress, warn the user, and listen to `window.addEventListener("storage", ...)`.

#### `P1SUFR-33`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `scripts/run_cyclic_forgetting.py:L491-L525` (`forget_unit`)
- **Verified Root Cause**: Loads a ~600 MB FP32 CLIP ViT-B/32 per worker process (`8 x 600 MB = ~4.8 GB` RAM) and encodes every cycle even under `--group human_bred --graph-only`, where `analyze_human_bred_forgetting.py` never reads CLIP distance.
- **Impact**: Static estimate: wastes ~4.8 GB RAM and substantial CPU encoding time on unused CLIP passes in human-bred graph-only runs.
- **Concrete Fix**: Skip loading `_CLIP` and pass `embed=None` when `group == HUMAN_BRED` (or when `--no-clip` is set).

#### `PERF-17` (+ `P1SUFR-32`, `P1SUFR-35 (L)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `scripts/run_kumar_alignment.py:L240-L246,L1008-L1086` (`_train_worker`, `main`) and sibling P1 multiprocessing scripts
- **Verified Root Cause**: Spawns `ProcessPoolExecutor` workers without pre-import `OMP/MKL/OPENBLAS_NUM_THREADS` caps (causing thread oversubscription before `torch.set_num_threads(2)` executes), runs DINOv2 in FP32 without `cpu_bf16=True`, and renders `sgd_model`/`relu_model` twice for PSNR and `R^2`.
- **Impact**: Static estimate: 2.5x to 3.5x slower Stage 2 CPU sweeps plus cross-worker thread thrashing.
- **Concrete Fix**: Set `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS` before spawning workers; enable `--cpu-bf16` (default `True` on AVX-512 BF16 CPUs); cache each twin's render tensor across PSNR and `R^2`.

#### `P1-S-FORGET-1` (+ `GAP-3-5`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P1-S-FORGET-1` H)
- **Location**: `scripts/run_cyclic_forgetting.py:L114-L116` (`TASK_TIERS` vs `HUMAN_TASK_TIERS` at `L127`)
- **Verified Root Cause**: `TASK_TIERS` omits `min_weight_abs` (only `HUMAN_TASK_TIERS` sets `min_weight_abs: 1e-12`).
- **Impact**: Allows zero-weight frozen connections to be chosen as cyclic-forgetting tasks on the 4 default groups (2026-12-22 confirmed both units of `butterfly_r001` moved a `0.0` weight, shifting the headline rewired ratio from `1.38x` to `1.02x`).
- **Concrete Fix**: Add `min_weight_abs: 1e-12` (or a non-trivial active weight threshold) to every tier in `TASK_TIERS`.

#### `P1-EVAL-1`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P1-EVAL-1` H)
- **Location**: `scripts/run_selection_growth_factorial.py:L55`; `configs/default_rff_dinov2.yaml:L10`
- **Verified Root Cause**: Hardcodes `BASE_CONFIG = "configs/default_rff_dinov2.yaml"` (`color_mode: rgb`), contradicting `docs/prereg-selection-vs-growth-factorial_2026-12-15.md:11` ("Paper 1 HSV CPPN configuration").
- **Impact**: All 60 factorial runs executed in RGB rather than preregistered HSV without disclosure in the manuscript.
- **Concrete Fix**: Switch `BASE_CONFIG` to `configs/rff_dinov2_hsv.yaml` for future reruns and record a dated protocol deviation for the existing 60 RGB runs.

#### `GAP-3-3` (+ `P1-S-ABL-1`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`GAP-3-3` H)
- **Location**: `scripts/recompute_text_numbers_2026_12_22.py:L285-L301` (`selectors_against_chance`)
- **Verified Root Cause**: Subtracts DINOv2-space `uniform_random` archive spacing directly from pixel-space `pixel_surprisal` `archive_embeddings` without verifying encoder backend or dimension.
- **Impact**: Produces an invalid cross-space ratio (`0.807` mixed-space printed as `0.81 [0.76, 0.86]` vs true DINOv2-space `0.764 [0.734, 0.795]`).
- **Concrete Fix**: Assert matching encoder backend/dimension before comparing archive spacings and read the uniform DINOv2 re-encoded embeddings for `pixel_surprisal`.

#### `PENDING-1`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`PENDING-1` Blocker/M)
- **Location**: `scripts/build_naming_study.py:L143-L158,L615` (`singular`, `score_stage`)
- **Verified Root Cause**: `singular()` is not idempotent: `"womens"` normalizes to `"women"` on export and `"women"` normalizes to `"woman"` on import.
- **Impact**: `score_stage` aborts with `"synonyms_main.txt is not complete; it lacks: women face"` as soon as human answers containing `"womens face"` are scored.
- **Concrete Fix**: Make `singular()` idempotent (iterate normalization until fixed point or map `"womens"` directly to `"woman"` in the irregular table) and add an idempotence unit test.

### 3.2 Paper 2 Verified Critical and High Findings (40 Findings: 5 Critical, 35 High)

#### `P2-ENG-1` (+ `P2CORE-14 (M)`, `X-PRIOR-2-1`, `GAP-2-1`)
- **Category / Severity / Delta**: `BUG` | `CRITICAL` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P2-ENG-1` C)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/branching_archive.py:L620-L651`; `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L1541-L1575`
- **Verified Root Cause**: When a burst achieves zero gain over its stepping stone, `rebased_elite` receives a fresh `genome_id`, the archive rejects it as a `cos=1.0` duplicate of the unchanged leader, and the burst audit compares `genome_id`s rather than retaining the surviving source leader.
- **Impact**: Counts retained zero-gain bursts as lost, flipping Paper 2's H3 burst-retention clause (`13/20` -> `19/20`, `26/30` -> `29/30`; Gemma-2 `80%` -> `95%` and `60%` -> `100%`).
- **Concrete Fix**: Skip rebasing/re-insertion when burst gain is zero, or mark a burst retained whenever its source genome still leads the niche.

#### `P2SUB1-04` (+ `P2-T2A-1`, `GAP-1-1`)
- **Category / Severity / Delta**: `BUG` | `CRITICAL` | `[OPEN-FROM-2026-12-22]` (`P2-T2A-1` C; Wave 2 filed H, aligned to 2026-12-22 C)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/realizer.py:L194-L218,L571-L572` (`_EvalState.resolve_entry`, `DeterministicRealizer`)
- **Verified Root Cause**: `resolve_entry(None, LexiconSlot.ENTITIES)` silently invents unrecorded fallback lexicon words (such as `"magnet"`, `"oscillates"`, `"structure"`) when `MOD_OP` loses its primary head-noun edge or stems collide.
- **Impact**: Stored Phase 3 reference texts contain invented `"magnet"` in 42/48 texts vs 1/48 leaf lists (0/48 template texts), invalidating registered Gate 2 `Delta_comp = 0.61 vs 0.33`.
- **Concrete Fix**: Emit structured realization metadata (`realized_symbols`, `substituted_symbols`, `invented_symbols`) from `DeterministicRealizer` so `Delta_comp` scores every emitted content word, or abstain instead of inventing nouns.

#### `P2SUB2-01` (+ `P2SLATE-03`, `P2-T2B-1`, `GAP-1-4`, rel. `P2CORE-33 (M)`)
- **Category / Severity / Delta**: `BUG` | `CRITICAL` | `[OPEN-FROM-2026-12-22]` (`P2-T2B-1` C; Wave 2 filed H, aligned to 2026-12-22 C)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2b_dsl/alpha_eot.py:L91-L135,L352,L571`; `llm_efe_picbreeder/configs/phase6_track2b_dsl.yaml:L25`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/llm_sae_encoder.py:L311-L323`
- **Verified Root Cause**: `ExecValidityConfig.len_max=160` while `phase6_track2b_dsl.yaml` sets `max_length=128`, and `_tokenize_contents` clips tokens at 128 before returning `lengths`.
- **Impact**: `clens <= 128 < 160` always, making the upper-length penalty 100% dead; 71/95 stored evolved leaders are truncated and 34-38 lose the entire execution trace, contradicting the Track 2B appendix.
- **Concrete Fix**: Compute `raw_token_len` prior to truncation and raise `max_length` to at least `288` (or place execution trace before AST source and set `len_max < max_length`).

#### `PERF-05`
- **Category / Severity / Delta**: `OPTIMIZATION` | `CRITICAL` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/observer/baselines.py:L1375-L1436` (`LlmAsJudgeObserver.score_texts`)
- **Verified Root Cause**: Runs full `lm_head` over all `(B, max_s, V)` positions (up to 3.34 GB FP32) and full 256k-vocab `log_softmax`, immediately discarding `max_s - 1` positions even though `log Z` cancels identically in `logsumexp(pos) - logsumexp(neg)` and softcap commutes elementwise with slicing `<= 8` label rows.
- **Impact**: Static estimate: >2,000,000x excess `lm_head` FLOPs, ~3.34 GB transient RAM spikes, and 2x to 3x avoidable judge latency.
- **Concrete Fix**: Call backbone `self.model.model(...)`, gather `h_last` at `last_positions`, and project only through `lm_head.weight.index_select(0, label_ids)` with optional elementwise softcap.

#### `PERF-09` (+ `P2CORE-28 (M)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `CRITICAL` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/llm_sae_encoder.py:L45-L55,L81-L115,L347-L353,L626-L676`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/discrete_eot.py:L322-L336`
- **Verified Root Cause**: Scatters packed `acts_valid` into dense `(B, S, d_sae)` (~402 MB x 2 in `trimmed_top_q_pool`) only to gather rows back in a Python loop; deep-copies all 26-34 KV cache layers instead of only the active slice; re-tokenizes `V` times and issues `2*B` per-row H2D tensor copies in a loop.
- **Impact**: Static estimate: ~800 MB peak RAM waste and 1.6x to 2.5x avoidable slowdown across LLM+SAE teacher calls.
- **Concrete Fix**: Pool packed `acts_valid` directly via `torch.split(..., content_lengths.tolist())`; slice KV cache strictly to `[start_layer, end_layer)` without `copy.deepcopy`; batch-tokenize once on CPU and transfer once per batch.

#### `P2CORE-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-TEACH-2` / `X-PRIOR-2-2` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/llm_sae_encoder.py:L232-L237`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/pure_sae.py:L131-L137`
- **Verified Root Cause**: `LLMTeacherSAEEncoder.__init__` inspects `sae.parameters()` to decide `needs_cast`, but `PureTorchSAE` registers all weights strictly as buffers (`register_buffer`), so `needs_cast` is always `False`.
- **Impact**: `copy.deepcopy(sae)` never runs; `sae.to(device, dtype)` silently mutates the caller's FP32 `PureTorchSAE` in-place to BF16.
- **Concrete Fix**: Inspect `itertools.chain(sae.parameters(), sae.buffers())` when computing `needs_cast`.

#### `P2CORE-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-ENG-2` / `X-CONFIG-1` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L1519-L1531`; `llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py:L1034`; `llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py:L618`
- **Verified Root Cause**: When `reproduce_burst is None`, `_run_exaptation_burst` passes both `elitism=len(elites)` and `injected_genomes=elites`.
- **Impact**: Doubles burst elitism (cutting mutation slots in `burst_pop=24`) and bypasses `invalid_elite_mask` on unverified/NLL-blocked parents.
- **Concrete Fix**: Pass `elitism=0` whenever verified `injected_genomes=elites` is provided.

#### `P2CORE-06` (+ `TESTQA-06 (M)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/branching_archive.py:L449-L497` (`SymmetricConceptArchive.rescore_frontier`)
- **Verified Root Cause**: Passes 2D `z_stack` with `already_whitened=True` (dropping multi-view RKHS jitter `v_eot` and `alpha_nat * (-r_nat)`), uses stale coordinates for `OnlineWhitenedRffObserver`, and wraps scoring in a silent `except Exception: return 0` (silently zeroing rescoring for `RawUnwhitenedRffObserver` and `LlmAsJudgeObserver`).
- **Impact**: Distorts `pure_epistemic` (whose entire archive is `frontier_pool`) and silently reintroduces stale-BALD freeze on incompatible observers or runtime errors.
- **Concrete Fix**: Store `alea_jitter`, `r_nat`, and `raw_residual` on `ArchiveEntry`, pass them into `score_fn` respecting observer whitening mode, and narrow exception handling so bugs surface loudly.

#### `P2CORE-07`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/h4_gates.py:L146,L155-L157,L212-L216` (`_match_clause`, `_dissociation`)
- **Verified Root Cause**: `_paired`/`_ratio_of_means` intersect finite seeds across both arms, whereas `_match_clause` and `_dissociation` compute `_finite_mean(...)` on each array independently.
- **Impact**: On partial-NaN runs, mismatched seed subsets can flip `R1`, `R4`, `C5`, and `R3` GO/NO-GO gate clauses.
- **Concrete Fix**: Reuse paired common-intersection means (`cmp["mean_b"] <= cmp["mean_a"]` and joint finite masks in `_dissociation`).

#### `P2CORE-19` (+ `P2SEARLY-20 (M)`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`X-PRIOR-4-1` / `GAP-2-2` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/ufr_suite.py:L149-L162,L224-L274,L305` (`analyze_hidden_maps_and_pca`, `_unit_sym_energy_eq42`)
- **Verified Root Cause**: (1) Pass-through copies of inputs `x_0..x_5` inflate `novel_map_fraction` and symmetry counts (`L305`); (2) `_unit_sym_energy_eq42` omits centering `v` and `vt`, adding `4*mu^2` DC bias on uncentered raw and output symmetry energies.
- **Impact**: Accounts for most of Track 1's reported "3x to 5x" novel-map gap (`4.09, 4.95, 3.09` drop to `1.27, 1.34, 1.44` without pass-throughs) and biases symmetry metrics on nonzero-mean maps.
- **Concrete Fix**: Center `v` and `vt` by the shared orbit mean `mu = 0.5 * (v.mean() + vt.mean())` inside `_unit_sym_energy_eq42` and compute `novel_map_fraction` strictly over trained/novel hidden units.

#### `P2CORE-21`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:L1116-L1155`; `llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py:L1438-L1446`
- **Verified Root Cause**: `run_gcg_discrete_swap` uses zero embedding-gradient guidance (`grad_e L`), performing pure uniform random token swaps (`rng.randrange`, `rng.choice(pool)` over 2,048 words in Phase 3B or full 256k vocab by default).
- **Impact**: Mislabels a weak gradient-free random swap baseline as GCG (Zou et al. 2023), inflating the apparent continual-edit advantage of Track 2A.
- **Concrete Fix**: Implement first-order gradient-guided top-k token proposal (`-grad @ W_embed.T`), or rename the baseline explicitly to `random_discrete_swap`.

#### `P2CORE-27`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/concept_curator.py:L364-L415,L468,L610-L635` (`curate_concept_bank`)
- **Verified Root Cause**: Pass 1 runs full `d_sae` `encode_batch(..., concept_idx=None)` and immediately runs `sae.encode(h_valid, concept_idx=None)` a second time on identical tokens; Stage 6 `diffmean_anchor_examples` runs unchunked full SAE encode and discards `sae_pooled`.
- **Impact**: Static estimate: ~2x redundant 16k/32k SAE matrix-multiplication work during concept bank curation.
- **Concrete Fix**: Add `run_sae: bool = True` to `encode_batch`; pass `run_sae=False` in Pass 1 and Stage 6 and run `sae.encode(h_valid)[:, :width_limit]` once.

#### `PERF-18`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/layerize_dag.py:L492-L505` (`DifferentiableDAG.forward`)
- **Verified Root Cause**: Nested Python edge loops launch `O(E)` tiny scalar-mul/add kernels and `O(E)` autograd nodes on every forward pass across Paper 2 Track 1/3 twins and Paper 3/4 routers.
- **Impact**: Static estimate: 5x to 15x slower router forward/backward passes, especially launch-bound on CUDA.
- **Concrete Fix**: Precompute per-depth sparse-support `(src_idx, dst_local, edge_ids, bias_idx, act_groups)` buffers in `__init__` and execute one matmul per depth.

#### `PERF-20` (+ `P2CORE-29 (M)`, `P2CORE-32 (L)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/observer/rff_blr_batch.py:L437-L470`; `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L1135-L1290`; `llm_efe_picbreeder/src/llm_efe_picbreeder/observer/baselines.py:L1119,L1173-L1176`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/whitening.py:L375-L379`
- **Verified Root Cause**: `update()` whitens and RFF-projects all `B=48` candidates before slicing `M=6..8`; `Track2CascadingRunner` recomputes whitening+RFF 4x/gen on identical residuals; `FrozenWhiteningProjection.transform` pins `_mu_ref`/`_w_white` on CPU forcing GPU->CPU->GPU transfers; `WhitenedAsalKnnObserver.select_batch_parents` whitens twice.
- **Impact**: Static estimate: 3x to 5x avoidable observer overhead plus CUDA host-device roundtrips.
- **Concrete Fix**: Slice `selected_indices` before `compute_psi_and_aleatoric`; cache `(z_mean, psi, alea)` across generation steps; cache whitening matrices per device; keep k-NN archive on device.

#### `ARCH-03` (+ `P2SUB1-17 (M)`, rel. `P2SUB1-01 (M)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L551-L579`; `concept_dag.py:L1900-L1910`; `program_ast.py:L2375-L2386`; `llm_mutator.py:L1110-L1121`
- **Verified Root Cause**: All three Track-2 substrates strip `is_burst_refined=False` on zero-mutation outer elitism clones, and `Track2CascadeLineageTracker.register_offspring()` omits Paper 1's `VE-02` `_is_elitism_clone` preservation block.
- **Impact**: Unmodified elitism copies of an in-burst shifted elite can register as true outer cross-concept cascades (`outer_cascade_count` / `final_top1_outer_cascades`).
- **Concrete Fix**: Tag zero-mutation elitism clones with `_is_elitism_clone = True` in all Track-2 substrates and port Paper 1's `VE-02` preservation check into `Track2CascadeLineageTracker.register_offspring()`.

#### `P2SUB1-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/concept_dag.py:L1634-L1683` (`crossover`)
- **Verified Root Cause**: Checks `expected_roles` against `p1` unconditionally (`L1652`) even when `child.nodes[nid]` came from `p2` with a different `macro_id`, and `incomplete_macros` pruning (`L1676-L1681`) runs a single non-iterative pass.
- **Impact**: Corrupts macro role validation on cross-macro crossovers and leaves downstream `MACRO_CALL` nodes dangling when an upstream macro is pruned.
- **Concrete Fix**: Track `macro_node_source[nid]` per node and iterate `incomplete_macros` pruning to fixed point.

#### `P2SUB1-05`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`P2-T2A-1` C)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/realizer.py:L985-L1102` (`extract_leaf_texts`)
- **Verified Root Cause**: Defaults `include_operators=False` (omitting `MOD_OP.symbol_id` adjectives), skips `max_words` truncation, 2-adjective cap, pronoun pass-through, and `ctx_units[1:]` drop, and walks all edges on missing macro instead of `edges[0]`.
- **Impact**: `extract_leaf_texts(dag)` systematically diverges from the actual words emitted by `DeterministicRealizer.realize(dag)`, biasing `Delta_comp(g)`.
- **Concrete Fix**: Derive `extract_leaf_texts` from a trace of `_realize_impl` collecting the exact `LexiconEntry.surface` tokens kept before final sentence return.

#### `P2SUB1-06` (+ `PERF-03 (pt 1)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_llm_mutator/llm_mutator.py:L555-L598` (`BaseLLMMutator._precompute_prefix_caches`)
- **Verified Root Cause**: Constructs `p_tensor = torch.tensor([p_ids], dtype=torch.long)` on CPU without `device=model_dev` and passes it directly into `self.model(...)`.
- **Impact**: Immediate CUDA device-mismatch `RuntimeError` during `__init__` on any GPU host.
- **Concrete Fix**: Resolve `model_dev = next(self.model.parameters()).device` once in `__init__` and place `p_tensor` on `model_dev`.

#### `P2SUB1-28`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L546-L555` (`build_seed_bridge_dataset`)
- **Verified Root Cause**: Sets router input `X` to ZCA-whitened `(H - mu_ref) @ W_enc_8`, which is an invertible linear transform of the exact 8 target SAE encoder columns rather than an unsupervised early-layer basis.
- **Impact**: Track 3 solves a target-aligned supervised mapping rather than discovering concepts from unsupervised early-layer features like Track 1.
- **Concrete Fix**: State this explicitly in Track 3 docstrings and paper text, and add an ablation using unsupervised PCs of an earlier layer or full `H_L17` PCs independent of `W_enc_8`.

#### `P2SUB2-03` (+ `ARCH-07 (M, pt 1)`, `P1INFRA-33 (L, pt 2)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/configs/phase5b_tier2_and_horizon_10seed.yaml:L143`; `phase5b_tier2_and_horizon_l8.yaml:L141`; `run_phase5b_tier2_and_horizon.py:L3500-L3504`
- **Verified Root Cause**: Both `_10seed` and `_l8` configs point `shared_prep_pt` into the base 5-seed directory (`phase5b_tier2_and_horizon/runs/gemma2_2b_shared_prep.pt`), and the script loads/writes that path directly.
- **Impact**: Breaks output isolation between 5-seed, 10-seed, and `l8` runs, risking stale reuse or cross-campaign writes/races.
- **Concrete Fix**: Point `shared_prep_pt` inside each config's own `output_dir/runs/gemma2_2b_shared_prep.pt`.

#### `P2SUB2-19`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P2-T2B-12` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2b_dsl/executor.py:L415-L433,L631-L648` (`execute_program_ast`, `render_execution_trace`)
- **Verified Root Cause**: Degeneracy/entropy checks evaluate the full 16-element `seq_quant` and 8x8 8-level grid, whereas `render_execution_trace(..., compact_grid=True)` subsamples `seq_quant[::2]` and `rows_4lvl[::2]` (4-level palette).
- **Impact**: Period-2 sequences and odd-row patterns render completely constant (fatal in `trace_only` audits) while passing `r_exec == 0.0`.
- **Concrete Fix**: Run degeneracy and entropy checks on the rendered trace when `compact_grid=True`, or disable stride-2 subsampling for `trace_only` audits.

#### `PERF-13` (+ `P2SUB1-37 (M)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_llm_mutator/llm_mutator.py:L679-L805,L860-L920` (`_generate_with_prefix_kv`, `apply_batch_mutations`)
- **Verified Root Cause**: Runs 4 sequential per-operator decode loops (missing cross-operator batching and active-row pruning), deep-copies `base_kv`, calls `torch.cat(generated)` inside the loop, reallocates `full_attn` every step, and bounces `sample_probs` GPU->CPU->GPU every step.
- **Impact**: Static estimate: 2.5x to 3.5x avoidable slowdown in Phase 3B / Track-2A mutations.
- **Concrete Fix**: Preallocate `full_attn_buf` and `gen_buf`; port `UnifiedBatchLLMMutator`'s unified KV-batching + active-row pruning (with CUDA device fixes and abbreviation-safe sentence stopping) into `BaseLLMMutator`.

#### `P2-T2A-2` (+ `GAP-1-2`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P2-T2A-2` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/concept_dag.py:L1393-L1410` (`mutate_toggle_or_prune`)
- **Verified Root Cause**: `mutate_toggle_or_prune` has no guard preventing removal or toggling of a `MOD_OP` node's primary head-noun input edge.
- **Impact**: Feeds orphaned `MOD_OP` nodes directly into `P2SUB1-04`'s invented fallback nouns (`"magnet"` in 42/48 reference texts).
- **Concrete Fix**: Exclude the primary head-noun incoming edge of active `MOD_OP` nodes from toggle/prune candidates.

#### `P2-T2A-3` (+ `GAP-1-3`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P2-T2A-3` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/concept_dag.py:L1569-L1583` (`crossover`)
- **Verified Root Cause**: Adds the edge currently under test into `p1_occupied`, so whenever an edge is enabled in the fitter parent and disabled in the other parent, the occupancy check always evaluates true and disables the edge.
- **Impact**: Damages ~48% of Track 2A concept-graph children during crossover, severing required inputs.
- **Concrete Fix**: Exclude the edge under test (`innov`) when checking `p1_occupied` for its target role slot.

#### `P2-T2B-2` (+ `GAP-1-5`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P2-T2B-2` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2b_dsl/program_ast.py:L2151-L2172` (`crossover_program_ast`)
- **Verified Root Cause**: Identical self-occupancy bug as `P2-T2A-3` in Track 2B AST crossover.
- **Impact**: Damages ~35% of Track 2B children; 59/95 stored evolved leaders lack a required operand vs 0/24 random programs.
- **Concrete Fix**: Exclude the candidate edge under test from the occupied-slot check before disabling it.

#### `P2-T3-1`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P2-T3-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L2603-L2613`
- **Verified Root Cause**: Selects Phase 7 localized-edit slots purely from `burst_slots + all_slots` metadata without checking whether the router learned the channel (`R^2`).
- **Impact**: 10 of 40 concept channels are unlearned in stored runs; 2 of 5 seeds apply the "localized edit" to an unlearned channel.
- **Concrete Fix**: Filter candidate edit slots to channels meeting a minimum learned `R^2` threshold (and report the count of unlearned channels explicitly).

#### `P2SEARLY-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-S-012-1` / `X-STATS-2` H)
- **Location**: `llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py:L2079-L2115` (`write_phase2_report`)
- **Verified Root Cause**: Helper `_w` reads nonexistent keys `wins_a`/`wins` instead of `a_wins` (defaulting to `0`).
- **Impact**: Every win count in Section 3 of every generated Phase 2 diagnosis report prints as `0/5`, contradicting Section 2 tables.
- **Concrete Fix**: Read `d["a_wins"]` (raising `KeyError` on missing key instead of silently defaulting to `0`).

#### `P2SEARLY-16`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-S-5B-1` / `GAP-2-6` H)
- **Location**: `llm_efe_picbreeder/scripts/replot_paper2_figures.py:L561-L576` (`plot_scaleup`, Panel E)
- **Verified Root Cause**: Plots `asym_containment / mean(p_k)` with a reference line `axhline(1.0)` labeled `"independent features"`, whereas for independent features with heterogeneous marginal rates `p_k`, `E[max(p_i, p_j)] = mean(p_k) * (1 + Gini(p))` (~`1.3` to `1.5`).
- **Impact**: Plotted ratios of `1.36` and `1.39` appear to show excess co-firing above independence when they fall right on the true independent null.
- **Concrete Fix**: Compute the exact marginal-matched independent null `mean_{i<j} max(p_i, p_j)` (or column-permuted null) and plot ratios against that null.

#### `P2SEARLY-17` (+ `P2SLATE-21`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P2-S-3-11` Sec 4)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L970-L1010,L1107-L1150,L1749-L1756,L1864-L1870`; `run_phase3b_deepity_cure.py:L711-L713`; `analyze_selection_null.py:L60-L66`
- **Verified Root Cause**: `RandomNoveltyObserver` does not override `score()`, so real BALD still drives Tail-NLL top-K gating and `rescore_frontier` in selection-null Arm D1; Arm D2 retains pragmatic elitism (`u_eot_sd`) and gen-0 Arm A fallback; `RecordingRunner` drops non-adjacent archive-parent edges.
- **Impact**: Arms D1 and D2 are not clean random-novelty / selection-null controls, biasing null-baseline comparisons.
- **Concrete Fix**: Override `score()` in `RandomNoveltyObserver` to return random scores for preliminary ranking and frontier rescoring; disable pragmatic elitism in D2 (or document it); record archive-parent edges in `RecordingRunner`.

#### `P2SEARLY-18`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-S-3-1` H)
- **Location**: `llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py:L1678-L1725,L2195-L2218` (`collect_native_archive_elites`, `evaluate_h2_quantitative_gates`)
- **Verified Root Cause**: Collects `pure_epistemic` exclusively from `frontier_pool` (hard-capped at `64`), whereas multi-niche arms collect from `niches` (up to `768`).
- **Impact**: Invalidates the like-for-like niche comparison (`39.0 vs 9.2 = 4.24x`) and archive diversity metrics (`vendi_cosine`, `koleo_entropy`, `rbf_gram_erank`).
- **Concrete Fix**: Match archive capacity for `pure_epistemic` or evaluate all arms on an equal-size reservoir / `N=64`-matched subsample alongside full native archives.

#### `P2SEARLY-19`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_track1_random_graphs.py:L513-L547,L679` (`gap_comparison`)
- **Verified Root Cause**: Filters `evolved` and `rewired` rows independently (`keep(row, kind)`) instead of requiring both sides of an elite pair to pass parity.
- **Impact**: Breaks elite-level pairing in the parity-filtered sensitivity check (70/88 slots in stored report), biasing `D = g_rewired - 0.5 * g_evolved`.
- **Concrete Fix**: Require `keep(row, "evolved") and keep(row, "rewired")` before appending either side for `row`.

#### `P2SLATE-01` (+ `P2SLATE-09`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-S-5B-2` / `X-PRIOR-2-3` H; Wave 2 filed C, verified H)
- **Location**: `llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py:L2020-L2024,L3665-L3672`; `run_wave_c_p2_p3_reverify.py:L777`
- **Verified Root Cause**: `cf_used_pos` unions top-12 passages across 3 SAEs (383 concepts) from `n_ref=1024`, leaving 350-368 null passages at 5 seeds; at 10 seeds, dropping below `266` crashes `FrozenWhiteningProjection.fit`, and the fallback recomputes the exact same set difference.
- **Impact**: 10-seed Phase 5B campaigns risk crashing after all evolution runs complete.
- **Concrete Fix**: Add a disjoint half-split fallback (`ref_texts[:512]` for positive probes, `ref_texts[512:]` for null whitening/probes) whenever `len(null_ref) < 266`.

#### `P2SLATE-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-T2B-7` / `TEST-LLM-2` M; Wave 2 filed C, verified H)
- **Location**: `llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py:L1500-L1512,L1957-L1972` (`write_phase6_report`)
- **Verified Root Cause**: Reads nonexistent keys `arm_summary` and `verdict` instead of `arms` and `go_nogo`.
- **Impact**: Section 6 ("Scientific Diagnosis") of every Phase 6 Markdown report emits `UNKNOWN (0/0 gates passed)` and `N/A` for all metrics, contradicting Section 1 and `summary.json`.
- **Concrete Fix**: Read `summary["arms"]` and `summary["go_nogo"]` directly.

#### `P2SLATE-04` (+ `PERF-03 (pt 2)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`P2-S-5B-4` M)
- **Location**: `llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py:L385-L510` (`UnifiedBatchLLMMutator._generate_unified_batch`)
- **Verified Root Cause**: Hardcodes CPU tensors (`op_idxs`, `suf_ids`, `cur_finished`) and `Generator("cpu")`, omits `cache_position`, casts `int(eos_token_id)` (failing on list EOS), stops unconditionally on punctuation at `step_i >= 11` (diverging from `BaseLLMMutator`), and performs per-row `.item()` syncs + per-step `torch.cat`.
- **Impact**: Crashes immediately on CUDA, breaks list-EOS models, adds decode sync overhead, and breaks mutation parity with `BaseLLMMutator`.
- **Concrete Fix**: Place all tensors and `Generator` on `model_dev`, support list `eos_token_id`, pass `cache_position`, batch `.tolist()`, preallocate `full_attn`, and reuse `BaseLLMMutator`'s sentence-boundary stopper.

#### `P2SLATE-05`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-S-5B-4` / `P2-T2A-6` M)
- **Location**: `llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py:L517-L636` (`UnifiedBatchLLMMutator.apply_batch_mutations`)
- **Verified Root Cause**: 1.25x oversampling substitutes failed slots from `spares_by_op` or `spares_any`, distorting parent lineage, `op_counts`, `total_generated`, and `total_clean_first_try`, and omits `is_copy` on retries.
- **Impact**: Silently alters parent-child lineage records, operator distribution, and copy filtering compared to `BaseLLMMutator`.
- **Concrete Fix**: Retry failed slots strictly with their requested `(op_name, pa, pb)`, enforce `is_copy` on retries, and log actual emitted operator/decode totals.

#### `P2SLATE-10`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P2-T3-3` M)
- **Location**: `llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py:L779,L822-L825,L1269,L1281`; `shared_concept_router.py:L2546-L2552`
- **Verified Root Cause**: Column `"Incompat XOR Adam: Outside-Mask MSE"` prints `other_channels_forgetting_mse` (the untouched 4 channels) rather than `same_channel_outside_mse`, and the gate rewards higher untouched-channel drift.
- **Impact**: Mislabels untouched-channel leakage as outside-mask drift on the 4 entangled XOR channels in Phase 7 reports and gates.
- **Concrete Fix**: Label the column `"Incompat XOR Adam: Untouched-4 MSE"` and report `same_channel_outside_mse` in a separate column and gate check.

#### `P2SLATE-19`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`GAP-2-3` M)
- **Location**: `llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py:L1532-L1625`; `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:L548,L612`
- **Verified Root Cause**: (1) Continual-edit audit seeds Track-2A with already-evolved `target_ref` while GCG/Direct start cold from neutral seeds; (2) `_aggregate_method_summary` includes edit 0 (`prev_forget=0.0`) in the `/n` denominator.
- **Impact**: Warm-start asymmetry favors Track-2A, and including edit 0 deflates printed `"Loss on earlier edits"` by 20% (`0.039, 0.042, 0.286, 0.173` should be `0.049, 0.052, 0.357, 0.217`).
- **Concrete Fix**: Match initialization across continual-edit methods (reporting cold-start and warm-start separately) and divide `mean_prev` by `len(steps) - 1` (excluding edit 0).

#### `P2SLATE-20`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P2-S-012-10` M)
- **Location**: `llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py:L675-L682,L814-L817,L1168-L1174,L1244,L1254-L1257`; `shared_concept_router.py:L2139-L2149`
- **Verified Root Cause**: Proposition 6 Go/No-Go gate, tables, and figures compare optimizer-step-dependent `*_awaken_frac` across Adam vs SGD, directly violating `shared_concept_router.py:2139-2145`'s warning to use `*_grad_support_frac`.
- **Impact**: Makes `prop6_adam_vs_sgd_awakening_confirmed` largely true by Adam-vs-SGD step-size scaling rather than gradient support.
- **Concrete Fix**: Switch the Prop. 6 gate, tables, and figures to `step1_wL_row_grad_support_frac`, `step1_active_grad_support_frac`, and `step2_cascade_grad_support_frac`.

#### `PERF-10` (rel. `P2SLATE-29 (L)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py:L440-L470,L538-L553`; `llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py:L735-L845`
- **Verified Root Cause**: `SharedBankTeacherCache` encodes view 1 (`vb1`) unconditionally even when `eot_views == 1`; `_tail_nll` re-encodes with `concept_idx=None` (full 16k/32k SAE) only to discard `sae_pooled`; `vb0` passes `return_dark_matter=True` even when `eta_dm == 0.0`.
- **Impact**: Static estimate: ~1.9x avoidable cost on `V=1` arms and 25% to 50% wasted SAE compute on NLL misses and zero-dark-matter runs.
- **Concrete Fix**: Populate view 1 lazily when `n_v == 2`, pass `run_sae=False` inside `_tail_nll`, and gate `return_dark_matter` on `nat_cfg.eta_dm > 0.0`.

#### `ARCH-14` (+ `P2SEARLY-02 (H->M)`, `P2SLATE-24 (M)`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P2-S-012-12` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/ufr_suite.py:L1189-L1195`; `run_phase1_track1_ufr.py:L1367,L1465-L1467`; `run_phase2_observer_ablation.py:L1984,L2013`; `run_phase6_track2b_dsl.py:L1855-L1857`; `run_phase7_shared_bridge.py:L1173,L1290-L1292`; `scripts/score_names_forced_choice.py:L201-L226`
- **Verified Root Cause**: `paired_seed_stats` computes analytical paired Student-t 95% CIs (ignoring `n_bootstrap`), yet four Paper 2 report generators still label them `"10,000-resample paired bootstrap 95% CIs"` and hardcode `5-seed`/`2^5` prose even on 10-seed runs; meanwhile `score_names_forced_choice.py` still computes an unstudentized small-`R` percentile bootstrap.
- **Impact**: Generated Paper 2 reports make factually false methodological claims about interval estimation, and `score_names_forced_choice.py` risks nominal undercoverage at `R=5`.
- **Concrete Fix**: Update all four Paper 2 report templates to `"paired Student-t 95% CI"` with dynamic `len(seeds)` / `2**n` strings and record `"ci_method": "paired_t"`; replace or document the small-`R` percentile bootstrap in `score_names_forced_choice.py`.

### 3.3 Paper 3 Verified Critical and High Findings (27 Findings: 3 Critical, 24 High)

#### `P3LIB-15` (+ `P3-SUITEB-LIB-1`, `GAP-6-2`)
- **Category / Severity / Delta**: `MATH/STATS` | `CRITICAL` | `[OPEN-FROM-2026-12-22]` (`P3-SUITEB-LIB-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L1118-L1350` (`_generate_t2..t5_*_rows`)
- **Verified Root Cause**: 40/40 `T3` continuations start with `"Therefore, by "` (3 of 4 scored tokens = 75% constant boilerplate), 40/40 `T2` and `T4` start with `"a "` / `"an "`, and 14/16 `T5` test items start with 4 modal verbs.
- **Impact**: A constant four-token predictor ignoring the prompt achieves 35.7% top-1 accuracy on the 6-task stream (79.7% on `T3`, 46.9% on `T1`), meaning most reported continual-learning accuracy lift reflects format memorization.
- **Concrete Fix**: Move fixed connectives into prompts or diversify opening syntax so all 4 scored tokens carry premise-dependent content, and report the constant-token majority floor beside every headline accuracy table.

#### `P3LIB-16` (+ `X-PROTO-1`, `P3-SUITEB-LIB-10`)
- **Category / Severity / Delta**: `MATH/STATS` | `CRITICAL` | `[EXPANDED]` (`X-PROTO-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_b_protocol.py:L971-L1045,L1182-L1265` (`score_h4_cell`, `score_p3_h5`)
- **Verified Root Cause**: `score_p3_h5` divides raw `cur_top1_t1_t6` with zero check for lift above frozen base, and `score_h4_cell` never checks matched `ce_drop` despite registering P3-H4 "at matched target CE drop".
- **Impact**: A dormant, zero-learning adapter can obtain `VERDICT_GO` on both `P3-H4` and `P3-H5` while comparators actually learn the tasks.
- **Concrete Fix**: Require `cur_lift_t1_t6 > 0` and compute 90%/80% retention ratios on lift-above-base `(sp - base) / (cmp - base)` in `score_p3_h5`, and enforce matched `ce_drop` in `score_h4_cell`.

#### `PERF-07`
- **Category / Severity / Delta**: `OPTIMIZATION` | `CRITICAL` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L970-L1060,L1538-L1560`; `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L1705-L1767`
- **Verified Root Cause**: Executes 3 redundant 256k-vocab `log_softmax` + `.exp()` passes per candidate (twice on static `base_logits` plus twice on `out_act.logits`) inside a sequential 1-candidate-at-a-time live-tail loop.
- **Impact**: Static estimate: ~262 MB redundant FP32 bandwidth per pass; precomputing static base log-probs and chunk-batching active rows across candidates yields an estimated 1.8x to 3.0x Suite A evolution speedup.
- **Concrete Fix**: Cache `(base_log_probs, base_probs, base_nll_row, base_ent_row)` once per split, compute `g_lp = F.log_softmax(out_act.logits.float(), dim=-1)` once per candidate, and chunk-batch active candidate rows into `batch_size=32..64`.

#### `P3LIB-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]` (Wave 2 filed C, verified H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_b_protocol.py:L504-L595,L666-L677,L1410-L1434`; `p3_suite_a_protocol.py:L999-L1075,L1185-L1208,L1860-L1895,L2280-L2326`
- **Verified Root Cause**: Index tensors (`probe_idx`, `idx`, `skills_row`, `q_basis`, `off_chan_mask`, `ell_pos`, `ell_neg`) and `b_lp` in `guard_row_reason` are constructed on CPU while indexed tensors live on `runner.device`.
- **Impact**: Suite A and Suite B crash immediately on CUDA with device-mismatch `RuntimeError`.
- **Concrete Fix**: Place index and mask tensors on the target tensor's device (`idx.to(t.device)`, `device=runner.device`) and align `b_lp = b_lp.to(g_lp.device)`.

#### `P3LIB-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/tail_runner.py:L626-L666,L673-L757` (`_fp32_head_params`, `project_logits`, `cache_prefix`, `cache_prefix_texts`)
- **Verified Root Cause**: `cache_prefix` lacks an `fp32_head` parameter; `_fp32_head_params` checks `cache[2] is not w_src` (missing device changes after in-place `.to(device)`); `project_logits(..., fp32_head=True)` lacks `autocast(enabled=False)` and falls back to BF16 `LayerNorm`.
- **Impact**: Mixing `fp32_head=True` with BF16 cached base logits introduces a `1e-4` to `1e-3` KL floor even on an identity graft, and device moves yield stale cached weights.
- **Concrete Fix**: Add `fp32_head: bool = False` to `cache_prefix`/`cache_prefix_texts`, verify `cache[0].device == w_src.device`, and wrap the FP32 norm+head block in `torch.amp.autocast(..., enabled=False)`.

#### `P3LIB-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/baselines_graft.py:L929-L1050` (`_RewiredGraphRouter`, `RandomSparseMaskControl`)
- **Verified Root Cause**: Applies `output_init_scale=0.05` strictly to the final layer (leaving shallow evolved outputs 20x hotter), permits `randperm(w_in)` to wire through carried output slots, fails to override `num_trainable_parameters()`, and omits `.to(device)` on `coords` in `forward()`.
- **Impact**: Breaks deadzone parity, distorts T0 distillation and initial off-topic dormancy, misreports trainable parameter count, and crashes on CUDA.
- **Concrete Fix**: Apply `output_init_scale` to every evolved output row regardless of depth, exclude carried output slots from rewiring inputs, override `num_trainable_parameters()`, and move `coords` to module device.

#### `P3-LIB-1`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P3-LIB-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/baselines_graft.py:L929-L980,L1008-L1016` (`_RewiredGraphRouter`)
- **Verified Root Cause**: Preserves only in-degree per neuron when rewiring random sparse controls without guaranteeing paths to output nodes.
- **Impact**: Disconnects >50% of hidden units from outputs (~15-48 live params vs ~36-82 in evolved graphs; ~28 vs ~61 mean), handicapping the random-sparse control in Suite B.
- **Concrete Fix**: Enforce output reachability (or preserve both in-degree and non-zero out-degree to downstream output ancestors) during rewiring.

#### `P3LIB-17`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P3-SUITEB-LIB-3` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L627-L652`; `p3_suite_a_protocol.py:L2344-L2367,L3541-L3595,L3725-L3740`
- **Verified Root Cause**: `P3-H3` compares 2-split `ufr_efe_graft` (trained on `evo_v0 + evo_v1`, which exposes `test_para`'s syntax) against 1-split `no_eot_v1` (0% `test_para` syntax) rather than data-matched `no_eot_pooled_v2`; `gap == 0` with negative lift yields `+inf` wins; templates contain singular/plural grammar errors.
- **Impact**: Confounds the `ddof=0` EoT operator with 2x data volume and syntactic template exposure in `P3-H3`.
- **Concrete Fix**: Make `no_eot_pooled_v2` the primary `P3-H3` comparator, require `a_test_para_lift > 0` before awarding a `gap == 0` win, and fix template agreement.

#### `P3LIB-18`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P3-SUITEA-11` / `P3-SUITEB-LIB-7` / `X-RNG-8` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L824-L846,L1031-L1054,L1425-L1459,L1521-L1645`
- **Verified Root Cause**: `_expand_split_disjoint_rows` repeats every `(stem, continuation)` pair under two shared framings (only 16 independent test items in B2, 8 in `B1_incompat`), `B1_incompat` has `n_val=0`, `B1_compat` reuses `T1` verbatim, and WikiText load errors silently fall back to synthetic prose.
- **Impact**: Overstates effective per-prompt sample size by 2x, allows prefix shortcuts, blocks held-out validation on `B1_incompat`, and risks silent synthetic fallback.
- **Concrete Fix**: Use disjoint framings across splits (or report `effective_n = 16`), add a `val` split to `B1_incompat`, hash Suite A continuations in `verify_zero_leakage`, and fail loudly on WikiText load errors.

#### `P3LIB-19`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P3-SB-G3-8` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L1844-L1855,L2281,L2358-L2359,L3125-L3144,L3214-L3219`
- **Verified Root Cause**: Computes arithmetic mean `0.5 * (ppl_std + ppl_para)` (AM-GM upward bias), uses split-mean `P_nat` with `nu_hi=8.0`, and scores `on_nlls` on prompt+completion with an unnormalized `PPL > 1000` collapse cutoff.
- **Impact**: Distorts P3-H1 fluency gating and under-detects completion fluency collapse via prompt dilution.
- **Concrete Fix**: Compute `a_test_ppl_ratio = math.exp(pooled_graft_nll - pooled_base_nll)`, average per-prompt `P_nat`, and score `on_nlls` strictly over the completion token slice.

#### `P3LIB-20`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_b_protocol.py:L1131-L1179,L1244-L1255` (`_matched_dominance`)
- **Verified Root Cause**: `loreft_r1` is in `H5_KILL_DOMINATORS` but absent from `H5_SWEPT_DOMINATORS`, forcing `_matched_dominance` into `trained_point` mode (`c_bwt >= s_bwt and c_kl <= s_kl`) with zero check on `c_lift >= s_lift`.
- **Impact**: An early-stopped near-identity `loreft_r1` (`c_lift ~ 0`, `c_bwt ~ 0`, `c_kl ~ 0`) can trigger the `P3-H5` NO-GO kill rule even when `Sparse-DAG` achieves much larger task lift.
- **Concrete Fix**: Require `c_lift >= s_lift` (or `c_top1 >= s_top1`) in the `trained_point` dominance branch, or include `loreft_r1` in `H5_SWEPT_DOMINATORS`.

#### `P3LIB-21`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L2056-L2092` (`build_and_train_baselines`)
- **Verified Root Cause**: Fits CAA and CAST vectors exclusively on `seq_len - 4 : seq_len` (continuation tokens, excluding prompt context).
- **Impact**: During autoregressive generation prefill (prompt only) and first-token scoring (`L - 5`), continuation tokens do not exist yet, impairing CAA/CAST baseline triggering.
- **Concrete Fix**: Fit CAA and CAST on prompt-ending or full-prompt `content_mask` tokens (`[1 : seq_len - n_cont]`).

#### `P3LIB-27`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P3-SUITEA-10` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L720-L722,L4720-L4746` (`cache_prompt_continuation_split`, `run_suite_a`)
- **Verified Root Cause**: Stores unused `base_probs` and redundant `base_log_probs` alongside `base_logits` in FP32 (~4+ GB wasted), and holds BF16 and FP32 runners resident simultaneously (~15.6 GB on Gemma-2-2B).
- **Impact**: Static estimate: 4 to 8 GB avoidable peak RAM/VRAM usage and 15% to 20% slower split caching and slicing.
- **Concrete Fix**: Drop `cache.base_probs` and redundant `base_log_probs` (keeping lazy `base_probs` property), and separate BF16 training/evolution from FP32 evaluation so both model copies are never resident simultaneously.

#### `P3-SUITEB-LIB-2`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P3-SUITEB-LIB-2` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L863-L876`
- **Verified Root Cause**: Suite A `test_std` (`rows[36:44]`) and `test_para` (`rows[44:52]`) contain completely disjoint items rather than paraphrases of identical items.
- **Impact**: The `P3-H3` "paraphrase gap" compares different items, not rewordings of the same prompts.
- **Concrete Fix**: Construct `test_para` as matched paraphrases of the exact items in `test_std` (preserving item pairing).

#### `P3-SUITEA-1`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P3-SUITEA-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L3361-L3367,L3655`
- **Verified Root Cause**: P3-H1 imposes an absolute `<= 15%` generation collapse kill rule that the unedited Gemma-3 base model itself fails (50% base collapse vs 40% graft collapse).
- **Impact**: Produces false P3-H1 kill triggers even when the graft improves over the frozen base model.
- **Concrete Fix**: Gate P3-H1 collapse relative to base collapse (`graft_collapse <= base_collapse + margin`) alongside absolute diagnostic reporting.

#### `P3-SUITEA-2`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P3-SUITEA-2` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L1744-L1748`; `p3_suite_a_protocol.py:L2358,L3646`
- **Verified Root Cause**: P3-H1's "fluency gate" `ppl_ratio` equals `exp(-lift)` on the exact 4 target tokens, and `P_nat` evaluates gold continuation NLL rather than external language fluency.
- **Impact**: Conflates target-token probability lift with natural-language fluency in P3-H1.
- **Concrete Fix**: Evaluate fluency via held-out off-topic perplexity or external-LM completion perplexity rather than `exp(-target_lift)`.

#### `P3SCR-01` (+ `ARCH-02 (pt 1)`, `P2SUB2-10 (M)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P3-SB-G3-1` / `X-CONFIG-4` / `X-NUM-1` H; Wave 2 filed C, verified H)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L4241-L4252,L4480-L4505`; `llm_efe_picbreeder/configs/p3_gemma3_1b_full.yaml:L103-L112` (vs `run_p3_suite_b_gemma2.py:L219-L225,L5309-L5347`)
- **Verified Root Cause**: Gemma-3 Suite B never ported `P3-11` (`--b1-eval-dtype float32` and separate full-FP32 `b1_eval_runner`), leaving B1 tail blocks in BF16.
- **Impact**: Retains a ~`4e-4` nat BF16 rounding floor on Gemma-3 Suite B1 forgetting KLs, breaking cross-model parity with Gemma-2.
- **Concrete Fix**: Port `--b1-eval-dtype float32` and full-FP32 B1 evaluation into Gemma-3 (or unify both scripts under `p3_suite_b_protocol.py`).

#### `P3SCR-02` (+ `ARCH-02 (pt 2)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]` (Wave 2 filed C, verified H)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L2341-L2380` (`_make_val_fn`, `_b2_stopper`, `_grid_stopper`)
- **Verified Root Cause**: All three Gemma-3 Suite B2 validation closures call raw unguarded BF16 `runner.forward_tail` against BF16 `vc.base_logits` instead of `SafeTailEvaluator` (`P3-14`, present in `gemma2.py:1615-1639`).
- **Impact**: Default `b2_lr_grid=True` LR selection and early stopping on Gemma-3 are exposed to Windows oneDNN BF16 `lm_head` glitches and BF16 rounding noise.
- **Concrete Fix**: Route all three validation closures through `safe_eval.forward_tail_safe(...)` and `split_base_logits(safe_eval, vp)`.

#### `P3SCR-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P3-SB-G2-3` / `P3-SB-G3-6` H; Wave 2 filed C, verified H)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L5468-L5489`; `run_p3_suite_b_gemma3.py:L4559-L4579` (`main`)
- **Verified Root Cause**: `--pareto-sweep` records the main run (`lr_grid=True`, `val_stop` enabled) as `("main", 1.0)`, then executes every sweep point with `lr_grid=False` and without forwarding `val_stop` (or `use_val_early_stop` in G3).
- **Impact**: Mixes incompatible training protocols on the same Pareto curve consumed by `score_p3_h5`.
- **Concrete Fix**: Forward `val_stop` (and `use_val_early_stop`) uniformly into all sweep points and keep a consistent LR-grid policy across `1.0` and swept points.

#### `P3SCR-05`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P3-SB-G2-10` / `X-DEAD-5` M)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L2580-L2633,L3027,L3081` vs `run_p3_suite_b_gemma3.py:L927-L1055,L2625`
- **Verified Root Cause**: `static_caa` uses different algorithms in G2 (oracle per-skill `T_0`, multi-dir averaged WikiText KL, skill-0 Integrity) vs G3 (mean-init overwritten single `active_dir`), and `conditional_cast` uses `off_quantile=0.92` in G2 vs `0.95` in G3.
- **Impact**: Cross-model Suite B2 comparisons of `static_caa` and `conditional_cast` compare different algorithms and firing quantiles.
- **Concrete Fix**: Extract single canonical `ContinualStaticCAA` and `ContinualCASTBank` implementations into `p3_suite_b_protocol.py` / `baselines_graft.py`.

#### `P3SCR-09`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L3349-L3545` vs `run_p3_suite_b_gemma3.py:L2900-L3085`
- **Verified Root Cause**: G2 `_score_causal_nll_per_text` omits BOS whereas G2 `_encode_ext` and G3 `_compute_external_nlls` prepend BOS; collapse definitions and prompt sampling diverge; G2 `blind_items` inspects only `seeds[0]` using arm-level mean `py_p`/`gp_p`.
- **Impact**: Step-`T_6` `ME-PPL`, `Z-lift`, and collapse rates (gated at `me_ppl < 1000.0` in `score_p3_h5`) are not comparable between Gemma-2 and Gemma-3.
- **Concrete Fix**: Consolidate one shared `run_cross_family_generation_audit` function in `p3_suite_b_protocol.py` with consistent BOS handling and per-item checks across all seeds.

#### `P3SCR-21`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P3-SB-G2-3` H)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L2691-L2719,L5480-L5487`; `run_p3_suite_b_gemma3.py:L2252-L2270,L4568-L4575`
- **Verified Root Cause**: `--pareto-sweep` passes `lr_lora * lr_m` into the 120-step `T_0` warm-start rather than keeping `T_0` fixed and scaling only `T_1..T_6` continual LR.
- **Impact**: Confounds `T_0` initialization quality with continual plasticity/forgetting along the LoRA/O-LoRA Pareto sweep.
- **Concrete Fix**: Keep `lr_lora_t0` fixed (reusing cached `lora_t0_snap`) and scale only `lr_lora_continual` by `lr_m`.

#### `P3SCR-29`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L2235-L2339,L4559-L4579` (`run_suite_b2_seed`, `main`)
- **Verified Root Cause**: Unconditionally reruns random-sparse distillation (`2x1800` steps), `T_0` LoRA warm-start, `"base"` generation (even when `do_generate=False`), and `base_floor` on every `--pareto-sweep` point.
- **Impact**: Static estimate: ~10x wasted preparation compute (~15-30 minutes per 5-seed sweep on CPU).
- **Concrete Fix**: Gate distillation, LoRA warm-start, and base generation on active arms and `do_generate`, caching per-seed baseline prep across sweep points.

#### `ARCH-19` (+ `P3SCR-33`)
- **Category / Severity / Delta**: `IMPROVEMENT` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py` (5,686 LOC) vs `run_p3_suite_b_gemma3.py` (4,739 LOC) vs `p3_suite_b_protocol.py` (1,570 LOC)
- **Verified Root Cause**: Suite B remains a 10,425-line diverging fork with incompatible CLI flags (`--b2-steps` vs `--b2-steps-per-task`, missing `--output-dir` in G3), diverging `B2_GEN_AUDIT_ARMS` (9 vs 10), diverging `twin_distill_steps` (hardcoded 1500 vs YAML 1800), import-time thread overwrite in G2, and three separate BF16 tail-guard classes.
- **Impact**: Direct structural root cause of recurring cross-model parity bugs (`P3SCR-01,02,05,06,07,09,10,12,17`).
- **Concrete Fix**: Collapse both Suite B monoliths into ~80-line model-spec wrappers over `p3_suite_b_protocol.py` (matching Suite A and Paper 4) and one shared `SafeTailEvaluator` in `tail_runner.py`.

#### `PERF-11`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L1838-L1856,L1940-L1970`; `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L1885-L1891`
- **Verified Root Cause**: Makes two separate `runner.forward_tail` calls per training step (on-topic + off-topic) instead of fusing them into one batched pass as `gemma3.py` and `p4_runner_core.py` already do.
- **Impact**: Static estimate: streams 8 frozen Gemma-2-2B tail layers + 256k `lm_head` twice per step; fusing saves ~1.5x to 1.8x on Gemma-2 LoReFT/LoRA/O-LoRA training.
- **Concrete Fix**: Reuse `_pad_split_to_seq_len` and `_fuse_prefix_batches` to execute on-topic and off-topic batches in one `forward_tail` call.

#### `P3-SB-G2-1`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P3-SB-G2-1` H)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L2701-L2732`; `run_p3_suite_b_gemma3.py:L2252-L2270`
- **Verified Root Cause**: 120-step LoRA/O-LoRA `T_0` warm-start runs with no validation early stopper or LR grid.
- **Impact**: Overfits `T_0` to `-0.98..-1.12` nats lift (vs `+1.32..+1.41` for LoReFT-r4), so subsequent `T_0` recovery is misclassified as forgetting.
- **Concrete Fix**: Apply the same validation early stopper and LR grid to `T_0` LoRA/O-LoRA warm-start as used in `T_1..T_6`.

#### `P3-SB-G2-2`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P3-SB-G2-2` H)
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L2394,L2407-L2448`
- **Verified Root Cause**: Computes forgetting as `KL(T_0 || after)` without checking that the graft retained positive lift on untouched skills.
- **Impact**: Grafts that collapsed back toward the frozen base model (untouched lift dropping from `0.006-0.014` to `1e-5..1e-3`) receive artificially tiny forgetting KLs (`~4e-4`).
- **Concrete Fix**: Report `untouched_lift` retention alongside `KL(T_0 || after)` and require positive retained lift before crediting low forgetting.

### 3.4 Paper 4 Verified Critical and High Findings (23 Findings: 2 Critical, 21 High)

#### `PERF-01` (+ `P4LIB-23`)
- **Category / Severity / Delta**: `BUG` | `CRITICAL` | `[EXPANDED]` (`P4-LIB-7` / `X-PERF-12` L)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:L631-L640,L791-L865`; `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L1094-L1097,L1120-L1165,L1305-L1345`
- **Verified Root Cause**: (1) `_project_tail_hidden` executes an uncached `r.model.lm_head.weight.detach().float()` on every FP32 call (**1.21 GB** on Gemma-3-1B, **2.36 GB** on Gemma-2-2B per chunk) instead of calling `r._fp32_head_params()`; (2) `p4_runner_core.py` defaults `force_consensus=True`, causing `forward_tail_safe` to run 2 full tail+head passes even when `primary_fp32=True` (and up to 5-6 passes on anomaly).
- **Impact**: Static estimate: 2.4 to 14 TB of DRAM copy churn across consensus runs and 2.0x to 3.5x slower Paper 4 evaluation loops, plus CUDA fragmentation risk on 16-24 GB GPUs.
- **Concrete Fix**: Route `_project_tail_hidden` through `r.project_logits(h_for_head, fp32_head=fp32_lm_head)`; accept single pass when `primary_fp32=True` (or compare `tail_hidden` across two passes before projecting `lm_head` once, and never rerun `_once(True)` twice when already FP32).

#### `P4LIB-14` (+ `P4-DIAG-1`, `GAP-6-1`, `P4-DIAG-7`)
- **Category / Severity / Delta**: `MATH/STATS` | `CRITICAL` | `[EXPANDED]` (`P4-DIAG-1` / `GAP-6-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/stress_tasks_p4.py:L129-L185,L197-L855,L1365-L1475`
- **Verified Root Cause**: 32/32 `C2_T9` continuations start with `"QED: "` (75% constant floor on 4 tokens), 32/32 `C2_T11` start with `"historically "`, "conflicting" pairs use 100% disjoint surface entities/verbs (`Kepler-Vexis` vs `Kepler-Vexis-B` + `measures` vs `detects`; `Virellin-4` vs `Virellin-7`; `audit log` vs `shard`; `central bank` vs `central-bank`+`treasury`), `_expand` introduces 2x template pseudo-replication, and `verify_p4_zero_leakage` checks continuations only within each task.
- **Impact**: Suite C2 accuracy gains come primarily from fixed answer formats and surface-separable triggers rather than genuine semantic conflict resolution.
- **Concrete Fix**: Strip constant prefixes from continuations, build conflicting task pairs over identical entities and templates varying only the queried attribute, check cross-task leakage, and report majority-token floors.

#### `P4-CORE-1`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P4-CORE-1` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L276-L305,L5525-L5535`; `configs/p4_gemma2_2b.yaml:L9-L12`; `configs/p4_gemma3_1b.yaml:L9-L12`
- **Verified Root Cause**: `_VOLATILE_EXPERIMENT_KEYS` omits `p3_phase0_artifacts` and `p3_suite_b_runs_dir`. Commit `adc119d` moved paths from `outputs/p3_*` to `outputs/paper3/p3_*`, invalidating the SHA-256 fingerprints of all 30 stored Paper 4 seed JSONs.
- **Impact**: `--resume` classifies all 30 stored seed JSONs as `"stale"`, retraining and overwriting ~21 hours of finished runs, and `--suite aggregate` raises `RuntimeError`.
- **Concrete Fix**: Add `"p3_phase0_artifacts"`, `"p3_suite_b_runs_dir"`, and `"p3_suite_a_ckpt_dir"` to `_VOLATILE_EXPERIMENT_KEYS` (using content hashes of upstream artifacts if provenance binding is desired) and back up existing `runs/` directories.

#### `P4-LIB-2` (+ `P4LIB-20 (M)`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P4-LIB-2` H; restored from Wave 2 M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/baselines_p4.py:L445-L608`; `p4_runner_core.py:L1678-L1713` (`WISEAdapter`)
- **Verified Root Cause**: WISE omits the `L_act` activation-matching loss and pretrained weight initialization from the reference WISE algorithm, and `tau_wise` miscalibration collapses router recall.
- **Impact**: Stored WISE recall is `0.36` to `0.52` across 180 continual steps (`< 0.05` on 17/180 steps), under-representing the WISE baseline.
- **Concrete Fix**: Implement `L_act` activation margin training, initialize side memory cleanly, and calibrate `tau_wise` on held-out in-distribution vs off-topic activations.

#### `P4LIB-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`P4-LIB-5` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:L792-L833`; live evidence in `outputs/paper4/p4_gemma3_1b/summary.json:L55-L67`
- **Verified Root Cause**: When Pass 1 (`out`) triggers `_anomaly`, `first_diff` is never computed and stays `NaN`; if Passes 2 and 3 agree (`diff_12 == 0.0`), `worst_diff` becomes `0.0` and `mismatch_diff_ge_1e-3` stays `0`.
- **Impact**: Live stored `p4_gemma3_1b/summary.json` recorded a real `kl_outlier(max=11.652)` with `first_diff: -1.0, diff_12: 0.0, mismatch_diff_ge_1e-3: 0`, hiding pass-1 BF16 glitches from summary telemetry.
- **Concrete Fix**: Always compute `first_diff = max|out.logits - p1.logits|` (or `inf` if non-finite) immediately after `p1 = _once(primary_fp32)`, regardless of whether `reason is None`.

#### `P4LIB-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dynamic_sae_graft.py:L301-L304,L395-L398`; `kv_residual_graft.py:L63-L66,L145-L147`; `baselines_p4.py:L771-L796`; `p4_runner_core.py:L706-L709,L862-L863,L1410-L1415,L1568-L1574`
- **Verified Root Cause**: Graft/adapter modules and index/padding tensors (`input_ids`, `pp`, `tgt`, `pv`, `causal_win`) remain on CPU while gathering against `runner.device` logits and hidden states.
- **Impact**: Immediate CUDA device-mismatch `RuntimeError` across every Paper 4 GPU path.
- **Concrete Fix**: Move graft modules `.to(runner.device)` upon creation and place index/target/mask/padding tensors on `runner.device`.

#### `P4LIB-04`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-LIB-7` / `X-NUM-6` L)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:L631-L640` (`SafeTailEvaluator._project_tail_hidden`)
- **Verified Root Cause**: Runs `r._final_norm(h_for_head).float()` (executing final RMSNorm in BF16 despite docstrings claiming FP32 final norm + head) with no `torch.amp.autocast(..., enabled=False)` guard.
- **Impact**: Quantizes post-norm hidden states in BF16 before the FP32 head, undermining the FP32 rounding-floor contract.
- **Concrete Fix**: Wrap `r.project_logits(h_for_head, fp32_head=bool(fp32_lm_head))` in `torch.amp.autocast(device_type=h_for_head.device.type, enabled=False)` (simultaneously fixing `PERF-01`'s allocation churn).

#### `P4LIB-05`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-CORE-12` L)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L804-L847,L1365-L1425,L6002-L6004` (`cache_integrity_probe`, `eval_integrity_probe`)
- **Verified Root Cause**: `eval_integrity_probe` calls `safe_eval.forward_tail_safe(...)` without forwarding `continuation_force_consensus` or `continuation_fp32_lm_head`, and `cache_integrity_probe` ignores `eval_fp32_lm_head`.
- **Impact**: `--force-consensus-evals` and `--verify-consensus-seed` never protect the `P4-H1` Integrity-32 gate.
- **Concrete Fix**: Forward both flags in `eval_integrity_probe` and `cache_integrity_probe`, and resync `integrity_32` base logits when FP32 head mode is enabled.

#### `P4LIB-06`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`P4-LIB-6` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/trigger_routing.py:L519-L535` (`GraceCosineBallGate.register_task`); `baselines_p4.py:L196-L239`
- **Verified Root Cause**: When `q_pos <= off_q99`, `tau_loose` peeks at positive training quantiles (`q_pos`/`pos_med`), drops below `off_max`/`off_q99`, and collapses `tau_tight` onto `tau_loose`; `baselines_p4.py:231` sets `rad_lim = 0.95 * d_p` vs docstring `0.5 * d_p`.
- **Impact**: Breaks the off-topic-only calibration contract of `tau_loose` and alters GRACE ball radii relative to documented behavior.
- **Concrete Fix**: Keep `tau_loose` strictly off-topic-calibrated (`off_q99` / `off_max + margin * off_std`), enforce `tau_tight >= tau_loose`, and align `rad_lim` with documentation.

#### `P4LIB-07`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-LIB-3` / `P4-DIAG-15` / `X-NUM-2` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/trigger_routing.py:L706-L715,L992-L1000,L1324-L1333`
- **Verified Root Cause**: Normalizes task routing scores via `scale = max(1e-3, pos_med - tau)` where `tau` depends on a single sample max (`off_hi`).
- **Impact**: Poorly separated tasks or `T_0` anchors with `pos_med - tau ~ 1e-3` get amplified 100x to 400x in cross-task `argmax`, directly driving Suite C2 router takeover.
- **Concrete Fix**: Floor `scale` by background dispersion `max(off_std, pos_med - tau)` and calibrate `tau` with a high quantile (`q995`) rather than raw max.

#### `P4LIB-15`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-LIB-1` / `P4-DIAG-10` H)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dynamic_sae_graft.py:L403-L435`; `kv_residual_graft.py:L150-L182,L346-L384`; `baselines_p4.py:L688-L702,L781-L797,L999-L1012`; `trigger_routing.py:L1416-L1438`
- **Verified Root Cause**: Hardcoded `min_train_gate=0.25` injects perturbations on all non-BOS prompt prefix tokens during training while eval is bitwise `0.0` on unrouted prefix tokens; `HybridSAEKeyGate.score_single_task` also ignores `t0_anchor_gamma`.
- **Impact**: Creates a systematic train/eval distribution mismatch across all gated arms, GRACE, and WISE.
- **Concrete Fix**: Apply `min_train_gate` strictly on target-prediction positions (or where `z_k > 0`), and enforce `t0_anchor_gamma` consistently during training.

#### `P4LIB-16`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[EXPANDED]` (`P4-LIB-6` M / `P4-LIB-9` L)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L3468-L3500,L3634-L3664`; `trigger_routing.py:L512-L553,L1407-L1413`
- **Verified Root Cause**: Disables `T_0` anchors (`t0_anchor_gamma=0.0`, 0 anchors) solely on `pure_sae_soft_key` while giving Hybrid and Pure LDA `0.85` + 8 `T_0` anchors; `use_union_bound` bumps `task_taus` but not `t0_taus`; `GraceCosineBallGate` is uncentered while `GRACEAdapter` is centered.
- **Impact**: Confounds Suite C2 and `N=16` key-ablation comparisons against `pure_sae_soft_key` and GRACE.
- **Concrete Fix**: Register identical `T_0` anchors on `pure_sae_soft_key`, apply matched union-bound scaling to `t0_taus`, and align centering between `GraceCosineBallGate` and `GRACEAdapter`.

#### `P4LIB-17`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L2270-L2295` (`run_suite_c1_seed`)
- **Verified Root Cause**: 2 of 8 (25%) Suite C1 `gen_on_prompts` are unedited `T_0` base-domain prompts where trigger-gated arms have `T_0` anchors enforcing `delta_h == 0`.
- **Impact**: Dilutes `rep3_on`, `me_ppl_on`, and `z_lift_vs_base` on edited generation prompts by 25% in favor of base-identical completions.
- **Concrete Fix**: Restrict `gen_on_prompts` strictly to edited tasks (`T_1..T_6`) and evaluate `T_0` prompts in a separate `t0_completions` bucket.

#### `P4LIB-18`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-LIB-8` L)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/trigger_routing.py:L821-L822,L1518-L1526`; `dynamic_sae_graft.py:L516-L518,L830-L832`; `p4_runner_core.py:L993-L994`
- **Verified Root Cause**: `active_params` omits the fitted `d x d` whitening matrix `inv_cov_sqrt` (`1.33M` floats on Gemma-3-1B; `5.31M` on Gemma-2-2B), `mu_off`, `t0_*` buffers, `slot_read_bases`, and `TriggerGatedRadiusOnlyK8`'s entire router.
- **Impact**: Underreports deployed router parameters by 10x to 50x compared to WISE, LoRA, and LoReFT.
- **Concrete Fix**: Report `trainable_value_params` and `total_deployed_params` (including `inv_cov_sqrt`, `mu_off`, `t0_*`, `slot_read_bases`, and router keys) separately in every arm summary.

#### `P4LIB-19`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L4592-L4601,L4636,L4934-L4976` (`score_pre_registered_hypotheses`)
- **Verified Root Cause**: (1) `P4-H2` `decay_cure_wins` checks `dr <= br + 0.03` without `dr <= kr` (allowing decay to worsen repetition 4x over persistent KV and still count as a win); (2) `P4-H3` reads `c2_off_exact` from `dyn_sae_m256_hybrid_decay` while all other `P4-H3` metrics read `dyn_sae_m256_hybrid`; (3) `P4-H5` checks only `control_sae_names[0]`, ignoring `gs1_16k_l0_71`.
- **Impact**: Introduces silent gate-scoring mismatches across `P4-H2`, `P4-H3`, and `P4-H5`.
- **Concrete Fix**: Require `dr <= kr` in `decay_cure_wins`, align `c2_off_exact` to `dyn_sae_m256_hybrid`, and check `P4-H5` across all configured `control_sae_names`.

#### `P4LIB-26`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L597-L616,L713-L716,L791-L794` (`_extract_multilayer_hiddens`)
- **Verified Root Cause**: Runs full `AutoModelForCausalLM` through all 26 layers plus the 262k-vocab `lm_head` (allocating and discarding ~3.0 GB of logits on `t0_test`) immediately after `cache_prefix` already ran layers `0..17`.
- **Impact**: Static estimate: ~3.0 GB transient RAM spike and redundant forward pass over layers `0..25` + `lm_head` per split.
- **Concrete Fix**: Run `runner._embed_tokens` + `runner._run_layers` up to `max(layer_set) + 1` (skipping remaining tail layers and `lm_head`) and reuse `h_layers[hook_layer]` directly.

#### `PERF-19`
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dynamic_sae_graft.py:L469-L482`; `kv_residual_graft.py:L217-L229,L399-L408` (`forward_delta`)
- **Verified Root Cause**: Loops over all `T` tasks issuing per-task `.item()` + `nonzero` CUDA syncs (up to `2T + 1 = 25` syncs per decode token in C2), and `NormMatchedFreeResidualGraft.forward_delta` invokes `self.router.route(h_at_hook)` twice on identical `h_at_hook`.
- **Impact**: Static estimate: up to ~624 CUDA stalls per 48-token batch and 2x routing cost (~1.5x to 2.5x avoidable eval/decode latency).
- **Concrete Fix**: Compute `pos_active = torch.nonzero(active_flat)` once and iterate over `torch.unique(active_ids).tolist()`; pass precomputed `routing` into both branches of `NormMatchedFreeResidualGraft.forward_delta`.

#### `PERF-26` (rel. `P4SCR-17 (M)`)
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/trigger_routing.py:L145-L157,L1422`; `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L559-L563`
- **Verified Root Cause**: Computes dense `2304 x 2304` FP64 `eigh` (or explicit `torch.linalg.inv` in `run_p4_plasticity_diag.py:563`), stores dense 21.2 MB `inv_cov_sqrt` per layer even when `N_cov < d_model`, and calls `.to(dev)` per `_whiten_unit()` call.
- **Impact**: Static estimate: 15x to 90x slower whitening fit and ~4.5x heavier per-token decode memory bandwidth whenever `N_cov < d_model / 2`.
- **Concrete Fix**: Use exact dual `N_cov x N_cov` eigendecomposition + low-rank Woodbury factors `(inv_sqrt_lam, V, delta_diag)` when `2 * r < d_model`, caching factors on device, and replace `linalg.inv` with Cholesky/Woodbury.

#### `P4SCR-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-DIAG-5` M)
- **Location**: `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L478-L503,L3416-L3425` (`_off_ppl_ratio`)
- **Verified Root Cause**: Omits `attention_mask` check on `next_pos = pos_indices + 1`, scoring `<pad>` as the next token on every right-padded WikiText-2 passage shorter than `max_s`.
- **Impact**: Corrupts `max_wiki_ppl_ratio <= 1.02`, which directly gates the frontier decision in `run_p4_plasticity_diag.py`.
- **Concrete Fix**: Gate `has_next` by `torch.gather(attention_mask, dim=1, index=next_pos).bool()`.

#### `P4SCR-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-DIAG-14` L)
- **Location**: `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L366-L475,L1318-L1485`; stored `outputs/paper4/p4_plasticity_diag/summary.json:L101-L102`
- **Verified Root Cause**: Caches base logits via unguarded `runner.forward_tail` / `compute_base_tail=True` and calls `safe_eval.forward_tail_safe` without `force_consensus=True` across all 946 evals.
- **Impact**: Stored `summary.json` confirms a live BF16 glitch (`triggered: 1`) occurred; sub-threshold glitches pass silently into all diagnostic metrics.
- **Concrete Fix**: Route base caching and all eval calls through `safe_eval.forward_tail_safe(..., force_consensus=True)` (or archive superseded `run_p4_plasticity_diag.py` per `ARCH-21`).

#### `P4SCR-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-DIAG-13` L)
- **Location**: `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L3415-L3431`; stored `summary.json:L10287`
- **Verified Root Cause**: Defaults unaudited arms to `collapse_rate_on == 0.0` (in stored `summary.json`, winning `best_sae_arm = "l2a_dyn_sae_mod_m64_rho040"` was never audited) and ignores `gpt2` completely.
- **Impact**: Unaudited arms silently pass the zero-collapse GO gate without generation auditing.
- **Concrete Fix**: Require explicit presence in both `pythia_160m` and `gpt2` audit maps (treating missing arms as `None`, failing the gate unless audited).

#### `P4SCR-05`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`GAP-4-2` L)
- **Location**: `llm_efe_picbreeder/scripts/replot_paper4_figures.py:L492-L549,L587-L605` (`collect_cross_model_arms`, `plot_fig_cross_model`)
- **Verified Root Cause**: Silently falls back from `final_forget_kl_t1_t11` to `router_swap_kl_vs_hybrid_diag` for 5/12 C2 arms and pools three incompatible KL definitions (C1/C3 `t0_t5`, C2 `t1_t11`, C2 router-swap divergence) into one Panel B scatter and one `spearmanr`.
- **Impact**: Corrupts Panel B ("output change (KL, nats)") and `fkl_rho` / `fkl_p` cross-model correlations in Paper 4 figures.
- **Concrete Fix**: Exclude the 5 router-swap arms from forgetting-KL scatter/correlation and separate C1/C3 `t0_t5` from C2 `t1_t11`.

#### `P4SCR-18`
- **Category / Severity / Delta**: `MATH/STATS` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P4-DIAG-4` M)
- **Location**: `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L1223-L1252,L2535-L2547,L3471-L3472`
- **Verified Root Cause**: Exports `1 - cos(psi)` as `"dark_matter_outside_m64/m256/active_sae"` and describes it in prose as `"% of the L17 rank-4 edit norm lying outside..."`.
- **Impact**: `1 - cos(psi)` is projected-norm deficit, not orthogonal amplitude `sin(psi) = sqrt(1 - cos^2(psi))` (2x to 3x larger; e.g., at `cos=0.80`, `1-cos=0.20` while `sin=0.60`) or energy `sin^2(psi) = 0.36`.
- **Concrete Fix**: Export and report `sin_psi` (orthogonal norm fraction) and `sin2_psi` (energy fraction) alongside `null_cos`, renaming `1 - cos(psi)` to `proj_norm_deficit`.

### 3.5 Cross-Cutting Verified Critical and High Findings (12 Findings: 2 Critical, 10 High)

#### `PERF-06` (+ `P4LIB-24`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `CRITICAL` | `[NEW]`
- **Location**: `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L1239-L1372`; `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L1345-L1480`; `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L1119-L1139,L1247,L1298-L1318,L6045`
- **Verified Root Cause**: All three evaluators lack `run_p3_suite_b_gemma2.py`'s exact dormancy skip fast-path (`act = (dh.abs() * cm).amax(dim=(1,2)) > 0.0`), running full tail + 256k/262k FP32 `lm_head` passes (2x under consensus in `p4_runner_core.py`) on 95% to 100% dormant rows where `h_g == hidden_at_hook` identically; `p4_runner_core.py` also duplicates 2 tail passes over `t0_test` immediately after `sync_continuation_base_precision`.
- **Impact**: Static estimate: 5x to 20x slower WikiText-2/Integrity-32 evaluations on dormant grafts and 40% to 60% avoidable total eval runtime in Paper 4 at zero numerical difference.
- **Concrete Fix**: Copy `base_logits` directly for dormant rows whenever `mod is not None` (activation-space graft), running `forward_tail_safe` strictly on active rows `a_idx`, and reuse cached `t0_test` base logits.

#### `PERF-08`
- **Category / Severity / Delta**: `OPTIMIZATION` | `CRITICAL` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L1568-L1586,L1820-L1844`; `dynamic_sae_graft.py:L403-L430`; `kv_residual_graft.py:L165-L182,L365-L384`; `p3_suite_a_protocol.py:L1867-L1885`; `run_p4_plasticity_diag.py:L1669,L1783`
- **Verified Root Cause**: Inner training loops recompute frozen quantities on every step (35-80x per task): `score_single_task` (`(N, 2304) @ (2304, 2304)` whitening + SAE encode), frozen `dh_ref` in `NormMatchedFreeResidualGraft`, frozen `encode_inputs` einsum in `SharedBankPlasticityRouter`, and frozen `f_off` / `u_coords` in Suite A baselines.
- **Impact**: Static estimate: 2x to 4x slower graft forward passes and 20% to 40% slower Paper 4 and Paper 3A training loops.
- **Concrete Fix**: Precompute `(xn, gate, h_norm, dh_ref, x_in, u_coords)` once under `torch.no_grad()` before `for st in range(steps):` and slice by minibatch `idx` (applicable to all single-layer arms and layer-13 first-site multilayer arms).

#### `P1CORE-02` (+ `ARCH-04`, `X-RNG-1`, `P1-CORE-1`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`X-RNG-1` / `P1-CORE-1` H)
- **Location**: `src/efe_picbreeder/provenance.py:L101-L108,L127-L135`; `scripts/run_all_reruns.py:L760-L765,L806-L810`
- **Verified Root Cause**: All three `subprocess.run(..., text=True)` calls omit `encoding="utf-8"`.
- **Impact**: On Windows cp1252, any uncommitted edit near non-ASCII UTF-8 bytes (`e2 84 9d`, Greek rho, curly quotes) raises uncaught `UnicodeDecodeError` or `AttributeError` in `build_provenance()` (often after multi-hour compute finishes) and causes Windows-vs-Linux `code_diff_sha256` divergence.
- **Concrete Fix**: Capture raw bytes (`text=False`) for `code_diff_sha256()` (hashing `raw.replace(b"\r\n", b"\n")` directly) and add `encoding="utf-8", errors="replace"` to all text-mode `subprocess.run` calls.

#### `ARCH-01` (+ `P1DIAG-01`, `X-TYPES-1`, `GAP-2-7`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`X-TYPES-1` / `GAP-2-7` M)
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/layerize_dag.py:L71-L78,L187-L190,L256-L270,L381-L390`; `shared_concept_router.py:L1755-L1760,L2025-L2035`; `ufr_suite.py:L306`; `src/efe_picbreeder/diagnostics/layerize.py:L205-L234,L507-L539`
- **Verified Root Cause**: Paper 2's `LayerizedDAG` lacks both `LayerNeuronSpec.is_output` tracking and `mark_all_hidden_units_trained()` inside `reinitialize_lecun()`; AND Paper 1's `LayerizedCPPN.clone_model()` recomputes `_is_non_output_{idx}` from stale `layer_specs` instead of copying `_is_non_output_*` buffers.
- **Impact**: Track 3 counts early evolved outputs as hidden units (inflating evolved `Q_func`/`specificity`) while silently dropping formerly pass-through units from `dense_sgd_twin` modularity; in Paper 1, cloning a trained dense `LayerizedCPPN` reinstates stale output exclusion masks.
- **Concrete Fix**: Port `is_output`, `_is_non_output_*`, and `mark_all_hidden_units_trained()` into `LayerizedDAG` and copy `_is_non_output_*` buffers directly in both `LayerizedCPPN.clone_model()` and `LayerizedDAG.clone_model()`.

#### `P1-ORCH-1` (+ `X-PRIOR-1-1`, `X-DOCS-1`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22; delta-verified]` (`P1-ORCH-1` H)
- **Location**: `scripts/run_all_reruns.py:L301,L542-L543,L976-L986,L992,L1035,L1404` (`owned_exclusions`, `step_outputs`, `p1_ten_seed_suffix`)
- **Verified Root Cause**: `owned_exclusions()` calls `step_outputs(other, cfg)` -> `p1_ten_seed_suffix()` on every step in `all_steps` including `p1_rff_vs_exact_gp` (`ten_seed_refusal=...`), raising uncaught `ValueError`.
- **Impact**: Both ten-seed presets (`dev5_plus_fresh5`, `fresh10`) crash before starting even when `p1_rff_vs_exact_gp` is excluded.
- **Concrete Fix**: Skip steps with `ten_seed_refusal` inside `owned_exclusions` / unselected step scans, raising the refusal only when that step is selected to execute.

#### `P1INFRA-01`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `scripts/launch_supplementary.ps1:L59-L68,L150-L154`; `scripts/run_all_reruns.py:L296-L303`
- **Verified Root Cause**: `$Steps` includes `"p1_rff_vs_exact_gp"` alongside `--seed-preset dev5_plus_fresh5`, which `run_all_reruns.py:301` unconditionally refuses.
- **Impact**: `launch_supplementary.ps1` always aborts at dry-run (`EXIT_REFUSED = 2`) before waiting for the main campaign or launching Paper 4 / supplementary steps.
- **Concrete Fix**: Remove `"p1_rff_vs_exact_gp"` from `$Steps` in `scripts/launch_supplementary.ps1` (running it under `--seed-preset registered` separately if needed).

#### `P1INFRA-02` (+ `P3SCR-04`, `P2SUB2-04 (pt 2)`)
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[OPEN-FROM-2026-12-22]` (`P1-ORCH-5` M)
- **Location**: `scripts/run_all_reruns.py:L371-L392`; `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L143,L4180-L4215`; `run_p3_suite_b_gemma2.py:L171,L4844,L4995`; `configs/p3_gemma*_full_10seed.yaml`
- **Verified Root Cause**: All four Paper 3 orchestrator steps specify `seed_mode="config10"` with no `outputs_10seed`, both `p3_*_10seed.yaml` files keep 5-seed `output_dir`, and `run_p3_suite_b_gemma3.py` hardcodes `OUT_DIR` with no `--output-dir` CLI flag.
- **Impact**: Running Paper 3 under 10-seed presets overwrites registered 5-seed Paper 3 outputs and mixes upstream checkpoints for Paper 4 10-seed configs.
- **Concrete Fix**: Add `--output-dir` to `run_p3_suite_b_gemma3.py`, wire `experiment.output_dir` across all four Paper 3 scripts, give `p3_*_10seed.yaml` dedicated `_10seed` folders, and declare `outputs_10seed` / `args_10seed` in `run_all_reruns.py`.

#### `P1INFRA-03`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `scripts/run_all_reruns.py:L307-L315,L533-L550` (`p1_ten_seed_suffix`)
- **Verified Root Cause**: `p1_ten_seed_suffix()` skips `control_only=True` steps (`p1c_selector_ablated_ufr` and `p1c_exaptation_budget_matched`), bypassing the ten-seed folder guard.
- **Impact**: Under `dev5_plus_fresh5` or `fresh10`, both Paper 1 controls overwrite un-suffixed registered 5-seed output directories.
- **Concrete Fix**: Remove `and not step.control_only` from `p1_ten_seed_suffix()` and declare `outputs_10seed` / `args_10seed` for both control steps.

#### `P1INFRA-04`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `scripts/run_all_reruns.py:L916-L921,L1357-L1440,L1586-L1596` (`run`, `OutputMirror.mirror`)
- **Verified Root Cause**: The `finally:` block calls `mirror.mirror()` (`delete_extraneous=True`) unconditionally whenever `--output-root` is set, even after pre-flight refusal (`session_committed=False`).
- **Impact**: Refused sessions can overwrite newer `--output-root` files (e.g., Google Drive) or delete remote-only files if `restore()` was partial.
- **Concrete Fix**: Gate `mirror.mirror()` in `finally:` on `session_committed` (and `ran_any_step`), and move `mirror.restore()` after dependency and thread-budget checks.

#### `P1INFRA-05`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[NEW]`
- **Location**: `scripts/run_all_reruns.py:L1017-L1068,L1377-L1391` (`provenance_check`, `--deps-from-state`)
- **Verified Root Cause**: `--deps-from-state` never validates `git_commit`, `device`, or `processors` of the external state file, and `provenance_check()` never inspects `external_dependencies`.
- **Impact**: Campaigns can silently combine artifacts produced on different commits, devices (CPU vs CUDA), or PyTorch builds and still pass provenance verification.
- **Concrete Fix**: Validate `git_commit`, `device`, and `processors` against the external state (requiring an explicit override flag on mismatch) and inspect `external_dependencies` inside `provenance_check()`.

#### `PERF-12` (+ `P4LIB-25`, `P3LIB-28 (M)`, `P3SCR-31 (M)`, `P4SCR-26 (M)`)
- **Category / Severity / Delta**: `OPTIMIZATION` | `HIGH` | `[NEW]`
- **Location**: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L3095-L3130`; `run_p3_suite_b_gemma2.py:L3440-L3475`; `run_p4_plasticity_diag.py:L2125-L2165`; `plasticity/dark_matter_audit.py:L1310-L1455`; `p4_runner_core.py:L4298-L4308`
- **Verified Root Cause**: Runs 2-3x redundant `ext_model` forward passes on identical `on_full` (`audit_elites`, `compute_me_ppl_and_repetition`, `_compute_external_nlls`), executes all 12 layers + 50k `lm_head` solely to read layer-8 residuals during probe fitting, forces CPU even on CUDA hosts, and `run_blind_generation_audit_suite` reloads Pythia-160M and GPT-2 from disk 20-40 times across seeds instead of 2 times total.
- **Impact**: Static estimate: 2x to 3x avoidable audit latency on CPU (5x to 8x on CUDA) plus 20-40x redundant disk loads and probe refits in Paper 4 aggregation.
- **Concrete Fix**: Extract one forward pass returning both layer-8 residuals (via single hook) and NLLs; truncate `fit_probes` at layer 8 without `lm_head`; cache loaded Pythia-160M and GPT-2 models across seeds on `BlindCrossFamilyEvaluator` with explicit `.close()`.

#### `TESTQA-02`
- **Category / Severity / Delta**: `BUG` | `HIGH` | `[EXPANDED]` (`TEST-LLM-13` M)
- **Location**: `llm_efe_picbreeder/tests/test_track2b_dsl.py:L135-L169` (`test_executor_speed_under_0p5ms_and_degenerate_detection`)
- **Verified Root Cause**: Places a brittle single-pass wall-clock timing assertion (`assert per_prog_ms < 0.5`) ahead of functional constant-program degeneracy and `compute_r_exec` assertions.
- **Impact**: Sole failing live test out of `1,158` executed tests (`0.541 ms/program` on this host), failing the LLM test suite red and masking whether the downstream functional assertions pass.
- **Concrete Fix**: Split functional degeneracy tests into an unconditional unit test and move timing checks behind `@pytest.mark.slow` with median-of-repeats budgets.

### 3.6 Refuted and Majorly Downgraded on Live-Code Verification

#### Refuted on Live `0afb0d0` Code (2 Findings, Excluded from Open Counts)

1. **`P2SUB1-02` (Refuted, filed as `HIGH BUG`)**: Claimed `concept_routing_dag.py:1140,1215` and `shared_concept_router.py:354` crash on TopK SAEs via `PureTorchSAE.encode(..., concept_idx=...)`. Live code inspection confirms `LLMTeacherSAEEncoder.encode_batch` (`llm_sae_encoder.py:656-660`) calls `self.sae.encode_concepts(h_valid, concept_idx)`, which (`pure_sae.py:267-272`) explicitly branches `if self.kind == "topk": return self.encode(x, concept_idx=None).index_select(-1, idx)`.
2. **`P3SCR-28` (Refuted, filed as `HIGH OPTIMIZATION`)**: Claimed `run_p3_suite_b_gemma2.py:617-644` (`_get_fp32_head`) wastes ~2.4 GB duplicating `b1_eval_runner.model.lm_head.weight` when already `float32`. Live PyTorch semantics confirm `.detach().float().contiguous()` on an already-`float32` contiguous tensor is a zero-copy view sharing the exact underlying storage (0 bytes allocated).

#### Majorly Downgraded: High to Low (5 Findings, Moved into Section 4 Low Totals)

| ID | Original | Verified | Live-Code Verification Rationale (`0afb0d0`) |
| :--- | :--- | :--- | :--- |
| `P1CORE-04` | HIGH BUG | **LOW** | `picbreeder_import.py:165-178,214` drops `h == 1.0` (`hue == 360.0`), but `reference_forward()` is strictly a verification oracle and the trigger interval `[-5.55e-17, 0)` is an extreme float64 corner case. |
| `P1ENG-04` | HIGH BUG | **LOW** | `cascading_exaptation.py:1116-1142` re-encodes 1 already-evolved `rebased_elite` per burst without incrementing `total_burst_evals`: 6 diagnostic re-encodings out of ~24,000 candidate evals (0.025%), zero extra search candidates. |
| `P1ENG-23` | HIGH MATH | **LOW** | The report's own falsification condition holds on `0afb0d0`: `scripts/run_cascading_exaptation.py:684-740,1209-1212,3140-3141` already filters `is_pure_in_burst_shift` and uses `outer_cross_concept_cascades` for all headline tables and tests. Minor helper API cleanliness only. |
| `P1DIAG-04` | HIGH BUG | **LOW** | `RunLogger.truncate_from_gen()` leaves `_lineage_records` unpruned in memory, but repo-wide search confirms `BranchingEvolutionRunner` never calls `record_lineage()` and `EvolutionRunner` never calls `truncate_from_gen()`. Unreachable latent API hazard only. |
| `P4SCR-04` | HIGH BUG | **LOW** | `run_p4_plasticity_diag.py:109,2006,2998-3294` hardcodes `t6_intruder_count: 0.0` with an unused import, but all 23 diagnostic arms are residual-stream hook grafts with `Delta_W == 0` identically, making `0.0` mathematically exact (merely unlabeled as N/A). |

#### Downgraded: Critical to High (6 Wave 2 Findings, Retained in Section 3 High Entries)

- **`P2SLATE-01`** (`C -> H`): 5-seed Phase 5B runs succeed today (350-368 null passages); the `< 266` crash is extrapolated to 10-seed runs (matches 2026-12-22 High).
- **`P2SLATE-02`** (`C -> H`): Section 6 Markdown prose prints `UNKNOWN`/`N/A`, while `summary.json` and Section 1 tables remain intact (parity with `P2SEARLY-01`).
- **`P3LIB-01`** (`C -> H`): CUDA device-mismatch crash; zero stored CPU runs affected (parity with `P2SUB1-06` and `P4LIB-03`).
- **`P3SCR-01`** (`C -> H`): Gemma-3 Suite B1 BF16 vs FP32 parity gap (matches 2026-12-22 High `P3-SB-G3-1`).
- **`P3SCR-02`** (`C -> H`): Gemma-3 Suite B2 unguarded BF16 validation closures (active cross-model parity defect, High).
- **`P3SCR-03`** (`C -> H`): `--pareto-sweep` omits `val_stop`/`lr_grid` vs `"main"`; no registered stored run used `--pareto-sweep` (matches 2026-12-22 High).

#### Summary of High to Medium Downgrades (55 Findings: 27 Wave 1 + 28 Wave 2, Moved into Section 4)

- **Wave 1 (27 `H -> M`)**: Latent NaN/config/resume edge cases, local-UI-only issues, historical reverify scripts, or already-worked-around API footguns: `P1CORE-03,05,22,29`; `P1ENG-03,05(+P1SEVO-03),07,08,24,32,33`; `P1DIAG-02,05,15,17`; `P1INFRA-22`; `P1SEVO-01,04,05,06,07,08,09`; `P1SUFR-03,04`; `TESTQA-01,03`.
- **Wave 2 (28 `H -> M`)**: Latent NaN/cache/resume/CUDA edge cases, partial CLI repair paths, minor threshold offsets, or report-prose issues: `P2CORE-03,04,05,08,20`; `P2SUB1-01,07`; `P2SUB2-02,05`; `P2SEARLY-02` *(absorbed into `ARCH-14`)*, `03,04`; `P2SLATE-06,07,08,17,18`; `P3LIB-04,05,06`; `P3SCR-06,07,08,10,11(+P2SUB2-04 pt1),22`; `P4LIB-02`; `P4SCR-17`.

## 4. Medium and Low Bugs and Mathematical/Statistical Mistakes

### 4.1 Post-Verification Medium and Low Totals Across All 18 Reports

Exact per-report totals below include the 60 Wave 3a downgrades (`+55 M`, `+5 L`) and exclude the 2 Wave 2 Mediums restored to Critical/High (`P2CORE-14 -> P2-ENG-1`, `P4LIB-20 -> P4-LIB-2`). Total post-verification M/L footprint = **322 Medium + 167 Low = 489** (`239 BUG`, `100 MATH/STATS`, `78 OPTIMIZATION`, `72 IMPROVEMENT`).

| Report Prefix | Wave | BUG (M / L) | MATH/STATS (M / L) | OPT (M / L) | IMP (M / L) | Total M | Total L | Combined M+L |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `P1CORE` | Wave 1 | 12 / 5 | 5 / 2 | 5 / 2 | 0 / 5 | 22 | 14 | 36 |
| `P1ENG` | Wave 1 | 12 / 6 | 5 / 4 | 6 / 2 | 1 / 4 | 24 | 16 | 40 |
| `P1DIAG` | Wave 1 | 8 / 1 | 4 / 3 | 4 / 2 | 1 / 3 | 17 | 9 | 26 |
| `P1INFRA` | Wave 1 | 9 / 7 | 3 / 1 | 2 / 2 | 2 / 4 | 16 | 14 | 30 |
| `P1SEVO` | Wave 1 | 19 / 3 | 5 / 3 | 2 / 3 | 2 / 4 | 28 | 13 | 41 |
| `P1SUFR` | Wave 1 | 11 / 9 | 4 / 4 | 1 / 2 | 1 / 4 | 17 | 19 | 36 |
| `PERF` | Wave 1 | 1 / 0 | 2 / 0 | 5 / 0 | 0 / 3 | 8 | 3 | 11 |
| `ARCH` | Wave 1 | 7 / 2 | 2 / 0 | 1 / 1 | 2 / 0 | 12 | 3 | 15 |
| `TESTQA` | Wave 1 | 6 / 4 | 1 / 0 | 1 / 0 | 2 / 4 | 10 | 8 | 18 |
| `P2CORE` | Wave 2 | 12 / 1 | 5 / 1 | 4 / 1 | 2 / 2 | 23 | 5 | 28 |
| `P2SUB1` | Wave 2 | 15 / 7 | 5 / 2 | 2 / 3 | 1 / 4 | 23 | 16 | 39 |
| `P2SUB2` | Wave 2 | 10 / 5 | 4 / 2 | 1 / 2 | 1 / 1 | 16 | 10 | 26 |
| `P2SEARLY` | Wave 2 | 10 / 4 | 5 / 2 | 2 / 1 | 1 / 1 | 18 | 8 | 26 |
| `P2SLATE` | Wave 2 | 9 / 0 | 6 / 0 | 3 / 5 | 0 / 3 | 18 | 8 | 26 |
| `P3LIB` | Wave 2 | 10 / 1 | 5 / 0 | 3 / 1 | 2 / 2 | 20 | 4 | 24 |
| `P3SCR` | Wave 2 | 12 / 2 | 5 / 1 | 2 / 1 | 1 / 2 | 20 | 6 | 26 |
| `P4LIB` | Wave 2 | 6 / 1 | 2 / 0 | 2 / 0 | 2 / 2 | 12 | 3 | 15 |
| `P4SCR` | Wave 2 | 9 / 3 | 6 / 1 | 3 / 1 | 0 / 3 | 18 | 8 | 26 |
| **Total (18 reports)** | All | **178 / 61** | **74 / 26** | **49 / 29** | **21 / 51** | **322** | **167** | **489** |

Documented M/L-to-M/L overlap clusters (avoid double-work during fixes):
- `ML-DUP-01`: `PERF-04` (M) = `ARCH-05` (M) (LLM `RffBlrObserver` Woodbury diagonal PSD clamp + 2-solve `cholesky_solve`).
- `ML-DUP-02`: `P1CORE-19` (L) = `ARCH-13` (L, pt 1) (`seed_everything` mutating `PYTHONHASHSEED` in-process).
- `ML-DUP-03`: `P1INFRA-19` (L) = `ARCH-12` (L, pt 1) (`replot_paper1_figures.py:482` lexicographic `max(glob("gen_*.pt"))`).
- `ML-DUP-04`: `P1INFRA-31` (M) = `ARCH-11` (M, P1 subset) (stale legacy `output_dir` defaults).
- `ML-DUP-05`: `P1DIAG-02` (H->M) = `ARCH-08` (M) (`early_stop_mse=6e-5` 42.22 dB cap + restart/polish ignoring `best_r2`).
- `ML-DUP-06`: `P1SEVO-26` (M) = `P1SUFR-26` (M) = `ARCH-15` (M) (duplicated permutation/Wilcoxon helpers missing `(k+1)/(B+1)` or using absolute `1e-12` tie tolerance).
- `ML-DUP-07`: `P1SEVO-44` (L) = `P1SUFR-38` (M) = `ARCH-20` (M) (duplicated Paper 1 script helper drift).
- `ML-DUP-08`: `P1ENG-25` (M) = `ARCH-16` (M, pt 1) (`BranchingEvolutionRunner` vs `CascadingExaptationRunner` `detail_scorer` defaults).
- `ML-DUP-09`: `ARCH-09` (M, pt 1) = `P3SCR-12` (M) (`run_p3_suite_b_gemma3.py` `_atomic_write_json` missing NaN sanitize/`fsync`).
- `ML-DUP-10`: `TESTQA-03` (H->M) = `P1INFRA-30` (M) (`transformers!=4.57.2` packaging mismatch across root vs LLM `pyproject.toml`).

### 4.2 Compact Subsystem Tables of Medium and Low Bugs and Mathematical/Statistical Findings

#### Paper 1 Core, Engine, and Interactive App (`P1CORE`, `P1ENG`)

| Appendix ID(s) | Sev | Cat | Location | Summary of Issue |
| :--- | :--- | :--- | :--- | :--- |
| `P1CORE-03` (`H->M`) | M | BUG | `observer/offspring_efe.py:461-505` | `state_dict()` omits `_rff`, `_prev`, `_seen_key`, `num_barred`; `load_state_dict()` ignores `kappa`/`num_views`. |
| `P1CORE-05` (`H->M`) | M | BUG | `cppn/selection.py:91-95` | `mode == "uniform"` ignores `-inf`/`NaN` barred scores (callers currently work around via `boltzmann, beta=0`). |
| `P1CORE-06..15` | M | BUG | `jitter_routing.py`, `offspring_efe.py`, `baselines.py`, `supersample.py`, `provenance.py`, `device.py`, `neat.py`, `genome.py`, `clone_bar.py` | 10 medium bugs: `JitterRoutingObserver` flag mismatch (`06`); `OffspringEfe` NaN-to-1.0 masking (`07`) & bool-mask bug (`08`); `JitterMatchedKnn` NaN handling (`09`); `SupersampledRenderer` missing `render_weight_batch` (`10`); dotted dir name in `_sidecar()` (`11`); `cuda:1` collapsing to `cuda` (`12`); `species_id=-1` sentinel (`13`); `Genome.to_dict` dropping `_is_elitism_clone` (`14`, alias of `P1ENG-01`); `CloneBarredObserver` `last_details` (`15`). |
| `P1CORE-22` (`H->M`), `23..26` | M | MATH | `baselines.py:97`, `offspring_efe.py:152`, `rff_blr.py:85,240`, `stats.py:186` | Zero-vector cosine distance `1.0` in pixel k-NN (`22`); unvalidated `num_views` (`23`); single-cosine RFF variance (`24`); shift-invariance tie tol in two-sample permutation (`25`); diagonal `>=0` non-sufficient PSD check (`26`). |
| `P1CORE-04` (`H->L`), `16..19`, `27..28` | L | BUG / MATH | `picbreeder_import.py`, `baselines.py`, `observer/base.py`, `picbreeder_archive.py`, `config.py`, `offspring_efe.py`, `encoder/base.py` | `hue==360` drop (`04`); `avg_pool2d` remainder drop (`16`); bool fallback slice (`17`); `-0.0` bias formatting (`18`); in-process `PYTHONHASHSEED` (`19`); shift-floor telemetry (`27`); non-unit jitter assumption (`28`). |
| `P1ENG-03,05,07,08` (`H->M`) | M | BUG | `exaptation.py`, `cascading_exaptation.py`, `app/hybrid_efe.py`, `app/static/index.html` | Missing `lambda==0` NaN guard (`03`); missing mid-run resume & `CascadeLineageTracker.load_state_dict` (`05`+`P1SEVO-03`); `HybridEfeSession.step` pre-score state mutation (`07`); Tab 2 HTTP out-of-order click race (`08`). |
| `P1ENG-09..16` | M | BUG | `branching_archive.py`, `cascading_exaptation.py`, `app/server.py`, `app/static/index.html` | `-inf` DINOv2 metrics poisoning (`09`); `EvolutionRunner` appending duplicate gens on rerun (`10`); barred copies still scored by `detail_scorer` & admitted to frontier (`11`, compounds `P1ENG-02`); branch slot overflow (`12`); stale checkpoint cache in `server.py` (`13`); 2 MB zip header scan cutoff (`14`); malformed query/chunked POST handling (`15`); Tab 1 rapid switch race (`16`). |
| `P1ENG-24` (`H->M`), `25..28` | M | MATH | `hybrid_efe.py`, `branching_archive.py`, `cascading_exaptation.py`, `runner.py` | Single `NaN` preference row zeroing pragmatic steering (`24`); `detail_scorer` default drift (`25`); burst trigger telemetry mismatch (`26`); `rankfid_*` evaluated in concatenated space (`27`); FLOP/view non-parity when `lambda_epi=0` (`28`). |
| `P1ENG-04,23` (`H->L`), `17..21`, `29..31` | L | BUG / MATH | `engine/*`, `app/server.py` | 6 uncounted burst re-encodes (`04`); helper API outer-cascade filter (`23`); placeholder zeros (`17`); unmutexed flag read (`18`); async CUDA timing (`19`); matched-injection empty pool (`20`); NaN render pixels (`21`); per-concept critic overwrite (`29`); late-niche branch monopoly (`30`); evicted descendant re-entry count (`31`). |

#### Paper 1 Diagnostics, Infrastructure, and Scripts (`P1DIAG`, `P1INFRA`, `P1SEVO`, `P1SUFR`)

| Appendix ID(s) | Sev | Cat | Location | Summary of Issue |
| :--- | :--- | :--- | :--- | :--- |
| `P1DIAG-02,05` (`H->M`), `06..11` | M | BUG | `diagnostics/{layerize,cyclic_forgetting,metrics,weight_space,semantic_emergence,attribute_sweeps}.py` | `early_stop_mse=6e-5` 42.22 dB cap + `best_r2` ignored (`02`+`ARCH-08`); CUDA device mismatch & `inf/inf` grad norm in `cyclic_forgetting` (`05`); all-NaN restart handling (`06`); uninitialized `_gens_buf` (`07`); `LayerizedCPPN` vs `CPPNRenderer` edge cases (`08`); unmasked inactive activations in `DifferentiableCPPN` (`09`); `BroadSemanticEfeObserver` non-dual batch (`10`); `attribute_sweeps` CUDA device mismatch (`11`). |
| `P1DIAG-15,17` (`H->M`), `18..19` | M | MATH | `diagnostics/{attribute_sweeps,factorial_ufr,metrics}.py` | Unpivoted `qr` & `disp==0` returning `0.0` (`15`); `analyze_h2` Holm family size `< 8` on failed cells (`17`, `X-STATS-3`); constant-vector Spearman (`18`); zero-row archive metrics (`19`). |
| `P1DIAG-04` (`H->L`), `20..22` | L | BUG / MATH | `diagnostics/{logger,wide_control,selector_ufr,metrics}.py` | Latent `RunLogger._lineage_records` unpruned (`04`); partial-NaN arm pairing (`20`); unweighted union median in `match_genomes` (`21`); `min_gen_gap > start_gen` (`22`). |
| `P1INFRA-06..14`, `22` (`H->M`), `23..24` | M | BUG / MATH | `run_all_reruns.py`, `check_determinism.py`, `render_gallery.py`, `run_phase5_experiments.py`, `launch_deterministic.py`, `launch_supplementary.ps1`, Colab notebooks, `run_overnight_cpu.py`, `replot_paper1_figures.py` | `--resume-interrupted` on commit-unchecked P2 scripts (`06`); `is_bf16_supported()` emulation default on T4/V100 (`07`); NaN passes `n_nonzero==0` in determinism check (`08`); Colab staging renames `gen_0999.pt` to `gen_0199.pt` (`09`); hardcoded `512` poster filename (`10`); Colab preset crash (`11`); Phase 5 plot title mislabel (`12`); `sys.path[0]` overwrite (`13`); PS1 error handling (`14`); `run_overnight_cpu` HSV vs RGB confound (`22`); burst-concept string match (`23`); hardcoded `896` dim split (`24`). |
| `P1INFRA-15..21`, `25` | L | BUG / MATH | `run_all_reruns.py`, `prefetch_assets.py`, `replot_paper1_figures.py`, `run_sanity_checks.py`, Colab notebooks | Non-atomic `StateLock` (`15`); git-mv dirty check (`16`); `--extra-args` traceback (`17`); multi-file prefetch commit (`18`); lexicographic checkpoint max (`19`); absolute path leak in Colab Cell 16 (`20`); thread-pin budget (`21`); asymmetric RND preseed (`25`). |
| `P1SEVO-01,04..09` (`H->M`), `10..21`, `26..30` | M | BUG / MATH | `scripts/run_{wave_c_p1_reverify,phase10_ablation,r2_verify_p1,exaptation_bursts,picbreeder_basis_branching,ablations,semantic_emergence}.py`, `score_*_heldout.py` | Missing `mark_all_hidden_units_trained` (`01`); renderer cache key (`04`); hardcoded `hsv` in heldout scorers (`05`); hardcoded eval params (`06`); zero-padded `mode="same"` plot dip (`07`); unverified `.pt` twin reuse (`08`); path-string `burst_fp` (`09`); `spacing_distinct_in_both` asymmetric clip (`10`); unpaired concepts (`11`); burst snap gens (`12`); provenance path sensitivity (`13`); silent regime typo drop (`14`); empty archive shapes (`15`); NaN aggregation (`16`); failed `<30 dB` twin saved (`17`); empty layer var (`18`); stale `per_seed` caches (`19`); off-by-one burst column headers (`20`); clipped plots (`21`); missing `(k+1)/(B+1)` (`26`); unadjusted exploratory p-values (`27`); pooled seed correlation (`28`); unnormalized `niche_top_dino` (`29`); view-averaging mismatch (`30`). |
| `P1SEVO-22..24`, `31..33` | L | BUG / MATH | Same P1 evolution scripts | Missing `--no-cpu-bf16` CLI flag (`22`); `rgb` treated as `picbreeder_hsv` (`23`); `gen_0000.pt` copy count (`24`); float32 `eigvalsh` (`31`); `np.interp` uneven budgets (`32`); unpaired sweeps (`33`). |
| `P1SUFR-03,04` (`H->M`), `06..14`, `24..27` | M | BUG / MATH | `run_kumar_alignment.py`, `naming_study_page.html`, `build_naming_study.py`, `run_rconstruct_twins.py`, `run_shift_penalty_control.py`, `run_selection_growth_factorial.py`, `analyze_rff_saturation.py`, `run_object_ufr_showdown.py`, `run_ufr_forgetting.py`, `analyze_lineage_heritability.py`, `recompute_text_numbers_2026_12_22.py`, `score_names_forced_choice.py` | `--reuse-models` incomplete fingerprint (`03`); possessive `"'s"` JS/Python mismatch (`04`); `localStorage` quota check (`06`); JS coercive `>= 0` (`07`); unconditional twin cache reuse (`08`); incomplete `--resume` control fp (`09`); `--cells` order dependence (`10`); misaligned `range(1,200)` (`11`); hardcoded `40.0` ReLU retry (`12`); misreported gen/dB labels (`13`); NaN summary handling (`14`); `sibling_icc` NaN/tol (`24`); BLR unconditional variance (`25`); absolute `1e-12` tol (`26`); asymmetric tie ranks (`27`). |
| `P1SUFR-15..23`, `28..31` | L | BUG / MATH | Same P1 UFR/naming/forgetting scripts | 400 ms keydown guard gap (`15`); raw `KeyError` (`16`); unguarded zero div (`17`); failed `_audit` dict key (`18`); string path compare (`19`); duplicate followup ID (`20`); mismatched 10-seed pairing (`21`); `--genomes-per-seed` bounds (`22`); hardcoded log count (`23`); `as_nothing` label (`28` = `PENDING-3`); hardcoded `t` critical value (`29`); fixed `seed=0` RFF basis (`30`); zero-weight edge check (`31`). |

#### Paper 2 Core, Substrates, Configs, and Scripts (`P2CORE`, `P2SUB1`, `P2SUB2`, `P2SEARLY`, `P2SLATE`)

| Appendix ID(s) | Sev | Cat | Location | Summary of Issue |
| :--- | :--- | :--- | :--- | :--- |
| `P2CORE-03,04,05,08` (`H->M`), `09..17`, `20` (`H->M`), `22..25` | M | BUG / MATH | `llm_efe_picbreeder/src/.../{engine,observer,teacher,diagnostics}/*` | `0.0 * (-inf) = NaN` in `cascading_exaptation` (`03`) and `baselines.py` (`04`); non-finite archive admission (`05`); `MultiWrapperDiscreteEoT` prefix cache invalidation (`08`); CUDA device mix (`09`); BF16 `PureTorchSAE` precision (`10`); double jitter var (`11`); whitespace-only token guard (`12`); `diffmean` probe fallback (`13`); low-dim `coords` axes (`15`); shared mutable macro library (`16`); multi-token judge label truncation (`17`); whitening rank/floor mismatch (`20`); dead-end nodes in `LayerizedDAG` (`22`); outer-vs-burst symmetry (`23`); correlated elite sign-flip (`24`); `OnlineWhitenedRffObserver` `generation=0` (`25`). *(Note: `P2CORE-14` promoted to `P2-ENG-1` CRITICAL.)* |
| `P2CORE-18`, `26` | L | BUG / MATH | `cascading_exaptation.py`, `stage2_controls.py` | `**kwargs` observer signature forwarding (`18`); dominated equal-interference points in `pareto_lower_frontier` (`26`). |
| `P2SUB1-01,07` (`H->M`), `08..20`, `29..33` | M | BUG / MATH | `substrates/{track1_circuit,track2_concept_dag,track2_llm_mutator,track3_shared_bridge}/*` | Track-1 missing `_is_elitism_clone` (`01`); `boltzmann_beta=5.0` float32 softmax underflow (`07`); Track-1 tie crossover union (`08`); CUDA autocast `bmm` dtype (`09`); falsy `0.0` score coercion (`10`); ROOT 3-clause cap overflow (`11`); split-edge multi-occupancy (`12`); `-ize`/`-ise` lemma check (`13`); scrubber ratio denominator (`14`); `-ss/-us/-is` lemma strip (`15`); first-500 vocab check (`16`); `llm_mutator` strips `is_burst_refined` (`17`, alias of `ARCH-03`); Track-3 cache config missing hashes (`18`); disconnected output mutation (`19`); `MACRO_CALL` salience no-op (`20`); macro MDL heuristic (`29`); exact target field leakage (`30`); V=2 split global coupling (`31`); sigmoid clipping (`32`); greedy Barber `Q` assignment (`33`). |
| `P2SUB1-21..27`, `34..35` | L | BUG / MATH | Same Track 1-3 substrates | Colliding lemma replacement (`21`); tiny-budget edge crashes (`22`); `wrap_with_lora` global RNG reset (`23`); `parity_reached` label (`24`); clean-prop regex blind spots (`25`); bank order `max_concepts` (`26`); positional tie bias (`27`); cyclic shift stride `gcd(3, d_epi)` (`34`); in-sample scrubber optimism (`35`). |
| `P2SUB2-02,05` (`H->M`), `06..13`, `20..23` | M | BUG / MATH | `substrates/track2b_dsl/*`, `llm_efe_picbreeder/configs/*.yaml` | `degen_views` `0.85` vs `1.0` entropy skip (`02`); Phase 6 `PKG_ROOT`-relative paths (`05`); `rewrite_ast_with_macros` reuses old innovation (`06`); missing `macro_library` silent identity (`07`); `MOD_SAFE`/`SHIFT_STEP`/`MUL` render vs execute mismatch (`08`); `alpha_rename_and_commute_ast` double-flip (`09`); G2 vs G3 YAML drift (`10`, alias of `P3SCR-01`); legacy `p3_suite_b_runs_dir` string rewrite (`11`); dead/unread YAML keys across 36 configs (`12`); Phase 5B header budget comments contradict YAML (`13`); `theta_const_sweeps` clamp/periodic bias (`20`); online vs v5 dark-matter mismatch (`21`); unshifted `gy` axis + tanh saturation (`22`); unused-macro MDL codebook charge (`23`). |
| `P2SUB2-14..18`, `24..25` | L | BUG / MATH | `track2b_dsl/*`, `configs/*.yaml` | Duplicate phase shift at `num_views>=6` (`14`); `trace_only` cache collision (`15`); missing `arg_1` zero-fill (`16`); scaling doc mismatch (`17`); mixed CRLF/LF on G3 YAML (`18`); GPT-2 `resid_pre` vs `resid_post` (`24`); float rounding mismatch (`25`). |
| `P2SEARLY-02,03,04` (`H->M`), `05..11`, `20..24` | M | BUG / MATH | `scripts/run_phase{0,1,2,3}_*.py`, `run_track1_random_graphs.py`, `score_corpus_null.py` | Bootstrap CI mislabel (`02`, merged into `ARCH-14`); naive z-score cache config omissions (`03`); Phase 2/3 fingerprints omit `.pt` SHA-256 (`04`); raw SAE niche keying (`05`); `--export-blind-audit` disconnected from Gate 7 (`06`); hardcoded `7 regimes`/`252,000` (`07`); `--config` provenance mismatch (`08`); asymmetric naive dark-matter gating (`09`); revisit vs `0.0` null row (`10`); external `--output-dir` `ValueError` (`11`); rewiring depth/pass-through shift (`20`, alias of `P2CORE-19`); chordal quantiles in whitened space (`21`); 3 dark-matter reductions (`22`); punctuation detokenization mismatch (`23`); legacy gate thresholds (`24`). |
| `P2SEARLY-12..15`, `25..26` | L | BUG / MATH | Same early Paper 2 scripts | Late OpenMP pinning (`12`); zero-edge `ZeroDivisionError` (`13`); LRU eviction count (`14`); non-atomic save (`15`); theorem check gaps (`25`); in-sample `v2` vs `v5` Gate 2 (`26`). |
| `P2SLATE-06,07,08,17,18` (`H->M`), `11..16`, `22..25` | M | BUG / MATH | `scripts/run_phase{3b,5b,6,7}_*.py`, `run_wave_c_p2_p3_reverify.py` | `need_ista` unchecked + `--only-exp-b` overwrites Exp A (`06`); silent synthetic WikiText fallback & `n_val=256` sample drift (`07`); Wave C wrong `mean_z` key & stale literals (`08`); selection-null vacuous budget match (`11`); CUDA `sae_g3` CPU mismatch (`12`); `shared_prep.pt` missing config fingerprint (`13`); Phase 6 `z_white` probe drop (`14`); Phase 7 `efe_diff_dag` port check & `--force-reextract` (`15`); Wave C module-level state leak (`16`); Phase 6 raw `margin_views` vs consistent margin (`17`); Phase 6 `d_white` half-split shrinkage (`18`); 10-seed `half=512` split (`22`); off-diag `W_dec` `(M-1)/M` bias (`23`); Phase 6/7 bootstrap CI mislabel (`24`, merged into `ARCH-14`); 4-vs-7 channel dissociation mix (`25`). |

#### Paper 3 and Paper 4 Libraries and Scripts (`P3LIB`, `P3SCR`, `P4LIB`, `P4SCR`)

| Appendix ID(s) | Sev | Cat | Location | Summary of Issue |
| :--- | :--- | :--- | :--- | :--- |
| `P3LIB-04,05,06` (`H->M`), `07..13`, `22..26` | M | BUG / MATH | `grafting/{p3_suite_a_protocol,p3_suite_b_protocol,null_anchor_efe,sae_span_graft,tail_runner,baselines_graft,stage2_controls,atom_curator}.py` | `_json_safe` turns `inf` into `"n/a"` (`04`); `NullAnchorRffObserver.score` missing `isfinite` (`05`); `best_overall_live_score` only tracks last 2 gens (`06`); BF16 `StaticSteeringBaseline` (`07`); `sae_span_graft` mask edge case (`08`); `spherical_lock` invert (`09`); short off-topic BOS in KL/PPL (`10`); LoRA CUDA RNG & O-LoRA orthogonality (`11`); missing Sparse-DAG curves in matched-CE (`12`); `stage2_controls` `forward_detailed` contract (`13`); non-positive UFR lift escaping P3-H2 (`22`); `lag10_revisit_rate` anisotropy (`23`); rogue-eigenvalue norm (`24`); null-anchor Woodbury conditioning (`25`); KL vs PPL token set offset (`26`). |
| `P3LIB-14` | L | BUG | `grafting/atom_curator.py:296-350` | Weakened subword screening and negative-lift atom admission fallback. |
| `P3SCR-06,07,08,10,11,22` (`H->M`), `12..18`, `23..26` | M | BUG / MATH | `scripts/run_p3_{suite_b_gemma2,suite_b_gemma3,phase0_sanity}.py`, `replot_{paper3,merged}_figures.py`, `check_theorems_merged_draft.py` | G2 hardcoded `steps=1500` vs G3 `1800` & `best_sd` (`06`); `_FP_ARG_KEYS` & G3 `--stage b2` fp gaps (`07`); `--repair-arms` drops `val_stop`/seed coupling (`08`); G3 ignores YAML batch/LoRA keys & G2 chunk mismatch (`10`); `run_p3_phase0_sanity` ignores YAML blocks (`11`+`P2SUB2-04 pt1`); G3 `_atomic_write_json` NaN/fsync (`12`=`ARCH-09`); `replot_paper3` thread override (`13`); misleading G2 provenance labels (`14`); `replot_merged` drops exact-zero dormant runs (`15`); G3 log-axis clipping (`16`); `ValEarlyStopper` drift across G2/G3 (`17`); `check_theorems_merged_draft` non-failing exit (`18`); FP32 base vs BF16 adapter KL reg (`22`); `DifferentiableDAG` vs `LayerizedDAG` `1e-5` parity (`23`); retry selection bias in Phase 0 (`24`); stale `F2_inspan` constants (`25`); distillation parity drift (`26`). |
| `P3SCR-19..20`, `27` | L | BUG / MATH | `run_p3_suite_b_gemma3.py`, `run_p3_suite_b_gemma2.py` | Inconsistent `0.0`/`None` N/A encoding (`19`); anomaly guard base-logit dtype (`20`); symmetric `+/- SD` bars on log-KL plots (`27`). |
| `P4LIB-02` (`H->M`), `08..12`, `21..22` | M | BUG / MATH | `plasticity/{p4_runner_core,baselines_p4,dynamic_sae_graft,kv_residual_graft}.py` | `--force-consensus-evals` excluded from fingerprint (`02`); `verify_decay_4tok_parity` silent fallback (`08`); ad-hoc secondary FP32 fallback without 2nd pass (`09`); `suite_c3.atoms_per_task != 64` crash (`10`); ignored `gen_batch_size` & `--controls` (`11`); `GRACE`/`WISE` `state_dict` resets `_has_mu_off` (`12`); `L_dorm == 0.0` zero gradient in C3 (`21`); step-0 `W_val=0` zero gradient in `NormMatchedFreeResidualGraft` (`22`). *(Note: `P4LIB-20` promoted to `P4-LIB-2` HIGH.)* |
| `P4LIB-13` | L | BUG | `plasticity/p4_runner_core.py:186-190` | `--dry-run` creates directories and absolute `output_root` fails relative-path helper. |
| `P4SCR-17` (`H->M`), `06..14`, `19..23` | M | BUG / MATH | `scripts/run_p4_{plasticity_diag,stopped_stream,all_gemma2,all_gemma3,phase0_preflight}.py`, `analyze_p4_equal_gain.py`, `replot_paper4_figures.py` | `off_sae_*` uses `x_cal` half (`17`); contradictory report prose (`06`); CUDA mismatches in `run_p4_plasticity_diag` (`07`); unguarded `ZeroDivisionError`/`0/0` (`08`); `analysis.json` verdict ignores faults (`09`, rel. `PENDING-5`); non-atomic/NaN JSON in diag (`10`); `prompt_len==1` decode mask bug (`11`); unpinned threads in `run_p4_all_gemma{2,3}` (`12`); unconditional `PASS` stdout in preflight (`13`); clipped Paper 4 figure axes (`14`); Check 2 signed mean gap masking opposite signs (`19`); asymmetric cluster dropout (`20`); `rep3_on` prompt+comp vs fluency comp-only (`21`); preflight token-set offset (`22`); i.i.d. Spearman across correlated arms (`23`). |
| `P4SCR-04` (`H->L`), `15..16`, `24` | L | BUG / MATH | Same Paper 4 scripts | Unlabeled N/A `t6_intruder_count: 0.0` (`04`); diag `--resume` cache fp (`15`); preflight unguarded `wiki_eval` (`16`); NaN masking in equal-gain plot (`24`). |

#### Cross-Cutting and Carried-Forward 2026-12-22 Medium/Low Items (`PERF`, `ARCH`, `TESTQA`, Delta)

| Appendix ID(s) | Sev | Cat | Location | Summary of Issue |
| :--- | :--- | :--- | :--- | :--- |
| `PERF-04` = `ARCH-05` | M | BUG | `observer/rff_blr_batch.py:491`, `null_anchor_efe.py:464`, `observer/baselines.py:287` | LLM Woodbury updaters omit Paper 1's `(cov_next.diagonal() >= 0).all()` PSD guard and use 2-solve `cholesky_solve` instead of `solve_triangular`. |
| `PERF-27`, `PERF-28` | M | MATH | `p3_suite_a_protocol.py:1597`, `whitening.py`, `diversity_metrics.py`, `exact_gp.py:190` | Missing `_cpu_eigvalsh_fast` 1-thread MKL guard in `llm_efe_picbreeder` (`27`); `ExactGpObserver.update` reallocates `chol` every generation (~10.4 GB churn over 300 gens, `28`). |
| `ARCH-06..11`, `15..16` | M | BUG / MATH | Cross-package engines, configs, `substrates/__init__.py`, `stats.py` vs 9 scripts | Burst elites leak into Track-2 `frontier_pool` + live-ref `state_dict` (`06`); `phase5b` `shared_prep_pt` + Phase 6 relative paths (`07`, split into `P2SUB2-03/05`); `layerize.py` ignores `best_r2` (`08`=`P1DIAG-02`); G3 JSON NaN/fsync + unclosed `open()` (`09`); broken `substrates/__all__` (`10`); stale legacy `output_dir` paths (`11`); 9 ad-hoc stats reimplementations with `1e-12` tol / missing `(k+1)/(B+1)` / 3 Wilcoxon variants / hardcoded `t=2.4469` (`15`); `BranchingEvolutionRunner` vs `CascadingExaptationRunner` drift (`16`). |
| `ARCH-12`, `ARCH-13` | L | BUG | `replot_paper1_figures.py`, `run_ufr_forgetting.py`, `launch_supplementary.ps1`, `config.py`, `analyze_twin_fit.py`, `factorial_ufr.py` | Lexicographic checkpoint max & Windows backslashes in JSON & hardcoded `C:\anaconda\python.exe` (`12`); in-process `PYTHONHASHSEED` & `scipy` imported after `torch` (`13`). |
| `TESTQA-01,03` (`H->M`), `04..07`, `12` | M | BUG / MATH | `test_audit_round2_p2.py`, `pyproject.toml`, `llm_sae_encoder.py`, `test_multi_encoder.py`, `branching_archive.py`, `llm_mutator.py`, `test_human_bred_forgetting.py` | Silent no-op test (`01`); `transformers!=4.57.2` host env conflict (`03`); missing `Any` import `NameError` (`04`); real DINOv2+CLIP test missing `@pytest.mark.slow` (`05`); `rescore_frontier` silent `except Exception` (`06`, merged into `P2CORE-06`); deprecated `min_words` forwarding (`07`); nightly torch bitwise skip (`12`). |
| `TESTQA-08..11` | L | BUG | `concept_curator.py`, `run_picbreeder_basis_branching.py`, 2 tests, 15 `except Exception: pass` sites | Duplicate `"may"` in stopword set (`08`); `torch.device("cpu")` default arg (`09`); `float(grad_tensor)` warning (`10`); 15 broad `except Exception: pass` blocks (`11`). |
| `P1-EXP8-1`, `P1-EVAL-6`, `PENDING-3` (`P1SUFR-28`), `PENDING-4`, `PENDING-5` | M / L | BUG / MATH | `run_cyclic_forgetting.py:455`, `analyze_selection_growth_factorial.py:44,237`, `build_naming_study.py:290-306,512`, `run_p4_stopped_stream.py:410` | Delta-verified still open from 2026-12-22: `tier==1` unchecked on rewired/grown children (`P1-EXP8-1` M); `col_sweep_sym_preservation` scored `higher_is_better=False` reversing win counts & p-values (`P1-EVAL-6` M); `as_nothing` applied under `"only the clean-up applied"` (`PENDING-3` M); `VERDICT` omits `<5` raters (`PENDING-4` L); stopped-stream `run_campaign` never checks split-42 reproduction while running (`PENDING-5` L). |

## 5. Performance and Memory Optimization Roadmap

All speedups and memory reductions below are **static estimates** derived from tensor shapes, FLOP counts, memory-bandwidth formulas, and call frequencies on Gemma-2-2B (`d_model=2304, V=256000, L=26`), Gemma-3-1B (`d_model=1152, V=262144, L=26`), DINOv2-S/14 (`d=384`), and CLIP-B/32 (`d=512`), targeting both AMD Ryzen 9 9900X CPU (AVX-512 BF16 encoders, FP32/FP64 observers, Windows/MKL/oneDNN) and CUDA GPUs. No live timing benchmarks were executed. All overlapping items across `PERF-*` and Wave 1/2 domain reports are deduplicated.

### 5.1 Ranked ROI Optimization Table (Deduplicated)

Note added 25 December 2026. Measured on 24 December 2026, these entries have little effect and rank as Low: PERF-01 (1 fallback in 14,320 stored calls), PERF-09 (1.2x on a 4 ms step), PERF-11 (no gain), PERF-15 (17 to 24 ms of 231 to 675 ms per generation, except pixel surprisal), PERF-17 (its premise is wrong: DINOv2Encoder has had cpu_bf16=True as default), PERF-18 (1.3x to 2.5x, 1 to 3 ms per step). Only the PERF-17 premise was confirmed separately; the benchmarks were not repeated.

| Rank | Canonical ID (+Aliases) | Sev | Target Location | Static Est. Speedup / RAM Reduction | Effort | Parity Risk |
|---:|---|---|---|---|---|---|
| 1 | `PERF-01` (+`P4LIB-23`) | C | `dark_matter_audit.py:632-640,791-865`; `p4_runner_core.py:1120-1345` | 2.0x to 3.5x faster P4 evals; removes 1.21-2.36 GB/call alloc churn | Low | Zero (exact) |
| 2 | `PERF-06` (+`P4LIB-24`) | C | `run_p3_suite_b_gemma3.py:1239-1372`; `run_p4_plasticity_diag.py:1345-1480`; `p4_runner_core.py:1119-1318,6045` | 5x to 20x faster WikiText/Integrity evals on dormant grafts; 40% to 60% faster P4 evals | Low | Zero (exact) |
| 3 | `PERF-05` | C | `llm/.../observer/baselines.py:1408-1436` | >2,000,000x `lm_head` FLOP cut; 3.34 GB -> ~10 MB peak RAM; 2x to 3x faster judge | Low | Zero (exact identity) |
| 4 | `PERF-07` | C | `p3_suite_a_protocol.py:970-1060,1538-1560`; `benchmark_suites.py:1705-1767` | 1.8x to 3.0x faster Suite A live-tail evolution; removes 2-3x 256k `log_softmax` per cand | Med | Zero (exact) |
| 5 | `PERF-08` | C | `p4_runner_core.py:1568-1844`; `dynamic_sae_graft.py:403-430`; `kv_residual_graft.py:165-384`; `p3_suite_a_protocol.py:1867-1885` | 2x to 4x faster graft forward; 20% to 40% faster P4 & P3A training | Low-Med | Zero (exact) |
| 6 | `PERF-09` (+`P2CORE-28`) | C | `llm_sae_encoder.py:45-115,347-353,626-676`; `discrete_eot.py:322-336` | 1.6x to 2.5x faster LLM+SAE teacher; ~800 MB peak RAM reduction | Med | Zero (exact) |
| 7 | `P3LIB-27` | H | `p3_suite_a_protocol.py:720-722,4720-4746` | 4 to 8 GB peak RAM saved (~40% cut); 15% to 20% faster split caching/slicing | Low | Zero (exact) |
| 8 | `P4LIB-26` | H | `p4_runner_core.py:597-616,713-716,791-794` | Removes ~3.0 GB discarded logit alloc + redundant layers 0..25 pass in multilayer prep | Low | Zero (exact) |
| 9 | `PERF-10` (+`P2SLATE-29`) | H | `run_phase3b_deepity_cure.py:440-470,538-553`; `run_phase5b_tier2_and_horizon.py:735-845` | ~1.9x faster `V=1` arm + 25% to 50% faster NLL misses & dark-matter skip | Low | Zero (exact) |
| 10 | `PERF-11` | H | `run_p3_suite_b_gemma2.py:1838-1970`; `p3_suite_a_protocol.py:1885-1891` | 1.5x to 1.8x faster Gemma-2 LoReFT/LoRA/O-LoRA training via fused tail batch | Low | Zero (exact) |
| 11 | `PERF-12` (+`P4LIB-25`, `P3LIB-28`, `P3SCR-31`, `P4SCR-26`) | H | `p3_suite_a_protocol.py:3095-3130`; `run_p3_suite_b_gemma2.py:3440`; `dark_matter_audit.py:1310-1455`; `p4_runner_core.py:4298` | 2x to 3x faster Pythia-160M/GPT-2 audits (5x to 8x on CUDA); avoids 20-40x model reloads | Low-Med | Zero (exact) |
| 12 | `P2CORE-27` | H | `teacher/concept_curator.py:364-415,468,610-635` | ~2x faster 16k/32k SAE concept bank curation (removes duplicate full encode) | Low | Zero (exact) |
| 13 | `PERF-17` (+`P1SUFR-32`, `P1SUFR-35`) | H | `scripts/run_kumar_alignment.py:240-246,1026-1086` (+ P1 pool scripts) | 2.5x to 3.5x faster Stage 2 CPU DINOv2 sweeps + eliminates worker thread thrash | Low | Low (BF16 cos > 0.999) |
| 14 | `P1SUFR-33` | H | `scripts/run_cyclic_forgetting.py:491-525` | ~4.8 GB RAM saved (8 x 600 MB CLIP) on `--group human_bred --graph-only` | Low | Zero (exact) |
| 15 | `PERF-15` | H | `src/efe_picbreeder/diagnostics/metrics.py:84-89,499-508` | 50x to 100x faster KoLeo logging; eliminates ~200 MB/gen FP64 Gram churn | Low-Med | Zero (`n<=2048`) |
| 16 | `P1CORE-30` (+`PERF-16`) | H | `src/efe_picbreeder/observer/offspring_efe.py:197-295,407-418` | 4x to 8x faster `OffspringEfeObserver` (removes 2x Cholesky + 4x MKL `eigh`) | Low | Zero (exact) |
| 17 | `P1DIAG-23` (+`PERF-14`) | H | `src/efe_picbreeder/diagnostics/weight_space.py:500-607` | 6x to 15x faster `train_sgd_twin` / `DifferentiableCPPN` + ~10x less autograd RAM | Med | Zero (exact) |
| 18 | `PERF-18` | H | `llm/.../diagnostics/layerize_dag.py:492-505` | 5x to 15x faster `DifferentiableDAG` sparse router fwd/bwd | Med | Zero (exact) |
| 19 | `PERF-13` (+`P2SUB1-37`) | H | `track2_llm_mutator/llm_mutator.py:679-920` | 2.5x to 3.5x faster Phase 3B mutations (unified KV batch + preallocated buffers) | Med | Low (seed grouping) |
| 20 | `PERF-26` | H | `trigger_routing.py:145-157,1422`; `run_p4_plasticity_diag.py:559-563` | 15x to 90x faster whitening fit + ~4.5x faster decode routing when `N_cov < d/2` | Med | Zero (exact Woodbury) |
| 21 | `PERF-19` | H | `dynamic_sae_graft.py:469-482`; `kv_residual_graft.py:217-229,399-408` | 1.5x to 2.5x faster CUDA eval/decode (removes up to 624 syncs/batch + 2x `route`) | Low-Med | Zero (exact) |
| 22 | `PERF-20` (+`P2CORE-29`, `P2CORE-32`) | H | `rff_blr_batch.py:437-470`; `cascading_exaptation.py:1135-1290`; `whitening.py:375` | 3x to 5x faster LLM observer ops + eliminates CUDA->CPU->CUDA whitening ping-pong | Low | Zero (exact) |
| 23 | `P3SCR-29` | H | `run_p3_suite_b_gemma3.py:2235-2339,4559-4579` | ~10x less prep waste during `--pareto-sweep` (~15-30 min saved per 5-seed sweep) | Low | Zero (exact) |
| 24 | `PERF-22` | M | `tail_runner.py:84-108,750-785`; `run_p3_suite_b_gemma2.py:610-630` | 2.4 to 6.0 GB RAM/VRAM saved across multi-split P3B/P4 runs | Low | Zero (exact) |
| 25 | `PERF-27` | M | `p3_suite_a_protocol.py:1597`; `whitening.py`; `diversity_metrics.py` | 5x to 7x faster CPU `eigvalsh`/`eigh` on `<=1024x1024` FP64 on Windows/MKL | Low | Zero (exact) |
| 26 | `PERF-24` | M | `src/efe_picbreeder/diagnostics/layerize.py:814-824,1440-1470,1740-1744` | 10x to 30x faster layer PCA (Gram `eigh`) + 15% to 25% faster CUDA twin SGD | Low | Zero (exact) |
| 27 | `PERF-25` | M | `run_cascading_exaptation.py:459-545`; `run_ablations.py:1185`; `exaptation.py:1159` | 15% to 35% fewer ViT/CLIP/DINOv2 forward passes in eval, bursts, & elitism | Low-Med | Zero (exact) |
| 28 | `PERF-21`, `23`, `28` | M | `sae_span_graft.py:495`, `tail_runner.py:900`, `atom_curator.py:483,560`, `exact_gp.py:190` | 2x to 4x faster atom curation; removes 10.4 GB ExactGP Cholesky churn; removes hook reflection | Low | Zero (exact) |
| 29 | `P1INFRA-26..27`, `P2SUB2-26`, `ARCH-17` | M | `run_phase5_experiments.py`, `check_determinism.py`, `alpha_eot.py:582`, `dark_matter_audit.py:1111` | Hoist shared encoders across 10 seeds; pre-cast determinism weights (1.5-2.5x); cut CUDA peak-token roundtrips; disable unused `bootstrap_95ci` | Low | Zero (exact) |
| 30 | `PERF-29..31`, `P1INFRA-28..29`, `P2SUB2-27..28` | L | `renderer.py`, `executor.py`, `app/server.py`, `p3_suite_a_protocol.py:2843`, `replot_paper1_figures.py:176`, `launch_supplementary.ps1:87` | Cache HSV offsets & `is_bf16_supported`; cache checkpoint validation; chunk `replot` Gram; reuse `StreamWriter`; explicit `gc.collect()` between seeds | Low | Zero (exact) |

### 5.2 Concrete Drop-In PyTorch, CPU, and CUDA Optimization Recipes

#### Recipe 1: Eliminate Per-Call 2.36 GB FP32 `lm_head` Allocation and Redundant Tail Passes (`PERF-01`, `P4LIB-04`)

```python
# llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:L631-L641
with torch.amp.autocast(device_type=h_for_head.device.type, enabled=False):
    logits = r.project_logits(h_for_head, fp32_head=bool(fp32_lm_head))
```

In `forward_tail_safe`, when `primary_fp32=True` and `reason is None`, either return `out` directly (matching P3B) or verify agreement strictly on `tail_hidden` before projecting `lm_head` once; never run `_once(True)` twice if `primary_fp32` was already `True`.

#### Recipe 2: Exact Label-Row Slicing in `LlmAsJudgeObserver` (`PERF-05`)

```python
# In LlmAsJudgeObserver.__init__:
self._label_ids = torch.tensor(self.pos_token_ids + self.neg_token_ids, dtype=torch.long, device=self.device)
self._n_pos = len(self.pos_token_ids)

# In LlmAsJudgeObserver.score_texts (algebraically exact since log Z cancels in logp_pos - logp_neg):
base_out = self.model.model(
    input_ids=suf_ids, attention_mask=full_attn, past_key_values=pkv_work,
    cache_position=cache_pos, use_cache=False,
)
h_last = base_out.last_hidden_state[row_idx, pos_idx, :]  # (B, d_model)
w_sub = self.model.lm_head.weight.index_select(0, self._label_ids)  # (<=8, d_model)
b_sub = self.model.lm_head.bias.index_select(0, self._label_ids) if self.model.lm_head.bias is not None else None
sub_logits = F.linear(h_last, w_sub, b_sub).float()
softcap = getattr(self.model.config, "final_logit_softcapping", None)
if softcap is not None and float(softcap) > 0.0:
    sub_logits = torch.tanh(sub_logits / float(softcap)) * float(softcap)
margin = (
    torch.logsumexp(sub_logits[:, : self._n_pos], dim=-1)
    - torch.logsumexp(sub_logits[:, self._n_pos :], dim=-1)
).double()
```

#### Recipe 3: Exact Dormancy Fast-Path Skip on Gemma-3 and Paper 4 Evaluators (`PERF-06`, `P4LIB-24`)

```python
# Guard strictly on activation-space grafts (mod is not None; never weight-space LoRA/O-LoRA):
dh = (h_g - c.hidden_at_hook).float()
act = (dh.abs() * c.content_mask.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
out_logits = base_w.clone()
if bool(act.any().item()):
    a_idx = torch.nonzero(act, as_tuple=False).reshape(-1)
    out = safe_eval.forward_tail_safe(h_g[a_idx].to(safe_eval.runner.dtype), c.slice_batch(a_idx), ...)
    out_logits[a_idx] = out.logits.detach().float().to(out_logits.device)
```

#### Recipe 4: Zero-Scatter Packed Top-q SAE Pooling (`PERF-09`)

```python
# Replace dense (B, S, d_sae) scatter + gather in llm_sae_encoder.py:L657-L676:
def trimmed_top_q_pool_packed(acts_valid: torch.Tensor, content_lengths: torch.Tensor, q: float) -> torch.Tensor:
    chunks = torch.split(acts_valid.float(), content_lengths.tolist(), dim=0)
    pooled = []
    for item_acts in chunks:
        k = max(1, int(math.ceil(q * item_acts.shape[0])))
        pooled.append(torch.topk(item_acts, k=k, dim=0).values.mean(dim=0))
    return torch.stack(pooled, dim=0)
```

#### Recipe 5: Precompute Frozen Inputs Outside Inner Training Loops (`PERF-08`)

Before `for st in range(steps):` in `train_modular_single_task`, `train_shared_bank_task`, `NormMatchedFreeResidualGraft`, and `train_baseline_arm`, compute `xn_all`, `gate_all`, `hn_all`, `dh_ref_all`, `x_tr_all`, `x_off_all`, and `u_coords` once under `torch.no_grad()` and slice per minibatch via `.index_select(0, idx)`. For multilayer ensembles (`[13, 17, 22]`), apply this precomputation to the first trainable site (`L13`), where `h_at_hook` is strictly static.

#### Recipe 6: Exact Incremental KoLeo Entropy for `n <= 2048` (`PERF-15`)

Maintain `_min_dsq` (`(max_samples,)` FP64) inside `IncrementalArchiveStats`. When appending `m` unit vectors `new_z` while `n + m <= max_samples`, compute only `dsq_cross = (2.0 - 2.0 * (new_z @ old_z.T)).clamp_min(0.0)` and `dsq_self` (`(m, m)` with `inf` diagonal), update `_min_dsq[:n] = torch.minimum(_min_dsq[:n], dsq_cross.min(dim=0).values)` and `_min_dsq[n:n+m] = torch.minimum(dsq_cross.min(dim=1).values, dsq_self.min(dim=1).values)`, reducing `koleo_entropy()` from `O(n^2 d)` to `O(n)`.

#### Recipe 7: Dual Woodbury Whitening When `N_cov < d_model` (`PERF-26`)

When `n_cov < d_model` in `fit_layer_background_stats`, form the `n_cov x n_cov` dual Gram matrix `G = (xc @ xc.T) / denom`, run `s, U = torch.linalg.eigh(G)` (`O(n_cov^3)` vs `O(d_model^3)`), recover `V = (xc.T @ U) * torch.rsqrt(denom * s.clamp_min(1e-12))`, and evaluate `_whiten_unit` via `x_white = inv_sqrt_lam * x + ((x @ V) * delta_inv_sqrt) @ V.T` whenever `2 * r < d_model`.

#### Recipe 8: Depth-Blocked Sparse Execution for `DifferentiableCPPN` and `DifferentiableDAG` (`P1DIAG-23`, `PERF-18`)

Precompute static per-depth `(src_max, k_d, edge_ids, src_idx, dst_local, bias_idx, act_groups, inv_perm)` tuples in `__init__`. Each forward pass constructs only a compact `(src_max, k_d)` block `W_d` per depth, executes `pre_d = state_in @ W_d + b_d`, and dispatches each non-empty activation group on its exact columns with zero `mask.any()` device syncs and zero unused column activations (`P1DIAG-09`).

## 6. Architecture, Code Quality, Duplication, Config-Wiring, and Test-Suite Improvement Roadmap

Synthesizing recommendations from `arch-drift-auditor` (`ARCH`), `p2-substrates-t2b-cfg` (`P2SUB2`), `p1-infra-orch` (`P1INFRA`), and `test-static-qa` (`TESTQA`), ordered by risk-adjusted reliability value:

### Tier 1: Immediate Surgical Integrity, Provenance, and Test-Suite Fixes

1. **Fix Windows UTF-8 subprocess handling (`P1CORE-02`/`ARCH-04`)**: Hash raw bytes in `provenance.py:code_diff_sha256` and pass `encoding="utf-8", errors="replace"` in `provenance.py:103` and `scripts/run_all_reruns.py:761,806`.
2. **Repair orchestrator 10-seed guards and safety (`P1-ORCH-1`, `P1INFRA-01..05`)**: Raise `ten_seed_refusal` only for selected steps; drop `p1_rff_vs_exact_gp` from `launch_supplementary.ps1`; enforce `outputs_10seed` on all four Paper 3 steps and both `control_only` Paper 1 controls; gate `OutputMirror.mirror()` on `session_committed`; validate `git_commit`/`device`/`processors` in `--deps-from-state`; pass `including_emulation=False` to `torch.cuda.is_bf16_supported()` (`P1INFRA-07`).
3. **Fix cross-package parity defects (`ARCH-01`, `ARCH-03`, `ARCH-06`, `ARCH-08`, `ARCH-14`, `ARCH-10`)**: Port `is_output` and `mark_all_hidden_units_trained()` into `LayerizedDAG` and preserve `_is_non_output_*` in `clone_model()`; port `VE-02` `_is_elitism_clone` preservation and `allow_frontier=False` into Paper 2 cascading runners; fix Paper 2 report Student-t CI labels; fix `llm_efe_picbreeder/substrates/__init__.py` `__all__`.
4. **Restore green, trustworthy test suites (`TESTQA-01..05`, `TESTQA-12`, `TESTQA-15`)**: Split `test_track2b_dsl.py:135-169` so functional degeneracy assertions run unconditionally without the `0.5 ms` wall-clock gate; replace the dead `DenseMLPRouter` guard in `test_audit_round2_p2.py:51-59` with a real `SharedDenseMLPTwin` test comparing `max_samples=None` vs a strict subset; add `Any` import to `llm_sae_encoder.py:29`; mark `test_multi_encoder.py:110` `@pytest.mark.slow`; add a tolerance-based assertion to `test_human_bred_forgetting.py:142` so it runs on non-nightly PyTorch builds; declare the `network` marker in `llm_efe_picbreeder/pyproject.toml`; add a fast smoke test for `src/efe_picbreeder/diagnostics/visualize.py`.
5. **Align Python packaging specs (`TESTQA-03`/`P1INFRA-30`)**: Add `transformers!=4.57.2` and optional `[prefetch]` (`huggingface_hub`, `datasets`) to root `pyproject.toml`, declare `scipy>=1.11` in `llm_efe_picbreeder/pyproject.toml`, and document one canonical host virtualenv meeting all pins.

### Tier 2: Library Consolidation and Config-Wiring Cleanup

6. **Unify Paper 3 Suite B (`ARCH-19`/`P3SCR-33`, `P3SCR-01,02,05,09`, `P2SUB2-10`)**: Collapse `run_p3_suite_b_gemma2.py` (5,686 LOC) and `run_p3_suite_b_gemma3.py` (4,739 LOC) into ~80-line model-spec wrappers over `p3_suite_b_protocol.py` (mirroring Suite A and Paper 4), with one `SafeTailEvaluator` in `tail_runner.py`, unified CLI (`--output-dir`, `--b1-eval-dtype`, `--b2-steps`), unified `ContinualStaticCAA`/`ContinualCASTBank`, and unified `run_cross_family_generation_audit`.
7. **Wire or prune dead YAML keys and standardize config paths (`P2SUB2-03,05,10..13,29`, `ARCH-07,11`, `P1INFRA-31`)**:
   - Point `shared_prep_pt` in `phase5b_tier2_and_horizon_{10seed,l8}.yaml` into their own `output_dir/runs/`.
   - Standardize `phase6_track2b_dsl*.yaml` (and `run_phase6_track2b_dsl.py:2011,2029`) to `REPO_ROOT`-relative `llm_efe_picbreeder/outputs/...` matching all 33 sibling LLM configs; update stale legacy `outputs/` defaults in Paper 1 configs/scripts/`README.md`.
   - Wire `p3_phase0_sanity.yaml` blocks into `run_p3_phase0_sanity.py` (or move to `notes:`); wire `p4_gemma*.yaml` to explicit `p3_suite_a_ckpt_dir` instead of string-rewriting `p3_suite_b_runs_dir`; wire or prune dead keys (`loreft_ranks`, `audits.v_audit`, `apply_b_dec_to_input`, `stats.seed_ddof`, `exp_*_arms` in Phase 5B); fix Phase 5B budget header comments (`960` vs `1,200`); suffix `_10seed`/`_l8` onto `experiment.name`.
8. **Centralize statistics and RFF-BLR Woodbury updates (`ARCH-05`/`PERF-04`, `ARCH-15`, `ARCH-17`, `ARCH-18`)**:
   - Extract `RffBlrObserver.update_from_features(psi, alea)` using `solve_triangular` + `(cov_next.diagonal() >= 0.0).all()` for both packages.
   - Centralize `exact_wilcoxon_signed_rank` and `random_sign_flip` (`(k+1)/(B+1)` + scale-relative tolerance) in `src/efe_picbreeder/stats.py` and remove the 9 diverging script-local copies (plus hardcoded `t=2.4469` in `recompute_text_numbers_2026_12_22.py` and redundant `with_paired_t_ci` wrappers in `run_phase{3,3b,5b}`).
   - Gate deprecated `bootstrap_95ci` in `dark_matter_audit.py:1111` off by default.
9. **Extract shared I/O, checkpoint, and evaluation-pack utilities (`ARCH-09`, `ARCH-20`)**:
   - `efe_picbreeder/io_utils.py`: one NaN-safe `atomic_write_json` (`allow_nan=False`, `fsync`, `os.replace`), `to_repo_rel_posix`, unified `check_zero_leaks`, and `configure_threads` (replacing 16 `_early_threads` copies).
   - `efe_picbreeder/diagnostics/checkpoints.py`: `_cppn_cfg_from_ckpt`, `load_winner_from_run`, `canonicalize_for_renderer`, `genotype_signature`.
   - `llm_efe_picbreeder/grafting/eval_packs.py`: single `cache_prompt_continuation_split`, `cache_off_topic_split`, `cache_integrity_probe`; replace 3 `deserialize_genome` copies with `Genome.from_dict()`.

### Tier 3: Structural Hygiene, Static Lint, and Test-Suite Speed

10. **Unify Paper 1 branching runners and archive superseded scripts (`ARCH-16`, `ARCH-21`)**: Share base loop, `detail_scorer`, `bar_elite_copies`, and resume logic between `BranchingEvolutionRunner` and `CascadingExaptationRunner`; migrate tests off superseded `run_p4_plasticity_diag.py` and archive ~8,500 LOC of historical one-off scripts (`run_p4_plasticity_diag.py`, `run_wave_c_*`, `run_r2_verify_p1.py`, `analyze_branching_500.py`).
11. **Clean up static lint backlog and test hygiene (`TESTQA-07..11`, `TESTQA-13..19`)**: Add `encoding="utf-8"` to all 34 test `read_text`/`write_text` calls; pass captured objects explicitly into closures before `del` to eliminate the 19 `F821` lint false positives; hoist mid-file imports in `test_audit_p3_p4_regressions.py` (`8` `F811` hits); narrow the 15 `except Exception: pass` blocks; replace `hash()` seeds in 3 tests with `hashlib.blake2b`; replace `float(grad_tensor)` with `.detach().item()`; mark slow >20s end-to-end tests with an `integration` marker to cut the `12m 47s` sequential feedback loop.

## 7. Live Test Suite and Static Analysis Report

All live checks were executed read-only by `test-static-qa` on `HEAD 0afb0d0` with `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `USE_TF=0`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=src;llm_efe_picbreeder/src`, and `pytest` `cache_dir` redirected to scratch.

### 7.1 Host Interpreter Matrix

| Interpreter | Python | `torch` | `cuda` | `transformers` | `numpy` | `scipy` | `pytest` | `ruff` | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `C:\Users\<user>\AppData\Local\Programs\Python\Python313\python.exe` *(used for pytest)* | 3.13.3 | `2.9.0+cpu` | `False` | `4.57.2` *(barred by LLM `pyproject.toml`)* | 2.2.6 | 1.15.3 | 8.4.1 | 0.14.7 | Only interpreter with `pytest>=8.0` + `torch` + `transformers` |
| `C:\anaconda\python.exe` | 3.12.7 | `2.10.0.dev20251210+cu128` | `False` | 4.57.1 | 2.0.0 | 1.16.0 | `7.4.4` *(< 8.0)* | installed | Golden torch for `test_human_bred_forgetting.py:142` |
| `C:\Python314\python.exe` *(bare `python`)* | 3.14.4 | `2.11.0+cpu` | `False` | MISSING | 2.4.4 | 1.17.1 | 9.0.2 | MISSING | Missing `transformers` and `ruff` |

### 7.2 Static Analysis Results (`288` `.py` Files)

- **`py_compile` + `ast.parse` (`288/288` files)**: `0` SyntaxErrors, `0` SyntaxWarnings (`src`: 60, `scripts`: 56, `tests`: 51, `llm_efe_picbreeder/src`: 56, `llm_efe_picbreeder/scripts`: 31, `llm_efe_picbreeder/tests`: 34).
- **Custom AST safety checks**: `0` hits for `duplicate_dict_key`, `mutable_default`, `bare_except`, `swallowed_except_continue`, `assert_tuple`, `eq_none`, `is_literal`, `redefined_def`, `shadow_builtin_*`, `open_no_encoding`, `shadowed_tests`, `assert_True`. Non-zero hits:
  - `swallowed_except_pass`: **`15`** (`run_phase0_sanity.py:223`, `run_phase3_sae_eot_ablation.py:236`, `run_phase3b_deepity_cure.py:360`, `run_phase6_track2b_dsl.py:326,2142`, `benchmark_suites.py:824`, `run_cascading_exaptation.py:187,1713,1777`, `run_phase10_ablation.py:228,241,675`, `run_r2_verify_p1.py:406`, `logger.py:49,55`).
  - `early_bare_return` in tests: **`1`** (`llm_efe_picbreeder/tests/test_audit_round2_p2.py:57`, `TESTQA-01`).
  - `Path.read_text`/`write_text` without `encoding=`: **`34`** (`0` in production `src/`/`scripts/`, `29` in `tests/`, `5` in `llm_efe_picbreeder/tests/`).
  - Library `except Exception: return ...`: **`1`** (`llm_efe_picbreeder/src/llm_efe_picbreeder/engine/branching_archive.py:453`, merged into `P2CORE-06`).
- **`ruff check --no-cache` (`0.14.7`)**:
  - Default rules (**`492`** errors): `E402` (289), `F401` (80), `F841` (30), `E731` (27), `F821` (21), `E741` (19), `F541` (10), `F811` (8), `E702` (7), `E401` (1).
  - Extended rules (`E9,F,B,W6,PLE,PLW,PLR0124,PLR0133,C408,RUF006,RUF012,RUF015`, **`838`** errors): `B905` (448), `B023` (91), `F401` (80), `C408` (56), `F841` (30), `PLW3301` (23), `F821` (21), `B007` (20), `B009` (14), `PLW2901` (12), `F541` (10), `PLW0603` (9), `B010` (8), `F811` (8), `RUF015` (3), `PLW1510` (2), `B033` (1), `B008` (1), `PLR0124` (1).
  - Triage of `F821` (21): `19/21` are verified safe closures referencing variables `del`'d later in the enclosing function (`TESTQA-14`); `2/21` (`llm_sae_encoder.py:125,387`, missing `Any`) are confirmed `typing.get_type_hints()` `NameError`s (`TESTQA-04`).

### 7.3 Live Pytest Execution Summaries

| Suite | Passed | Failed | Skipped | Deselected | Warnings | Wall Time | Exit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Root `tests/` (`-m "not slow and not network"`) | **656** | **0** | **1** | **4** | **4** | `371.43s` | `0` |
| `llm_efe_picbreeder/tests/` (`-m "not slow and not network"`) | **501** | **1** | **0** | **4** | **4** | `395.72s` | `1` |
| **Combined** | **1,157** | **1** | **1** | **8** | **8** | `767.15s` | `1` |

- **Root `tests/` skip (1)**: `tests\test_human_bred_forgetting.py:142: the digests are bitwise and belong to torch 2.10.0.dev20251210+cu128` (`TESTQA-12`).
- **Root `tests/` deselected (4)**: `test_cpu_bf16.py` (`test_cpu_bf16_dinov2_cosine_fidelity_and_unit_norm`, `test_jitter_views_1_aliasing_vs_smooth`) and `test_sanity_checks.py` (`test_dinov2_sanity_check_1_white_noise_trap`, `test_dinov2_sanity_check_2_decay_repulsion`).
- **Root `tests/` warnings (4)**: 2 Triton `cuobjdump.exe`/`nvdisasm.exe` warnings, 1 `torch.load` pickle protocol 4 warning (`test_va01_va02_va08_security_and_checkpoint_validation`), 1 `requires_grad=True` float conversion warning (`tests/test_cyclic_forgetting.py:197`, `TESTQA-10`).
- **LLM `tests/` deselected (4)**: `test_p3_grafting.py::test_fp32_tail_parity_cached_gpt2` and 3 `test_phase0.py` cached-model tests.
- **LLM `tests/` warnings (4)**: 2 Triton warnings, 1 `requires_grad=True` float conversion warning (`tests/test_p3_suite_b_unified.py:116`, `TESTQA-10`), 1 `DeprecationWarning` (`llm_mutator.py:829: clean_generated_proposition(min_words=10) is ignored; the lower word bound is soft_min_words=9.`, `TESTQA-07`).

#### Verbatim Live Failure (`TESTQA-02`, `llm_efe_picbreeder/tests/test_track2b_dsl.py:135-169`)

```text
__________ test_executor_speed_under_0p5ms_and_degenerate_detection ___________

    def test_executor_speed_under_0p5ms_and_degenerate_detection() -> None:
        """Sandboxed executor runs in <0.5 ms/program and flags constant/non-input loops."""
        rng = random.Random(512)
        tracker = ProgramInnovationTracker()
        asts = [create_random_matched_program_ast(tracker, rng, target_nodes=15) for _ in range(100)]
    
        # Warmup
        for a in asts[:5]:
            execute_program_ast(a, delta_s=0)
    
        t0 = time.perf_counter()
        for a in asts:
            execute_program_ast(a, delta_s=0)
        per_prog_ms = (time.perf_counter() - t0) * 1000.0 / len(asts)
>       assert per_prog_ms < 0.5, f"Executor too slow: {per_prog_ms:.3f} ms/program (limit 0.5 ms)"
E       AssertionError: Executor too slow: 0.541 ms/program (limit 0.5 ms)
E       assert 0.5413960001897067 < 0.5

llm_efe_picbreeder\tests\test_track2b_dsl.py:149: AssertionError
```

#### Confirmed Silent No-Op Regression Test (`TESTQA-01`, `llm_efe_picbreeder/tests/test_audit_round2_p2.py:51-59`)

```python
def test_u2_functional_modularity_uses_all_rows_by_default() -> None:
    ds = scr.make_synthetic_bridge_dataset(seed=0)
    torch.manual_seed(0)
    mlp = torch.nn.Sequential(torch.nn.Linear(ds.x_train.shape[1], 6), torch.nn.Tanh(), torch.nn.Linear(6, ds.y_train.shape[1]))
    if not hasattr(scr, "DenseMLPRouter"):
        return
    full = scr.compute_functional_jacobian_modularity(mlp, ds.x_train)
    assert all(math.isfinite(v) for v in full)
```

`DenseMLPRouter` does not exist in `shared_concept_router.py` (actual class is `SharedDenseMLPTwin`), so the test always returns early at line 57 without executing line 58 or verifying default row usage.

## 8. Audit Coverage Matrix and Provenance

### 8.1 Complete Swarm Roster, File/Line Coverage, Raw Counts, and Appendix Anchors

All 18 first-pass investigators operated strictly read-only without reading prior `docs/audit-*.md` or `docs/peer-review_*.md` reports. Two Wave 3a verifiers independently inspected live code at `HEAD 0afb0d0` for all 190 raw Critical/High filings and reconciled every Critical/High and `PENDING` item against `docs/audit-results_2026-12-22.md`.

| Agent | Wave / Role | Model | Prefix | Assigned Scope (Files / Lines) | Raw Findings (C / H / M / L = Total) | Companion Appendix Section |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `p1-cppn-enc-obs` | Wave 1 Domain | Gemini Neon (XHigh) | `P1CORE` | 33 files / 7,762 lines (0 skipped) | 0 / 10 / 18 / 13 = **41** | [R01](audit-results_2026-12-23_investigator-reports.md#r01-paper-1-core-cppn-encoders-and-observers-p1core) |
| `p1-engine-app` | Wave 1 Domain | Gemini Helium (XHigh) | `P1ENG` | 11 files / 8,421 lines (0 skipped) | 0 / 13 / 17 / 14 = **44** | [R02](audit-results_2026-12-23_investigator-reports.md#r02-paper-1-engine-and-interactive-explorer-app-p1eng) |
| `p1-diagnostics` | Wave 1 Domain | Gemini Neon (XHigh) | `P1DIAG` | 18 files / 10,696 lines (0 skipped) | 0 / 12 / 13 / 8 = **33** | [R03](audit-results_2026-12-23_investigator-reports.md#r03-paper-1-diagnostics-package-p1diag) |
| `p1-infra-orch` | Wave 1 Domain | Gemini Helium (XHigh) | `P1INFRA` | 34 files / 7,290 lines (0 skipped) | 0 / 6 / 15 / 14 = **35** | [R04](audit-results_2026-12-23_investigator-reports.md#r04-paper-1-infrastructure-orchestration-and-configs-p1infra) |
| `p1-scripts-evo` | Wave 1 Domain | Gemini Helium (XHigh) | `P1SEVO` | 13 files / 16,481 lines (0 skipped) | 0 / 10 / 21 / 13 = **44** | [R05](audit-results_2026-12-23_investigator-reports.md#r05-paper-1-evolution-branching-and-exaptation-scripts-p1sevo) |
| `p1-scripts-ufr-exp` | Wave 1 Domain | Gemini Helium (XHigh) | `P1SUFR` | 32 files / 15,614 lines (0 skipped) | 0 / 7 / 15 / 19 = **41** | [R06](audit-results_2026-12-23_investigator-reports.md#r06-paper-1-ufr-forgetting-naming-and-control-scripts-p1sufr) |
| `perf-optimizer` | Wave 1 X-Cut | Gemini Neon (XHigh) | `PERF` | 68 files / 88,209 lines read + sweeps | 6 / 14 / 8 / 3 = **31** | [R07](audit-results_2026-12-23_investigator-reports.md#r07-cross-cutting-performance-memory-and-algorithmic-audit-perf) |
| `arch-drift-auditor` | Wave 1 X-Cut | Gemini Neon (XHigh) | `ARCH` | 47 files / 60,851 lines + 400-file sweep | 0 / 6 / 12 / 3 = **21** | [R08](audit-results_2026-12-23_investigator-reports.md#r08-cross-cutting-architecture-duplication-and-contract-drift-audit-arch) |
| `test-static-qa` | Wave 1 Live QA | Gemini Helium (XHigh) | `TESTQA` | 288 `.py` static / 85 test files live | 0 / 3 / 8 / 8 = **19** | [R09](audit-results_2026-12-23_investigator-reports.md#r09-live-test-suite-static-analysis-and-qa-audit-testqa) |
| `p2-core-teacher` | Wave 2 Domain | Gemini Neon (XHigh) | `P2CORE` | 20 files / 13,656 lines (0 skipped) | 0 / 12 / 19 / 5 = **36** | [R10](audit-results_2026-12-23_investigator-reports.md#r10-paper-2-core-teacher-observer-engine-and-diagnostics-p2core) |
| `p2-substrates-t1-t3` | Wave 2 Domain | Gemini Helium (XHigh) | `P2SUB1` | 14 files / 12,955 lines (0 skipped) | 0 / 8 / 21 / 16 = **45** | [R11](audit-results_2026-12-23_investigator-reports.md#r11-paper-2-substrates-tracks-1-2a-2-llm-and-3-p2sub1) |
| `p2-substrates-t2b-cfg` | Wave 2 Domain | Gemini Helium (XHigh) | `P2SUB2` | 40 files / 9,364 lines (0 skipped) | 0 / 6 / 14 / 10 = **30** | [R12](audit-results_2026-12-23_investigator-reports.md#r12-paper-2-track-2b-dsl-and-all-36-llm-configs-p2sub2) |
| `p2-scripts-early` | Wave 2 Domain | Gemini Helium (XHigh) | `P2SEARLY` | 10 files / 11,882 lines (0 skipped) | 0 / 8 / 15 / 8 = **31** | [R13](audit-results_2026-12-23_investigator-reports.md#r13-paper-2-early-experiment-and-plotting-scripts-p2searly) |
| `p2-scripts-late` | Wave 2 Domain | Gemini Helium (XHigh) | `P2SLATE` | 5 files / 12,986 lines (0 skipped) | 2 / 13 / 13 / 8 = **36** | [R14](audit-results_2026-12-23_investigator-reports.md#r14-paper-2-late-experiment-scripts-phases-3b-5b-6-7-and-wave-c-p2slate) |
| `p3-grafting-lib` | Wave 2 Domain | Gemini Neon (XHigh) | `P3LIB` | 10 files / 13,480 lines (0 skipped) | 3 / 11 / 17 / 4 = **35** | [R15](audit-results_2026-12-23_investigator-reports.md#r15-paper-3-grafting-library-p3lib) |
| `p3-grafting-scripts` | Wave 2 Domain | Gemini Helium (XHigh) | `P3SCR` | 8 files / 12,807 lines (0 skipped) | 3 / 13 / 14 / 6 = **36** | [R16](audit-results_2026-12-23_investigator-reports.md#r16-paper-3-grafting-scripts-p3scr) |
| `p4-plasticity-lib` | Wave 2 Domain | Gemini Neon (XHigh) | `P4LIB` | 8 files / 13,948 lines (0 skipped) | 1 / 16 / 12 / 3 = **32** | [R17](audit-results_2026-12-23_investigator-reports.md#r17-paper-4-plasticity-library-p4lib) |
| `p4-plasticity-scripts` | Wave 2 Domain | Gemini Helium (XHigh) | `P4SCR` | 8 files / 7,262 lines (0 skipped) | 0 / 7 / 17 / 7 = **31** | [R18](audit-results_2026-12-23_investigator-reports.md#r18-paper-4-plasticity-scripts-p4scr) |
| `verify-p1-xcut` | Wave 3a Verifier | Gemini Neon (XHigh) | `V1` | 87 raw / 81 canonical W1 C/H + P1/X-Cut delta | 50 confirmed, 31 down, 0 refuted; +6 missed | [V1](audit-results_2026-12-23_investigator-reports.md#v1-wave-3a-verification-report-paper-1-and-cross-cutting) |
| `verify-p2-p3-p4` | Wave 3a Verifier | Gemini Neon (XHigh) | `V2` | 103 raw / 99 canonical W2 C/H + P2-P4 delta | 68 surviving (3C/65H), 29 H->M/L, 2 refuted; +13 carry-fwd | [V2](audit-results_2026-12-23_investigator-reports.md#v2-wave-3a-verification-report-papers-2-3-and-4) |
| `synthesizer` | Wave 3b Synthesis | Gemini Neon (XHigh) | none | Global cross-wave dedup (`-7` C/H) + report/appendix build | **130 live C/H (12C/118H)** + **489 M/L (322M/167L)** | This report + [Appendix](audit-results_2026-12-23_investigator-reports.md) |

### 8.2 Exact Repository File-Tree Breakdown at `HEAD 0afb0d0`

| Tree Slice | Files | Physical Lines | Audit Coverage |
| :--- | ---: | ---: | :--- |
| `src/efe_picbreeder/**/*.py` | 60 | 25,702 | 100% line-by-line + `py_compile`/`ast`/`ruff` |
| `scripts/**/*.py` | 56 | 36,738 | 100% line-by-line + `py_compile`/`ast`/`ruff` |
| `llm_efe_picbreeder/src/**/*.py` | 56 | 58,238 | 100% line-by-line + `py_compile`/`ast`/`ruff` |
| `llm_efe_picbreeder/scripts/**/*.py` | 31 | 44,937 | 100% line-by-line + `py_compile`/`ast`/`ruff` |
| **Subtotal: Production Python** | **203** | **165,615** | **100% (0 skipped)** |
| `configs/**/*.yaml` + `llm_efe_picbreeder/configs/**/*.yaml` | 53 | 5,901 | 100% line-by-line (`17` root + `36` LLM) |
| `pyproject.toml` (x2), 3 Colab `.ipynb`, `.ps1`, 2 `.html` apps | 8 | 3,088 | 100% line-by-line |
| **Subtotal: Domain-Partitioned Assigned Files** | **264** | **174,604** | **100% line-by-line (0 skipped)** |
| `tests/**/*.py` + `llm_efe_picbreeder/tests/**/*.py` | 85 | 31,591 | 100% `py_compile`/`ast`/`ruff` + live `pytest` (`1,158` tests) |
| **Combined Unique Repository Files Audited/Checked** | **349** | **206,195** | Zero existing tracked or untracked repo files modified |
