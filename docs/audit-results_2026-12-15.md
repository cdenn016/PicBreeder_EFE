# Consolidated Codebase Audit Results (2026-12-15)

- **Repository:** `EFE_Picbreeder` (`C:\Users\chris and christine\Desktop\EFE_Picbreeder`)
- **Commit:** `cfedb32`
- **Date:** `2026-12-15`
- **Audit Scope:** Full read-only static audit across Papers 1 through 4, shared utilities, YAML configurations, experiment runners, interactive explorer, Colab notebooks, packaging, and both visual and LLM pytest suites (49 test files). Excluded by scope: generated artifacts in `outputs/`, `runs/`, `.claude/worktrees/`, and `docs/archive/`.
- **Methodology:** Ten read-only auditors swept disjoint repository scopes against live files at commit `cfedb32`. A dedicated mechanical spot-checker then verified all 14 unique CRITICAL findings (16 raw entries), 39 top HIGH findings across all 10 scopes, and 1 MEDIUM cross-report duplicate pair (54 unique findings / 57 raw entries total) line-by-line against files on disk. Per standing read-only / no-concurrent-compute rules, no pytest suite, Python script, or GPU/CPU computation was executed, and no adversarial skeptic/defender adjudication pass was run.

## 1. Executive Summary and Severity/Category Matrix

Across 10 disjoint audit scopes, the sweep identified **219 raw findings**, which reduce after exact cross-report deduplication (3 duplicate pairs: `[E10]` into `[M4]`, `[P4-2]` into `[P3-6]`, `[P4-3]` into `[P3-5]`) to **216 unique findings**: **14 CRITICAL, 66 HIGH, 103 MEDIUM, and 33 LOW** (`100 BUG`, `38 MATH-STATS`, `30 CONFIG-WIRING`, `24 OPTIMIZATION`, `16 IMPROVEMENT`, `8 TEST-GAP`). Mechanical spot-checking confirmed all 54 checked findings (`51 CONFIRMED`, `3 CONFIRMED (with caveat)`, `0 REFUTED`). One spot-checked finding (`[M1]`) was adjusted from `HIGH` to `MEDIUM` because its tolerance floor is documented in the function docstring; `[L3]` and `[P2-6]` retained `HIGH` severity with updated caveats.

### Unique Finding Counts by Scope, Severity, and Category

| Section & Scope | Unique | CRIT | HIGH | MED | LOW | BUG | MATH-STATS | CONFIG-WIRING | OPT | IMPR | TEST-GAP |
| :- | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| A. Paper 1 Core Math, CPPN, Encoders, Observers (`M1`-`M16`) | 16 | 0 | 1 | 13 | 2 | 7 | 1 | 2 | 5 | 1 | 0 |
| B. Paper 1 Engines & Explorer App (`E1`-`E20`, excl. `E10`) | 19 | 0 | 4 | 10 | 5 | 9 | 2 | 2 | 4 | 2 | 0 |
| C. Paper 1 Diagnostics & UFR/Factorial (`D1`-`D21`) | 21 | 1 | 5 | 12 | 3 | 6 | 11 | 1 | 2 | 1 | 0 |
| D. Paper 1 Scripts, Orchestrator & Notebooks (`S1`-`S24`) | 24 | 2 | 6 | 11 | 5 | 11 | 2 | 7 | 1 | 3 | 0 |
| E. Paper 2 LLM Core Library (`L1`-`L21`) | 21 | 1 | 8 | 9 | 3 | 10 | 5 | 2 | 3 | 1 | 0 |
| F. Paper 2 Evolutionary Substrates (`U1`-`U20`) | 20 | 1 | 8 | 8 | 3 | 11 | 3 | 2 | 3 | 1 | 0 |
| G. Paper 2 Phase Scripts & YAML Configs (`P2-1`-`P2-25`) | 25 | 1 | 8 | 12 | 4 | 11 | 3 | 8 | 2 | 1 | 0 |
| H. Paper 3 Adapter Grafting (`P3-1`-`P3-34`) | 34 | 6 | 14 | 11 | 3 | 18 | 8 | 4 | 2 | 2 | 0 |
| I. Paper 4 Plasticity (`P4-1`-`P4-19`, excl. `P4-2`, `P4-3`) | 17 | 2 | 5 | 8 | 2 | 9 | 3 | 2 | 1 | 2 | 0 |
| J. Visual & LLM Test Suites (`T1`-`T19`) | 19 | 0 | 7 | 9 | 3 | 8 | 0 | 0 | 1 | 2 | 8 |
| **Total Unique Findings** | **216** | **14** | **66** | **103** | **33** | **100** | **38** | **30** | **24** | **16** | **8** |

Table notes:
- Deduplicated exact cross-report pairs (3 raw entries merged, 0 findings dropped): `[E10]` merged into `[M4]` (Section A); `[P4-2]` merged into `[P3-6]` (Section H); `[P4-3]` merged into `[P3-5]` (Section H). Secondary sections retain cross-reference pointers.
- Severity adjustment on mechanical spot-check: `[M1]` (`src/efe_picbreeder/stats.py:L61-L74`) was adjusted from `HIGH` to `MEDIUM` because `stats.py:L55` explicitly documents the `max(1, sum|d|)` floor; raw pre-spot-check HIGH count was 67.

### Cross-Cutting Systemic Themes

1. **10-seed campaign readiness gaps across Papers 1 through 4:** Multiple scripts and configs retain hardcoded 5-seed assumptions that break or distort 10-seed runs: Gemma-2 Suite B ignores YAML `experiment.seeds` completely (`[P3-1]`); Paper 4 10-seed configs use four extra seeds (`3001, 4093, 5003, 6007`) absent from Paper 3's 10-seed configs (`3141, 4096, 5555, 8192`) while enforcing a strict Paper 3 checkpoint gate (`[P4-1]`); `p1_rff_vs_exact_gp` hardcodes `dev5` seeds and crashes under `fresh10` (`[S5]`); Paper 2 Phases 3, 3B, and 5B hardcode `>= 4` win gates (passing at 4/10 = 40%) and `/5` labels while Phases 1 and 7 drift to `n - 1` (90%) (`[P2-5]`); Phase 5B's cross-family `null_ref` pool can drop below `133` docs at 10 seeds and crash `FrozenWhiteningProjection.fit` (`[P2-6]`); and report captions/headers across Papers 1 through 3 hardcode `n=5`, `2^5`, or `"10k Bootstrap CI"` (`[S20]`, `[P2-17]`, `[P3-3]`).
2. **Incomplete PR #29 (`outputs/paper{1,2,3,4}/`) migration stragglers:** Core scripts migrated cleanly, but several operational entrypoints were missed: `run_r2_verify_p3_p4.py` retains all 7 flat pre-PR #29 paths (`[P3-6]`); `EFE_Picbreeder_Colab_GPU.ipynb` Cell 12 stages and copies pre-PR #29 `outputs/` paths alongside a `gen_0199` vs `gen_0149` mismatch (`[S1]`); standalone Paper 1 defaults (`configs/cpu_overnight_rff_hsv.yaml`, `configs/picbreeder_exact_rff.yaml`, `run_sanity_checks.py`, `run_overnight_cpu.py`) still point outside `outputs/paper1/` (`[M9]`, `[S19]`); Phase 6 YAMLs omit the `llm_efe_picbreeder/` prefix (`[P2-18]`); and Explorer gallery/grouping and tests still target legacy flat folders (`[E20]`, `[T13]`).
3. **FP32 vs BF16 head-precision and numerical-stability mismatches:** Gemma-3 Suite B compares FP32-head arm logits against BF16-head cached `base_logits` in Integrity-32, B1 `untouched_kl_vs_base`, and row-anomaly checks (`[P3-2]`); Gemma-2 Suite B validation early stopping and LR-grid run unguarded BF16 forwards against FP32 `val` `base_logits` (`[P3-14]`); Paper 4 `--force-consensus-evals` and `--verify-consensus-seed` mix FP32 continuation evals against BF16 cached base/step-0 logits while leaving off-topic KL and integrity probes in BF16 (`[P4-5]`); `LLMTeacherSAEEncoder` casts caller FP32 SAEs in-place to BF16, leaving full-dictionary `PureTorchSAE.encode` vulnerable to E3 cancellation (`[L4]`); and float32 precision flaws affect `koleo_entropy` (`[D6]`), Track 3 `multinomial` (`[U4]`), and `selector_ufr` FP32 sensitivity gating (`[D4]`).
4. **Resume, provenance, and cache-fingerprint holes:** `run_all_reruns.py --resume-interrupted` fails provenance verification on every reused file (`[S3]`) and writes `state.json` before pre-flight refusals (`[S4]`); `provenance.py` excludes `git_dirty` from its SHA-256 (`[M2]`); `BranchingEvolutionRunner` never writes `config_fingerprint` to `summary.json`, appends onto stale `metrics.jsonl` after mismatch (`[E3]`), and fails to reconstruct `detail_scorer` on resume (`[E2]`); Suite A's `--resume-allow-commit-mismatch` unconditionally rejects normal-run seeds (`[P3-9]`); Gemma-2 Suite B hashes raw YAML including `seeds` (`[P3-1]`) and reuses stale `det_gen_cache` entries (`[P3-17]`); Paper 4 ignores `--force-consensus-evals` in its resume fingerprint (`[P4-6]`); Phase 3/3B/5B/6 caches and `ista_audits.json` skip fingerprint checks or share non-atomic `.pt` paths across 5-seed and 10-seed configs (`[S7]`, `[P2-7]`, `[P2-8]`); and Track 3 omits Phase 0, scrub report, and `cpu_bf16` from its corpus cache key (`[U3]`).
5. **Post-compute aggregation, schema-key, and report-serialization defects (PR #19 and PR #26 siblings):** Multiple scripts risk crashing or printing fabricated metrics only after hours of evolution/training finish: `run_r2_verify_p3_p4.py:aggregate_all()` indexes 6 nonexistent flat keys (`KeyError: 'mean_diff'`, `[P3-5]`); `p3_suite_a_protocol.py` crashes on `_json_safe` `None` round-trips (`float(None)`) and non-finite plot limits before writing `summary.json` (`[P3-4]`); `run_phase6_track2b_dsl.py` reads nonexistent summary keys (`UNKNOWN`, `0/0`, 10 `N/A`s, `[P2-2]`); `run_phase2_observer_ablation.py` reads `wins_a`/`wins` instead of `a_wins` (`0/5` on all 11 checks, `[P2-3]`); `run_p3_suite_b_gemma3.py` prints hardcoded stale 5-seed `NO-GO (REFUTED)` synthesis text (`[P3-3]`); `run_wave_c_p2_p3_reverify.py` crashes on missing `tau` (`[P2-1]`) and reads wrong keys / hardcoded prose (`[P2-4]`); `run_ablations.py` crashes on Google Drive output paths (`[S2]`); and Python `or` falsy-zero / `min(20, nan)` / `null.toFixed()` bugs corrupt or crash downstream UI and selection (`[E4]`, `[S15]`, `[P3-13]`, `[P3-22]`, `[P3-24]`).
6. **Scientific, statistical, and baseline-parity distortions:** Dense SGD twins in Paper 1 inherit sparse NEAT pass-through masks, discarding 75-90% of hidden units from novel-map, symmetry, and PCA audits (`[D1]`), while `novel_map_fraction` uses mismatched denominators across `LayerizedCPPN` vs `ReLUCPPN`/wide ReLU (`[D2]`); `selector_ufr` hardcodes `higher_is_better=True` for 9 lower-is-better metrics (`[D3]`); Track 3 RFF-BLR BALD projects disjoint splits onto an IID random Gaussian matrix, turning RKHS stability into random noise (`[U1]`); identical strict-inequality Pareto-frontier bugs in two separate `stage2_controls.py` files collapse zero-interference/zero-KL sweeps to 1 point (`[L2]`, `[P3-7]`); P3-H5 `_matched_dominance` combines independent 1D frontiers into non-existent operating points (`[P3-8]`); H4 `_match_clause` uses direction-blind `p_two_sided` (`[L3]`); unshuffled `[:256]` and right-padded `<pad>` slicing corrupt Track 3 and Suite A modularity (`[U2]`, `[P3-10]`); and RSM distillation truncates `off_dorm` (Gemma-3) or `S5..S8` (Gemma-2) (`[P3-15]`).
7. **Copy-paste monolith drift paired with targeted test gaps:** Heavy duplication across Paper 1 engines (`[E15]`), diagnostics (`[D21]`), scripts (`[S23]`), Paper 2 libraries/scripts (`[L21]`, `[P2-25]`), Paper 3 Suite B (`[P3-31]`, 10,115 lines across two scripts), Paper 4 monoliths (`[P4-17]`), and tests (`[T19]`) repeatedly produced one-sided bug regressions. Recent PR #16-#29 crash surfaces remain uncovered by tests (`[T3]`-`[T7]`, `[T13]`-`[T15]`), alongside unmarked HF downloads (`[T1]`) and a vacuous seed-independence test (`[T2]`).

## 2. Priority Action Queue

### 2.1 All Unique CRITICAL Findings (14)

| ID | Scope | Location | Core Defect | Concrete Fix | Spot-Check |
| :- | :- | :- | :- | :- | :- |
| `[D1]` | P1 Diagnostics | `diagnostics/layerize.py:L482-L493,L863-L889,L1623-L1767` | Dense SGD twins inherit sparse NEAT pass-through masks, dropping 75-90% of hidden neurons from novel-map, symmetry, and PCA audits. | Reset `_is_novel_*` and `_is_non_output_*` to all `True` in `reinitialize_lecun` (or expose explicit `eval_scope`). | CONFIRMED |
| `[S1]` | P1 Scripts/NB | `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L354,L387-L420` | Cell 12 stages/copies pre-PR #29 `outputs/` paths, stages `gen_0199.pt` instead of `gen_0149.pt` for `run_ufr_forgetting`, uses bare `"python"`. | Set `REPO_OUTPUTS = Path("outputs/paper1").resolve()`, stage both checkpoints, use `[sys.executable, ..., "--device", DEVICE]`. | CONFIRMED |
| `[S2]` | P1 Scripts/NB | `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L72,L230`; `scripts/run_ablations.py:L175-L185,L1196` | Default Colab Drive output dir outside repo causes `run_ablations.py` to crash after hours of evolution in `_to_repo_relative_posix`. | Allow external `--output-dir` in `_to_repo_relative_posix` (relative to `output_dir`) or write in-repo then copy; add `scipy` to Cell 4. | CONFIRMED |
| `[L1]` | P2 Core Lib | `diagnostics/compositional_ufr.py:L722-L747` | Unconditional `NameError: name 'ordered_concepts' is not defined` in `run_track2_concept_dag` shared-single-DAG branch. | Pass `probed_indices=None` at `L746` matching GCG and direct-objective arms. | CONFIRMED |
| `[U1]` | P2 Substrates | `track3_shared_bridge/shared_concept_router.py:L534-L538,L607-L610,L1132-L1146,L1296-L1308` | Track 3 RFF-BLR BALD projects disjoint splits onto IID `QR(randn)`, turning RKHS jitter into random noise and flattening BALD. | Build `func_proj` from top `d_epi` left singular vectors of centered `Z_white_train` and column-normalize per split. | CONFIRMED |
| `[P2-1]` | P2 Scripts | `scripts/run_wave_c_p2_p3_reverify.py:L602-L604`; `run_phase3b_deepity_cure.py:L1655-L1665` | `run_lc04` omits required kw-only `tau` (`TypeError`) and reads `phase5_audits` instead of `phase5_validation`. | Pass `cfg_3b.get("phase5_validation", {})` and `tau=float(cfg_3b["teacher"]["tau"])`. | CONFIRMED |
| `[P3-1]` | P3 Grafting | `scripts/run_p3_suite_b_gemma2.py:L421,L4642,L4714,L4768-L4770` | Gemma-2 Suite B ignores YAML `experiment.seeds` (runs 5 seeds on 10-seed preset) and hashes full raw YAML in per-seed fingerprints. | Default `--seeds` to `None`, read `exp.get("seeds")`, strip run-level metadata from `compute_run_fingerprint`. | CONFIRMED |
| `[P3-2]` | P3 Grafting | `scripts/run_p3_suite_b_gemma3.py:L726-L777,L1194-L1346,L1987-L2078`; `tail_runner.py:L673-L756` | Gemma-3 Suite B mixes FP32-head arm logits against BF16-head cached `base_logits` in Integrity-32, B1 `untouched_kl_vs_base`, and row guards. | Add `fp32_head` option to `cache_prefix` / route integrity base, B1 KL, and guard refs through FP32 `safe_eval.base_logits_for`. | CONFIRMED |
| `[P3-3]` | P3 Grafting | `scripts/run_p3_suite_b_gemma3.py:L3989-L3994`; `run_p3_suite_b_gemma2.py:L4436,L4476,L4552-L4554` | Gemma-3 report hardcodes stale 5-seed `NO-GO (REFUTED)` synthesis verbatim; Gemma-2 hardcodes `rho_cal`/`mu_D`, `n=5`, and mislabels Bootstrap CI. | Format all synthesis sections and headers dynamically from `summary`; rename Gemma-2 CI label to `"95% Paired-t CI"`. | CONFIRMED |
| `[P3-4]` | P3 Grafting | `grafting/p3_suite_a_protocol.py:L201-L205,L3465,L3644-L3647,L4552-L4590`; `run_r2_verify_p3_p4.py:L1834-L1835` | `_json_safe` `None` round-trip crashes Suite A aggregation (`float(None)`), drops `numeric_keys`, and hits non-finite plot limits before saving `summary.json`. | Add `_as_float(v)` (`None -> nan`), union `numeric_keys`, filter finite plot bounds, write JSON/CSV/MD before plotting. | CONFIRMED |
| `[P3-5]` *(dup `P4-3`)* | P3 / P4 Shared | `scripts/run_r2_verify_p3_p4.py:L1836,L1994-L2000`; `dark_matter_audit.py:L1099-L1113` | `aggregate_all()` indexes 6 nonexistent flat keys (`pt['mean_diff']`, etc.) on nested `full_paired_comparison` dict (`KeyError`). | Index `pt['sign_flip'][...]`, `pt['wilcoxon']['p_two_sided']`, `pt['ci95_paired_t'][...]` and fix CI heading. | CONFIRMED |
| `[P3-6]` *(dup `P4-2`)* | P3 / P4 Shared | `scripts/run_r2_verify_p3_p4.py:L21,L144,L157-L159,L174-L176` | All 7 hardcoded paths missed PR #29 (`outputs/paper{3,4}/`, `outputs/shared/`), causing immediate `FileNotFoundError`. | Point `OUT_DIR` to `outputs/shared/r2_verify_p3_p4` and `MODEL_SPECS` to `outputs/paper{3,4}/...` (or derive from YAML). | CONFIRMED |
| `[P4-1]` | P4 Plasticity | `plasticity/p4_runner_core.py:L5752-L5805`; `configs/p4_*_10seed.yaml` | Paper 4 10-seed YAMLs list 4 seeds absent from Paper 3 10-seed configs and crash immediately on the unconditional Paper 3 checkpoint gate. | Align Paper 4 10-seed seeds with Paper 3 (`3141, 4096, 5555, 8192`), set 10-seed checkpoint dir, scope check to `need_c1 | ver_c1`. | CONFIRMED |
| `[P4-4]` | P4 Plasticity | `scripts/run_p4_plasticity_diag.py:L2706-L2714`; `dark_matter_audit.py:L663-L680` | `layer_grafts={}` is falsy in `_run_tail_once`, routing Layer-13 states straight to Layer 18 (skipping Layers 14-17) and failing `assert ml_diff < 5e-2`. | Pass non-empty identity `layer_grafts` (or call `runner._run_layers(h13, 14, ...)` directly). | CONFIRMED |

### 2.2 Top HIGH Scientific, Correctness, and Infrastructure Findings

| Priority Tier | IDs | Summary of Impact & Required Fix |
| :- | :- | :- |
| **Scientific / Statistical Validity** | `[D2]`, `[D3]`, `[D4]`, `[D5]`, `[D6]`, `[L2]`, `[L3]`, `[L5]`, `[L8]`, `[U2]`, `[P2-5]`, `[P3-7]`, `[P3-8]`, `[P3-10]`, `[P3-11]`, `[P3-12]`, `[P3-15]` | Fix mismatched `novel_map_fraction` denominators (`[D2]`), inverted `higher_is_better` on 9 `selector_ufr` metrics (`[D3]`), bypassed/L-inf FP32 gate (`[D4]`), dead-channel symmetry bias (`[D5]`), float32 KoLeo cliff (`[D6]`), sibling zero-KL/interference Pareto collapse (`[L2]`, `[P3-7]`), direction-blind H4 match clause (`[L3]`), view-flipping EoT margin inflation (`[L5]`), `NaN -> p=1e-4` MC sign-flip (`[L8]`), unshuffled `[:256]` and `<pad>` modularity slicing (`[U2]`, `[P3-10]`), hardcoded `>= 4` 10-seed gates (`[P2-5]`), chimeric P3-H5 dominance (`[P3-8]`), P3-H2 dominant-UFR block (`[P3-11]`), `no_eot_v1` 4x dormancy confound (`[P3-12]`), and truncated RSM distillation (`[P3-15]`). |
| **Precision, Resume & Provenance Integrity** | `[M2]`, `[E2]`, `[E3]`, `[S3]`, `[S4]`, `[S6]`, `[S7]`, `[L4]`, `[U3]`, `[P2-7]`, `[P2-8]`, `[P3-9]`, `[P3-14]`, `[P3-17]`, `[P4-5]`, `[P4-6]` | Hash `git_dirty` in `provenance.py` (`[M2]`); restore `detail_scorer` and stamp `config_fingerprint` / truncate `metrics.jsonl` in `BranchingEvolutionRunner` (`[E2]`, `[E3]`); fix `--resume-interrupted` mtime cutoff and pre-flight state persistence in `run_all_reruns.py` (`[S3]`, `[S4]`); isolate 5-seed/10-seed caches atomically and validate all checkpoint fingerprints (`[S6]`, `[S7]`, `[U3]`, `[P2-7]`, `[P2-8]`, `[P3-9]`, `[P3-17]`, `[P4-6]`); preserve FP32 SAE weights (`[L4]`) and align FP32 `lm_head` across validation/base/strict evals (`[P3-14]`, `[P4-5]`). |
| **Runtime Crashes, Wiring & Report Corruption** | `[E1]`, `[E4]`, `[S5]`, `[S8]`, `[L6]`, `[L7]`, `[L9]`, `[U4]`, `[U5]`, `[U6]`, `[U7]`, `[U8]`, `[U9]`, `[P2-2]`, `[P2-3]`, `[P2-4]`, `[P2-6]`, `[P2-9]`, `[P3-13]`, `[P3-16]`, `[P3-18]`, `[P3-19]`, `[P3-20]`, `[P4-7]`, `[P4-8]`, `[P4-9]` | Forward `lambda_epi`/`use_eot` in branching runners (`[E1]`); guard `null.toFixed` in `index.html` (`[E4]`); parameterize `p1_rff_vs_exact_gp` seeds (`[S5]`) and `p1_weight_space` deps (`[S8]`); fix `rescore_frontier` (`[L6]`), zero-gain burst rebasing (`[L7]`), `LlmAsJudgeObserver` NaN sort (`[L9]`), Track 3 float32 multinomial (`[U4]`), Track 2A CUDA prefix tensor (`[U5]`), Track 2/2B macro corruption and `R_exec` drops (`[U6]`-`[U8]`), Track 1 elitism clone/cap regressions (`[U9]`), Phase 2/6/Wave-C report keys (`[P2-2]`-`[P2-4]`), Phase 5B `null_ref` rank crash (`[P2-6]`), Suite B falsy-zero LR grid, B1 cell mismatch, `lora_ctl.attach` teardown, and sweep parity (`[P3-13]`, `[P3-16]`, `[P3-18]`, `[P3-19]`), `RoutedPerTaskTailLoRA` `_ctx`/decay bugs (`[P4-7]`), and dead YAML keys (`[P2-9]`, `[P3-20]`, `[P4-8]`, `[P4-9]`). |
| **Test Suite Safety & Coverage** | `[T1]`, `[T2]`, `[T3]`, `[T4]`, `[T5]`, `[T6]`, `[T7]` | Mark live HF downloads `@pytest.mark.slow` (`[T1]`); fix duplicate `seed=42` check (`[T2]`) and shift-invariant fake logits (`[T3]`); add fast regression tests for PR #19/#23/#26/#27/#28 crash surfaces (`[T4]`-`[T7]`). |

### 2.3 Highest-ROI Optimization and Architectural Improvement Opportunities

| Category | ID | Scope | Hotspot / Structural Issue | Expected Benefit |
| :- | :- | :- | :- | :- |
| `OPTIMIZATION` | `[P3-30]` | P3 Grafting | Gemma-3 Suite B caches 3 FP32 `(B, 4, 262144)` tensors on train splits; lacks `dh==0` skip; Suite A/B run external NLL twice per arm and re-score final inner gen. | Cuts 5-11 GB peak RAM on Gemma-3 Suite B and hours of CPU wall time across 5- and 10-seed reruns. |
| `OPTIMIZATION` | `[P3-29]` | P3 Grafting | `OLoRAAdapterLayer` multiplies full dense FP32 `frozen_delta` instead of stacked rank-`t*r` factors; `compute_intruder_dimension_svd` recomputes `svd(W_base)` every call. | ~50-100x lower O-LoRA delta FLOPs and minutes saved per run on repeated base-weight SVDs. |
| `OPTIMIZATION` | `[D14]` | P1 Diagnostics | `DifferentiableCPPN.forward` runs every activation over all `N` columns before `torch.where` (also a `0 * NaN` grad hazard). | 10-30x reduction in elementwise autograd compute/memory across 720k+ SGD twin/factorial steps. |
| `OPTIMIZATION` | `[P4-16]` | P4 Plasticity | `_pad_split_to_seq_len` reruns ~19 full model prefix passes solely to right-pad zeros; routed LoReFT/LoRA project full `(B, S, d)` instead of active rows; blind auditor recomputes identical off-topic NLLs. | Major CPU wall-time savings across C1/C2 caching, routed baselines, and cross-family audits. |
| `OPTIMIZATION` | `[L16]`, `[L17]`, `[L18]` | P2 Core Lib | `curate_concept_bank` encodes full 16k/32k SAE twice in Pass 1; `LLMTeacherSAEEncoder` deep-copies untouched KV layers and scatters `(B, S, 32k)` twice; `ista_sparse_code_check` recomputes `cand @ w_dec` for all rows. | 2x faster Pass-1 curation, 30-70% less KV-copy bandwidth, 600-800 MB lower peak RAM, 2-7x fewer ISTA matmuls. |
| `OPTIMIZATION` | `[P2-21]`, `[P2-22]` | P2 Scripts | Phase 3B encodes 2 EoT views for `NO_EOT_ARM` (`V=1`); Phase 1 re-extracts identical 4,096-doc corpora for 10-seed runs. | 2x faster `NO_EOT_ARM` inference; avoids full 4,096-doc teacher re-extraction on 10-seed Phase 1. |
| `OPTIMIZATION` | `[E12]`, `[E13]`, `[E14]` | P1 Engines/App | Unbounded `CascadeLineageTracker.records` ($O(G^2)$ pickling); unchanged elitism clones re-encoded every gen; Explorer decompresses up to 2 MB/checkpoint per request and resends all 12 PNGs per click. | Eliminates multi-second checkpoint stalls, saves 4-8% backbone compute, removes Explorer lag/flicker. |
| `OPTIMIZATION` | `[M10]`, `[M12]`, `[M13]`, `[M14]` | P1 Core Math | `ExactGpObserver` $O(T N^2)$ Cholesky reallocation; `sign_flip_pvalues` `itertools.product` (~390 MB at `n=20`); sequential RND ensemble loops + syncs; 5 CUDA syncs in `semantic_efe`. | Eliminates GBs of memory churn, ~50x faster exact sign-flip at `n=16..20`, cleaner GPU utilization. |
| `OPTIMIZATION` | `[U16]`, `[U17]`, `[D20]`, `[T16]` | P2 Sub / P1 / Tests | Trailing wasted LLM decode pass in `llm_mutator`; unneeded weight grads in Track 3 `Q_func`; redundant sweep renders/encodes; 14k-step training loops in non-`slow` unit tests. | Faster decode/modularity/sweeps and significantly faster default `pytest -m "not slow"` cycles. |
| `IMPROVEMENT` | `[P3-31]`, `[P4-17]` | P3 & P4 | 10,115-line duplication across `run_p3_suite_b_gemma{2,3}.py`; 6,121-line `p4_runner_core.py` + 3,512-line `run_p4_plasticity_diag.py`. | Eliminates primary root cause of one-sided regressions (`[P3-1]`-`[P3-3]`, `[P3-14]`, `[P3-18]`, `[P4-4]`, `[P4-12]`). |
| `IMPROVEMENT` | `[E15]`, `[D21]`, `[S23]`, `[L21]`, `[P2-25]`, `[T19]` | Repo-wide | Shared runner, diagnostic, script, and test helper duplication (`conftest.py` absent in both test suites). | Single source of truth for canonicalization, JSON sanitization, provenance, paired stats, and test hygiene. |

## 3. Mechanical Spot-Check Ledger

`@spot-checker` mechanically verified 54 unique findings (57 raw entries: all 14 unique CRITICALs, 39 top HIGHs across all 10 scopes, and 1 MEDIUM exact-duplicate pair) directly against commit `cfedb32` on disk, strictly read-only.

### Spot-Check Totals

| Scope / Severity | Unique Checked | Raw Entries | Confirmed | Confirmed (with caveat) | Refuted |
| :- | -: | -: | -: | -: | -: |
| CRITICAL (all 10 reports) | 14 | 16 | 14 | 0 | 0 |
| HIGH (top across all 10 reports) | 39 | 39 | 36 | 3 | 0 |
| MEDIUM (duplicate verification) | 1 | 2 | 1 | 0 | 0 |
| **Total** | **54** | **57** | **51** | **3** | **0** |

### Complete Verified Findings Table (54 Unique Entries)

| ID | Section | Verified File & Lines | Status | Mechanical Verification Summary |
| :- | :- | :- | :- | :- |
| `[D1]` | C | `src/efe_picbreeder/diagnostics/layerize.py:L482-L508,L863-L870,L1623-L1767` | CONFIRMED | `reinitialize_lecun` overwrites only weights/biases without resetting `_is_novel_*`/`_is_non_output_*`; `extract_layer_maps_and_pca` slices by those oracle masks. |
| `[S1]` | D | `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L354,L387-L420`; `run_weight_space_experiment.py:L289-L290`; `run_ufr_forgetting.py:L100,L200-L202` | CONFIRMED | Cell 12 uses `Path("outputs")`, stages `gen_0199.pt` while `run_ufr_forgetting` expects `gen_0149.pt` under `outputs/paper1/`, and calls bare `"python"`. |
| `[S2]` | D | `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L72,L122-L130,L218,L230`; `scripts/run_ablations.py:L80,L175-L185,L1196` | CONFIRMED | Drive `OUTPUT_ROOT` is outside repo; `run_ablations.py:L1196` raises `ValueError` in `_to_repo_relative_posix`; Cell 4 omits `scipy`. |
| `[L1]` | E | `llm_efe_picbreeder/.../diagnostics/compositional_ufr.py:L671-L747` | CONFIRMED | Shared single-DAG branch (`L722`) passes undefined `ordered_concepts` at `L746`, causing unconditional `NameError`. |
| `[U1]` | F | `llm_efe_picbreeder/.../track3_shared_bridge/shared_concept_router.py:L534-L538,L607-L610,L1132-L1146,L1296-L1308` | CONFIRMED | `func_proj` is `QR(randn)` independent of inputs/corpus; disjoint halves `proj0`/`proj1` yield orthogonal random views in `compute_rkhs_eot_variance`. |
| `[P2-1]` | G | `llm_efe_picbreeder/scripts/run_wave_c_p2_p3_reverify.py:L602-L604`; `run_phase3b_deepity_cure.py:L1655-L1665`; `phase3b_deepity_cure.yaml:L160` | CONFIRMED | Omits required kw-only `tau: float` (`TypeError`) and reads `phase5_audits` instead of `phase5_validation`. |
| `[P3-1]` | H | `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L421,L4642,L4714,L4768-L4770`; `p3_gemma2_2b_full_10seed.yaml:L11-L12` | CONFIRMED | `--seeds` defaults to `DEFAULT_SEEDS` (never reads `exp.get("seeds")`); `L421` hashes full raw YAML dict into per-seed fingerprint. |
| `[P3-2]` | H | `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L726-L728,L760-L777,L1194-L1346,L1987-L2078` | CONFIRMED | `cache_integrity_probe` and `evaluate_integrity_probe_base` use BF16 while `eval_integrity_probe`, B1 KL, and guard refs compare FP32 arm logits against BF16 `base_logits`. |
| `[P3-3]` | H | `run_p3_suite_b_gemma3.py:L3989-L3994`; `run_p3_suite_b_gemma2.py:L4436,L4476,L4552-L4554,L5408-L5409` | CONFIRMED | Gemma-3 hardcodes two non-f-string 5-seed `NO-GO (REFUTED)` sections verbatim; Gemma-2 hardcodes `mu(D)`, `rho_cal`, `rho=0.10`, `n=5`, and `Bootstrap 95% CI`. |
| `[P3-4]` | H | `grafting/p3_suite_a_protocol.py:L201-L205,L3464-L3465,L3508,L3543-L3544,L3632-L3647,L4534-L4590`; `run_r2_verify_p3_p4.py:L1834-L1835` | CONFIRMED | `_json_safe` writes `None` for non-finite floats; reload runs unchecked `float(None)`, inspects only seed 0 for `numeric_keys`, and plots unguarded min/max before saving `summary.json`. |
| `[P3-5]` *(dup `P4-3`)* | H / I | `scripts/run_r2_verify_p3_p4.py:L1836,L1994-L2000`; `plasticity/dark_matter_audit.py:L1099-L1113` | CONFIRMED | `L1997-L1999` indexes 6 nonexistent flat keys on nested `full_paired_comparison` output (`summary_a`, `summary_b`, `sign_flip`, `wilcoxon`, `ci95_paired_t`, `bootstrap_95ci`). |
| `[P3-6]` *(dup `P4-2`)* | H / I | `scripts/run_r2_verify_p3_p4.py:L21,L144,L157-L159,L174-L176` | CONFIRMED | All 7 hardcoded paths (`OUT_DIR`, `p4_runs_dir`, `p3_phase0`, `p3_suite_a_ckpts`) remain pre-PR #29 flat paths. |
| `[P4-1]` | I | `plasticity/p4_runner_core.py:L5752-L5760,L5797-L5805`; `p4_*_10seed.yaml`; `p3_*_10seed.yaml` | CONFIRMED | P4 10-seed YAMLs use 4 seeds (`3001, 4093, 5003, 6007`) absent from P3 10-seed YAMLs (`3141, 4096, 5555, 8192`); `L5800-L5804` unconditionally raises `FileNotFoundError`. |
| `[P4-4]` | I | `scripts/run_p4_plasticity_diag.py:L326-L328,L2706-L2714`; `plasticity/dark_matter_audit.py:L663-L675` | CONFIRMED | `layer_grafts={}` is falsy at `L663`, routing Layer-13 states directly to Layer 18 (`r.num_prefix_layers`), skipping Layers 14-17 and failing `assert ml_diff < 5e-2`. |
| `[M1]` | A | `src/efe_picbreeder/stats.py:L55,L61-L74` | CONFIRMED (with caveat) | `L66` imposes a `1e-12` floor via `max(1.0, sum|d|)`, breaking scale invariance for tiny diffs; caveat: docstring `L55` documents this floor intentionally (adjusted `HIGH -> MEDIUM`). |
| `[M2]` | A | `src/efe_picbreeder/provenance.py:L146-L160,L172-L189,L222-L227` | CONFIRMED | `"git_dirty"` sits outside hashed `body` (`L146-L151`); `provenance_status` returns `STATUS_CURRENT` on SHA match without checking `git_dirty`. |
| `[M4]` *(dup `E10`)* | A / B | `src/efe_picbreeder/engine/runner.py:L373-L385` | CONFIRMED | `_encode_with_encoder` gates multi-view encoding on `alpha_jit > 0.0`, disabling both `RndEnsembleObserver`'s learned view-noise path and `EoTSemanticEfeObserver` CLIP EoT. |
| `[E1]` | B | `engine/branching_archive.py:L813-L831,L1537-L1583`; `engine/cascading_exaptation.py:L785-L803` | CONFIRMED | Both runners omit `lambda_epi` and `use_eot` when constructing `EoTSemanticEfeObserver.from_clip_model` and omit them from `summary.json`. |
| `[E2]` | B | `engine/branching_archive.py:L833-L846,L1050-L1056,L1311-L1324,L1351` | CONFIRMED | `_try_resume` restores `archive.rank_by == "u_detail_eot"` without constructing or syncing `self.detail_scorer`, passing `u_detail_eot=None` (`-inf` rank). |
| `[E3]` | B | `engine/branching_archive.py:L874-L896,L1079,L1219-L1227,L1489,L1537-L1587` | CONFIRMED | `summary.json` omits `"config_fingerprint"`, and fingerprint mismatch sets `ckpt_path=None`, skipping `_try_resume` and `_truncate_metrics_from(0)`. |
| `[E4]` | B | `app/static/index.html:L871-L902`; `app/hybrid_efe.py:L598-L650` | CONFIRMED | Backend emits JSON `null` for non-finite Tab 2 metrics; `renderHybridState` calls `.toFixed(...)` unconditionally (`TypeError`). |
| `[D2]` | C | `diagnostics/layerize.py:L601-L614,L1624-L1645,L1755-L1766`; `diagnostics/wide_control.py:L40-L44,L241-L243` | CONFIRMED | `LayerizedCPPN` divides `num_novel_maps` by `num_structural_novel` while `ReLUCPPN` divides by all `sum(widths[1:-1])` dense slots; `wide_control` pairs them directly. |
| `[D3]` | C | `diagnostics/selector_ufr.py:L95-L109,L629,L653,L658` | CONFIRMED | `aggregate_selector_ufr` hardcodes `higher_is_better=True` across all 13 metrics despite 9 being lower-is-better. |
| `[D4]` | C | `diagnostics/selector_ufr.py:L72-L93,L375-L386,L406-L468,L550-L583`; `layerize.py:L533-L558` | CONFIRMED | Skips `float32_render_sensitivity` when `max_diff < 1e-4`, perturbs weights only (no biases), compares $L_\infty$ to an RMSE bar, still trains twins on excluded genomes, and omits exclusion from `selector_parity_block`. |
| `[D6]` | C | `diagnostics/metrics.py:L92-L99,L289,L494-L499` | CONFIRMED | Both KoLeo implementations compute `(2.0 - 2.0 * sim).clamp(min=0.0)` in float32, collapsing distances `< 3.5e-4` to `0.0`. |
| `[S3]` | D | `scripts/run_all_reruns.py:L307-L310,L990-L1009,L1036,L1052-L1059,L1438-L1453,L1479` | CONFIRMED | Retry overwrites `rec["started_at"]`, causing `provenance_check` to reject attempt-1 reused files as older than the step; `p1c_exaptation_budget_matched` omits `--no-resume`. |
| `[S4]` | D | `scripts/run_all_reruns.py:L1350-L1416,L1563-L1568` | CONFIRMED | `save_state` runs at `L1350` (and in `finally:` with `mirror.mirror()`) before all five pre-flight refusal checks (`L1359`-`L1414`). |
| `[S5]` | D | `scripts/run_all_reruns.py:L293-L303`; `scripts/run_r2_verify_p1.py:L936-L957` | CONFIRMED | `stage_block3` hardcodes `seed42` and `[137, 256, 512, 1024]`, crashing under `fresh10` and ignoring fresh seeds under `dev5_plus_fresh5`. |
| `[S7]` | D | `scripts/run_all_reruns.py:L339-L344`; `configs/phase3_sae_eot_ablation_10seed.yaml:L10,L121` | CONFIRMED | 10-seed Phase 3 YAML writes `naive_zscore_moments.pt` into the 5-seed directory outside `p2_phase3.outputs_10seed`. |
| `[L2]` | E | `llm_efe_picbreeder/.../diagnostics/stage2_controls.py:L237-L283` | CONFIRMED | `pareto_lower_frontier` strict `i < best` drops `(0.0, 0.0)` whenever `(a_max, 0.0)` exists, making `interference_at_adaptation` return `NaN` for all `lv < a_max`. |
| `[L3]` | E | `llm_efe_picbreeder/.../diagnostics/h4_gates.py:L145-L167,L215-L237,L320-L343` | CONFIRMED (with caveat) | Direction-blind `p_two_sided > 0.25` lets a significantly superior control clear `R1`/`R4` and yield `"GO"`; caveat: docstring `L146` notes this matches the plan's literal wording (spec-level loophole). |
| `[L4]` | E | `teacher/llm_sae_encoder.py:L229`; `teacher/pure_sae.py:L175-L184,L231-L264,L290-L306` | CONFIRMED | `sae.to(dtype=bfloat16)` mutates caller FP32 SAE in-place; full-dictionary `encode(..., concept_idx=None)` runs `h - b_dec` in BF16 (unlike FP32 fused path). |
| `[L5]` | E | `engine/cascading_exaptation.py:L320-L337,L361,L1049-L1065,L1144-L1161`; `teacher/concept_curator.py:L240-L242` | CONFIRMED | Per-view `max_pos` before EoT allows view-flipping margin inflation in outer evolution while inner bursts fix `target_concept_idx` outside EoT. |
| `[L6]` | E | `engine/branching_archive.py:L439-L468` | CONFIRMED | `rescore_frontier` calls `score_fn(z_stack, already_whitened=True)` inside bare `except Exception: return 0`, omitting `jitter_var`, `r_nat`, `alpha_nat`, and `texts`. |
| `[U2]` | F | `track3_shared_bridge/shared_concept_router.py:L329-L333,L1934-L1948,L2059` | CONFIRMED | `texts_train` prepends `evo_texts` before `wiki_train`, and `compute_functional_jacobian_modularity` slices unshuffled `coords[:256]`. |
| `[U4]` | F | `track3_shared_bridge/shared_concept_router.py:L1328-L1334` | CONFIRMED | Float32 `softmax` + `torch.multinomial(..., replacement=False)` without floor or float64 Gumbel-top-k crashes on float32 underflow. |
| `[U5]` | F | `track2_llm_mutator/llm_mutator.py:L553-L562` | CONFIRMED | `_precompute_prefix_caches` leaves `p_tensor` on CPU, crashing on CUDA models during `__init__`. |
| `[P2-2]` | G | `scripts/run_phase6_track2b_dsl.py:L1500-L1510,L1955-L1983` | CONFIRMED | Report reads nonexistent `arm_summary`/`verdict` instead of `arms`/`go_nogo`, emitting `UNKNOWN (0/0)` and 10 `N/A`s. |
| `[P2-3]` | G | `scripts/run_phase2_observer_ablation.py:L2079-L2082`; `diagnostics/ufr_suite.py:L1147-L1164` | CONFIRMED | `_w()` reads `wins_a`/`wins` instead of `a_wins`, printing `0/5` (or `0/10`) for all 11 Section 3 win ratios. |
| `[P2-5]` | G | `run_phase3_sae_eot_ablation.py:L2203-L2294`; `run_phase3b_deepity_cure.py:L2541-L2563`; `run_phase5b_tier2_and_horizon.py:L2666-L2706` | CONFIRMED | Phases 3, 3B, and 5B hardcode `>= 4` win gates and `/5` verdict strings, breaking 10-seed threshold scaling. |
| `[P2-6]` | G | `scripts/run_phase5b_tier2_and_horizon.py:L2016-L2020,L3658-L3664`; `teacher/whitening.py:L305-L316` | CONFIRMED (with caveat) | Lacks `< 128` disjoint half-split fallback and `d_out` clamp against `len(null_ref)`; caveat: `L2018` sets `r_rogue=4, d_out=min(128, d_model//2)`, making the crash threshold `len(null_ref) <= 132` (tighter than claimed `<= 131`). |
| `[P3-7]` | H | `llm_efe_picbreeder/.../grafting/stage2_controls.py:L152-L212,L230-L257` | CONFIRMED | Strict `mf < best_metric` collapses flat `0.0`-KL sweeps to 1 point, returning `NaN` in `interpolate_at_lift` and `[]` in `matched_lift_targets`. |
| `[P3-8]` | H | `grafting/p3_suite_b_protocol.py:L1099,L1117-L1149`; `run_p3_suite_b_gemma{2,3}.py:L3508/L3117` | CONFIRMED | `_matched_dominance` combines independent 1D frontiers for BWT and KL; both Suite B scripts omit `"loreft_r1"` from `B2_SWEEP_BASELINES_DEFAULT`. |
| `[P3-9]` | H | `grafting/p3_suite_a_protocol.py:L539-L563,L4281-L4314` | CONFIRMED | `include_commit=False` hashes `git_commit: None`, never matching normal-run `sha256`; unguarded `torch.load` at `L4309`; Phase 0 SHA omitted. |
| `[P3-10]` | H | `grafting/p3_suite_a_protocol.py:L2421-L2427,L2441,L2456,L2665`; `tail_runner.py:L462-L472`; `shared_concept_router.py:L1943` | CONFIRMED | Right-padded `[:, -4:, :]` extracts `<pad>` tokens; `[:256]` drops 100% of `off_test_wiki`; DAG dedup uses 320 rows vs DenseMLP's 256. |
| `[P3-13]` | H | `scripts/run_p3_suite_b_gemma2.py:L2707`; `scripts/run_p3_suite_b_gemma3.py:L2351` | CONFIRMED | `best_val_score or -math.inf` treats valid `0.0` lift as falsy, demoting it below negative lifts. |
| `[P3-14]` | H | `scripts/run_p3_suite_b_gemma2.py:L929-L940,L986-L990,L1775-L1917,L2676-L2691,L5095,L5115` | CONFIRMED | Validation stoppers and LR-grid run raw BF16 `forward_tail` against FP32 cached `base_logits`; off-topic KL omits `_bad_train_logits_reason`. |
| `[P3-15]` | H | `scripts/run_p3_suite_b_gemma3.py:L1823-L1829,L2187-L2193`; `run_p3_suite_b_gemma2.py:L4943-L4945,L5133-L5135` | CONFIRMED | Gemma-3 `cat([t0_evo_u, off_dorm_u])[:2048]` drops `off_dorm`; Gemma-2 `u_tr_cm[:1024]` truncates unshuffled `S1..S8` to `S1..S4`. |
| `[P3-16]` | H | `run_p3_suite_b_gemma2.py:L2428-L2429,L3595-L3622`; `run_p3_suite_b_gemma3.py:L2113-L2114,L3190-L3278`; `p3_suite_b_protocol.py:L1083-L1084` | CONFIRMED | Aggregation reads frozen top-level B1 `matrix`/`cells` instead of `dormancy_cells[headline_cell]`, diverging from `score_h4_from_payloads`. |
| `[P4-5]` | I | `plasticity/p4_runner_core.py:L684-L751,L1248-L1289,L5733-L5911`; `dark_matter_audit.py:L539-L547,L740-L795` | CONFIRMED | `forward_tail_safe` ignores instance `continuation_fp32_lm_head` attrs; base/step-0 caches and integrity/off-topic probes stay BF16 under strict FP32 flags. |
| `[P4-6]` | I | `plasticity/p4_runner_core.py:L285-L305,L5708-L5780` | CONFIRMED | `p4_config_seed_fingerprint` omits `args.force_consensus_evals`, reusing BF16 caches under `--resume --force-consensus-evals`. |
| `[P4-8]` | I | `plasticity/p4_runner_core.py:L2552,L2564-L2565,L4051-L4075,L5765,L5913` | CONFIRMED | Hardcodes `[64]` in C3, omits `atoms_per_task`/`multilayer_m` from `m_grid_all`, hardcodes `"multilayer_sae_m64"`, ignores `c3_cfg["n_tasks"]`. |
| `[T1]` | J | `tests/test_multi_encoder.py:L109-L142`; `tests/test_picbreeder_preset.py:L226-L269` | CONFIRMED | Both tests load live DINOv2/CLIP models from YAML without `@pytest.mark.slow`. |
| `[T2]` | J | `llm_efe_picbreeder/tests/test_p3_suite_a_unified.py:L389-L394` | CONFIRMED | Calls `build_suite_a_dataset(seed=42, ...)` twice instead of testing two distinct seeds. |

### Refuted Findings and Cross-Report Reconciliations

- **Refuted audit findings on spot-check:** **0**. Every one of the 54 spot-checked findings held on disk (51 verbatim, 3 with documented caveats applied above and in their respective sections).
- **Exact cross-report duplicates deduplicated (-3 raw entries):**
  1. `[P3-5]` (Section H) and `[P4-3]` (Section I): Identical `KeyError: 'mean_diff'` crash in `run_r2_verify_p3_p4.py:L1836,L1994-L2000`. Retained as `[P3-5]` (whose nested key listing matches `dark_matter_audit.py:L1099-L1113` verbatim; `[P4-3]` misnamed `summary_a`/`summary_b` as `n, mean_a, mean_b`).
  2. `[P3-6]` (Section H) and `[P4-2]` (Section I): Identical missed PR #29 layout across all 7 hardcoded paths in `run_r2_verify_p3_p4.py:L21,L144,L157-L159,L174-L176`. Retained as `[P3-6]` (merging `[P4-2]`'s additional usage line references `L316,L617,L1308,L1364`).
  3. `[M4]` (Section A) and `[E10]` (Section B): Identical `alpha_jit > 0.0` gate in `src/efe_picbreeder/engine/runner.py:L373-L385`. Retained as `[M4]` (broader scope covering both `RndEnsembleObserver` and `EoTSemanticEfeObserver`, enriched with `[E10]`'s references).
- **Partial overlaps kept unique and cross-referenced (4 pairs):** `[M9]` <-> `[S19]` (2 stale YAML `output_dir` values); `[S7]` <-> `[P2-7]` (Phase 3 10-seed `moments_cache` path); `[S14]` <-> `[T8]` (module-level env/thread mutations); `[D21]` <-> `[S23]` (`canonicalize_for_renderer` duplication).
- **Distinct sibling-file / adjacent-line patterns kept unique (3 pairs):** `[L2]` (`diagnostics/stage2_controls.py`) vs `[P3-7]` (`grafting/stage2_controls.py`), identical bug in two separate files; `[U2]` (`shared_concept_router.py:L1943`) vs `[P3-10]` (`p3_suite_a_protocol.py:L2421-L2427,L2665`), distinct defects linked by call chain; `[P3-4]` (`run_r2_verify_p3_p4.py:L1834-L1835`) vs `[P3-5]` (`L1997-L1999`), adjacent lines with distinct failure modes.
- **Cross-report factual resolutions applied:**
  1. `audit_p1-scripts.md:L217` listed `BranchingEvolutionRunner` fingerprint-checked resume as Checked and Clean; spot-checking refuted that claim via `[E3]` (`summary.json` omits `config_fingerprint` and mismatch skips `_truncate_metrics_from(0)`), so it is omitted from Section K.
  2. `audit_p2-scripts.md:L248` claimed Phase 6's `load_gemma_scope2_sae` casts cleanly to `cpu_bf16`; qualified in Section K per `[L4]` (avoids E3 cancellation because Gemma Scope 2 has `apply_b_dec_to_input=False`, but still quantizes caller FP32 weights in-place to BF16).
  3. `[P4-17]` originally included `SafeTailEvaluator` among classes duplicated inside `run_p4_plasticity_diag.py`; corrected in Section I because `run_p4_plasticity_diag.py:L326-L328` now imports `SafeTailEvaluator` from `dark_matter_audit` (the remaining ~1,800+ duplicated lines still hold).

## Section A: Paper 1 Core Math, CPPN-NEAT, Encoders, Observers, Shared Utilities & Configs (`p1-math-core`)

**Scope:** 42 files (`src/efe_picbreeder/{__init__,config,device,provenance,seeds,stats}.py`, `cppn/*`, `encoder/*`, `observer/*`, `configs/*.yaml`, `configs/seeds/presets.yaml`).
**Unique Counts:** 16 findings (0 CRITICAL, 1 HIGH, 13 MEDIUM, 2 LOW | 7 BUG, 1 MATH-STATS, 2 CONFIG-WIRING, 5 OPTIMIZATION, 1 IMPROVEMENT). Absorbs duplicate `[E10]` into `[M4]`; `[M1]` adjusted `HIGH -> MEDIUM` on spot-check.

### [M1] Exact sign-flip tolerance floor breaks scale invariance (`MEDIUM` [adjusted from `HIGH` on spot-check] | `MATH-STATS` | spot-checked; caveat noted)
- **Location:** `src/efe_picbreeder/stats.py:L55, L61-L74`
- **Evidence:** `sign_flip_pvalues` (`L66`) computes `tol = rel_tol * max(1.0, float(np.abs(d).sum()))` with default `rel_tol = 1e-12`, followed by `np.abs(s_perm) >= abs(s_obs) - tol` (`L71-L73`). Because of `max(1.0, ...)`, `tol` is lower-bounded by `1e-12` regardless of the scale of `diffs`. **Spot-check caveat:** docstring `L55` explicitly states `"Sums within rel_tol * max(1, sum|d|) of the observed one count as extreme"`, indicating an intentional zero-noise floor rather than an accidental typo.
- **Impact:** Reachable whenever paired differences have small magnitude (`sum(|d|) ~ 1e-12` or smaller, such as tiny KL/BALD/probability shifts). Breaks scale invariance of the randomization test: for `d = [1e-12, 1e-12, 1e-12, 1e-12, 4e-13]`, `s_obs = 4.4e-12` and `tol = 1e-12` falsely count `3.6e-12 >= 3.4e-12` as extreme, doubling `p_two_sided` from `0.0625` to `0.125`; for `d = [1e-13] * 10`, `p_two_sided` inflates from `0.00195` to `1.0`.
- **Fix:** Replace `L66` with `tol = rel_tol * float(np.abs(d).sum())` (keeping `0.0 >= 0.0` exact on all-zero vectors while restoring strict scale invariance for non-zero vectors), or expose a separate explicit `abs_tol: float = 0.0` parameter.
- **Falsifies:** All callers only pass paired differences with `min_{s: S_s != S_obs} |S_obs - S_s| > 1e-12`, or an absolute `1e-12` zero-noise floor is explicitly required by callers.

### [M2] Provenance SHA-256 and cache reuse ignore `git_dirty` (`HIGH` | `BUG` | spot-checked)
- **Location:** `src/efe_picbreeder/provenance.py:L146-L160, L172-L189, L222-L227`
- **Evidence:** `build_provenance` (`L146-L160`) stores `"git_dirty": git_is_dirty(repo_root)` in the outer return dict (`L157`) but excludes it from `body` (`L146-L151`) over which `sha256` is computed (`L154`). `provenance_status` (`L180`) immediately returns `STATUS_CURRENT` whenever `stored.get("sha256") == current.get("sha256")` without inspecting `git_dirty`.
- **Impact:** Modifying tracked source files locally without committing (`git_dirty=True`) matches a clean-`HEAD` hash, causing `run_is_reusable` to silently reuse stale pre-edit artifacts or accept dirty-worktree artifacts as clean-`HEAD` results after reverting.
- **Fix:** When `include_commit=True`, incorporate a hash of `git diff HEAD` into `body` (or fail reuse in `provenance_status` whenever `stored.get("git_dirty")` or `current.get("git_dirty")` is `True`) and report `"git_dirty"` in `diffs`.
- **Falsifies:** Dirty-tree edits are deliberately excluded from cache invalidation (contradicts module docstring `L1-L6`).

### [M3] `JitterMatchedKnnObserver` fails to mask non-finite `jitter_var` in `score` and `update` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/observer/baselines.py:L133-L141, L187-L208`
- **Evidence:** Unlike `RffBlrObserver` (`rff_blr.py:L150-L161,L211-L212`), `ExactGpObserver` (`exact_gp.py:L135-L142,L167-L168`), and `RndEnsembleObserver` (`rnd_ensemble.py:L245-L249,L280`), which AND `torch.isfinite(batch.jitter_var)` into `valid_mask`, `JitterMatchedKnnObserver.score` (`L199-L207`) checks only `batch.embeddings`. `compute_aleatoric` maps `NaN`/`Inf` jitter to `1.0`, leaving `finite_in = torch.isfinite(base.score)` `True` and yielding a finite positive score `novelty / (sigma0_sq + alpha_jit)`. `update()` inherits `KnnNoveltyObserver.update()` and admits non-finite `jitter_var` rows into the archive.
- **Impact:** Under `configs/baseline_b_asal_knn_jitter.yaml`, candidates with non-finite `jitter_var` can win selection and enter the archive, breaking VC-04 control parity with `RffBlrObserver` and `ExactGpObserver`.
- **Fix:** In `JitterMatchedKnnObserver.score`, AND `torch.isfinite(batch.jitter_var.to(device=alea.device))` into `finite_in` when `self.alpha_jit > 0.0 and batch.jitter_var is not None`, zero `epistemic` on invalid rows, and override `update` to filter non-finite `jitter_var` rows before calling `super().update`.
- **Falsifies:** Non-finite `jitter_var` in `JitterMatchedKnnObserver` is intentionally penalized to `jitter_var=1.0` rather than rejected with `-inf`.

### [M4] `EvolutionRunner._encode_with_encoder` disables multi-view encoding when `alpha_jit == 0.0`, breaking `RndEnsembleObserver` learned view-noise and `EoTSemanticEfeObserver` CLIP EoT (`MEDIUM` | `CONFIG-WIRING` | spot-checked; consolidates duplicate `[E10]`)
- **Location:** `src/efe_picbreeder/observer/rnd_ensemble.py:L324-L328`, `src/efe_picbreeder/engine/runner.py:L210-L241, L373-L385`
- **Evidence:** `RndEnsembleObserver.update` (`L324-L328`) implements two non-double-counting jitter regimes (VC-02): when `alpha_jit == 0`, `use_view_targets = (self.alpha_jit <= 0.0) and (new_views is not None)` trains members against random jitter views so they learn heteroscedastic aleatoric variance directly. Likewise, `build_observer` (`runner.py:L210-L241`) supports `kind == "eot_semantic_efe"` with `use_eot=cfg.observer.use_eot`. However, `EvolutionRunner._encode_with_encoder` (`runner.py:L374-L378`) gates multi-view encoding on `self.cfg.encoder.alpha_jit > 0.0`, forcing `num_views=1, max_shift_px=0.0` (`view_embeddings=None`) whenever `alpha_jit == 0.0` (contrast `branching_archive.py:L913-L924` and `cascading_exaptation.py:L890-L901`, which omit the `alpha_jit > 0.0` guard).
- **Impact:** Configuring `encoder.alpha_jit: 0.0` with `jitter_views: 2` and `jitter_max_shift_px: 1.0` under `EvolutionRunner` turns `RndEnsembleObserver`'s documented `use_view_targets=True` path into dead code and silently collapses `eot_semantic_efe` CLIP EoT to a single unperturbed view with `u_var == 0.0`.
- **Fix:** Remove `self.cfg.encoder.alpha_jit > 0.0` from `use_jitter` in `EvolutionRunner._encode_with_encoder` (relying on `jitter_views >= 1 and jitter_max_shift_px > 0.0`, since no-jitter configs already set `jitter_max_shift_px: 0.0`), or enable multi-view encoding whenever `alpha_jit > 0.0`, `getattr(self.observer, "use_eot", False)`, or `observer.kind == "rnd_ensemble"`.
- **Falsifies:** No runner-driven experiment uses `RndEnsembleObserver` with `use_view_targets=True` or `eot_semantic_efe` with `alpha_jit=0.0`.

### [M5] `provenance._sidecar` misclassifies non-existent dotted run directories and extensionless files (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/provenance.py:L191-L214`
- **Evidence:** `_sidecar` (`L191-L193`) computes `return p / filename if p.is_dir() or p.suffix == "" else p.with_name(p.name + ".provenance.json")`.
- **Impact:** For a not-yet-created directory containing a dot (such as `outputs/rff_sigma0.05_seed42` or `runs/beta2.0_seed0`), `p.is_dir()` is `False` and `p.suffix` is `".05"`/`.0"`: `write_provenance(run_dir, prov)` before `mkdir` writes sibling file `rff_sigma0.05_seed42.provenance.json`, and after `run_dir` is created, `read_provenance`/`run_is_reusable` looks inside `rff_sigma0.05_seed42/provenance.json` and permanently misses (`STATUS_LEGACY`). Conversely, an extensionless file target (`Path("outputs/checkpoint")`) resolves to `outputs/checkpoint/provenance.json`, raising `FileExistsError`/`NotADirectoryError`.
- **Fix:** Add an explicit `is_dir: bool | None = None` parameter to `write_provenance`, `read_provenance`, `run_is_reusable`, and `invalidate_provenance` (when `None`, inspect `p.is_dir()`/`p.is_file()` if `p.exists()`, else match known file extensions rather than `p.suffix == ""`).
- **Falsifies:** Callers never pass dotted directory names before `mkdir` and never attach provenance to extensionless files.

### [M6] `EoTSemanticEfeObserver.score()` mutates telemetry state consumed by `update()` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/observer/semantic_efe.py:L740-L777, L792-L808`; `src/efe_picbreeder/observer/base.py:L104-L105`
- **Evidence:** `BaseObserver.score` (`base.py:L105`) specifies `"Score a batch of encoded candidates without mutating observer state."` Yet `EoTSemanticEfeObserver.score()` calls `score_detailed()` -> `score_split()`, mutating `self._last_stats` (`L740`) and `self.last_details` (`L776`), and `update()` (`L807`) injects `self._last_stats` into its returned metrics dict.
- **Impact:** Any diagnostic, probe, or archive evaluation invoking `observer.score(probe_batch)` between scoring the population and calling `observer.update(pop_batch, winners)` overwrites `self._last_stats` and `self.last_details`, corrupting logged generation metrics (`raw_bald_mean`, `u_eot_mean`, `pop_eot_margin_mean`, `pop_positive_margin_frac`). `self.last_details` also retains ~10 CPU batch tensors indefinitely.
- **Fix:** Return stats inside `EoTSemanticBatchDetails` instead of mutating `self._last_stats` in `score()`, or add `record_stats: bool = False` (default `False` on `score()`, `True` only on the runner's primary population call).
- **Falsifies:** `EoTSemanticEfeObserver.score` is guaranteed never to be called on non-population batches between population scoring and `update()`.

### [M7] `encode_clip_text_prototypes` silently ignores its `device` parameter and returns CPU tensors (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/observer/semantic_efe.py:L370-L386, L414-L436`
- **Evidence:** `CLIPTextEncoderCache.__init__` pins `self.device = torch.device("cpu")` (`L379`), `get_clip_text_encoder_cache` keys on `(str(model_name), "cpu")` (`L420`), and `encode_clip_text_prototypes` (`L429-L436`) returns `cache.encode_texts(prompts)` (CPU tensor, `L405`), silently ignoring `device`.
- **Impact:** Masked in `EoTSemanticEfeObserver.from_clip_model` because `__init__` moves embeddings to `self.device` afterward (`L549, L560`). Direct callers invoking `encode_clip_text_prototypes(prompts, device="cuda")` get a CPU tensor and hit a CUDA/CPU device mismatch error on dot products with CUDA image embeddings.
- **Fix:** Keep the cached CLIP text model on CPU (zero pinned text-tower VRAM per VC-19) and return `cache.encode_texts(prompts).to(device)` (~150 KB for 74 prompts).
- **Falsifies:** `encode_clip_text_prototypes` is documented as CPU-only and drops the unused `device` parameter.

### [M8] `device.py` strips CUDA device index (`cuda:N` -> `cuda`) and loses CPU model/ISA flags on Windows (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/device.py:L48-L49, L88-L109, L127-L145`
- **Evidence:** (1) `resolve_device_choice` (`L48-L49`) converts `cuda:<idx>` to `"cuda"`, discarding GPU index (unlike `config.py:resolve_device`), while `describe_runtime` (`L127`) and `accelerator_name` (`L143`) check exact `device == "cuda"` and hardcode GPU `0`. (2) `_cpu_model` (`L88-L96`) and `_cpu_flags` (`L99-L109`) read Linux `/proc/cpuinfo` only; on Windows `_cpu_flags` always returns `[]` and `_cpu_model` falls back to generic `platform.processor()`.
- **Impact:** `EFE_DEVICE=cuda:1` silently targets GPU 0 (and passing `"cuda:1"` to `describe_runtime`/`accelerator_name` skips GPU properties); Windows workstations record empty `cpu_flags` (hiding AVX-512 / `avx512_bf16`) and generic family strings in runtime provenance.
- **Fix:** Preserve validated `cuda:<idx>` strings in `resolve_device_choice` (using `torch.device(device).index or 0` and `device.startswith("cuda")`), and add Windows fallbacks for `_cpu_model` (`winreg` `ProcessorNameString`) and `_cpu_flags` (`torch.__config__.show()` / CPU probe).
- **Falsifies:** Multi-GPU selection and Windows runtime provenance are explicitly out of scope.

### [M9] Stale `output_dir` paths, `jitter_views: 1` vs `2` aliasing, and observer default drift across `configs/` and `config.py` (`MEDIUM` | `CONFIG-WIRING`; partial overlap with `[S19]`)
- **Location:** `configs/cpu_overnight_rff_hsv.yaml:L28,L41`, `configs/picbreeder_exact_rff.yaml:L37,L50`, `configs/semantic_branching_efe.yaml:L26`, `configs/semantic_branching_vitb16.yaml:L27`, `configs/exact_gp_dinov2.yaml:L30,L33`, `src/efe_picbreeder/config.py:L105,L114,L130`, `src/efe_picbreeder/encoder/base.py:L292`, `src/efe_picbreeder/observer/{rff_blr.py:L50,exact_gp.py:L71,rnd_ensemble.py:L154,L158}`
- **Evidence:** (1) `cpu_overnight_rff_hsv.yaml:L41` (`outputs/overnight_cpu`) and `picbreeder_exact_rff.yaml:L50` (`outputs/picbreeder_exact`) still point outside `outputs/paper1/` (also flagged in `[S19]`). (2) `cpu_overnight_rff_hsv.yaml`, `semantic_branching_efe.yaml`, and `semantic_branching_vitb16.yaml` set `jitter_views: 1`, whereas peer configs set `jitter_views: 2`, yet `BaseEncoder.encode_with_jitter` (`L292`) maps both `1` and `2` to `effective_views = 2` (creating distinct provenance hashes for identical behavior and silently charging 2 views when a user sets `jitter_views: 1` with nonzero shift). (3) Observer constructor defaults drift from `config.py` (`alpha_jit=2.0`, `lambda_anc=1e-3`): `RffBlrObserver` and `ExactGpObserver` default to `alpha_jit=1.0`, while `RndEnsembleObserver` defaults to `alpha_jit=0.0` and `lambda_anc=1e-4` (10x lower). `ObserverConfig.kind` comment (`L114`) omits `"exact_gp"` and `"knn_novelty_jitter"`, and `exact_gp_dinov2.yaml` retains unused `rff_dim: 1024` and `cholesky_refresh_interval: 50`.
- **Impact:** Legacy YAML runs scatter outputs outside `outputs/paper1/`; `jitter_views` aliasing confuses provenance; direct observer instantiation gets mismatched `alpha_jit`/`lambda_anc`.
- **Fix:** Move both legacy `output_dir` values under `outputs/paper1/`; standardize all 2-view configs to `jitter_views: 2` and drop unused RFF keys from `exact_gp_dinov2.yaml`; align observer `__init__` defaults (`alpha_jit=2.0`, `lambda_anc=1e-3`) with `config.py` and update the `ObserverConfig.kind` comment.
- **Falsifies:** Those two configs intentionally write outside `outputs/paper1/`, and observers are never instantiated with default `alpha_jit`/`lambda_anc`.

### [M10] `ExactGpObserver` reallocates $O(N^2)$ Cholesky every update, lacks refresh, keeps write-only `noise`, and omits `chol_jitter` from `state_dict` (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/observer/exact_gp.py:L90, L177-L213, L220-L242`
- **Evidence:** Every `update` (`L191-L198`) allocates a new `(n + m, n + m)` float64 `new_chol`, copies all `n^2` elements, and concatenates `self.inputs` and `self.noise`. `self.noise` is appended and serialized (`L228`) but never read because there is no `refresh_cholesky()` method; diagonal jitter added by `_chol_with_jitter` (`L206-L212`) is not recorded in `self.noise`; and `self.chol_jitter` is absent from `state_dict`/`load_state_dict` (`L220-L242`).
- **Impact:** $O(T N^2)$ memory traffic (~4.6 GB over 300 gens at $M=8$, ~170 GB over 1,000 gens); no clean Cholesky rebuild after Schur-complement jitter retries; custom `chol_jitter` lost across checkpoints.
- **Fix:** Use capacity-doubling preallocated buffers for `inputs`, `noise`, and `chol` (exposing `[:n]`, `[:n, :n]`); add `refresh_cholesky()` using `self.inputs` and `self.noise`; persist `chol_jitter` in `state_dict`/`load_state_dict`.
- **Falsifies:** `ExactGpObserver` never runs past small $N \ll 500$ and never checkpoints non-default `chol_jitter`.

### [M11] `reproduce_population` elitism sort breaks on `NaN` scores, and `boltzmann_select` crashes on CUDA `torch.Generator` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/cppn/neat.py:L434-L437`, `src/efe_picbreeder/cppn/selection.py:L85, L135`
- **Evidence:** (1) `reproduce_population` (`neat.py:L435`) sorts `sorted(elite_candidates, key=lambda i: scores[i], reverse=True)`. Because `NaN` breaks Timsort's weak-ordering invariant (reachable under `boltzmann_select`'s `n_finite == 0` fallback or unfiltered `elite_pool_indices`), a `NaN`-scored genome can be kept as an elite. (2) `boltzmann_select` (`selection.py:L85,L135`) moves `scores` to CPU and calls `torch.rand(n, dtype=torch.float64, generator=generator)`, raising `RuntimeError` if `generator` is on CUDA.
- **Impact:** Corrupted `NaN`-scored genomes can survive via elitism; CUDA callers passing a device-matched `torch.Generator` crash immediately.
- **Fix:** Map non-finite scores to `float("-inf")` in `neat.py:L435`; pass `device=generator.device if generator is not None else "cpu"` and move to CPU float64 in `selection.py:L135` (or raise a clear `ValueError` documenting CPU-only generator contracts).
- **Falsifies:** `scores` entering `reproduce_population` is guaranteed strictly finite (false under `n_finite == 0` fallback) and `boltzmann_select` callers always pass CPU generators.

### [M12] `stats.py:sign_flip_pvalues` materializes a $(2^n, n)$ matrix via Python `itertools.product` (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/stats.py:L20, L61-L74`
- **Evidence:** `L67-L68` runs `signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)), dtype=np.float64); s_perm = signs @ d`, with `MAX_EXACT_N = 20` (`L20`).
- **Impact:** At `n = 20`, materializing `1,048,576` Python 20-tuples plus a `(2^20, 20)` float64 matrix allocates ~390 MB and spends seconds in Python tuple construction (>20 MB even at `n = 16`).
- **Fix:** Compute exact sign-flip sums via vectorized 1D doubling over nonzero entries: `s_perm = np.array([0.0], dtype=np.float64); for val in d[d != 0.0]: s_perm = np.concatenate((s_perm + val, s_perm - val))` (~16 MB peak at `n = 20`, zero Python tuple allocations, ~50x faster, exact because zero entries duplicate every sum equally).
- **Falsifies:** `sign_flip_pvalues` is never called with `n > 10` (currently advertised up to `MAX_EXACT_N = 20`).

### [M13] `RndEnsembleObserver` uses sequential per-member loops and per-step GPU-to-CPU syncs (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/observer/rnd_ensemble.py:L251-L260, L396-L429`
- **Evidence:** `score()` (`L253-L258`) and `update()` (`L397-L428`) loop sequentially in Python over `K = 5` `nn.Sequential` members (`75` sequential tiny `(32, 384) -> 256 -> 256 -> 128` steps/gen) and call `bool(torch.isfinite(loss_stack).all().item())` on every update step (15 host syncs/gen).
- **Impact:** Low GPU SM utilization and extra dispatch overhead on CPU across `ensemble_rnd_dinov2.yaml` and `baseline_c_no_replay.yaml`.
- **Fix:** Vectorize all `K` members into stacked `(K, out, in)` parameter tensors evaluated with 3 `torch.bmm` calls under one `Adam` optimizer, and replace per-step host syncs with masked grad scaling or a single end-of-update finiteness check.
- **Falsifies:** Profiling shows RND ensemble update time is `< 2%` of DINOv2 encoding on both CPU and CUDA.

### [M14] Per-generation archive H2D copy/renormalization in `KnnNoveltyObserver` and 5 boolean-mask CUDA syncs in `EoTSemanticEfeObserver` (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/observer/baselines.py:L87-L102`, `src/efe_picbreeder/observer/semantic_efe.py:L716-L736`
- **Evidence:** (1) `KnnNoveltyObserver.score` (`L88-L100`) copies the entire CPU archive `(N_arch, d)` (up to 10,000 rows) to `device` and re-normalizes every row on every generation despite immutability. (2) `EoTSemanticEfeObserver.score_split` (`L715-L736`) runs five boolean-mask indexing ops (`raw_bald[torch.isfinite(raw_bald)]`, etc.) before `torch.stack(...).cpu().tolist()`, forcing 5 immediate `nonzero` GPU-to-CPU stream syncs per generation on CUDA.
- **Impact:** Unnecessary $O(N_{\text{arch}} d)$ H2D/normalization traffic every generation in `baseline_b_asal_knn*` and 5 extra CUDA syncs/gen in `semantic_branching_*`.
- **Fix:** Cache the normalized device-resident archive tensor in `KnnNoveltyObserver` (updated on `update()`/`load_state_dict()`); compute finite means/maxes in `semantic_efe.py` with fixed-shape `torch.where` reductions so only one `.cpu().tolist()` transfer occurs.
- **Falsifies:** Runs execute strictly on CPU (which eliminates CUDA syncs in `semantic_efe.py`, though `KnnNoveltyObserver` renormalization remains).

### [M15] `CPPNRenderer` scalar tensor-indexing build loop, redundant `hsv_to_rgb` allocation/modulo, and late config validation (`LOW` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/cppn/renderer.py:L35-L44, L57-L64, L200-L220, L517-L526`
- **Evidence:** `render_batch` (`L214, L219`) populates `bias_sub` and `w_sub` via scalar Python indexing into PyTorch tensors inside nested loops; `hsv_to_rgb` (`L41`) allocates a fresh `torch.tensor([0.0, 4.0, 2.0], ...)` every call while `_map_color` (`L518-L526`) computes `h % 1.0` and `torch.cat([h, s, v], dim=1)` before `hsv_to_rgb` slices them back apart and recomputes `h % 1.0`; `__init__` (`L57-L64`) defers validating `color_mode`, `1 <= num_inputs <= 4`, and `num_outputs == 3`.
- **Impact:** Avoidable dispatch overhead in multi-thousand-sample rendering sweeps (`weight_space`, `ufr_tests`, `layerize`) and delayed config validation.
- **Fix:** Build `w_sub`/`bias_sub` in NumPy and wrap via `torch.from_numpy`; cache the `[0, 4, 2]` tensor per `(device, dtype)` and eliminate double `cat`/`slice`/`% 1.0`; validate `color_mode`, `num_inputs`, and `num_outputs` in `__init__`.
- **Falsifies:** Rendering overhead is negligible across all workloads.

### [M16] Minor boundary-validation, deserialization, and duplication gaps across shared utilities, encoders, observers, and configs (`LOW` | `IMPROVEMENT`)
- **Location:** `config.py:L217-L232,L253,L298`; `stats.py:L53-L54,L105-L117,L192`; `seeds.py:L66-L74`; `encoder/base.py:L57-L67,L171-L175,L296-L299`; `encoder/{dinov2.py:L91-L101,clip_enc.py:L66-L76}`; `observer/baselines.py:L238-L255,L400-L406`; `observer/replay.py:L184`; `observer/semantic_efe.py:L439-L458,L540-L545`; `provenance.py:L184-L188`; `configs/{baseline_random,uniform_random_dinov2}.yaml`
- **Evidence:** (1) `seed_everything` (`config.py:L298`) sets `PYTHONHASHSEED` in-process (ignored by running CPython); `_merge_dataclass` (`L253`) does not coerce YAML 1.1 un-dotted sci-notation strings (`"1e-3"`) to `float`; legacy `encoder.sigma0_sq` migration (`L221-L222`) drops a pre-instantiated `ObserverConfig`. (2) `paired_t_interval` (`stats.py:L105-L117`) skips `0 < confidence < 1` validation; `lift_over_base` (`L192`) uses `np.isscalar` (rejects 0-d arrays); docstring `L53-L54` contains literal tab characters. (3) `resolve_seeds` (`seeds.py:L66-L74`) rejects duplicate seeds in presets but not explicit `--seeds`. (4) `EncodedBatch.select` (`encoder/base.py:L57-L67`) raises `AttributeError` on `tuple` indices; `_jitter_offsets` (`L171-L175`) crowds `num_views > 9` into `[2*pi*9/V, 2*pi)`; `encode_with_jitter` (`L296-L299`) shifts on `images.device` before transfer (`V`x H2D traffic from CPU to CUDA); `dinov2.py` and `clip_enc.py` duplicate AMP context selection and re-query `is_bf16_supported()`. (5) `PixelSurprisalObserver.load_state_dict` (`baselines.py:L403-L406`) ignores saved `"static"`; `_spatial_multiscale_prediction` (`L238-L255`) truncates border pixels when `side >= 8` is not divisible by 4. (6) `sample_stratified(..., new_fraction=0.0)` (`replay.py:L184`) clamps `n_new = max(1, ...)`. (7) `EoTSemanticEfeObserver.__init__` (`semantic_efe.py:L540-L545`) skips sign validation on `lambda_epi`/`lambda_prag`/`tau`/`gamma_amb`; `_extract_dino_subbatch` (`L441`) omits the `shape[-1] >= dino_dim` check. (8) `provenance_status` (`L184-L188`) reports `"unknown fields"` on `commit_in_hash`-only mismatches. (9) `baseline_random.yaml` and `uniform_random_dinov2.yaml` are functionally identical.
- **Impact:** Edge-case failures on non-default overrides, misleading diagnostics on rare parameter combinations, and minor maintenance duplication.
- **Fix:** Add eager parameter validation (`confidence`, `lambda_*`, `tau`, `gamma_amb`, `dino_dim`, explicit seed duplicates), centralize the AMP helper in `encoder/base.py`, restore `static` in `PixelSurprisalObserver.load_state_dict`, allow `n_new = 0` when `new_fraction <= 0.0`, report `commit_in_hash` diffs, and consolidate duplicate random configs.
- **Falsifies:** Individual sub-items are moot if their non-default edge cases are excluded by caller contracts.

## Section B: Paper 1 Evolutionary Engines & Interactive Explorer (`p1-engines`)

**Scope:** `src/efe_picbreeder/engine/` (`__init__`, `runner`, `branching_archive`, `exaptation`, `cascading_exaptation`, `matched_injection`) and `src/efe_picbreeder/app/` (`__init__`, `hybrid_efe`, `server`, `static/index.html`).
**Unique Counts:** 19 findings (0 CRITICAL, 4 HIGH, 10 MEDIUM, 5 LOW | 9 BUG, 2 MATH-STATS, 2 CONFIG-WIRING, 4 OPTIMIZATION, 2 IMPROVEMENT). Exact duplicate `[E10]` consolidated into `[M4]` (Section A).

### [E1] `BranchingEvolutionRunner` and `CascadingExaptationRunner` silently drop `cfg.observer.lambda_epi` and `cfg.observer.use_eot` (`HIGH` | `CONFIG-WIRING` | spot-checked)
- **Location:** `src/efe_picbreeder/engine/branching_archive.py:L723-L831, L1537-L1583`, `src/efe_picbreeder/engine/cascading_exaptation.py:L688-L803`
- **Evidence:** Both constructors build `EoTSemanticEfeObserver.from_clip_model(...)` passing `lambda_prag`, `tau`, and `gamma_amb` while omitting `lambda_epi=cfg.observer.lambda_epi` and `use_eot=cfg.observer.use_eot` (unlike `runner.py:L228-L230`). Neither accepts `lambda_epi`/`use_eot` overrides, neither syncs `self.lambda_prag`/`self.tau`/`self.gamma_amb` when passed a prebuilt `observer`, and `summary.json` omits `lambda_epi` and `use_eot`.
- **Impact:** Setting `observer.lambda_epi: 0.0` (pure pragmatic ablation) or `observer.use_eot: false` (no-EoT ablation) via YAML/CLI silently runs with `lambda_epi=1.0` and `use_eot=True`, despite dedicated fast paths in `_encode_and_score_population`. Custom observers also leave stale `cfg` values in `summary.json`.
- **Fix:** Forward `lambda_epi` and `use_eot` (with optional override kwargs) into `from_clip_model(...)` in both runners, sync all five hyperparameters from `self.observer` after construction, and serialize `lambda_epi` and `use_eot` in `summary.json`.
- **Falsifies:** `EoTSemanticEfeObserver.from_clip_model` reads `cfg.observer` implicitly or both constructors forward `lambda_epi` and `use_eot`.

### [E2] `BranchingEvolutionRunner` resume freezes `u_detail_eot` niches when `detail_scorer` is not reconstructed after loading archive state (`HIGH` | `BUG` | spot-checked)
- **Location:** `src/efe_picbreeder/engine/branching_archive.py:L833-L854, L1050-L1056, L1310-L1324, L1351`
- **Evidence:** `self.detail_scorer` is instantiated before `_try_resume` (`L839-L846`) only if `archive_rank_by="u_detail_eot"` or `detail_scorer` was explicitly passed. `_try_resume` (`L1056`) calls `self.archive.load_state_dict(state["archive"])`, restoring `self.archive.rank_by = "u_detail_eot"` without constructing `self.detail_scorer` (and without syncing `self.detail_scorer.gamma_amb` to restored `self.gamma_amb` at `L1055`). In `run()` (`L1311`), `if self.detail_scorer is not None:` is `False`, so `u_detail_eot=None` is passed to `archive.insert(...)` (`L1351`), mapping to `float("-inf")` in `_rank_key` (`L259-L261`).
- **Impact:** Resuming a `u_detail_eot`-ranked checkpoint via `BranchingEvolutionRunner(cfg, out_dir, resume=True)` (including `scripts/run_branching_efe.py --resume`) assigns every post-resume candidate rank `-inf`, permanently freezing all pre-resume niches.
- **Fix:** In `_try_resume`, after loading archive state, instantiate `MultiConceptDetailScorer.from_clip_cache(...)` if `self.archive.rank_by == "u_detail_eot"` and `self.detail_scorer is None`, and sync `self.detail_scorer.gamma_amb = self.gamma_amb`.
- **Falsifies:** `_try_resume` instantiates `self.detail_scorer` when `self.archive.rank_by == "u_detail_eot"` or `_rank_key` falls back to `eot_margin`.

### [E3] `BranchingEvolutionRunner` never writes `config_fingerprint` to `summary.json` and appends onto stale `metrics.jsonl` after fingerprint mismatch (`HIGH` | `BUG` | spot-checked)
- **Location:** `src/efe_picbreeder/engine/branching_archive.py:L874-L896, L1079, L1219-L1227, L1489, L1537-L1587`
- **Evidence:** (1) `save_checkpoint` writes `"config_fingerprint": self.config_fingerprint` (`L1489`), and `run()` checks `cached_summary.get("config_fingerprint") == self.config_fingerprint` (`L1219-L1227`), yet `summary` (`L1537-L1586`) never writes `"config_fingerprint"`. (2) On fingerprint mismatch (`L879-L888`), setting `ckpt_path = None` skips `_try_resume` (`L895`) and therefore skips `_truncate_metrics_from(0)` (`L1079`) and leaves stale `checkpoints/gen_*.pt` on disk. Because `RunLogger.log_generation` appends (`logger.py:L138`), fresh rows concatenate onto stale `metrics.jsonl` (same append issue occurs on fresh re-runs into an existing directory across `EvolutionRunner`, `BranchingEvolutionRunner(resume=False)`, and `CascadingExaptationRunner`).
- **Impact:** Resuming a completed `BranchingEvolutionRunner` run always misses the summary cache guard and overwrites `summary.json` with `~0s` `total_wall_time_s`; restarting fresh after a C4 fingerprint mismatch silently corrupts `metrics.jsonl`, `summary.png`, and `mean_late_revisit_rate` (`L1510-L1535`).
- **Fix:** Include `"config_fingerprint": self.config_fingerprint` in `summary`, and when starting fresh (`ckpt_path is None`), truncate `metrics.jsonl` from gen `0` and clear stale `checkpoints/gen_*.pt` on fingerprint mismatch.
- **Falsifies:** `BranchingEvolutionRunner.run()` writes `"config_fingerprint"` into `summary.json` or truncates `metrics.jsonl` when `ckpt_path is None`.

### [E4] Interactive Explorer `index.html` crashes with `TypeError` on `null.toFixed(...)` when backend sanitizes non-finite Tab 2 metrics to `null` (`HIGH` | `BUG` | spot-checked)
- **Location:** `src/efe_picbreeder/app/static/index.html:L871-L902`; `src/efe_picbreeder/app/hybrid_efe.py:L598-L650`
- **Evidence:** `HybridEfeSession.get_state_summary()` converts non-finite `bald`, `pragmatic`, `hybrid_score`, `bald_mean`, and `pragmatic_mean` to `None` (JSON `null`). `renderHybridState(state)` unconditionally calls `.toFixed(...)` on `state.stats.bald_mean` (`L874`), `state.stats.pragmatic_mean` (`L875`), `c.bald` (`L893`), `c.pragmatic` (`L894`), and `c.hybrid_score` (`L895`), and evaluates `c.hybrid_score >= 0` (`null >= 0` is `true`) before throwing.
- **Impact:** Any non-finite candidate score (or poisoned bank via `[E5]`) crashes Tab 2 rendering with `TypeError: Cannot read properties of null (reading 'toFixed')`, leaving the grid broken on every subsequent action.
- **Fix:** Add `fmtNum(v, digits, signed = false) => (typeof v === "number" && Number.isFinite(v)) ? ((signed && v >= 0 ? "+" : "") + v.toFixed(digits)) : "N/A"` and use it for all stats and candidate fields in `renderHybridState`.
- **Falsifies:** `get_state_summary()` never emits `None` for any numeric field or `renderHybridState` guards `null` before `.toFixed`.

### [E5] Starring a non-finite candidate in `HybridEfeSession` permanently poisons preference bank `C` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/app/hybrid_efe.py:L107-L118, L391-L403, L487-L499`
- **Evidence:** `_active_preference_tensor()` (`L394-L400`) and `step()` (`L491-L497`) omit `torch.isfinite(cur_z[idx]).all()` before `F.normalize` and insertion into `_preference_embs`. In `compute_hybrid_scores()` (`L107-L118`), one non-finite row makes its column of `sims = z @ c.T` all `NaN`; PyTorch `max` and `mean` propagate `NaN` to all `N` candidates, collapsing `prag_z` to zeros while leaving `prag_raw` all `NaN`.
- **Impact:** Starring a single non-finite candidate disables pragmatic guidance across all future generations until `clear_preferences()` is called and turns every `pragmatic`/`pragmatic_mean` into `null` (triggering `[E4]`).
- **Fix:** Reject or skip non-finite/zero-norm candidate embeddings in `_active_preference_tensor()` and `step()`, and filter non-finite preference rows in `compute_hybrid_scores()`.
- **Falsifies:** `compute_hybrid_scores()` filters non-finite preference rows or `HybridEfeSession` rejects non-finite embeddings before storing them.

### [E6] `CascadingExaptationRunner` mixes raw BALD (nats) and within-generation z-scores inside `frontier_pool` (`MEDIUM` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/engine/cascading_exaptation.py:L1186-L1196, L1215-L1225`, `src/efe_picbreeder/engine/branching_archive.py:L305`
- **Evidence:** Outer candidates pass `frontier_score=f_score_i` as within-generation z-scored BALD (`L1582-L1614`). Burst-refined elites omit `frontier_score`, so `archive.insert()` (`branching_archive.py:L305`) falls back to `f_val = float(bald_score)` (raw BALD in nats, typically `0.01-0.5`, decaying with posterior contraction). Legacy resumed `BranchingEvolutionRunner` checkpoints with `frontier_score=None` exhibit the same scale mix.
- **Impact:** `frontier_pool` ranks and evicts candidates on mixed dimensionless standard deviations and decaying nats, breaking scale invariance and skewing frontier competition.
- **Fix:** Pass a z-score computed against the current outer generation's `(b_mean, b_std)` when inserting burst elites, or pass `include_in_frontier=False` if burst elites belong solely in concept niches.
- **Falsifies:** `_run_and_integrate_burst` passes `frontier_score` on the same z-score scale or `archive.insert` excludes burst elites from `frontier_pool`.

### [E7] `MultiNicheBranchingArchive` skips deduplication on `frontier_pool` and lets `NaN` rank keys wedge unfilled buckets and frontier eviction (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/engine/branching_archive.py:L322-L378, L417-L447`
- **Evidence:** (1) Genotype dedup (`L333-L339`) and CLIP cosine dedup (`L340-L353`) run only on `niches`, never on `frontier_pool` (`L373-L378`), which checks only `genome_id` (bypassed by elitism clones receiving fresh IDs at `neat.py:L440`). Under `lambda_epi == 0.0`, identical high-margin elitism clones re-enter `frontier_pool` every generation. (2) Unfilled capacity branches (`len(bucket) < elites_per_niche`, `L365`; `len(frontier_pool) < max_frontier_size`, `L375`) admit `NaN` `u_detail_eot`/`u_eot`/`frontier_score` unconditionally, breaking Timsort ordering and making `cand_key > _entry_rank_key(bucket[-1])` always `False` once `NaN` lands at index `-1`.
- **Impact:** `lambda_epi == 0.0` runs fill `frontier_pool` with identical clones; a single early `NaN` score permanently wedges that niche or frontier against future improvements.
- **Fix:** Apply genotype/cosine deduplication to `frontier_pool` and reject non-finite primary rank keys at entry to `insert()`.
- **Falsifies:** `frontier_pool` checks `genotype_signature`/cosine similarity or `insert()` rejects `NaN` keys before `< capacity`.

### [E8] `ExaptationBurstRunner.run()` has `0.0 * (-inf) = NaN` hazard in `combined_scores` and unguarded `NaN` selection in raw elitism / `best_idx` (`MEDIUM` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/engine/exaptation.py:L1021-L1025, L1176-L1185`
- **Evidence:** `L1176-L1178` computes `combined_scores = self.cfg.lambda_prag * z_prag + self.cfg.lambda_epi * z_epi` without skipping zero-weight terms (unlike `semantic_efe.py:L699-L711` and `hybrid_efe.py:L120-L133`), yielding `0.0 * (-inf) = NaN` when `lambda_epi == 0` or `lambda_prag == 0` meets a non-finite candidate. `best_idx` (`L1183`) and `sorted(..., reverse=True)` (`L1021-L1025`) also do not map `NaN` to `-inf`.
- **Impact:** Pragmatic-only or epistemic-only bursts generate `NaN` combined scores on any non-finite candidate, and `NaN` `u_detail_eot` can hijack `best_idx`, corrupting `final_snapshot`, elitism, and outer-cascade rebasing.
- **Fix:** Skip zero-weighted terms and mask non-finite entries to `-inf` (mirroring `semantic_efe.py`), and map non-finite tuple elements to `float("-inf")` in `best_idx` and `ranked_by_raw`.
- **Falsifies:** `exaptation.py` guards `0.0 * (-inf)` before combining scores and filters `NaN` before `max()`/`sorted()`.

### [E9] `BranchingEvolutionRunner` and `CascadingExaptationRunner` omit finite-masking on logged metrics, emitting invalid JSON `-Infinity` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/engine/branching_archive.py:L1402-L1407`, `src/efe_picbreeder/engine/cascading_exaptation.py:L1719-L1724`
- **Evidence:** Unlike `runner.py:L449-L469` and `semantic_efe.py:L717-L736`, both branching runners take raw `details.raw_bald.mean()`, `score_t.mean()`, `epi_t.mean()`, and `alea_t.mean()` directly without `torch.isfinite(...)` masking.
- **Impact:** One `-inf` candidate turns `bald_mean` and `score_mean` into `-inf`, writing non-standard `-Infinity` into `metrics.jsonl` and `summary.json`, breaking strict JSON parsers and distorting plots.
- **Fix:** Add a shared `_finite_mean` / `_finite_max` helper (matching `runner.py:L449-L469`) for all logged batch summaries in both runners.
- **Falsifies:** `details.raw_bald` and `score_t` are guaranteed finite or masked before `.mean()`/`.max()`.

### [E10] Cross-Referenced Duplicate
- Exact duplicate of `[M4]` in Section A (`src/efe_picbreeder/engine/runner.py:L373-L385`, `EvolutionRunner._encode_with_encoder` `alpha_jit > 0.0` gate collapsing CLIP EoT when `alpha_jit == 0.0`). Consolidated under `[M4]` to avoid double counting.

### [E11] Frontend async race conditions, mid-drag slider snapback, unhandled rejections, and background animation timer leak in `index.html` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/app/static/index.html:L658-L668, L715-L746, L773-L781, L831-L866, L919-L989`
- **Evidence:** (1) `toggleStar` (`L919-L931`) and `#btn-clear-prefs` (`L975-L988`) check `if (hybridBusy) return;` without setting `hybridBusy = true`; `#lambda-slider`'s 120ms debounced `POST /api/hybrid/lambda` (`L934-L950`) ignores `hybridBusy`, is not cancelled by Evolve/Reset, and `renderHybridState` (`L879`) overwrites `#lambda-slider.value` while dragging. (2) `loadCheckpointInfo` (`L715-L746`) lacks a sequence token/`AbortController` and `#ckpt-select`/`#genome-select` (`L861-L866`) omit `.catch(...)`. (3) Tab switching (`L658-L668`) and manual slider drags (`L773-L781`) never call `stopAnimation()`, leaving `setInterval(..., 95)` (`L841-L851`) running indefinitely.
- **Impact:** Rapid star+evolve clicks race on `server.py`'s lock and can star the wrong next-gen candidate; dragging the lambda slider snaps back mid-drag; fast checkpoint switches race or throw unhandled rejections; leaving Tab 1 Ping-Pong active spams `GET /api/render_weight` every 95ms during Tab 2 evolution.
- **Fix:** Serialize Tab 2 mutations with a full `hybridBusy`/queue guard, cancel `lambdaDebounce` on Evolve/Reset, skip overwriting `#lambda-slider.value` during active drag, add a monotonic request token + `.catch(showToast)` to `loadCheckpointInfo`, and call `stopAnimation()` on tab switch and manual slider input.
- **Falsifies:** `index.html` sets `hybridBusy` in `toggleStar`/`clear_prefs`, cancels `lambdaDebounce`, guards `loadCheckpointInfo` ordering, and stops animation on tab switch.

### [E12] Unbounded `CascadeLineageTracker.records` growth and $O(G^2)$ full-history checkpoint pickling in `CascadingExaptationRunner` (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/engine/cascading_exaptation.py:L376, L455-L496, L664-L669, L866, L1294, L1811`
- **Evidence:** `self.lineage.records` stores a `GenomeLineageInfo` entry for every genome ever created (`pop_size * G`, e.g., `96,000` records at `G=2000`) and never prunes extinct non-archived genomes. Every `checkpoint_interval` generations (`L1811`), `"lineage": self.lineage.state_dict()` pickles every historical genome (`O(G^2)` cumulative work), even though `CascadingExaptationRunner` has no `resume` loader and `CascadeLineageTracker` has no `load_state_dict()`. `self.burst_results` (`L866, L1294`) also keeps every full `ExaptationBurstResult` in RAM unread.
- **Impact:** Quadratic checkpoint pickling overhead (~2M dicts across 40 checkpoints at `G=2000`), multi-second I/O stalls, and bloated `.pt` files.
- **Fix:** Prune `self.lineage.records` periodically (or before checkpointing) to live `genome_id`s in `self.population`, `self.archive`, and `self.burst_events` (tags already propagate eagerly at `register_offspring`), and make full `self.burst_results` retention opt-in.
- **Falsifies:** `CascadeLineageTracker.records` is bounded/pruned or extinct ancestors are queried after offspring registration.

### [E13] Repeated rendering and multi-view encoding of unchanged elitism clones across all four evolutionary runners (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/engine/runner.py:L320-L355, L404-L409`, `src/efe_picbreeder/engine/branching_archive.py:L1260-L1266`, `src/efe_picbreeder/engine/cascading_exaptation.py:L1131-L1132, L1515-L1522`, `src/efe_picbreeder/engine/exaptation.py:L1028-L1034, L1106-L1178`
- **Evidence:** Each generation carries `elitism` (default 2) zero-mutation clones through deterministic `CPPNRenderer` + `encode_with_jitter`, repeating identical DINOv2 + CLIP + jitter forward passes (~4.2% of backbone compute at `pop=48`, ~8.3% in 24-pop bursts). In `CascadingExaptationRunner`, injected `rebased_elite` is rendered/encoded at `L1131-L1132` and again at `gen + 1` (`L1515-L1522`). Additionally, `ExaptationBurstRunner.run()` runs DINOv2 + `clade_observer` even when `lambda_epi == 0.0`, and `EvolutionRunner.__init__` encodes the 16 trivial stimuli twice when `preseed_trivial=True` and `rank_fidelity_interval > 0`.
- **Impact:** Avoidable CPU/GPU wall time across 1,000-2,000 generation runs and pragmatic-only bursts.
- **Fix:** Cache previous-generation `(image, EncodedBatch)` slices for `_is_elitism_clone` genomes and exact injected `rebased_elite`; skip `clade_observer` + DINOv2 in `ExaptationBurstRunner` when `lambda_epi == 0.0`; reuse `trivial_batch` for `rank_fidelity_probe.preseed`.
- **Falsifies:** `encode_with_jitter` is stochastic across calls or any runner already caches elitism-clone encodings.

### [E14] Explorer `list_checkpoints()` decompresses up to 2 MB per `.pt` ZIP on every request, and Tab 2 resends all 12 base64 PNGs + wipes DOM on every star/slider event (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/app/server.py:L184-L197, L262-L318, L501-L554, L794-L799`; `src/efe_picbreeder/app/static/index.html:L871-L902`
- **Evidence:** (1) `list_checkpoints()` (`L268-L270`) walks `outputs_dir.rglob("*.pt")` uncached on every `GET /api/checkpoints`, and `_is_valid_population_checkpoint()` (`L191`) reads up to 2 MB of `data.pkl` per `.pt` file even though `"population"` and `"genome_id"` appear in the first few KB. (2) `hybrid_toggle_star`, `hybrid_set_lambda`, and `hybrid_clear_prefs` (`L523-L549`) embed all 12 base64 PNGs (~150-400 KB) on every score-only update, and `renderHybridState` (`L882-L901`) wipes `grid.innerHTML = ""` and recreates all 12 `<img>` nodes on every click and 120ms slider tick (leaving `/api/hybrid/image` unused).
- **Impact:** Slow initial Explorer page loads across multi-seed `outputs/paper1/` trees and visible Tab 2 grid flicker / wasted bandwidth on star/slider events.
- **Fix:** Stream-read `data.pkl` in 64 KB chunks with early exit and cache validation by `(path, mtime_ns, size)`; omit `image_b64` from score-only mutations and patch card text/starred classes in place when `generation`/`image_version` is unchanged.
- **Falsifies:** `list_checkpoints()` caches results or early-exits before 2 MB, or Tab 2 skips resending/recreating images on star/slider mutations.

### [E15] Massive (~550+ line) duplication between `BranchingEvolutionRunner` and `CascadingExaptationRunner`, duplicated helpers, and fragile monkey-patched `Genome` attributes (`MEDIUM` | `IMPROVEMENT`)
- **Location:** `engine/branching_archive.py:L720-L1587`, `engine/cascading_exaptation.py:L364-L370, L677-L1936`, `app/hybrid_efe.py:L163-L198`, `engine/exaptation.py:L213-L227, L449-L459`
- **Evidence:** `CascadingExaptationRunner` duplicates ~550+ lines of `__init__`, encoding, branching, and outer-loop logic from `BranchingEvolutionRunner` (directly duplicating `[E1]` and `[E9]` while drifting on `resume`/`config_fingerprint`). `hybrid_efe.py:_make_trivial_stimuli` duplicates `runner.py:make_trivial_stimuli`, `MultiConceptDetailScorer.compute_visibility_regularization` duplicates `DetailAwareEoTCritic.compute_visibility_regularization`, and `attach_lineage_attributes` (`L364-L370`) monkey-patches 4 untyped attributes onto `Genome` that `Genome.clone()`/`to_dict()` drop (requiring 5 manual re-attachment loops).
- **Impact:** High maintenance burden and recurring bug-fix drift across Paper 1 runners.
- **Fix:** Subclass `CascadingExaptationRunner` from `BranchingEvolutionRunner` with hook methods; import `make_trivial_stimuli` in `hybrid_efe.py`; extract a module-level `compute_visibility_regularization`; use `CascadeLineageTracker` keyed by `genome_id` instead of monkey-patching `Genome`.
- **Falsifies:** `CascadingExaptationRunner` inherits from `BranchingEvolutionRunner` or `Genome.clone()`/`to_dict()` preserves dynamic attributes.

### [E16] `EvolutionRunner` `RankFidelityProbe` builds 896-d concatenated shadows instead of 384-d DINOv2 when paired with `eot_semantic_efe` (`LOW` | `BUG`)
- **Location:** `src/efe_picbreeder/engine/runner.py:L326-L355, L432-L436`, `src/efe_picbreeder/diagnostics/rank_fidelity.py:L145-L172`
- **Evidence:** Preseed (`L326-L328`) properly unwraps `self.encoder.dinov2` when `hasattr(self.observer, "rff_observer")`, but `rank_fidelity_probe` (`L336-L354`) passes `self.observer` directly with `embed_dim=self.encoder.dim` (896 for `dinov2_clip`) and feeds full concatenated `encoded` batches (`L435-L436`), while `RankFidelityProbe.for_observer` checks `isinstance(observer, RffBlrObserver)` (`False` for `EoTSemanticEfeObserver`).
- **Impact:** Measuring rank fidelity on `EvolutionRunner` with `eot_semantic_efe` benchmarks an 896-d DINO+CLIP shadow pair instead of the 384-d DINOv2 `rff_observer` actually driving selection.
- **Fix:** Unwrap `self.observer.rff_observer` with `embed_dim=self.observer.dino_dim` and pass `_extract_dino_subbatch(encoded, self.observer.dino_dim)` to `rank_fidelity_probe`.
- **Falsifies:** `RankFidelityProbe.for_observer` unwraps `EoTSemanticEfeObserver.rff_observer` or `EvolutionRunner` rejects `rank_fidelity_interval > 0` for `eot_semantic_efe`.

### [E17] `MultiConceptDetailScorer` `from_critic_factory` stack crash on unequal negative counts and `_ensure_concept_index` 3D negative tensor desync (`LOW` | `BUG`)
- **Location:** `src/efe_picbreeder/engine/exaptation.py:L412-L420, L432-L447, L503-L508`
- **Evidence:** (1) `from_critic_factory` (`L412-L420`) calls `torch.stack([cr.neg_text_embeds.float() for cr in critics], dim=0)` when `same_neg` is `False`, raising `RuntimeError` if negative prompt counts differ. (2) With 3D `neg_text_embeds` `(K, N, D)`, `_ensure_concept_index` (`L443-L447`) appends to `pos_mean_embeds` `(K+1, D)` without appending to `neg_text_embeds`, causing `IndexError` at `L506`.
- **Impact:** Edge-case crashes with heterogeneous per-concept negative banks or dynamic concept additions alongside 3D negative tensors.
- **Fix:** Validate uniform negative prompt counts in `from_critic_factory` (raise `ValueError` or pad), and expand or reject 3D `neg_text_embeds` in `_ensure_concept_index`.
- **Falsifies:** `from_critic_factory` pads ragged negative banks or `_ensure_concept_index` handles 3D `neg_text_embeds`.

### [E18] `ExaptationBurstConfig.to_dict()` omits NEAT and RFF-BLR hyperparameters, and `_reproduce_with_raw_elitism` ignores `use_species_sharing` (`LOW` | `CONFIG-WIRING`)
- **Location:** `src/efe_picbreeder/engine/exaptation.py:L661-L709, L1046-L1072, L1157`
- **Evidence:** `to_dict()` (`L680-L709`) omits `rff_dim`, `rff_lengthscales`, `prior_precision`, `sigma0_sq`, `alpha_jit`, `preseed_trivial`, `device`, and all 19 NEAT mutation/cap fields. Meanwhile `to_burst_neat_config()` leaves `use_species_sharing=True` and `run()` speciates every generation (`L1157`), yet `_reproduce_with_raw_elitism()` selects primary parents uniformly (`rng.choice(breeding_pool)`, `L1047`).
- **Impact:** Incomplete burst JSON provenance when mutation/RFF fields are varied, and `use_species_sharing` on `burst_neat_cfg` is a silent no-op.
- **Fix:** Return `dataclasses.asdict(self)` (with tuple-to-list conversion) in `to_dict()`, and either delegate reproduction to `reproduce_population(..., elite_pool_indices=elite_indices)` or set `use_species_sharing=False` explicitly.
- **Falsifies:** `to_dict()` outputs RFF/mutation fields or `_reproduce_with_raw_elitism` weights parents by species size.

### [E19] `MultiNicheBranchingArchive.insert()` recomputes `genotype_signature` and `F.normalize` for all existing niche members on every check (`LOW` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/engine/branching_archive.py:L333-L353`
- **Evidence:** On every candidate exceeding `margin_threshold` targeting an existing niche, `L336` recomputes `genotype_signature(existing.genome)` and `L343-L348` recomputes `F.normalize(existing.clip_embedding...)` for every archived entry in `bucket`.
- **Impact:** Thousands to hundreds of thousands of redundant genotype sorts and normalizations on immutable archived entries across 1,000-2,000 generation runs.
- **Fix:** Lazily cache `_genotype_sig` and `_clip_unit` on `NicheEntry` (excluded from `to_dict()`).
- **Falsifies:** `NicheEntry` caches `genotype_signature` or normalized `clip_embedding` between `insert()` calls.

### [E20] Explorer `CURATED_GALLERY` and `list_checkpoints()` only classify legacy `ablations/` and `phase5/` folders, not registered 5-seed / 10-seed Paper 1 folders (`LOW` | `IMPROVEMENT`)
- **Location:** `src/efe_picbreeder/app/server.py:L58-L115, L277-L301`
- **Evidence:** `CURATED_GALLERY` (`L98`) hardcodes `ablations/figures/ablation_curves.png`, and `list_checkpoints()` (`L285-L296`) only groups `ablations/runs/` and `phase5/runs/`, while primary 5-seed and 10-seed Paper 1 outputs reside in `ablations_5seed/`, `ablations_10seed/`, `phase5_10seed/`, `phase10_ablation_5seed/`, and `cascading_exaptation/`.
- **Impact:** Workspaces running registered 5-seed or 10-seed campaigns display "Not generated yet" on the ablation gallery card and dump checkpoints into `"Other"`.
- **Fix:** Support ordered candidate relative paths in `CURATED_GALLERY` (checking `ablations_10seed/`, `ablations_5seed/`, `ablations/`) and match `ablations*/runs/`, `phase5*/runs/`, `phase10*`, and `cascading*` in `list_checkpoints()`.
- **Falsifies:** `CURATED_GALLERY` or `list_checkpoints` probes `ablations_5seed/` or `ablations_10seed/`.

## Section C: Paper 1 Diagnostics & UFR/Factorial/Layerization (`p1-diagnostics`)

**Scope:** All 15 modules in `src/efe_picbreeder/diagnostics/` (`__init__`, `factorial_ufr`, `gallery`, `heldout_critic`, `layerize`, `logger`, `metrics`, `rank_fidelity`, `selector_ufr`, `semantic_emergence`, `twin_parity`, `ufr_tests`, `visualize`, `weight_space`, `wide_control`).
**Unique Counts:** 21 findings (1 CRITICAL, 5 HIGH, 12 MEDIUM, 3 LOW | 6 BUG, 11 MATH-STATS, 1 CONFIG-WIRING, 2 OPTIMIZATION, 1 IMPROVEMENT).

### [D1] Dense SGD twins inherit oracle pass-through masks, silently dropping 75-90% of hidden neurons from novel-map, symmetry, and PCA audits (`CRITICAL` | `MATH-STATS` | spot-checked)
- **Location:** `src/efe_picbreeder/diagnostics/layerize.py:L482-L508, L863-L889, L1623-L1767`
- **Evidence:** `train_layerized_sgd_twin` (`L863-L870`) clones the NEAT oracle `LayerizedCPPN` (copying `_is_novel_*` and `_is_non_output_*` buffers, `L501-L502`) and calls `m.reinitialize_lecun(seed=run_seed)` (`L482-L493`), which overwrites all dense `layer.weight` matrices with dense LeCun normal weights and zeroes `layer.bias`, without updating `_is_novel_{idx}` or `_is_non_output_{idx}`. `extract_layer_maps_and_pca` (`L1624-L1645`) slices every hidden layer by `non_out_masks` and `struct_masks` (`model.hidden_is_novel_masks`) into `struct_layer_maps`, computing `num_novel_maps`, `novel_map_fraction`, `total_hidden_neurons`, `raw_hidden_sym_energy`, `raw_active_hidden_sym_energy`, `pca_layer_maps`, `pca_active_hidden_sym_energy`, `pca_weighted_hidden_sym_energy`, `num_novel_pca_maps`, and `empirical_novel_masks` exclusively on `struct_layer_maps` (`L1645-L1774`).
- **Impact:** Reached by every dense-twin UFR comparison (`run_kumar_alignment.py`, `run_object_ufr_showdown.py`, `selector_ufr.audit_genome_against_twins`). After dense reinitialization and full-batch Adam training, every hidden unit in the dense SGD twin has dense incoming and outgoing connections, yet 75-90% of hidden neurons (e.g., ~161/179 for `apple`, ~123/149 for seed 42) are discarded: (1) `num_novel_maps` is artificially capped at the NEAT node count (~18-26 instead of 149-179), breaking Kumar et al. (2025) Fig. 5 / Fig. 11; (2) layer-wise SVD/PCA (`L1686-L1690`) runs on only 1-3 coordinate slots per ~15-wide dense layer, breaking orthonormal basis invariance (Kumar App. F Fig. 24); (3) `empirical_novel_masks` (`L1735-L1740`) forces all `~smask` tiles to `False`, marking 80-90% of dense SGD maps as gray "pass-through/redundant" regardless of actual correlation; and (4) `test_layerize.py` never ran `extract_layer_maps_and_pca` on a trained SGD twin.
- **Fix:** In `LayerizedCPPN.reinitialize_lecun`, set `_is_novel_{idx}` and `_is_non_output_{idx}` for hidden layers `0 .. num_layers - 2` to all `True` (preserving a boolean buffer `_is_dense_reinitialized` across `clone_model` and `state_dict`), or expose an explicit `eval_scope` (`"structural"` vs `"all_hidden"`) in `extract_layer_maps_and_pca`.
- **Falsifies:** `reinitialize_lecun` resets `_is_novel_*`/`_is_non_output_*` or freezes non-novel rows to identity pass-throughs during `train_layerized_sgd_twin`.

### [D2] Incompatible `novel_map_fraction` denominators invert comparisons between `LayerizedCPPN` EFE and `ReLUCPPN` / wide ReLU controls (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `src/efe_picbreeder/diagnostics/layerize.py:L601-L614, L1624-L1645, L1755-L1766`, `src/efe_picbreeder/diagnostics/wide_control.py:L40-L44, L241-L243`
- **Evidence:** For `LayerizedCPPN` (EFE oracle), `extract_layer_maps_and_pca` sets `total_hidden = num_structural_novel` (`L1755-L1756`, excluding pass-through and early-output slots) and `novel_map_fraction = num_novel_maps / max(1, total_hidden)` (`L1766`). For `ReLUCPPN` (`L601-L614`), `_is_novel_{idx}` is all ones and `hidden_is_non_output_masks` does not exist, so `total_hidden_neurons = sum(layer_widths[1:-1])` includes every pass-through and early-output slot (multiplied by `k` in `wide_relu_widths`, `wide_control.py:L71`). `wide_control.py:L40-L44,L241-L243` pairs `efe["maps_pca"]["novel_map_fraction"]` directly against `wide["maps_pca"]["novel_map_fraction"]` with `higher_is_better=False`.
- **Impact:** In `run_kumar_alignment.py` and `run_object_ufr_showdown.py` (`relu_mlp`, `relu_mlp_w2`, `relu_mlp_w4`), `LayerizedCPPN` divides by real NEAT nodes (`16 / 18 = 0.89`) whereas wide ReLU divides by all dense slots (`k * 179`), allowing a wide ReLU MLP with 10-15x more entangled maps (`250 / 716 = 0.35`) to score lower ("more factored") than the 16-map EFE oracle (`0.89`).
- **Fix:** Normalize `novel_map_fraction` on a matched denominator (`sum(layer_widths[1:-1])`) for all dense-capacity comparisons (`LayerizedCPPN` vs `ReLUCPPN` / `Layerized SGD` / `wide_relu`), while reporting `structural_novel_fraction = num_novel_maps / num_structural_novel` separately for NEAT-only comparisons (`factorial_ufr.py`).
- **Falsifies:** `ReLUCPPN` excludes pass-through/early-output slots from `total_hidden_neurons`, or `wide_control_block` normalizes `layerized_efe` by `all_slot_total_hidden_neurons`.

### [D3] `aggregate_selector_ufr` hardcodes `higher_is_better=True` for all 13 metrics, inverting wins and one-sided p-values on 9 lower-is-better metrics (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `src/efe_picbreeder/diagnostics/selector_ufr.py:L95-L109, L629, L653, L658`
- **Evidence:** `UFR_METRICS` (`L95-L109`) includes 9 lower-is-better metrics (`num_novel_maps`, `novel_map_fraction`, `raw_hidden_sym_energy`, `pca_active_hidden_sym_energy`, `col_sweep_mid_jitter`, `dense_forget_held_out_mse`, `dense_forget_dinov2_drift`, `sparse_forget_held_out_mse`, `sparse_forget_dinov2_drift`), 3 higher-is-better metrics (`col_sweep_straightness`, `col_sweep_min_id_retention`, `col_sweep_sym_preservation`), and 1 count (`num_structural_novel`). `aggregate_selector_ufr` passes `higher_is_better=True` unconditionally at `L629` (`evolved_vs_twin`), `L653` (`between` evolved), and `L658` (`between` `effect_vs_twin`).
- **Impact:** On every `run_selector_ablated_ufr.py` run (including `--reaggregate`), whenever an evolved genome beats its SGD twin with lower forgetting, fewer novel maps, lower symmetry energy, or lower jitter ($d < 0$), `summary.json` reports `a_wins=0`, `b_wins=n`, `higher_is_better=True`, and `p_one_sided_a_better=1.0` instead of `a_wins=n`, `b_wins=0`, and `p_one_sided_a_better=2^{-n}`.
- **Fix:** Define `UFR_METRIC_HIGHER_IS_BETTER: dict[str, bool]` (matching `factorial_ufr.METRIC_DIRECTIONS` and `wide_control.WIDE_CONTROL_METRICS`) and pass `higher_is_better=UFR_METRIC_HIGHER_IS_BETTER[m]` at `L629`, `L653`, and `L658`.
- **Falsifies:** Downstream consumers ignore `a_wins`, `b_wins`, `higher_is_better`, and `p_one_sided_a_better` and intend `a_wins` to mean strictly `a > b` despite `stats.paired_comparison`'s documented contract.

### [D4] PR #27-28 FP32 ill-conditioning gate in `selector_ufr.py` is bypassed under matching summation order, compares $L_\infty$ against an RMSE bar, wastes twin training compute, and disagrees with `parity` counts (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `src/efe_picbreeder/diagnostics/selector_ufr.py:L72-L93, L375-L386, L406-L468, L550-L583`, `src/efe_picbreeder/diagnostics/layerize.py:L533-L558`
- **Evidence:** (1) `audit_genome_against_twins` (`L380-L386`) computes `fp32_sensitivity` only when `max_diff >= 1e-4`, and `render_is_fp32_determined` (`L88-L90`) returns `True` when `None`. (2) `float32_render_sensitivity` (`layerize.py:L554-L558`) perturbs only `c.weight` (never `node.bias`) and returns single-pixel $L_\infty$, while `LAYERIZE_FP32_SENSITIVITY_MAX = 10 ** (-PSNR_MIN / 20)` (`L78`, ~0.0126) is whole-image RMSE at 38 dB PSNR. (3) Excluded genomes (`fp32_sensitivity > LAYERIZE_FP32_SENSITIVITY_MAX`) still train all `K` dense and `K` sparse twins (`L406-L448`) before `aggregate_selector_ufr` discards them (`L512-L513`). (4) `selector_parity_block` (`L550-L583`) neither excludes nor annotates `fp32_ill_conditioned` genomes.
- **Impact:** In `run_selector_ablated_ufr.py`, any ill-conditioned genome whose `CPPNRenderer` and `LayerizedCPPN` paths happen to match summation order yields `max_diff == 0.0 < 1e-4` and bypasses exclusion; a single edge pixel shifting by `0.015` (PSNR 82 dB) fails the RMSE bar while bias-driven sensitivity goes undetected; minutes of twin training are wasted on excluded genomes; and `parity.per_arm[arm][fam].num_included` disagrees with `per_arm[arm][m].num_genomes_included`.
- **Fix:** Compute `float32_render_sensitivity` unconditionally (<5 ms), perturbing both enabled weights and non-input biases; compare `max_diff` against `4 * linf_sens` and `render_is_fp32_determined` against `rmse_sens <= 10**(-PSNR_MIN/20)`; skip or flag twin training on excluded genomes; reconcile `selector_parity_block` counts.
- **Falsifies:** Proof that `max_diff < 1e-4` implies `float32_render_sensitivity <= 0.0126` (refuted by any 1-in-1-out high-gain `sin` chain where `max_diff == 0.0`).

### [D5] Unweighted per-channel RGB symmetry and all-neuron hidden symmetry score constant/dead channels as `0.0` (perfect symmetry) (`HIGH` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/diagnostics/layerize.py:L84-L103, L1674-L1683, L1769`, `src/efe_picbreeder/diagnostics/ufr_tests.py:L402-L433`, `src/efe_picbreeder/diagnostics/selector_ufr.py:L285`
- **Evidence:** `_map_bilateral_symmetry_energy` (`L84-L89`) returns `mse_sym / (var_h + eps) == 0.0` for dead/constant maps. `_rgb_bilateral_symmetry_energy` (`L92-L103`) and `compute_bilateral_symmetry_energy` (`ufr_tests.py:L422-L433`) average unweighted across R, G, B, so an antisymmetric single-channel image (`R = 0.5 + 0.5*x`, `G = B = 0`) scores `(4.0 + 0.0 + 0.0) / 3 = 1.333`. `extract_layer_maps_and_pca` (`L1674-L1683, L1769`) includes dead neurons (`E_sym = 0.0`) in `raw_hidden_sym_energy` and `per_layer_raw_sym`, and `selector_ufr.py:L285` exports `raw_hidden_sym_energy` instead of `raw_active_hidden_sym_energy`.
- **Impact:** Dead/constant hidden neurons pull `raw_hidden_sym_energy` (`selector_ufr.py`) and `hidden_sym_energy` (`ufr_tests.py`) toward `0.0`; saturated HSV/RGB channels distort `output_sym_energy` and `mean_sweep_sym_energy` by up to 3x.
- **Fix:** Compute RGB symmetry via total channel variance `sum_c mse_sym(c) / (sum_c var_c + eps)` (or average active channels with `var_c > active_var_eps`, returning `nan` if all constant); export `maps.raw_active_hidden_sym_energy` at `selector_ufr.py:L285` and filter active units in `per_layer_raw_sym`.
- **Falsifies:** HSV/RGB CPPNs never saturate a channel to constant 0/1 and never produce dead/constant hidden units.

### [D6] `koleo_entropy` float32 `2 - 2*sim` cancellation snaps near-neighbor distances `< 3.5e-4` to `0.0`, causing up to a 5.3-nat cliff error (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `src/efe_picbreeder/diagnostics/metrics.py:L92-L99, L289, L494-L499`
- **Evidence:** Both `koleo_entropy` (`L92-L99`) and `IncrementalArchiveStats.koleo_entropy` (`L289, L494-L499`) normalize embeddings in float32 and compute `sim = z @ z.T`, `dist_sq = (2.0 - 2.0 * sim).clamp(min=0.0)`, `min_dist = dist_sq.min(dim=1).values.sqrt()`, `torch.log(min_dist + 1e-6)`.
- **Impact:** Reached every generation in `EvolutionRunner` and `BranchingEvolutionRunner`. For unit vectors at Euclidean distance `d = 2e-4`, `1 - d^2/2 = 1 - 2e-8` rounds to exact `1.0` in float32 (ULP `5.96e-8`), collapsing `dist_sq` to `0.0` and turning `log(2.01e-4) = -8.51` into `log(1e-6) = -13.82` (5.3-nat downward bias per winner). Zero-norm vectors also produce `dist_sq = 2.0` even against other zero vectors.
- **Fix:** Compute `sim` / squared distances in `float64` (e.g., `torch.cdist(z.double(), z.double(), compute_mode="donot_use_mm_for_euclid_dist")` or `||z_i||^2 + ||z_j||^2 - 2 z_i^T z_j` in float64), accurate down to `d ~ 1e-8 << eps`.
- **Falsifies:** Archive embeddings never have distinct pairs within Euclidean distance `3.5e-4` on $S^{d-1}$.

### [D7] `evaluate_archive_heldout` returns `0.0` for empty archives or unmatched subsets, outscoring real negative-margin archives (`MEDIUM` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/diagnostics/heldout_critic.py:L160-L176`
- **Evidence:** `_mean(rows)` (`L160-L161`) returns `0.0` when `rows` is empty, and `L167-L168` return `0.0` for `archive_mean_heldout_margin` and `archive_max_heldout_margin` when `arr.size == 0`.
- **Impact:** Reached in `scripts/run_cascading_exaptation.py:L2152`. Because CLIP held-out margins (`pos_mean - neg_max`) are signed and often negative (`-0.02` to `-0.05`), returning `0.0` lets a 0-niche failed run outscore real negative-margin archives.
- **Fix:** Return `math.nan` when `arr.size == 0` or `rows` is empty, and filter/flag `NaN` seeds explicitly in downstream aggregators.
- **Falsifies:** All arms in `run_cascading_exaptation.py` are guaranteed non-empty with non-negative margins, or aggregators treat `0.0` as missing.

### [D8] `_seed_level` filters NaN independently across `evolved` and `twin_mean`, breaking within-seed pairing when `genomes_per_seed > 1` (`MEDIUM` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/diagnostics/selector_ufr.py:L520-L547, L616-L629`
- **Evidence:** `aggregate_selector_ufr` calls `ev = _lvl(recs, m, "evolved")` and `tw = _lvl(recs, m, "twin_mean")` (`L616-L617`), and `_seed_level` filters `[v for v in vals if math.isfinite(v)]` (`L543`) independently for each single field before averaging within a seed.
- **Impact:** Under `--genomes-per-seed >= 2`, if genome 0 has finite `evolved` and `NaN` `twin_mean` (specifically `pca_active_hidden_sym_energy` on a collapsed twin) while genome 1 has both finite, `ev[s]` averages `{0, 1}` while `tw[s]` averages `{1}`, breaking `ev[s] - tw[s] == diff[s]` and potentially flipping effect sign.
- **Fix:** Require both `evolved` and `twin_mean` (equivalently `math.isfinite(diff)`) to be finite on a genome before including it in either `ev` or `tw`.
- **Falsifies:** `genomes_per_seed` is permanently restricted to `1` and all metrics are guaranteed finite on all twins.

### [D9] `extract_layer_maps_and_pca` returns `novel_map_fraction = 0.0` on zero-hidden-layer genomes and retains dead-end hidden nodes at `depth < L` (`MEDIUM` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/diagnostics/layerize.py:L284-L288, L1755-L1766`
- **Evidence:** (1) `L1766` sets `novel_map_fraction = float(num_novel_maps / max(1, total_hidden))`, returning `0.0` (the best possible factoredness score) instead of `nan` when `total_hidden == 0`, unlike symmetry metrics (`L1769-L1773`). (2) `_compile_from_genome` (`L284-L288`) filters hidden nodes only by `depths[nid] < L`, pruning dead-end hidden nodes at `depth >= L` while keeping dead-end hidden nodes at `depth < L` that have no path to any output.
- **Impact:** Disconnected-hidden genomes (`L = 1`) receive `0.0` and enter averages; dead-end hidden nodes at `depth < L` inflate `num_structural_novel`, `total_hidden_neurons`, and `num_novel_maps` while becoming live trainable units in dense SGD twins.
- **Fix:** Return `float("nan")` for `novel_map_fraction` when `total_hidden == 0`, and restrict `_compile_from_genome` (or `struct_masks`) to hidden nodes backward-reachable from `output_ids` over enabled edges.
- **Falsifies:** Every audited genome has `>= 1` output-reachable hidden node and zero dead-end hidden nodes at `depth < L`.

### [D10] `_train_dense_cppn_fullbatch` `max(early_stop_mse, ...)` silently caps `early_stop_psnr` at 42.22 dB, overriding `selector_ufr.py`'s 44 dB setting (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `src/efe_picbreeder/diagnostics/layerize.py:L742, L849-L850`, `src/efe_picbreeder/diagnostics/selector_ufr.py:L416-L418`
- **Evidence:** `layerize.py:L742` computes `mse_stop_thresh = max(early_stop_mse, 10.0 ** (-early_stop_psnr / 10.0))` with default `early_stop_mse = 6e-5` (42.22 dB). `selector_ufr.py:L416-L418` passes `target_psnr=dense_twin_target_psnr` (40.0) and `early_stop_psnr=dense_twin_target_psnr + 4.0` (44.0 dB, MSE `3.98e-5`) without overriding `early_stop_mse`.
- **Impact:** `selector_ufr.py`'s 44.0 dB early-stop bar is silently capped at 42.22 dB; setting `--twin-target-psnr 43.0` causes every restart to early-stop at 42.22 dB (`< target_psnr`), forcing all `max_restarts` restarts to fail the bar.
- **Fix:** Default `early_stop_mse: float | None = None` (computing `10.0 ** (-early_stop_psnr / 10.0)` when `None`, or `min(...)` when both are explicitly given).
- **Falsifies:** `selector_ufr.py` passes `early_stop_mse=0.0` explicitly.

### [D11] `RankFidelityProbe.measure` explodes `mean_epi_ratio` to `~1e+296` on zero `e_ex` and includes invalid candidates in epistemic means (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/diagnostics/rank_fidelity.py:L193-L209`
- **Evidence:** `L199-L208` computes `ratio = e_rff / np.maximum(e_ex, 1e-300)` and averages `ratio[np.isfinite(ratio)]`, `np.nanmean(e_rff)`, and `np.nanmean(e_ex)`. Both `RffBlrObserver.score` and `ExactGpObserver.score` emit `epi = 0.0, score = -inf` for invalid candidates, and `ExactGpObserver.epistemic_variance` (`exact_gp.py:L127`) clamps tiny negative cancellation to `0.0`.
- **Impact:** One candidate with `e_ex == 0.0` and `e_rff > 0` makes `ratio ~ 1e+296` (finite!), blowing up `rankfid_mean_epi_ratio_rff_over_exact`; invalid (`score == -inf`) candidates also dilute epistemic means as `0.0`.
- **Fix:** Restrict all three epistemic metrics to `valid = np.isfinite(b_rff) & np.isfinite(b_ex) & np.isfinite(e_rff) & np.isfinite(e_ex)` and compute `ratio` only where `valid & (e_ex > 1e-12)` (also reporting `mean(e_rff[valid]) / mean(e_ex[valid])`).
- **Falsifies:** `ExactGpObserver` guarantees `e_ex >= 1e-12` and no non-finite batches ever reach `measure`.

### [D12] `analyze_h2` and `aggregate_selector_ufr` apply Holm adjustment over `len(ok)` instead of the declared family size when some comparisons fail (`MEDIUM` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/diagnostics/factorial_ufr.py:L1352-L1366, L1673`, `src/efe_picbreeder/diagnostics/selector_ufr.py:L647-L666`
- **Evidence:** Both functions collect only `"ok"` comparisons into `pvals` before calling `holm_adjust(pvals)`, while `factorial_ufr.py` still reports `"family_size": len(comps)` (8) and renders `"Holm family of 8 comparisons"` (`L1673`).
- **Impact:** Whenever one or more cells/arms lack valid pairs, individual `p_holm` values and `neat_better_significant` flags are under-multiplied by up to `8 / k` (2x-4x too small), contradicting the declared family size.
- **Fix:** Pad non-`"ok"` comparisons with `1.0` inside `holm_adjust` (preserving registered family size `m`) or report the actual `len(pvals)` explicitly and suppress `neat_better_significant` when `not all_ok`.
- **Falsifies:** `holm_adjust` accepts `family_size` or all cells/arms always return `status == "ok"`.

### [D13] `factorial_ufr.network_metrics` and `semantic_emergence.audit_genome_kumar_ufr` omit edge canonicalization and FP32 roundoff tolerance (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/diagnostics/factorial_ufr.py:L932-L933`, `src/efe_picbreeder/diagnostics/semantic_emergence.py:L776, L783-L784`
- **Evidence:** `factorial_ufr.network_metrics` omits `canonicalize_for_renderer` and runs `oracle.verify_equivalence(..., atol=1e-4, strict=False)` without inspecting `max_diff` or `float32_render_sensitivity`. `semantic_emergence.audit_genome_kumar_ufr` omits `canonicalize_for_renderer` and calls `verify_equivalence(..., atol=1e-4, strict=True)` without PR #27's FP32 sensitivity guard (and docstring `L776` still says `< 1e-5`).
- **Impact:** `factorial_ufr` silently admits ill-conditioned or mis-ported genomes; `semantic_emergence.py` (used by `run_semantic_emergence.py`, `run_cascading_exaptation.py`, `run_picbreeder_basis_branching.py`) crashes with `AssertionError` on any deep genome with FP32 summation diff `>= 1e-4`.
- **Fix:** Extract a shared `verify_layerization_with_fp32_guard` helper in `layerize.py` (with duplicate-edge canonicalization) and call it uniformly from `selector_ufr`, `factorial_ufr`, and `semantic_emergence`.
- **Falsifies:** `run_semantic_emergence`, `run_cascading_exaptation`, and `run_factorial_ufr` can never produce genomes with float32 summation-order diff `>= 1e-4`.

### [D14] `DifferentiableCPPN.forward` applies every activation to all `N` columns before `torch.where`, wasting 10-30x autograd work and risking `0 * NaN` gradient poisoning (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `src/efe_picbreeder/diagnostics/weight_space.py:L577, L590-L602`
- **Evidence:** At each depth `depth_idx`, `DifferentiableCPPN.forward` runs full `(P, N) @ (N, N)` and evaluates `self._act_fns[a](pre)` over ALL `N` columns for every activation `a` present at that depth before masking with `torch.where`. Lines `L577, L591` also concatenate all 4 columns of `grid` without slicing `[:, :self.num_inputs]`.
- **Impact:** Reached across 720,000+ forward/backward passes in `factorial_ufr.py`, `train_sgd_twin`, and `run_masked_finetuning_forgetting`. Multiplies elementwise autograd compute/memory ~10-30x, and in reverse-mode AD, `torch.where(mask, f(pre), next_state)` passes `grad_y = 0` on `~mask` entries into `f'(pre)` so overflowed `cos(inf) = NaN` in unused columns leaks `0.0 * NaN = NaN` into `W.grad` and `bias.grad`.
- **Fix:** Precompute per-depth `(active_src_max, active_dst_slots, act_groups)` so GEMMs and activations execute strictly on active destination slots, and slice `grid[:, :self.num_inputs]`.
- **Falsifies:** Profiling shows `DifferentiableCPPN` forward/backward share is negligible in `factorial_ufr` / `train_sgd_twin`.

### [D15] `RunLogger.truncate_from_gen` crashes on non-dict JSONL lines and does not restore or truncate `lineage.json` on resume (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/diagnostics/logger.py:L127-L153, L174-L231`
- **Evidence:** `truncate_from_gen` (`L209, L220`) and `load_metrics` (`L180`) call `rec.get(...)` on `json.loads(stripped)` without checking `isinstance(rec, dict)`, raising `AttributeError` on valid non-dict JSON fragments (`null`, `123`, `[]`). `RunLogger.__init__` (`L128`) initializes `self._lineage_records = []` without loading existing `lineage.json`, and `truncate_from_gen` never truncates `lineage.json`, so subsequent `save_lineage` (`L147-L152`) overwrites pre-resume lineage.
- **Impact:** Non-dict lines in `metrics.jsonl` crash `BranchingEvolutionRunner._try_resume`; any resumed `RunLogger` caller recording lineage loses generations `0 .. start_gen - 1`.
- **Fix:** Require `isinstance(parsed, dict)` in `load_metrics` and `truncate_from_gen`; load and truncate `lineage.json` by `gen < cutoff` inside `truncate_from_gen`.
- **Falsifies:** `RunLogger` is documented non-resumable for lineage and `metrics.jsonl` contains only JSON objects or syntax errors.

### [D16] `IncrementalArchiveStats` exposes uninitialized memory in `gens_tensor()` when `gen` is omitted and lacks NaN guards in `append()` (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/diagnostics/metrics.py:L290, L397-L428`
- **Evidence:** `L290` allocates `self._gens_buf = torch.empty((cap,), dtype=torch.int64)`. When `append(embeddings)` is called without `gen` (`self._has_gens == False`), `gens_tensor()` (`L426-L428`) returns uninitialized `self._gens_buf[:self._n]` directly (unlike `gens_list()` at `L432`). `append()` (`L397-L416`) also never filters non-finite embeddings before updating `_mean`, `_m2`, `_sum_vec`, and `_sum_norm_vec`.
- **Impact:** `gens_tensor()` returns garbage `int64` values when `gen` is omitted; a single `NaN`/`Inf` embedding permanently poisons float64 running moments and breaks `effective_rank()`.
- **Fix:** Return empty `int64` tensor when `not self._has_gens` (and zero-init `_gens_buf`), and filter non-finite rows in `append()`.
- **Falsifies:** No caller invokes `gens_tensor()` without `gen` and upstream selection never emits non-finite embeddings.

### [D17] `mean_pairwise_cosine_distance` assumes unit norm (`sum ||z_i||^2 == N`) and sums in float32 (`LOW` | `MATH-STATS`)
- **Location:** `src/efe_picbreeder/diagnostics/metrics.py:L60-L70, L477-L483`
- **Evidence:** Both functions compute `(sum_all_dots - n) / (n * (n - 1))`, substituting `n` for `sum_i ||z_i||_2^2`; standalone `mean_pairwise_cosine_distance` (`L65-L67`) also sums in float32.
- **Impact:** Zero vectors (e.g., all-black image under `PixelEncoder(normalize=False)`) yield `1 + 1/(n - 1)` (e.g., `2.0` at `n = 2`) instead of `1.0`, and tightly clustered large `n` archives lose precision in float32.
- **Fix:** Accumulate `sum_vec` and `sum_sq = (z * z).sum()` in float64 (tracking `_sum_norm_sq` in `IncrementalArchiveStats`) and compute `(sum_all_dots - sum_sq) / (n * (n - 1))`.
- **Falsifies:** All embeddings are strictly non-zero and `n` is small enough that float32 cancellation is negligible.

### [D18] `gallery.py` and `visualize.py` lineage truncation, legacy `GenomeRecord` load crash, negative-score fallback bug, and unguarded figure cleanup (`MEDIUM` | `BUG`)
- **Location:** `src/efe_picbreeder/diagnostics/gallery.py:L174-L178, L214-L236, L365-L403, L448-L558, L776-L952`, `src/efe_picbreeder/diagnostics/visualize.py:L52-L85, L102-L154, L157-L214`
- **Evidence:** (1) `visualize.py:L166` slices `lineage[:max_nodes]` (`max_nodes=400`), discarding generations 34-199 on a 200-gen, 12-winner/gen run. (2) `gallery.py:L177` calls `GenomeRecord.from_dict(r)` unconditionally, crashing with `TypeError` on legacy pickled `GenomeRecord` instances allowlisted by `logger.py:L52`. (3) `gallery.py:L214-L236` sets `fallback_score = 0.0` for non-winners, so when all lineage winners have negative z-scores, a non-winner gets marked `is_top_winner=True`. (4) `trace_best_phylogenetic_chain(..., num_stones=1)` (`L365-L403`) returns 2 stones when `len(chain) >= 2`. (5) Neither module wraps `plt.close(fig)` in `try/finally`, and `save_summary_dashboard` (`L128-L149`) omits legends on panels 3-4 and hardcodes `(>20 gen, cos>0.95)`.
- **Impact:** Standard `EvolutionRunner` runs produce `plots/lineage.png` missing the final ~80% of evolution; legacy archives crash `load_run_genomes`; negative-score fallback misidentifies top winners.
- **Fix:** Subsample `lineage` evenly across generations in `save_lineage_tree`; accept `isinstance(r, GenomeRecord)` in `load_run_genomes`; use `fallback_score = float("-inf")`; guard `num_stones <= 1`; wrap all `plt.close(fig)` calls in `try/finally`.
- **Falsifies:** `EvolutionRunner` runs always have `<= 400` total lineage records.

### [D19] Edge-case crashes and silent contract violations in `twin_parity.py`, `heldout_critic.py`, `semantic_emergence.py`, and `factorial_ufr.py` (`LOW` | `BUG`)
- **Location:** `twin_parity.py:L58-L70,L193-L195`, `heldout_critic.py:L111-L122`, `semantic_emergence.py:L428-L432,L542-L545,L621-L648`, `factorial_ufr.py:L1395-L1422,L1463-L1468`
- **Evidence:** (1) `compute_image_r2` compares unnormalized pixel sums against `eps = 1e-12` (smaller than float32 ULP squared over 37,632 pixels), `compute_image_psnr` lacks a `p.shape != t.shape` guard, and `paired_comparison_finite` skips `len(seeds) == len(a)`. (2) `HeldOutDetailCritic.score_images` crashes on empty batches (`B == 0`). (3) `FixedGoalClipObserver.score` crashes on `B == 0` and omits non-finite masking; `BroadSemanticEfeObserver.score` omits finite masking on telemetry and `_extract_clip_embeddings` omits `dim >= dino_dim + clip_dim`. (4) `factorial_ufr.spearman_permutation_test` returns `0.0` instead of `nan` on constant vectors, and `factorial_contrasts` reports `status="ok"` with `n=0` when a cell is missing.
- **Impact:** Edge-case crashes or wrong sentinel values on constant targets, empty batches, partial `--cells` runs, or non-finite embeddings.
- **Fix:** Normalize `ss_res`/`ss_tot` by `t.numel()`, add shape/length/empty/dim/finite guards, return `NaN` for constant vectors in `spearman_permutation_test`, and mark missing cells `"insufficient"` in `factorial_contrasts`.
- **Falsifies:** None of these boundary inputs ever occur in direct API or partial CLI calls.

### [D20] Redundant renders, encodes, prefix passes, and wasted final Adam steps across sweep/training/revisit loops (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `ufr_tests.py:L212-L253`, `layerize.py:L763-L787,L1177-L1187,L1298-L1308`, `weight_space.py:L345-L351,L390-L405,L695-L720`, `factorial_ufr.py:L288,L714-L742`, `metrics.py:L184-L188`, `heldout_critic.py:L88`
- **Evidence:** (1) `run_random_direction_sweeps` compiles the DAG and encodes 12 separate times without batching across directions and repeats `delta == 0.0` 12 times. (2) `run_layer_column_sweeps` recomputes prefix layers `0 .. layer_idx - 1` and re-renders `delta == 0.0` on every sweep. (3) `_train_dense_cppn_fullbatch`, `train_sgd_twin`, and `run_sgd_fixed_target` snapshot `best_params` before `backward()/step()` and restore after the loop, discarding the final step's backward+step (`factorial_ufr.py:L727` also allocates `.clone()` on every improvement). (4) `late_revisit_rate_single_space` re-normalizes old archive embeddings every generation (`O(G * N * d)`). (5) `fixed_target_fitness` casts full image batches to float64 every gen (~29 GB/run); `HeldOutDetailCritic.from_clip` ignores `get_clip_text_encoder_cache`.
- **Impact:** Avoidable CPU/GPU compute and memory churn across multi-seed Paper 1 sweeps.
- **Fix:** Batch `R * num_nonzero` rows and reuse `base_enc`; cache prefix layers in `run_layer_column_sweeps`; skip final backward+step (or evaluate post-step); pre-normalize once in `late_revisit_rate_single_space`; reuse `get_clip_text_encoder_cache`.
- **Falsifies:** Profiling shows negligible runtime share for these loops.

### [D21] Significant cross-module helper duplication and inconsistent NaN/empty conventions across diagnostics (`LOW` | `IMPROVEMENT`; partial overlap with `[S23]`)
- **Location:** `layerize.py:L63-L104,L1834-L1910`, `ufr_tests.py:L114-L123,L314-L452,L552-L632`, `twin_parity.py:L65-L70,L163-L167`, `wide_control.py:L87-L91,L194-L199`, `weight_space.py:L624-L627`, `selector_ufr.py:L130-L147`, `factorial_ufr.py:L814-L861,L1050-L1069`
- **Evidence:** `mean_std`/`finite_mean`/`_mean_sd` is implemented 6 ways with conflicting empty/NaN conventions; `canonicalize_for_renderer` is duplicated across diagnostics and scripts (see also `[S23]`) and omitted in `factorial_ufr`/`semantic_emergence`; masked forgetting, bilateral symmetry, PSNR, and naive CPPN forward are duplicated; `factorial_ufr.write_json_atomic` omits the PID suffix used in `logger._atomic_write_text`.
- **Impact:** Maintenance drift directly produced `[D5]`, `[D13]`, and `[D19]`.
- **Fix:** Consolidate canonicalization (`cppn/genome.py`), image PSNR/R2/finite stats (`twin_parity.py`), and shared symmetry/forgetting helpers into single sources of truth.
- **Falsifies:** Incompatible schemas intentionally require divergent helper behavior.

## Section D: Paper 1 Scripts, Rerun Orchestrator, Notebooks & Packaging (`p1-scripts`)

**Scope:** All 28 files in `scripts/`, all 3 notebooks in `notebooks/`, and `pyproject.toml`.
**Unique Counts:** 24 findings (2 CRITICAL, 6 HIGH, 11 MEDIUM, 5 LOW | 11 BUG, 2 MATH-STATS, 7 CONFIG-WIRING, 1 OPTIMIZATION, 3 IMPROVEMENT).

### [S1] PR #29 Path Migration Incomplete in `EFE_Picbreeder_Colab_GPU.ipynb` Cell 12 + Hero Checkpoint Name Mismatch (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L222, L299, L354, L387-L420` (cross-refs `scripts/run_weight_space_experiment.py:L289-L290,L869,L881,L927`, `scripts/run_ufr_forgetting.py:L100,L200-L202,L661`)
- **Evidence:** Cell 12 comments reference `outputs/paper1/hero_run/...` (`L387`) and `outputs/paper1/ablations/runs/...` (`L390`), but the code sets `REPO_OUTPUTS = Path("outputs").resolve()` (`L354`), stages into `REPO_OUTPUTS / "hero_run"` (`L388`) and `REPO_OUTPUTS / "ablations" / "runs" / f"{regime}_seed42"` (`L399`), and copies from `REPO_OUTPUTS / "weight_space"` (`L411`) and `"ufr_forgetting"` (`L418`). Both scripts read/write under `outputs/paper1/...`. Independently, `L388` stages `gen_0199.pt` while `run_ufr_forgetting.py:L200-L202` loads `gen_0149.pt` (`NEW_RUN_GENERATIONS - 1`). Cell 12 (`L410, L417`), Cell 8 (`L222`), and Cell 10 (`L299`) also invoke bare `"python"` instead of `sys.executable`, and Cell 12 omits `--device DEVICE`.
- **Impact:** Running Cell 12 immediately fails with `FileNotFoundError` looking under `outputs/paper1/`, `shutil.copytree` fails on missing pre-PR #29 dirs, and even after fixing `paper1/`, Seed 42 fails in `run_ufr_forgetting.py` because only `gen_0199.pt` is staged.
- **Fix:** Set `REPO_OUTPUTS = Path("outputs/paper1").resolve()`, stage both `gen_0199.pt` and `gen_0149.pt`, and invoke `[sys.executable, ..., "--device", DEVICE]`.
- **Falsifies:** Both scripts fall back to pre-PR #29 `outputs/` paths and `run_ufr_forgetting.py` reads `gen_0199.pt` for Seed 42.

### [S2] Colab GPU Ablations Cell Guaranteed Crash on Default Google Drive Output Root (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L72, L122-L130, L218, L230`; `scripts/run_ablations.py:L80, L175-L185, L1196`
- **Evidence:** Under default `USE_GOOGLE_DRIVE = True` (`L72`), `OUTPUT_ROOT` is `/content/drive/MyDrive/EFE_Picbreeder_Outputs` (outside `REPO_DIR`). Cell 8 passes `--output-dir str(ABLATIONS_DIR)` (`L218, L230`) to `scripts/run_ablations.py`, which after finishing evolution unconditionally calls `_to_repo_relative_posix(run_dir)` (`L1196`, `L175-L185`), raising `ValueError: Refusing to serialize path outside repository root`. Cell 4 (`L122-L130`) also omits `scipy` from `pip install`, whereas `run_ablations.py:L80` executes `from scipy.stats import wilcoxon`.
- **Impact:** Under default Colab GPU settings, Cell 8 runs hours of 1,000-gen GPU evolution and then crashes at `L1196` before writing `eval_summary.json` or `summary.json`.
- **Fix:** Allow external `--output-dir` targets in `_to_repo_relative_posix` (serializing relative to `output_dir` when outside `REPO_ROOT`) or write inside `REPO_DIR` in Cell 8 and copy to Drive after completion; add `scipy` to Cell 4 `pip install`.
- **Falsifies:** `OUTPUT_ROOT` resolves inside `REPO_ROOT` when `USE_GOOGLE_DRIVE = True`, or `_to_repo_relative_posix` handles external paths without raising.

### [S3] `--resume-interrupted` Always Fails Orchestrator Provenance Verification (`HIGH` | `BUG` | spot-checked)
- **Location:** `scripts/run_all_reruns.py:L307-L310, L990-L1009, L1036, L1052-L1059, L1438-L1453, L1479`; `scripts/run_exaptation_bursts.py:L594`
- **Evidence:** When `--resume-interrupted` retries an interrupted/failed step, `start()` overwrites `rec["started_at"] = _now()` (`L1444`, pushing attempt 1 into `previous_attempts`, `L1450-L1452`). Upon exit 0, `write_step_manifest()` sets `start = _parse_time(rec.get("started_at"))` (`L993`) and marks `"written_by_step": st.st_mtime >= start - 2.0` (`L1003`). `provenance_check()` (`L1036, L1052-L1059`) rejects any file reused from attempt 1 as `"files older than the step"` and returns `EXIT_PROVENANCE (3)`. Independently, `p1c_exaptation_budget_matched` (`L307-L310`) omits `--no-resume` while `run_exaptation_bursts.py:L594` resumes by default, triggering the same failure on normal retries.
- **Impact:** Any campaign using `--resume-interrupted` that reuses even one same-commit per-seed checkpoint deterministically fails Stage 3 provenance verification.
- **Fix:** When `rec["script_resume_used"]` is True and prior attempts share the same `git_commit`, compute the `written_by_step` cutoff from the earliest same-commit attempt's `started_at`; add `--no-resume` to `p1c_exaptation_budget_matched.args` when not resuming.
- **Falsifies:** `write_step_manifest()` compares mtimes against `previous_attempts[0]["started_at"]` when `script_resume_used` is True.

### [S4] Orchestrator Persists `state.json` and Mirrors Outputs Before Pre-Flight Refusal Checks (`HIGH` | `BUG` | spot-checked)
- **Location:** `scripts/run_all_reruns.py:L1350-L1416, L1563-L1568`
- **Evidence:** `save_state(state_path, state)` runs at `L1350` (and unconditionally in `finally:` at `L1564`, followed by `mirror.mirror()` at `L1567`) BEFORE five pre-flight refusals: `--deps-from-state` (`L1359`), `missing_deps` (`L1373`), `--thread-budget` (`L1378`), `stale_files` (`L1394`), and `determinism_runner` (`L1414`).
- **Impact:** After a pre-flight refusal (e.g., `--threads 10 --jobs 2 --thread-budget 16`), `state.json` is already persisted with the rejected `settings`; re-running with corrected flags is then refused at `L1320` (`"settings differ from the state file"`), the dirty-tree guard (`L1292`) is bypassed on retry because `new_campaign` is `False`, and `--output-root` runs `mirror.mirror(delete_extraneous=True)` despite the refusal.
- **Fix:** Defer the first `save_state` until all pre-flight checks succeed, and gate `finally:`'s `save_state` and `mirror.mirror()` on `campaign_committed`.
- **Falsifies:** `run()` returns `EXIT_REFUSED` before `L1350` for all five pre-flight checks.

### [S5] `p1_rff_vs_exact_gp` Crashes Under `--seed-preset fresh10` and Silently Ignores Fresh Seeds Under `dev5_plus_fresh5` (`HIGH` | `BUG` | spot-checked)
- **Location:** `scripts/run_all_reruns.py:L293-L303`, `scripts/run_r2_verify_p1.py:L936-L957` (cross-ref `src/efe_picbreeder/seeds.py:L21-L22`)
- **Evidence:** `p1_rff_vs_exact_gp` points `args_10seed` to `outputs/paper1/ablations_10seed/runs` (rewritten to `ablations_fresh10/runs` under `fresh10`), but `stage_block3` hardcodes `full_rff_blr_seed42` (`L937`) and `[137, 256, 512, 1024]` (`L952`) and accepts no `--seeds` or `--seed-preset` flag.
- **Impact:** Deterministic `FileNotFoundError` under `--seed-preset fresh10`; under `dev5_plus_fresh5`, writes a `dev5`-only 5-seed result into `rff_vs_exact_gp_10seed` while silently ignoring all 5 fresh seeds.
- **Fix:** Add `--seeds` / `add_seed_preset_argument` to `stage_block3` (using `seeds[0]` as archive seed and `seeds[1:]` as held-out pool) and set `seed_mode="preset"` on `p1_rff_vs_exact_gp` (or reject `fresh10` via `ten_seed_refusal`).
- **Falsifies:** `stage_block3` discovers seeds dynamically from `--ablation-runs-dir`.

### [S6] `scripts/run_exaptation_bursts.py` `KeyError` Crash on Config-Fingerprint Cache Invalidation (`HIGH` | `BUG`)
- **Location:** `scripts/run_exaptation_bursts.py:L768-L795, L801-L887`
- **Evidence:** `specs_to_run` (`L768-L776`) checks only `args.no_resume or not (bursts_dir / f"{s.run_name}.pt").exists()`, ignoring `.fp.json` validity, and `critics` (`L780-L794`) is built only for `specs_to_run`. Inside the loop (`L806-L833`), cache reuse checks `fp_ok`; when `.pt` exists but `.fp.json` is missing/mismatched, execution falls through to `critic=critics[spec.target_concept]` (`L886`) and raises `KeyError`.
- **Impact:** Any resumed invocation with modified flags or pre-fingerprint `.pt` artifacts crashes with `KeyError` instead of recomputing stale bursts.
- **Fix:** Check `burst_fp` and `fp_ok` when building `specs_to_run`, or construct missing critics lazily inside the loop.
- **Falsifies:** `critics` is populated for all `active_specs` or created lazily on miss.

### [S7] `p2_phase3` 10-Seed Config Writes `naive_zscore_moments.pt` Outside Declared `outputs_10seed` (`HIGH` | `CONFIG-WIRING` | spot-checked; partial overlap with `[P2-7]`)
- **Location:** `scripts/run_all_reruns.py:L339-L344`, `llm_efe_picbreeder/configs/phase3_sae_eot_ablation_10seed.yaml:L10, L121`, `llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py:L3173-L3184`
- **Evidence:** `phase3_sae_eot_ablation_10seed.yaml` sets `output_dir: .../phase3_sae_eot_10seed` (`L10`) but keeps `moments_cache: .../phase3_sae_eot/naive_zscore_moments.pt` (`L121`, inside the 5-seed directory). Unlike `p2_phase5b` (`L354-L355`), `p2_phase3.outputs_10seed` declares only `phase3_sae_eot_10seed`.
- **Impact:** Under `--seed-preset dev5_plus_fresh5`, `stale_files()` misses pre-existing `naive_zscore_moments.pt`, `OutputMirror` skips mirroring it, and `write_step_manifest()` omits it from provenance. (See `[P2-7]` for concurrent write race and incomplete cache key.)
- **Fix:** Point `moments_cache` in `phase3_sae_eot_ablation_10seed.yaml` to `phase3_sae_eot_10seed/naive_zscore_moments.pt` (preferred) or declare it in `p2_phase3.outputs_10seed` after fixing file-level exclusions (`[S11]`).
- **Falsifies:** `load_or_fit_naive_zscore_scorer` ignores `nz_cfg["moments_cache"]` and writes inside `out_dir`.

### [S8] `p1_weight_space` 10-Seed Dependency List Omits Direct Dependency `p1_hero_run` (`HIGH` | `CONFIG-WIRING`)
- **Location:** `scripts/run_all_reruns.py:L271-L281`, `scripts/run_weight_space_experiment.py:L287-L291`
- **Evidence:** `Step("p1_weight_space")` sets `needs_10seed=("p1_ufr_forgetting", "p1_ablations")` (`L273`), omitting `"p1_hero_run"`, even though `MultiSeedPlan.hero_location(42)` (`run_weight_space_experiment.py:L287-L291`) reads `outputs/paper1/hero_run/checkpoints/gen_0149.pt` directly for Seed 42 (included in `dev5_plus_fresh5`).
- **Impact:** Running `--seed-preset dev5_plus_fresh5 --only p1_weight_space` with `--deps-from-state` containing `p1_ufr_forgetting` and `p1_ablations` without `p1_hero_run` passes pre-flight and fails with `FileNotFoundError`.
- **Fix:** Set `needs_10seed=("p1_hero_run", "p1_ufr_forgetting", "p1_ablations")`.
- **Falsifies:** `MultiSeedPlan.hero_location(42)` reads from `ufr_runs_dir` instead of `outputs/paper1/hero_run`.

### [S9] `p1_semantic_emergence` Declares Three Spurious Dependencies Because Multi-Seed Mode Always Skips Stage 1 (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `scripts/run_all_reruns.py:L247-L255`, `scripts/run_semantic_emergence.py:L2568-L2569, L2614`
- **Evidence:** `run_all_reruns.py` gives `p1_semantic_emergence` `needs=("p1_hero_run", "p1_ablations_legacy", "p1_ufr_forgetting")` and passes `--seeds ...` / `--seed-preset ...`, setting `multi_seed_mode = True` (`L2569`). Line `L2614` skips Stage 1 whenever `multi_seed_mode` is True.
- **Impact:** Under `run_all_reruns.py`, Stage 1 never executes (`archive_audit` is always `None`), contradicting the manifest note while unnecessarily serializing `p1_semantic_emergence` behind three upstream steps.
- **Fix:** Add an explicit `--with-stage1` flag (or drop `and (not multi_seed_mode)`) if Stage 1 is required, or remove the three spurious `needs` entries and update the note.
- **Falsifies:** `audit_existing_pure_efe_archives()` is invoked when `multi_seed_mode` is True.

### [S10] `provenance_check` Scans Stale Output Directories After `--allow-settings-change` (`MEDIUM` | `BUG`)
- **Location:** `scripts/run_all_reruns.py:L1316-L1322, L1479, L1550, L1585-L1595`
- **Evidence:** With `--allow-settings-change`, `run()` logs the diff in `state["overrides"]` without updating `state["settings"]`. Steps write manifests under active `cfg` (`L1479`), whereas `provenance_check()` (`L1550`) uses `cfg_from_state(state, cfg)` (`L1585-L1595`), restoring the old `seed_preset`.
- **Impact:** Switching `--seed-preset` via `--allow-settings-change` causes `provenance_check` to scan the old preset's output paths and fail provenance.
- **Fix:** Record resolved `outputs` in each step manifest JSON (`man["outputs"]`) and scan those recorded paths in `provenance_check`.
- **Falsifies:** `state["settings"]` updates on `--allow-settings-change` or `provenance_check` reads `man["outputs"]`.

### [S11] Orchestrator Scheduler Thread Accounting, Non-Atomic `StateLock`, File-Exclusion, `--rerun`, Windows Signal, and Missing `resume_args` Edge Cases (`MEDIUM` | `BUG`)
- **Location:** `scripts/run_all_reruns.py:L345-L399, L408-L422, L608-L610, L630-L644, L930, L985, L994, L1032, L1097-L1122, L1346-L1349, L1538-L1545`
- **Evidence:** Six operational defects in `run_all_reruns.py`: (1) `step_threads()` returns `cfg.threads` before checking `--extra-args` overrides, and 8 steps with neither `thread_flag` nor `threads_pin` assume `UNKNOWN_STEP_THREADS = 4` while leaving `OMP_NUM_THREADS` unset under `--jobs > 1` without `--threads` (oversubscribing CPUs); (2) `StateLock.beat()` uses non-atomic `write_text` (`L1116`), and `acquire()` uses a non-exclusive check while catching `JSONDecodeError` as stale `heartbeat = 0.0` (`L1107-L1109`); (3) exclusion filters append `"/"` to every path (`L930, L985, L994, L1032`), failing to match single-file outputs like `gemma2_2b_shared_prep.pt`; (4) `--rerun` silently ignores unknown step IDs (`if sid in recs:`) and leaves completed dependents uninvalidated; (5) Windows `proc.terminate()` (`L1538-L1545`) can orphan `spawn` multiprocessing pool workers on Ctrl-C; (6) `p2_phase3b`, `p2_phase6`, `p2_phase7`, `p4_gemma3`, and `p4_gemma2` all implement fingerprint-verified `--resume` yet omit `resume_args=("--resume",)` in `default_steps()`.
- **Impact:** CPU oversubscription, `StateLock` race takeover, broken single-file exclusions, silent `--rerun` typos, orphaned Windows workers, and 10+ hour Paper 4 full restarts on interruption.
- **Fix:** Inspect the built command in `step_threads()` and cap `OMP/MKL_NUM_THREADS` when `--jobs > 1` and `--threads` is unset; make `StateLock` atomic (`O_CREAT | O_EXCL` + temp-file `os.replace`); match `rel == e or rel.startswith(e + "/")` in exclusions; validate `--rerun` IDs and cascade/warn on dependents; terminate Windows child process trees (`CREATE_NEW_PROCESS_GROUP` / `taskkill /T /F`); wire `resume_args=("--resume",)` on the five resumable LLM steps once `[S3]` is fixed.
- **Falsifies:** `StateLock` uses `O_CREAT | O_EXCL`, `step_threads` checks `--extra-args` first, and `--rerun` validates IDs.

### [S12] `scripts/launch_deterministic.py` Overwrites `sys.path[0]`, Evicting `llm_efe_picbreeder/src` (`MEDIUM` | `BUG`)
- **Location:** `scripts/launch_deterministic.py:L21-L23, L46`
- **Evidence:** `L21-L23` inserts `src` then `llm_efe_picbreeder/src` at index `0` (leaving `llm_efe_picbreeder/src` at `sys.path[0]`). `L46` runs `sys.path[0] = str(script.parent)`, evicting `llm_efe_picbreeder/src` before `runpy.run_path`.
- **Impact:** Standalone deterministic launches of `llm_efe_picbreeder` scripts fail with `ModuleNotFoundError` when `PYTHONPATH` is unset and the package is not installed in site-packages.
- **Fix:** Change `L46` to `sys.path.insert(0, str(script.parent))`.
- **Falsifies:** `llm_efe_picbreeder/src` stays on `sys.path` after `L46` without `PYTHONPATH`.

### [S13] Three Paper 1 Scripts Hardcode `HF_HUB_OFFLINE=1`, Defeating `--online` and Cold-Cache Runs (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `scripts/run_selector_ablated_ufr.py:L57`, `scripts/run_r2_verify_p1.py:L42-L43`, `scripts/run_wave_c_p1_reverify.py:L40-L41` (and `llm_efe_picbreeder/scripts/run_p4_all_gemma{2,3}.py:L37`)
- **Evidence:** These scripts call `os.environ.setdefault("HF_HUB_OFFLINE", "1")` (and `HF_DATASETS_OFFLINE="1"`). `run_all_reruns.py --online` (`L679-L680`) pops `HF_HUB_OFFLINE` from the child env, which `setdefault` immediately restores to `"1"`.
- **Impact:** `run_all_reruns.py --online` and standalone cold-cache runs fail with offline HF errors instead of downloading models.
- **Fix:** Remove hardcoded `HF_HUB_OFFLINE="1"` defaults from experiment scripts, or have `run_all_reruns.py --online` set `HF_HUB_OFFLINE="0"`.
- **Falsifies:** `run_all_reruns.py --online` sets `HF_HUB_OFFLINE="0"` rather than popping it.

### [S14] Module-Level Thread-Env / PyTorch Side Effects & Unwired `--num-threads` Argparse Flag (`MEDIUM` | `CONFIG-WIRING`; partial overlap with `[T8]`)
- **Location:** `scripts/run_r2_verify_p1.py:L27-L62,L214,L1405`, `scripts/run_wave_c_p1_reverify.py:L25-L60,L440,L555,L1199`, `scripts/run_ablations.py:L70-L72`, `scripts/run_phase10_ablation.py:L74`, `scripts/run_cascading_exaptation.py:L55-L63`, `scripts/run_semantic_emergence.py:L54-L57`
- **Evidence:** `run_r2_verify_p1.py` and `run_wave_c_p1_reverify.py` scan `sys.argv` at import time with unguarded `int(...)` parsing, mutate BLAS/OpenMP env vars plus `torch.set_num_threads`/`set_num_interop_threads`, and define `args.num_threads` in `argparse` without ever reading it (child commands use module-level `_NT`). Four other scripts mutate `os.environ` unconditionally on import (triggering test pollution noted in `[T8]`).
- **Impact:** Importing script helpers mutates process-wide threads/env vars; programmatic `main(argv)` ignores `--num-threads`; non-integer `--num-threads` crashes before argparse help/errors.
- **Fix:** Guard early `sys.argv` pre-parsing with `if __name__ == "__main__":` and `try/except ValueError`, and wire `args.num_threads` inside `main()`.
- **Falsifies:** `args.num_threads` is read inside `run_r2_verify_p1.py`/`run_wave_c_p1_reverify.py` or env mutations are guarded on import.

### [S15] `scripts/run_factorial_ufr.py` Falsy-Zero Bug Converts `psnr == 0.0` to `NaN`, and `--neat-tuning` Ignores `--resolution` (`MEDIUM` | `BUG`)
- **Location:** `scripts/run_factorial_ufr.py:L172, L202-L204, L424-L428`
- **Evidence:** `L172` writes `float(best["info"].get("psnr") or float("nan"))`, turning valid `0.0` dB PSNR into `NaN`. `L424-L428` hardcodes `112` in `fu.load_object_genome(..., 112)` and omits `resolution=int(args.resolution or 112)` in `run_tuning(...)`.
- **Impact:** A `0.0` dB pilot fit corrupts to `NaN` in `pilot_bar_rule()`; `--neat-tuning --resolution 32` silently tunes at 112 px instead of 32 px.
- **Fix:** Use explicit `is None` check at `L172`, and forward `res = int(args.resolution or 112)` to both `load_object_genome` and `run_tuning`.
- **Falsifies:** `psnr` is strictly positive in all failure modes and `--neat-tuning` forwards `args.resolution`.

### [S16] NaN-Unsafe Paired Statistics and Determinism Verification Across Five Paper 1 Scripts (`MEDIUM` | `MATH-STATS`)
- **Location:** `scripts/run_ablations.py:L280-L295`, `scripts/run_phase10_ablation.py:L1421-L1426`, `scripts/run_cascading_exaptation.py:L932-L934`, `scripts/run_semantic_emergence.py:L1264-L1277`, `scripts/check_cpu_determinism.py:L35-L37`
- **Evidence:** (1) `run_ablations.py:L285` (`_paired_wilcoxon`) filters `np.abs(diffs) > 1e-15`, returning `(None, 1.0)` on all-`NaN` diffs. (2) `run_phase10_ablation.py:L1421-L1426` counts `NaN` pairs as `losses += 1`. (3) `run_cascading_exaptation.py:L932-L934` counts `NaN` diffs as `ties`. (4) `run_semantic_emergence.py:L1264-L1277` (`summarize_scalar_array`) runs `np.mean`/`np.std`/`np.median` without filtering non-finite values. (5) `check_cpu_determinism.py:L35-L37` checks `(d > 0).sum() == 0` with no `torch.isfinite` check (all-`NaN` outputs pass determinism) and crashes on `passes <= 1`.
- **Impact:** Non-finite metrics bias win/loss/tie counts, fabricate `p = 1.0`, poison summaries, or let `check_cpu_determinism.py` pass on `NaN` outputs.
- **Fix:** Filter `np.isfinite` explicitly in all four statistical helpers (tracking invalid pairs separately), and assert `torch.isfinite(out).all()` plus `passes >= 2` in `check_cpu_determinism.py`.
- **Falsifies:** All upstream callers filter `NaN` before these helpers and `check_cpu_determinism.py` rejects non-finite outputs.

### [S17] `scripts/run_wave_c_p1_reverify.py` Mixes `FORGET_LR = 5e-3` (Cached) with `3e-3` (Fresh) Across Seeds (`MEDIUM` | `MATH-STATS`)
- **Location:** `scripts/run_wave_c_p1_reverify.py:L679, L731-L769` (cross-refs `scripts/run_ufr_forgetting.py:L104`, `scripts/run_kumar_alignment.py:L131`)
- **Evidence:** Stage 3 reuses cached sparse-DAG forgetting from `ufr_forgetting/summary.json` (computed at `FORGET_LR = 5e-3`) for Seeds 137 and 256, while running the fresh `else:` branch (`L753-L763`, e.g., Seed 42 at `gen_0149`) with `run_kumar_alignment.FORGET_LR = 3e-3`.
- **Impact:** Aggregates `lr=3e-3` (Seed 42) and `lr=5e-3` (Seeds 137, 256) into one 3-seed forgetting metric.
- **Fix:** Use `run_ufr_forgetting.FORGET_LR` (`5e-3`) in the fresh branch or re-evaluate all 3 seeds at one shared learning rate.
- **Falsifies:** Both scripts use the same `FORGET_LR` or Stage 3 never mixes cached and fresh seeds.

### [S18] `scripts/render_gallery.py` Hardcodes `_512.png` Output Filename Regardless of `--render-size` (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `scripts/render_gallery.py:L143, L153`; `notebooks/EFE_Picbreeder_Colab_GPU.ipynb:L289, L302, L317`
- **Evidence:** `render_gallery.py` renders at `args.render_size` (`L143`) but saves `save_dir / "hero_stepping_stones_512.png"` (`L153`), while Colab Cell 10 passes `--render-size str(GALLERY_RENDER_SIZE)` and loads `hero_stepping_stones_{GALLERY_RENDER_SIZE}.png` (`L317`).
- **Impact:** Any `GALLERY_RENDER_SIZE != 512` skips inline display in Colab and writes a misnamed file.
- **Fix:** Save to `save_dir / f"hero_stepping_stones_{args.render_size}.png"`.
- **Falsifies:** `render_gallery.py` interpolates `args.render_size` into the saved filename.

### [S19] Legacy Pre-PR #29 Standalone Output Defaults and Degenerate-Run Plotting Crashes (`MEDIUM` | `BUG`; partial overlap with `[M9]`)
- **Location:** `scripts/run_sanity_checks.py:L465`, `scripts/run_overnight_cpu.py:L281`, `configs/cpu_overnight_rff_hsv.yaml:L41`, `configs/picbreeder_exact_rff.yaml:L50`, `scripts/run_picbreeder_basis_branching.py:L747-L755`, `scripts/run_phase10_ablation.py:L445, L594, L952, L1721`
- **Evidence:** (1) `run_sanity_checks.py:L465` defaults `--save-dir` to `runs/sanity_checks`; `run_overnight_cpu.py:L281`, `cpu_overnight_rff_hsv.yaml:L41`, and `picbreeder_exact_rff.yaml:L50` default outside `outputs/paper1/` (last two shared with `[M9]`). (2) `run_picbreeder_basis_branching.py:L747-L755` passes `n_items = len(burst_bundles)` to `GridSpec(n_items, 1)`, crashing with `ValueError` on 0-niche smoke runs. (3) `run_phase10_ablation.py:L1721` assumes `generations > 10` in curve slicing and hardcodes `render_size=112` at `L445, L594, L952`.
- **Impact:** Standalone runs scatter outputs outside `outputs/paper1/`; 0-niche or short smoke runs crash during plotting; non-112 Phase 10 configs evaluate at the wrong resolution.
- **Fix:** Move standalone defaults under `outputs/paper1/`; early-return on `n_items == 0` in `render_exaptation_check_figure`; clamp curve slices to `len(curve)` and read `cfg.cppn.render_size` in `run_phase10_ablation.py`.
- **Falsifies:** Scripts/configs are never invoked standalone, with short generation counts, or with non-112 render sizes.

### [S20] Hardcoded Historical Numbers, Topologies, Seeds, and Model Names in Figure Captions Across Six Scripts (`LOW` | `CONFIG-WIRING`)
- **Location:** `run_object_ufr_showdown.py:L559,L786`, `run_kumar_alignment.py:L461,L900-L901,L1290`, `run_phase5_experiments.py:L274`, `run_phase10_ablation.py:L1790`, `run_semantic_emergence.py:L828,L1612,L1658,L1692-L1693,L1767,L1798,L1961`, `run_ufr_forgetting.py:L597,L640`
- **Evidence:** Static strings remain embedded in figures/logs: `"42.5 dB apple/mushroom, 31.3 dB 620p eye"`, `"12 Hidden Layers, 149 Slots, 2,066 Params"`, hardcoded `"outputs/paper1/kumar_alignment/"` log path, `"(seed=42)"` in multi-seed `phase5_comparison.png`, `"ViT-B/32"` regardless of `--config`, `"5-Seed"` / `"100 Gens"` in `run_semantic_emergence.py` (with unused `seed` param at `L828`), and `G199` footer + fixed 16.5-inch width for 10-seed `run_ufr_forgetting.py`.
- **Impact:** 10-seed and fresh-seed figures display inaccurate captions contradicting `summary.json`, and 10-seed image strips crowd into 16.5 inches.
- **Fix:** Format all captions from runtime metadata and scale figure width with `len(SEEDS)`.
- **Falsifies:** Those captions are already dynamically formatted from summary dicts.

### [S21] Redundant Model/Checkpoint Reloads, Duplicate Forward Passes, and Over-Broad Cache Invalidation (`LOW` | `OPTIMIZATION`)
- **Location:** `run_phase5_experiments.py:L298-L304,L621`, `run_exaptation_bursts.py:L524,L606,L744`, `run_cascading_exaptation.py:L1799,L1896`, `run_kumar_alignment.py:L1077-L1083`
- **Evidence:** `run_phase5_experiments.py` reloads DINOv2-S/14 and CLIP ViT-B/32 10x in 10-seed mode; `run_exaptation_bursts.py --budget-matched-controls` loads `gen_1999.pt` 8x; `run_cascading_exaptation.py` hashes Stage-2 control flags into the base-arm fingerprint, recomputing base arms when toggling Stage-2 controls; `run_kumar_alignment.py` evaluates `sgd_model` and `relu_model` twice each.
- **Impact:** Avoidable disk I/O, repeated model loading, and multi-hour redundant recomputation when adding Stage-2 controls.
- **Fix:** Hoist encoders across seeds; load `args.checkpoint` once; exclude Stage-2-only flags from base-arm fingerprints; reuse `pred_sgd`/`pred_relu`.
- **Falsifies:** Any of those loaders reuse an in-memory object or exclude Stage-2 flags from base fingerprints.

### [S22] Undeclared Optional Dependencies for `prefetch_assets.py` in `pyproject.toml` (`LOW` | `IMPROVEMENT`)
- **Location:** `pyproject.toml:L15-L31`, `scripts/prefetch_assets.py:L113, L140, L154`
- **Evidence:** `scripts/prefetch_assets.py` imports `datasets` (`L154`) and `huggingface_hub` (`L113, L140`), neither declared in `pyproject.toml` `dependencies` or `[project.optional-dependencies]`. No `[project.scripts]` entry points are declared.
- **Impact:** Installing Paper 1 standalone via `pip install -e .` leaves `prefetch_assets.py` failing with `ModuleNotFoundError: No module named 'datasets'`.
- **Fix:** Add `prefetch = ["huggingface_hub>=0.25", "datasets>=3.0", "safetensors>=0.4"]` under `[project.optional-dependencies]`.
- **Falsifies:** `datasets` is a transitive dependency of packages listed in `pyproject.toml:L15-L24`.

### [S23] Extensive Boilerplate Duplication Across ~20 Paper 1 Experiment Scripts (`LOW` | `IMPROVEMENT`; partial overlap with `[D21]`)
- **Location:** `scripts/run_{ablations,cascading_exaptation,exaptation_bursts,kumar_alignment,object_ufr_showdown,phase5_experiments,phase10_ablation,picbreeder_basis_branching,r2_verify_p1,selector_ablated_ufr,semantic_emergence,ufr_forgetting,wave_c_p1_reverify,weight_space_experiment}.py`
- **Evidence:** Identical helpers are copy-pasted across scripts and drifted (causing `[S2]`, `[S13]`, `[S14]`, `[S16]`): `_canonicalize_for_renderer` (6 scripts, also `[D21]`), `_cppn_cfg_from_ckpt` (6 scripts), `load_winner_from_run` (4 scripts), early `sys.argv` thread parsers (6 scripts), paired-stat helpers (8 scripts despite `efe_picbreeder.stats`), `find_top_sensitive_weights` + articulation GIF rendering (3 scripts), and `_render_feature_map_canvas` (2 scripts).
- **Impact:** Recurring divergence when path conventions, NaN handling, or thread pinning change.
- **Fix:** Extract shared checkpoint loading, CLI thread-bootstrap, repo-relative path serialization, paired stats (`efe_picbreeder.stats`), and articulation rendering into `src/efe_picbreeder/`.
- **Falsifies:** Those helpers already import from shared library modules.

### [S24] `scripts/launch_supplementary.ps1` Process-Detection Miss on Default `--state-file` and Hardcoded Python Path (`LOW` | `IMPROVEMENT`)
- **Location:** `scripts/launch_supplementary.ps1:L35, L120-L125, L138-L142`; `scripts/run_all_reruns.py:L1146, L1264`
- **Evidence:** `L35` hardcodes `C:\anaconda\python.exe`. `Test-MainCampaignAlive` (`L120-L125`) requires `$_.CommandLine -match $statePattern` for default `runs/rerun_campaign/state.json`, missing main campaigns launched without explicit `--state-file` and falling back solely to the non-atomic lock heartbeat (`[S11]`). `L138-L142` warns on a dirty git tree, runs `--dry-run`, and waits hours before `run_all_reruns.py` immediately refuses to start.
- **Impact:** Reduced portability, weakened liveness checks on default invocations, and hours-delayed dirty-tree failures.
- **Fix:** Match any `run_all_reruns.py` process lacking `--state-file` when `$MainState` is default; fail fast on dirty git trees unless `-AllowDirty` is passed; fall back to `(Get-Command python).Source`.
- **Falsifies:** Main campaigns always pass `--state-file` explicitly and lock heartbeats are atomic.

## Section E: Paper 2 Core LLM Library (`p2-llm-lib`)

**Scope:** 21 files in `llm_efe_picbreeder/` (`pyproject.toml`, `__init__.py`, `teacher/*`, `observer/*`, `engine/*`, `diagnostics/*`).
**Unique Counts:** 21 findings (1 CRITICAL, 8 HIGH, 9 MEDIUM, 3 LOW | 10 BUG, 5 MATH-STATS, 2 CONFIG-WIRING, 3 OPTIMIZATION, 1 IMPROVEMENT).

### [L1] Unconditional `NameError` in `ContinualEditRetentionBenchmark.run_track2_concept_dag` Shared-Single-DAG Mode (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:L671-L747`
- **Evidence:** Inside `ContinualEditRetentionBenchmark.run_track2_concept_dag`, the non-dict shared-single-DAG branch (`if not isinstance(archive_dags, dict):`, `L722`) calls `_compute_concept_drifts(before_scores, after_scores, c_t, prev_edited, probed_indices=ordered_concepts)` at `L741-L747`. `ordered_concepts` is never defined in `run_track2_concept_dag` or at module scope (it exists only inside `run_continual_lora_sft` at `L916`).
- **Impact:** Calling the documented shared-single-DAG protocol (`L691-L692`) unconditionally crashes on step 0 with `NameError: name 'ordered_concepts' is not defined` (currently masked only because `run_phase3b_deepity_cure.py:L1503` passes a `dict`).
- **Fix:** Pass `probed_indices=None` at `L746`, matching `run_gcg_discrete_swap` (`L1194`) and `run_direct_objective_evolution` (`L1295`).
- **Falsifies:** Defining `ordered_concepts` in `run_track2_concept_dag` or removing the non-dict branch from the API.

### [L2] `pareto_lower_frontier` + `interference_at_adaptation` Drops Zero-Interference Modular Ports as `NaN` (`HIGH` | `BUG` | spot-checked; sibling copy of `[P3-7]`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/stage2_controls.py:L237-L283`
- **Evidence:** `pareto_lower_frontier` sorts `(a, i)` by `(-a, i)` and keeps points only under strict `if i < best:` (`L253`). When any sweep point achieves zero interference `(a_max, 0.0)` with `a_max > 0`, `best` becomes `0.0` immediately, discarding `(0.0, 0.0)` (`include_origin=True`) and leaving `fr = [(a_max, 0.0)]`. `interference_at_adaptation` (`L275`) then checks `lv < fr[0][0] - 1e-12` and returns `float("nan")`. (Separate source file from sibling `[P3-7]` in `grafting/stage2_controls.py`.)
- **Impact:** Reached from `run_phase1_track1_ufr.py:L491` and `run_phase7_shared_bridge.py:L540` via `matched_adaptation_comparison`. Any zero-forgetting Sparse-DAG port returns `NaN` for every queried adaptation level `lv < a_max`, dropping the best modular ports from seed means and paired tests. Same defect hits `include_origin=False` whenever `lv < fr[0][0]`.
- **Fix:** When `lv < fr[0][0]`, return `float(fr[0][1])` if `include_origin and lv >= -1e-12` (or retain `(0.0, 0.0)` as lower anchor when `i <= best` at the origin) and for `include_origin=False` whenever `lv <= fr[-1][0] + 1e-12` and a point with `a >= lv` exists.
- **Falsifies:** Interference is strictly positive for all `(lr, steps)` points across all ports and `include_origin=False` is never queried below `fr[0][0]`.

### [L3] Direction-Blind Two-Sided p-Value in `h4_gates._match_clause` Allows a Superior Control to Clear `R1`/`R4` and Yield False `"GO"` (`HIGH` | `MATH-STATS` | spot-checked; caveat noted)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/h4_gates.py:L145-L167, L215-L237, L320-L343`
- **Evidence:** `_match_clause` tests `"matches"` as `ratio <= 1.3` AND `p_two_sided > 0.25` (`L155-L159`) from `_paired(r_pca, c_pca, higher_is_better=False, seeds=seeds)` without checking `mean_a < mean_b`. `fixed_goal` appears solely in `R4_fixed_goal_matches` (`L329-L333`). Separately, `_dissociation` (`L217-L219`) uses independent `_finite_mean` calls (unpaired if seeds drop on one metric/arm) and calls `_ratio_of_means` without a length-mismatch check. **Spot-check caveat:** docstring `L146` notes this literally implements the plan wording (`novel-map ratio <= 1.3 AND PCA two-sided p > 0.25`), so the loophole originates in the specification itself rather than a coding typo.
- **Impact:** Reached in `run_phase1_track1_ufr.py:L868`. If `fixed_goal` significantly beats `cascading_efe` on both novel maps (`ratio <= 1.3`) and PCA symmetry energy (`mean_FG < mean_EFE`, `p_two_sided = 0.0625 <= 0.25`), `pca_part` is `False`, `R4_fixed_goal_matches` reports `"clear"`, and `score_h4_gates` can return `verdict = "GO"`. Same loophole affects `R1_sgd_twin_matches`.
- **Fix:** Require EFE to beat the control for `pca_part` to clear (`pca_part = bool(cmp["mean_a"] >= cmp["mean_b"] or p > MATCH_PCA_P_MIN)` or `p_one_sided_a_better`), and pair finite seeds with length checks inside `_dissociation`.
- **Falsifies:** A formal pre-registration explicitly intending that Fixed-Goal significantly beating Cascading EFE should yield `"GO"` rather than firing `R4`.

### [L4] `LLMTeacherSAEEncoder` In-Place BF16 Cast Permanently Quantizes Caller's FP32 SAE and Leaves Full-Dictionary `PureTorchSAE.encode` Vulnerable to E3 Cancellation (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/llm_sae_encoder.py:L132, L229`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/pure_sae.py:L175-L184, L231-L264, L290-L306`
- **Evidence:** All four SAE loaders in `pure_sae.py` load in FP32 by default (`L335, L403, L468, L532`), yet `LLMTeacherSAEEncoder.__init__` defaults to `dtype=torch.bfloat16` (`cpu_bf16=True`) and mutates `self.sae = sae.to(device=self.device, dtype=self.dtype)` (`L229`) in-place. In `PureTorchSAE.encode`, the `concept_idx is not None` path uses fused FP32 specifically to avoid BF16 E3 cancellation on `h - b_dec` when `apply_b_dec_to_input=True` (`L180-L183`), whereas full-dictionary `encode(x, concept_idx=None)` (`L248-L264`) and `_encode_preprocessed_full` (`L290-L306`) subtract `h - self.b_dec` and run `addmm` + `pre > threshold` in BF16.
- **Impact:** Reached in every default `cpu_bf16=True` script (`run_phase1` through `run_phase6` and `run_wave_c`). `curate_concept_bank` Pass 1 (`concept_idx=None`) suffers E3 cancellation in BF16 on `chanind` Gemma-2-2B Matryoshka and `jbloom` GPT-2 SAEs while Pass 2 (`encode_concepts`) runs in FP32; `encode(x, concept_idx=idx)` disagrees with `encode(x, concept_idx=None)[..., idx]`; and `ista_sparse_code_check` receives permanently BF16-quantized SAE weights.
- **Fix:** Add `sae_dtype: torch.dtype | None = None` to `LLMTeacherSAEEncoder` defaulting to preserving caller FP32 (`sae.W_enc.dtype`, cloning if casting is requested), and perform `h.float() - self.b_dec.float()` in full-dictionary `encode` and `_encode_preprocessed_full` when `apply_b_dec_to_input=True` and weights are BF16/FP16.
- **Falsifies:** Parity tests showing full-dictionary BF16 `h - b_dec` on `chanind`/`jbloom` introduces negligible activation/ISTA error and callers intentionally request in-place BF16 SAE mutation.

### [L5] View-Flipping EoT Margin Inflation and Outer-vs-Burst Jensen Mismatch in `FrozenTeacherEoTAdapter` / `Track2CascadingRunner` (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L320-L337, L361, L1049-L1065, L1144-L1161`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/concept_curator.py:L240-L242`
- **Evidence:** `CuratedConceptBank.score_calibrated` computes `max_pos = s_pos.max(dim=-1)` and `margin = max_pos - max_neg` independently per view `v`. `FrozenTeacherEoTAdapter` passes `margin_views=cal["margin"]` (`L361`) and picks `best_idx = s_pos.mean(dim=1).argmax(dim=-1)` (`L337`). Outer evolution (`L1060, L1144`) computes `EoT_v[max_k s_pos(v, k) - max_a s_neg(v, a)]`, while inner bursts (`L1052`) fix `target_concept_idx` outside view aggregation (exact bug Paper 1 fixed as `VC-10`/`VE-05` in `semantic_efe.py:L335-L342`).
- **Impact:** In Track-2 runs using `FrozenTeacherEoTAdapter` (`run_phase2_observer_ablation.py:L363`), a view-fragile artifact triggering concept A (`0.9`) on view 0 and concept B (`0.9`) on view 1 scores `margin_eot = 0.9` despite every single concept having EoT margin `0.0`, and `best_idx` via arithmetic mean prefers `[0.9, 0.0]` over consistent `[0.44, 0.44]`.
- **Fix:** Compute per-concept view margins `s_pos - max_neg.unsqueeze(-1)`, aggregate via `compute_u_eot_sd` per concept, pick `best_concept_idx = argmax_k concept_margin_eot[:, k]`, and pass `concept_margins[arange, :, best_concept_idx]` as outer `margin_views`.
- **Falsifies:** All downstream Track-2 scripts bypass `FrozenTeacherEoTAdapter` (refuted by `run_phase2_observer_ablation.py:L363`).

### [L6] `SymmetricConceptArchive.rescore_frontier` Silently Fails on 3 of 5 Observers and Inflates BALD by Dropping EoT Jitter & `r_nat` (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/branching_archive.py:L439-L468` (invoked every gen at `engine/cascading_exaptation.py:L1687`)
- **Evidence:** `rescore_frontier` stacks 2D frozen-whitened `z_stack` (`(N_f, d_white)`) and invokes `score_fn(z_stack, already_whitened=True)` inside bare `except Exception: return 0` (`L449-L454`), omitting `jitter_var`, `r_nat`, `alpha_nat`, and `texts`.
- **Impact:** Across all 5 Phase 2 arms in `run_phase2_observer_ablation.py`: `RawUnwhitenedRffObserver` (`d_model`) and `LlmAsJudgeObserver` (`requires texts`) raise every generation and silently swallow the exception (freezing stale frontier BALD); `OnlineWhitenedRffObserver` skips `self.project()` due to `already_whitened=True`; and `WhitenedBatchRffBlrObserver` omits `V_eot` and `r_nat`, inflating existing high-jitter frontier entries over incoming low-jitter candidates during `insert()` (`L339`).
- **Fix:** Store `raw_residual` (or `z_views`/`jitter_var` and `r_nat`) on frontier `ArchiveEntry` objects, score through the same `_observer_score` adapter with `r_nat`, `alpha_nat`, and `texts`, and stop silently swallowing dimension/contract exceptions.
- **Falsifies:** Frontier entries are never sampled or compared across Phase 2 arms and `V_eot == 0` for all frontier entries.

### [L7] Zero-Gain Burst Rebasing Falsely Fails `burst_top1_retention`, Extracts Macros on Unimproved Bursts, and Inflates `outer_cross_concept_cascades` (`HIGH` | `BUG`)
- **Location:** `engine/cascading_exaptation.py:L1326-L1404, L1467-L1589`; `engine/branching_archive.py:L308-L320, L615-L631`
- **Evidence:** Even when no burst candidate improves `best_detail` (`L1386` never triggers), `L1468` unconditionally calls `rebase_burst_elite(best_genome, source_entry.genome, ...)`, allocating a new `genome_id` and setting `is_burst_refined=True`. Then `L1479` registers the unimproved clone as burst-refined; `archive.insert` (`L1498`) rejects it (`cos == 1.0`, `gain == 0.0 <= clone_deadband`); `L1576` triggers `extract_macros` on `gain >= 0.0`; `L1766` injects fake burst-tagged children into the outer loop; and `audit_burst_top1_retention` marks `retained = False` because `bucket[0].genome_id != refined_gid`.
- **Impact:** Any burst that fails to beat `source_entry.u_detail_eot` under-reports `burst_top1_retention`, mines Stitch macros from non-improving bursts, and inflates `outer_cross_concept_cascades`.
- **Fix:** Track `burst_improved = False` (set `True` only when `d_i > best_detail`); skip rebasing, burst-elite registration, macro extraction (`gain > 0.0`), and burst-tagged outer injection when `not burst_improved`.
- **Falsifies:** Every burst strictly improves `best_detail` by `> 5e-4` across all seeds and tasks.

### [L8] `CrossFamilyTransferAuditor.audit_elites` MC Sign-Flip Turns `NaN` into Spurious `p ~ 1e-4` and Reuses Training Null Set In-Sample (`HIGH` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:L1442-L1450, L1498-L1540, L1559-L1570`
- **Evidence:** (1) For `n_e > n_perm_max_exact` (default 14), `L1562-L1569` implements an inline MC sign-flip loop without a finiteness guard: if any `target_zscore` is `NaN`, `(perm_means >= mean_z - 1e-15)` is all `False` (count `0`), returning `p_two = p_one = 1 / (n_mc_perms + 1) = 9.999e-5` instead of `NaN`. (2) `fit_probes` (`L1442-L1450`) fits `ref_mean`, `null_means`, and `null_stds` on `null_reference_texts` and reuses that exact in-sample `self._null_z` as the evaluation negative distribution for `auroc_vs_null` and per-concept `auroc` (`L1498, L1508, L1536`).
- **Impact:** In multi-seed Phase 3B / 5B / 6 / Wave-C cross-family audits (`n_e > 14`), a single `NaN` z-score yields a highly significant false `p < 1e-4`, and in-sample null reuse inflates reported cross-family AUROCs/z-scores. (Sign-flipping across elites also treats multiple elites per concept/seed as independent units.)
- **Fix:** Call imported `exact_sign_flip_pvalue` at `L1560-L1569`, and add an optional `eval_null_reference_texts` split to `fit_probes`/`audit_elites`.
- **Falsifies:** `target_zs` can never be non-finite and a disjoint evaluation null corpus is passed externally.

### [L9] `LlmAsJudgeObserver.select_batch_parents` Lacks Non-Finite Guard; `NaN` Candidates Sort First as Top Parents (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/observer/baselines.py:L1458-L1477`
- **Evidence:** Computes `combined = float(lambda_epi) * zscore_1d(judge_s).double() + float(lambda_prag) * zscore_1d(prag).double()` (`L1460`) and runs `torch.argsort(combined, descending=True)` (`L1474/L1476`) with no `isfinite` mask and no zero-weight guard (`0.0 * (-inf) = NaN` in pure epistemic Phase 2). In PyTorch, `argsort(..., descending=True)` places `NaN` at index `0`.
- **Impact:** Reached in Phase 2 Arm 5 (`run_phase2_observer_ablation.py:L933`, mirrored at `L724-L730`): any candidate with `NaN` judge score or `0.0 * (-inf)` is selected as the #1 parent.
- **Fix:** Skip zero-weighted terms and mask non-finite rows to `-inf` before `argsort` / Gumbel selection (matching `rff_blr_batch.py:L310-L320`).
- **Falsifies:** `judge_s` and `pragmatic_scores` are guaranteed strictly finite and neither weight is ever zero when both are passed.

### [L10] Post-Tail-NLL Observer Rescoring Silently Skipped for `**kwargs`-Wrapping Observers (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L885, L1163-L1176`
- **Evidence:** `_score_and_tail_gate` sets `obs_uses_r_nat = ("r_nat" in obs_sig.parameters) and (float(self.cfg.alpha_nat) > 0.0)` (`L1166`), ignoring `VAR_KEYWORD` (`**kwargs`). `run_phase2_observer_ablation.py:L687` wraps all 5 Phase 2 observers with `def score(self, raw_or_whitened, **kwargs)`.
- **Impact:** Whenever an observer is wrapped with `**kwargs`, `obs_final` is never recomputed with `r_nat_final`, so frontier admission and telemetry ignore Tail-NLL naturalness penalties even when `alpha_nat > 0`.
- **Fix:** Expose an explicit `supports_r_nat: bool` attribute on observers (forwarded by wrappers), falling back to signature inspection only when absent.
- **Falsifies:** Removing `**kwargs` wrappers or confirming `alpha_nat == 0.0` for all wrapped runs.

### [L11] Tail-NLL Parent Gate Admits Unverified Candidates, Leaks `0.0 * (-inf) = NaN` in `prelim_rank`, and Fails to Block `NaN` Tail-NLL (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/engine/cascading_exaptation.py:L1078-L1081, L1088-L1138, L1219-L1251`
- **Evidence:** (1) `prelim_rank` (`L1078-L1081`) does not skip zero-weighted terms (`0.0 * (-inf) = NaN` sorts first in `L1090`, stealing Top-K Tail-NLL slots). (2) `if pen_j < -1e-6:` (`L1134`) treats `NaN` `tail_nll` as unblocked. (3) `non_blocked = torch.nonzero(~blocked_mask)` (`L1219`) includes all unevaluated candidates (ranks 17..48 with `margin_pre <= 0`) at unpenalized `r_nat_final = 0.0`, allowing Woodbury BatchBALD or Boltzmann noise to select unverified gibberish while hard-excluding slightly penalized top-16 candidates.
- **Impact:** Reached in every `Track2CascadingRunner` run with `tail_nll_gate_enabled=True` and `outer_pop > tail_nll_top_k` (`48 > 16`).
- **Fix:** Guard zero-weighted terms and mask non-finite `prelim_rank` to `-inf`; block non-finite `pen_j`; lazily evaluate `tail_nll_fn` on unverified selected parents (or restrict `strict_nll_parent_mask` to `nll_evaluated_mask & ~blocked_mask` when `>= m_parents` pass).
- **Falsifies:** Setting `tail_nll_top_k >= outer_pop`.

### [L12] `_masked_edit_trajectory` Omits Defensive `.clone()`, Crashing on Inference-Mode Dataset Tensors (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/ufr_suite.py:L1016-L1020, L1037, L1041`
- **Evidence:** Unlike `layerize_dag.py:L664-L666` and `ufr_suite.py:L808-L812`, `_masked_edit_trajectory` (`L1017-L1020`) calls `coords.detach().to(device=dev, dtype=torch.float32)` without `.clone()`. When `coords` is an in-memory float32 inference tensor already on `dev`, `.detach().to(...)` is a no-op and `loss.backward()` (`L1037`) raises `RuntimeError: Inference tensors cannot be saved for backward`.
- **Impact:** Reached by `run_track1_adaptation_sweep` when `dataset.coords` comes directly from `@torch.inference_mode()` without a save/reload cycle.
- **Fix:** Append `.clone()` to `x_dev`, `m_dev`, and `y_dev` at `L1017-L1020` (and convert `rec` to a `set` at `L1041`).
- **Falsifies:** `dataset.coords` is always materialized outside `torch.inference_mode()` before `run_track1_adaptation_sweep`.

### [L13] `run_active_column_sweeps` Reports `0.0` (Zero Jitter) on Dead Networks and `_unit_sym_energy_eq42` Omits Mean-Centering for Raw/Sigmoid Outputs (`MEDIUM` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/ufr_suite.py:L150-L166, L255-L258, L307, L590-L606`
- **Evidence:** (1) `_avg(xs)` (`L591-L592`) returns `0.0` when `num_active_sweeps == 0`, giving dead/saturated networks `active_mid_sweep_jitter = 0.0` (the best possible jitter score), unlike `active_hoyer_sparsity`/`active_monotonicity` (`float("nan")`). (2) `_unit_sym_energy_eq42` computes `e_odd = (v + vt).pow(2).mean()` without subtracting the orbit mean; `raw_layers` (`L258`) and sigmoid `out_base` (`L307`, range `(0, 1)`) are uncentered, so an odd sigmoid `0.5 + odd(x)` gets `v + vt = 1.0` instead of `0.0` (while `pca_layers` are orbit-centered, so H4 PCA gates are unaffected).
- **Impact:** Dead networks skew `active_mid_sweep_jitter` downward in `C4_jitter`; `raw_active_sym_energy` and `output_sym_energy` penalize antisymmetric sigmoid/ReLU units.
- **Fix:** Return `float("nan")` for active sweep averages when `n_act == 0`; center `v` and `vt` by `0.5 * (v.mean() + vt.mean())` before computing `e_odd` in `_unit_sym_energy_eq42`.
- **Falsifies:** `num_active_sweeps >= 1` always holds and `output_sym_energy` intentionally tests zero-origin oddness on `(0, 1)` sigmoid outputs.

### [L14] Rank-M Woodbury Covariance Update in `rff_blr_batch.py` and `baselines.py` Drops Paper 1's VC-20 Triangular SPD Downdate and Negative-Diagonal Guard (`MEDIUM` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/observer/rff_blr_batch.py:L488-L505`; `llm_efe_picbreeder/src/llm_efe_picbreeder/observer/baselines.py:L286-L303`
- **Evidence:** Unlike Paper 1 (`src/efe_picbreeder/observer/rff_blr.py:L238-L249`, VC-20: single `solve_triangular` + `cov - v_mat.T @ v_mat` + `(cov_next.diagonal() >= 0.0).all()`), both Paper 2 files use two-solve `torch.cholesky_solve` (`cov - a_mat @ sol`) and check only `torch.isfinite(cov_next).all()`.
- **Impact:** Double triangular-solve work and risk of negative diagonal covariance drift persisting between `cholesky_refresh_interval=50` refreshes.
- **Fix:** Consolidate into one shared helper using `solve_triangular` + `v_mat.T @ v_mat` and `(cov_next.diagonal() >= 0.0).all()`.
- **Falsifies:** `cholesky_refresh_interval` guarantees strictly non-negative diagonals across all Paper 2/3/4 horizons and noise floors.

### [L15] `run_continual_lora_sft` Global RNG Mutation, Silent Zero-Target Fallback, Stale `MultiWrapperDiscreteEoT` Prefix Cache Risk, and Cross-Paradigm Drift Metric Asymmetry (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:L911, L926-L929, L954-L963, L1042-L1048`
- **Evidence:** (1) `L911` mutates global RNG via `torch.manual_seed`. (2) Missing `spec.target_concept_idx` in `probe_texts_by_concept` silently yields `delta_target = 0.0` (vs `KeyError` in `run_track2_concept_dag`). (3) `_invalidate_prefix_cache` (`L926-L929`) clears `teacher._prefix_cache` but not `MultiWrapperDiscreteEoT.prefix_caches` (`discrete_eot.py:L303-L305`), risking stale pre-LoRA KV caches. (4) `run_continual_lora_sft` averages `delta_unrel_mean` over `K_probes - 1` (`ordered_concepts`, ~8-10 concepts), whereas `track2`/`gcg`/`direct` average over all `M - 1` concepts (~64-128, diluting `mean_delta_unrel` by `M / K_probes`).
- **Impact:** Reached in `run_phase3b_deepity_cure.py:L1503-L1564`, distorting cross-paradigm `mean_delta_unrel` and `selectivity_ratio` comparisons between LoRA SFT and Track 2 / GCG / direct arms.
- **Fix:** Seed LoRA via local `torch.Generator`; raise `KeyError` on missing probe targets; refresh/disable `MultiWrapperDiscreteEoT` prefix caches during LoRA edits; align `probed_indices` denominators across all 4 benchmark paradigms.
- **Falsifies:** `len(probe_texts_by_concept) == M` in all calls and `score_sae_fn` never wraps `MultiWrapperDiscreteEoT`.

### [L16] `curate_concept_bank` Encodes Full 16k/32k SAE Twice in Pass 1, Wastes Full-SAE Encoding on DiffMean Anchors, and Ignores `cfg.batch_size` on Example Maps (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/concept_curator.py:L319-L360, L555-L588`
- **Evidence:** Pass 1 calls `encoder.encode_batch(chunk, concept_idx=None, return_hidden_at_hook=True)` (`L321`, full 16k/32k SAE encode) and immediately re-encodes `sae.encode(h_valid.to(encoder.device), concept_idx=None)` (`L354`). `L560` runs full-SAE encoding for `diffmean_anchor_examples` while only reading `pooled_residual`. `L560` and `L577` pass unbatched `list(ex_texts)`, ignoring `cfg.batch_size`.
- **Impact:** Doubles full-dictionary SAE encoding cost during every offline concept curation and risks RAM spikes on large example dicts.
- **Fix:** Disable SAE encoding inside `encode_batch` during Pass 1 and compute both token counts and `trimmed_top_q_pool` from one `acts_valid` pass; disable SAE encoding at `L560`; chunk by `cfg.batch_size` at `L560` and `L577`.
- **Falsifies:** Pass 1 SAE encoding is negligible on 32k Gemma-2-2B SAEs on CPU.

### [L17] Full-Depth KV-Cache Deep-Copy of Untouched Layers and Double Padded `(B, S, D_SAE)` Materialization in `LLMTeacherSAEEncoder` (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/llm_sae_encoder.py:L45-L50, L81-L116, L622, L653-L672, L746`
- **Evidence:** `_clone_cache_for_batch` deep-copies and repeats all `num_layers` of `DynamicCache` even though `encode_batch` only runs layers `0 .. num_prefix_layers - 1` and `compute_tail_nll` only runs `num_prefix_layers .. num_layers - 1`. In `encode_batch` (`L653-L672`), packed `acts_valid (N_valid, M)` is scattered into padded `(B, S, M)` and then copied into a second FP32 `(B, S, M)` buffer inside `trimmed_top_q_pool` (`L99-L115`) before unpacking the same rows.
- **Impact:** 30-70% wasted KV-copy bandwidth and ~600-800 MB temporary buffers per full-dictionary batch (`M=32768, B=32, S=96`).
- **Fix:** Clone only the active layer slice of `DynamicCache`, and pool directly over `torch.split(acts_valid.float(), content_lengths.tolist())`.
- **Falsifies:** Profiling shows KV-cache cloning and full-SAE pooling allocations are `< 1%` of wall time and peak RAM.

### [L18] Redundant Full-Batch Matmuls in `ista_sparse_code_check` Backtracking and Zero-Mean-Vulnerable Initial Vector in `_estimate_spectral_norm_sq` (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:L91-L111, L202-L225`
- **Evidence:** `ista_sparse_code_check` recomputes `a_cur @ w_dec` at `L203` after already computing `cand @ w_dec` inside `_objective(cand)` (`L213`) over all `B` rows rather than only `pending` rows. `_estimate_spectral_norm_sq` (`L96`) initializes `v = torch.ones((cols,))`, which can vanish or lie near-orthogonal to top singular vectors on mean-centered dictionaries.
- **Impact:** Wastes 2x-7x of dominant `(B, D_SAE) @ (D_SAE, d_model)` matmuls in every Phase 3B / 5B / 6 / Wave-C ISTA audit.
- **Fix:** Cache `resid` across steps, restrict backtracking matmuls to `pending` rows, and seed `v` with a fixed-seed normal vector.
- **Falsifies:** ISTA wall time is negligible on large `B x 32k` Gemma-2-2B audits.

### [L19] Engine Telemetry & Archive Edge Bugs: `equivalent_outer_batches` 2x Overcount, Missing `isfinite` Guard in `SymmetricConceptArchive.insert`, and Unfocused Default Crossover Fallback (`LOW` | `BUG`)
- **Location:** `engine/cascading_exaptation.py:L809-L811, L1626-L1639`; `engine/branching_archive.py:L290-L325`
- **Evidence:** (1) `Track2RunResult.summary_dict()` divides `total_view_forward_passes` by `outer_pop` instead of `outer_pop * outer_eot_views` (`200.0` for 100 gens at `V=2`). (2) `SymmetricConceptArchive.insert` omits `math.isfinite` checks on `d_val`, `m_val`, `u_val`, `rn_val` for niche admission (`L290-L292`), letting `NaN` break Timsort and summary means. (3) Default `_build_burst_feedback_genomes` fallback (`L1626-L1639`) does not guarantee `rebased_elite` participates in crossover.
- **Impact:** 2x-inflated `equivalent_outer_batches` telemetry, fragile archive sorting on `NaN`, and weak default burst crossover injection.
- **Fix:** Divide by `outer_pop * outer_eot_views`, require all four niche metrics to be finite, and tighten or document the default crossover fallback.
- **Falsifies:** `equivalent_outer_batches` is defined as single-view batch equivalents and inputs are always finite.

### [L20] Teacher Empty-Batch Crashes and Unprotected Nullspace Amplification in `FrozenWhiteningProjection.fit` (`LOW` | `BUG`)
- **Location:** `teacher/llm_sae_encoder.py:L45-L50, L742-L761, L886-L898`; `teacher/whitening.py:L338-L340`; `teacher/concept_curator.py:L346, L362`
- **Evidence:** `compute_tail_nll(..., indices=[])` pairs batch-1 `DynamicCache` with batch-0 `h_hook`; `logit_lens_top_tokens` crashes on 0-row `decoder_vectors`; `FrozenWhiteningProjection.fit` (`L339`) sets `eps_white = max(1e-12, eta * median_lam)`, amplifying nullspace rounding noise by `1e6` when `median_lam == 0` (fixed in `baselines.py:L592-L600` but not backported); `curate_concept_bank` crashes on `reference_texts=[]` and misaligns `doc_hidden_chunks` if an entire chunk has `n_tok == 0`.
- **Impact:** Empty-batch crashes and silent whitening corruption on rank-deficient/duplicated corpora.
- **Fix:** Early-return on empty batches in `compute_tail_nll`/`logit_lens_top_tokens`, validate non-empty `reference_texts`, and backport the `pos_lam` + `lambda_floor` shrinkage guard into `FrozenWhiteningProjection.fit`.
- **Falsifies:** Batches are always non-empty and calibration corpora are strictly full-rank.

### [L21] Code Duplication vs. Paper 1 (`src/efe_picbreeder/`), Drift on Edge Guards, and Incomplete Package Exports (`LOW` | `IMPROVEMENT`)
- **Location:** `observer/rff_blr_batch.py:L27,L133-L520`, `observer/baselines.py:L54-L318,L1099-L1102`, `diagnostics/stage2_controls.py:L41-L150`, `diagnostics/layerize_dag.py:L75-L81,L187-L188`, `diagnostics/ufr_suite.py:L209-L232`, `diagnostics/__init__.py:L1-L49`, `diagnostics/diversity_metrics.py:L547-L563`, `teacher/whitening.py:L364`
- **Evidence:** `observer/baselines.py` duplicates ~250 lines of `rff_blr_batch.py`, `WhitenedAsalKnnObserver.select_batch_parents` projects `raw_or_whitened` twice, and none of the 5 observers implement `load_state_dict()`; `diagnostics/stage2_controls.py` duplicates Paper 1's `twin_parity.py` with 3 edge regressions (empty `twins={}` -> `port_ok=True`, `float(None)` crash, all-NaN `RuntimeWarning`); `layerize_dag.py` omits Paper 1's `VE-03` `is_output` mask; `ufr_suite.py:L209-L232` runs 4 redundant orbit forward passes; `diagnostics/__init__.py` and `diversity_metrics.__all__` omit multiple public modules/functions; `whitening.py:L364` pins float64 matmuls to CPU and recomputes SVD in `compute_isoscore`.
- **Impact:** Maintenance drift between Paper 1 and Paper 2 (directly producing `[L5]`, `[L14]`, and parity/layerize edge regressions).
- **Fix:** Share RFF-BLR Woodbury helpers, delegate parity helpers to `efe_picbreeder.diagnostics.twin_parity`, add `is_output` to `LayerNeuronSpec`, reuse single-axis flips in `ufr_suite.py`, and complete `__all__` exports.
- **Falsifies:** Explicit policy forbids sharing parity/layerize helpers with `efe_picbreeder` (already imported directly across `llm_efe_picbreeder`).

## Section F: Paper 2 Evolutionary Substrates (`p2-substrates`)

**Scope:** All 18 files under `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/` (`track1_circuit`, `track2_concept_dag`, `track2_llm_mutator`, `track2b_dsl`, `track3_shared_bridge`, `__init__.py`).
**Unique Counts:** 20 findings (1 CRITICAL, 8 HIGH, 8 MEDIUM, 3 LOW | 11 BUG, 3 MATH-STATS, 2 CONFIG-WIRING, 3 OPTIMIZATION, 1 IMPROVEMENT).

### [U1] Track 3 RFF-BLR BALD projects disjoint splits onto an IID random Gaussian matrix, destroying cross-split RKHS stability (`CRITICAL` | `MATH-STATS` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L534-L538, L607-L610, L1132-L1146, L1296-L1308`
- **Evidence:** `build_seed_bridge_dataset` (`L535-L537`) and `make_synthetic_bridge_dataset` (`L607-L610`) construct `func_proj, _ = torch.linalg.qr(torch.randn((N_tr, d_epi), ...))`, independent of `x_tr`, `y_tr`, and `corpus_cache["Z_white_train"]`. `_score_population_views` (`L1132-L1146`) slices `proj0 = func_proj.index_select(0, s0)` and `proj1 = func_proj.index_select(0, s1)` on disjoint halves `s0 ∩ s1 = ∅` to form `z_views = [z0, z1]`, which `run_shared_router_evolution` (`L1297-L1308`) passes into `compute_rkhs_eot_variance` and `compute_aleatoric_variance`.
- **Impact:** Executed every generation of Arm 1 (`efe_modular_router`) in `run_phase7_shared_bridge.py`. Because `proj0` and `proj1` are independent random row blocks (`E[proj0[i]^T proj1[j]] = 0`), even an exact zero-noise router `p(x) = y(x)` produces near-orthogonal views (`||z0 - z1||_2 ~ sqrt(2)`), turning `rkhs_jit` into random-projection noise, inflating `alea` ~10-16x uniformly (flattening BALD), and making `z_mean_all` a sum of independent random vectors (contrast Track 1 `concept_routing_dag.py:L1257-L1262`, which projects onto SVD axes of `Z_late`).
- **Fix:** Construct `func_proj` from top `d_epi` left singular vectors of centered `corpus_cache["Z_white_train"]` (and centered `[x_tr, y_tr]` in synthetic datasets) and column-normalize `proj0`/`proj1` per split (matching `Track1FieldScorer._basis_splits`).
- **Falsifies:** `func_proj` rows are tied to `x_tr`/`Z_white_train` across splits so `z0 . z1 -> 1` for generalizing functions (impossible for `QR(randn)`).

### [U2] Track 3 `compute_functional_jacobian_modularity` truncates unshuffled `coords[:256]`, biasing `Q_func` to Track-2A evolved propositions (`HIGH` | `MATH-STATS` | spot-checked; call-chain link to `[P3-10]`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L329-L333, L1934-L1948, L2059`
- **Evidence:** `extract_or_load_track3_corpus_cache` (`L329-L332`) builds `texts_train = list(evo_texts) + list(wiki_train)`, putting all Track-2A evolved propositions ahead of `n_wiki_train=1000` WikiText passages. `analyze_router_modularity_and_maps` runs `num_novel_maps` on full `coords` (`L2025-L2028`) but invokes `compute_functional_jacobian_modularity(model, coords)` (`L2059`), which slices unshuffled `coords[:min(max_samples, N)]` (`L1943`, default `max_samples=256`). (Also impacts Suite A via `[P3-10]`.)
- **Impact:** Published Phase 7 `Q_func`, `Q_func_norm`, and `func_concept_specificity` evaluate mostly or exclusively on Track-2A evolved propositions, ignoring the ~1,000 WikiText passages that dominate `x_train` and `num_novel_maps`.
- **Fix:** Evaluate all rows of `coords` or take a deterministic evenly-spaced / stratified subset across `coords`.
- **Falsifies:** `x_train` is shuffled prior to `analyze_router_modularity_and_maps` or `len(x_train) <= 256`.

### [U3] Track 3 `extract_or_load_track3_corpus_cache` omits Phase-0 bank, SAE scrub report, and `cpu_bf16` from `cache_config` (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L282-L328`
- **Evidence:** `cache_config` (`L286-L299`) omits digests of `phase0_pt_path` (`whitening_state_dict`, `pos_sae_indices`, `pos_scales`), `phase3b_runs_dir / "sae_scrub_report.json"` (`kept_original_indices`), and `cpu_bf16` (`L324` also calls `_collect_track2a_evolved_texts` redundantly).
- **Impact:** Re-running Phase 0, re-scrubbing the SAE bank, or toggling `cpu_bf16` silently reuses stale `sae_ids_127`/`scales_127`/`mu_ref`/`Y_127_*`/`Z_white_*`, either raising `SAE ID mismatch` (`L491`) or silently training on mismatched scales.
- **Fix:** Include content SHA-256 digests for `phase0_pt_path` and `sae_scrub_report.json`, plus `cpu_bf16`, in `cache_config`, and reuse `evo_texts_check`.
- **Falsifies:** `phase0_pt_path`, `sae_scrub_report.json`, and `cpu_bf16` are validated before returning `cached`.

### [U4] Track 3 Arm 1 `torch.multinomial(..., replacement=False)` crashes on float32 softmax underflow (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L1328-L1334`
- **Evidence:** Computes float32 `probs = torch.softmax(logits - logits.max(), dim=0)` (`boltzmann_beta=5.0`) and calls `torch.multinomial(probs, num_samples=k_par, replacement=False, generator=torch_gen)`.
- **Impact:** Whenever high-scoring outliers push `logits - logits.max() < -88.7` in float32 for more than `pop_size - k_par` genomes, `probs` has `< k_par` nonzero entries and raises `RuntimeError: invalid multinomial distribution`.
- **Fix:** Replace with float64 Gumbel-top-k selection matching `concept_routing_dag.py:L2009-L2012`.
- **Falsifies:** `probs` has a positive floor or uses float64 Gumbel-top-k.

### [U5] Track 2A `BaseLLMMutator._precompute_prefix_caches` leaves `p_tensor` on CPU, crashing on CUDA models (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_llm_mutator/llm_mutator.py:L553-L562`
- **Evidence:** `_precompute_prefix_caches` (`L559-L560`) constructs `p_tensor = torch.tensor([p_ids], dtype=torch.long)` on CPU and passes it directly to `self.model(input_ids=p_tensor, use_cache=True)`, despite `_generate_batch_for_op` and `_generate_with_prefix_kv` explicitly resolving `model_dev`.
- **Impact:** Constructing `BaseLLMMutator(model=cuda_model, tokenizer=tok)` with default `use_prefix_kv_cache=True` immediately crashes during `__init__` (`L530`) with a device-mismatch `RuntimeError`.
- **Fix:** Resolve `model_dev = next(self.model.parameters()).device` and pass `device=model_dev` to `torch.tensor(...)`.
- **Falsifies:** `p_tensor` is moved to `model_dev` before calling `self.model(...)`.

### [U6] Track 2B `crossover_program_ast`, `mutate_toggle_or_prune`, and `mutate_insert_macro` corrupt `MACRO_CALL` argument bindings (`HIGH` | `BUG`)
- **Location:** `track2b_dsl/program_ast.py:L707-L717, L1214-L1222, L1913-L1922, L2156-L2229`; `track2b_dsl/executor.py:L244-L272, L604-L606`
- **Evidence:** (1) `crossover_program_ast` (`L2156-L2229`) lacks post-pass `MACRO_CALL` arg completeness repair, and `validate_program_ast` (`L707-L717`) skips `MACRO_CALL` arity/contiguity validation. (2) `mutate_toggle_or_prune` (`L1214-L1222`) prunes inactive nodes without protecting `macro_arg_sources` (unlike `concept_dag.py:L1356-L1365`), stripping args from inactive `MACRO_CALL`s. (3) `mutate_insert_macro` (`L1913-L1922`) hardcodes `[edge.in_id, rng.choice(others)]` for all `n_args >= 2`, dropping `arg_2..` when `max_args > 2`.
- **Impact:** Reached in `run_phase6_track2b_dsl.py` (`cascading_ast_stitch`) once macros are extracted: a `MACRO_CALL` missing `arg_0` with surviving `arg_1` causes execution (`_eval_macro_on_grid`, binds `arg_1` to `-2` and zeros `-1`) to diverge silently from rendered expression (`m0(arg_1)`).
- **Fix:** Add fixed-point `MACRO_CALL` completeness pruning to `crossover_program_ast`, protect `macro_arg_sources` in `mutate_toggle_or_prune`, sample `n_args - 1` distinct sources in `mutate_insert_macro`, and enforce contiguous `arg_0..arg_{k-1}` in `validate_program_ast`.
- **Falsifies:** All three ops preserve contiguous `arg_0..arg_{k-1}` edges and `validate_program_ast` asserts it.

### [U7] Track 2 `concept_dag.crossover` has single-pass macro pruning and reverts split edges into `MACRO_CALL` (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/concept_dag.py:L1572, L1638-L1683`
- **Evidence:** (1) `L1648-L1682` deletes `incomplete_macros` in a single pass; deleting incomplete `M1` that feeds `M2` removes `M1 -> M2 (arg_0)` after `M2` passed, breaking `validate_dag_invariants`. (2) Ascending `all_innovs` iteration (`L1638-L1643`) eagerly re-enables an old disabled `u -> M (arg_0)` ahead of active split `w -> M (arg_0)`, disabling the active split. (3) `L1652-L1654` always chooses `p1` as `src_p` when `nid in p1.nodes` even if `child.nodes[nid]` came from `p2` with a different `macro_id`.
- **Impact:** Chained `MACRO_CALL` crossovers crash `validate_dag_invariants`, and crossovers silently revert edge splits entering `MACRO_CALL` nodes.
- **Fix:** Iterate `incomplete_macros` pruning to a fixed point; drop eager re-enabling at `L1638-L1641`; track the source parent of each cloned `MACRO_CALL`.
- **Falsifies:** `MACRO_CALL` nodes cannot chain and `L1638-L1641` does not re-enable disabled historical edges ahead of active split edges.

### [U8] Track 2B `Track2BAlphaEoTEvaluator` drops non-degenerate shifted-view `R_exec` penalties and ignores `seed_shifts_v5` (`HIGH` | `BUG`)
- **Location:** `track2b_dsl/alpha_eot.py:L86-L89, L384, L611-L626`; `track2b_dsl/executor.py:L427-L433`
- **Evidence:** `evaluate_asts` (`L616`) loops over hardcoded `DEFAULT_SEED_SHIFTS_V5` instead of `self.seed_shifts_v5`. `L621-L625` only runs `select_worst_exec` on `degen_views` (`ex.is_degenerate`, requiring `entropy < 0.85` or `unique <= 2`), falling back to `vw.canonical_exec` whenever `degen_views` is empty even though `compute_r_exec` penalizes `entropy < 1.0` and `unique < 3` (or custom thresholds).
- **Impact:** Programs healthy at `delta_s=0` whose shifted views have entropy in `[0.85, 1.0)` (or breach custom `ExecValidityConfig` thresholds) silently escape shifted-view `R_exec` penalties, and custom `seed_shifts_v5` configs are ignored.
- **Fix:** Loop over `self.seed_shifts_v5` at `L616` and pass all `checked_execs` into `select_worst_exec` unconditionally at `L623-L625`.
- **Falsifies:** `select_worst_exec` evaluates all `checked_execs` and `L616` reads `self.seed_shifts_v5`.

### [U9] Track 1 `reproduce_track1_population` drops `_is_elitism_clone` (VE-02 regression) and Track 1/3 `crossover` omits `max_nodes`/`max_conns` caps (`HIGH` | `BUG`)
- **Location:** `track1_circuit/concept_routing_dag.py:L479-L486, L502, L2361`; `track3_shared_bridge/shared_concept_router.py:L973`
- **Evidence:** (1) `reproduce_track1_population` (`L479-L486`) clones elites without setting `_is_elitism_clone = True` (required by `CascadeLineageTracker.register_offspring` to preserve `is_burst_refined=True`). (2) `concept_routing_dag.py:L502,L2361` and `shared_concept_router.py:L973` call `crossover(...)` without `max_nodes=neat_cfg.max_nodes, max_conns=neat_cfg.max_conns` (both default to `None`).
- **Impact:** Unmutated elitism clones of burst elites can inflate `outer_only_cascade` counts in Track 1 `cascading_efe`; equal-score crossover ties in Track 1 and Track 3 can violate `max_nodes`/`max_conns` caps.
- **Fix:** Set `setattr(elite, "_is_elitism_clone", True)` in `reproduce_track1_population`, and forward `max_nodes`/`max_conns` to every `crossover(...)` call in Tracks 1 and 3.
- **Falsifies:** `CascadeLineageTracker` detects elitism clones without `_is_elitism_clone` and `crossover` enforces size caps by default.

### [U10] Track 2B `Track2BAlphaEoTEvaluator` collides in `trace_only` registry, caches mean residuals as `peak_token_residual_v0`, and skips dark-matter on views `v > 0` (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2b_dsl/alpha_eot.py:L438, L471-L478, L571-L573, L593-L607, L709-L716`
- **Evidence:** (1) `register_and_realize_batch` (`L438`) keys `self._text_registry[txt]` by string `txt`, colliding distinct ASTs that share a `delta_s=0` quantized trace in `trace_only` mode. (2) `evaluate_asts` (`L571, L593-L607`) disables `return_hidden_at_hook` when `use_cache=True`, storing mean-pooled `pooled[u_i, 0]` under `"peak_token_residual_v0"` (`L644`), and `_make_cache_key` omits whether peak-token extraction ran. (3) `L572` enables `return_dark_matter` only for `v_idx == 0` (unlike `MultiWrapperDiscreteEoT`, which takes `.max(dim=1)` across all views).
- **Impact:** `trace_only` runs can evaluate the wrong AST on shifted views; `use_cache=True` silently serves mean-pooled vectors as `peak_token_residual_v0`; shifted-view dark-matter spikes go unpenalized.
- **Fix:** Disambiguate `trace_only` registry entries, include `compute_peak_token` in `_make_cache_key` (or return `None` when disabled), and compute `dark_matter` across all views with `.max(dim=1)`.
- **Falsifies:** `trace_only` never calls `__call__`, `peak_token_residuals_v0` is unused under `use_cache=True`, and view-0-only dark matter is intended.

### [U11] Track 2 `extract_leaf_texts` crashes on unbound macro placeholders and misreports dead `MOD_OP` adjectives, skewing `Delta_comp` (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_concept_dag/realizer.py:L580-L598, L1048-L1054, L1085-L1095`
- **Evidence:** `extract_leaf_texts._walk` (`L1053`) indexes `nodes[nid]` without guarding negative unbound macro placeholders (unlike `_eval_node:L343`). Also, `_eval_mod_op` (`L580-L586`) skips `mod_edges` on `CLAUSE`/pronoun primaries and caps adjectives at 2, while `extract_leaf_texts` (`L1085-L1095`) walks all `mod_edges` above `salience_threshold` and ignores `enforce_unique_lemmas` substitutions.
- **Impact:** Raises `KeyError: -1` on unbound macro placeholders and biases Phase-3 `Delta_comp` by counting unrealized adjectives.
- **Fix:** Guard `if nid not in nodes: return` at `L1053`, and record realized leaf surfaces inside `_realize_impl` via `_EvalState`.
- **Falsifies:** `extract_leaf_texts` guards `nid not in nodes` and matches exact realized leaves.

### [U12] Track 2B `_canonicalize_subast` hashes 3-decimal rounded floats while storing unrounded floats in templates, breaking lossless execution parity (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2b_dsl/program_ast.py:L547, L551, L574-L576, L1561-L1588, L1772-L1881`
- **Evidence:** `_canonicalize_subast` hashes `_qfloat(..., 3)` (`L1561, L1576`) yet stores unrounded floats (`L1566, L1583`) in `ASTStitchMacro`, while `with_param_value` (`L547, L551`) also writes unrounded floats.
- **Impact:** Sub-ASTs differing in the 4th+ decimal collide on `canonical_hash`, so `rewrite_ast_with_macros` can alter outputs across `IF_GT`/`MOD_SAFE`/quantization boundaries, breaking `exec(rewritten, lib) == exec(original, lib)`; `structural_hash` can also collide in `_eval_cache` on fine parameter sweeps.
- **Fix:** Quantize `const_val` and `edge.weight` at write time or hash full float precision in `_canonicalize_subast` and `structural_hash`.
- **Falsifies:** All `const_val` and `edge.weight` fields are strictly 3-decimal quantized before hashing.

### [U13] Track 2A `LLMMutatorConfig.max_retries` uses `if` instead of a loop, `min_words` is ignored, and `reproduce_burst` ignores `elitism` (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_llm_mutator/llm_mutator.py:L264-L289, L460, L463, L829-L834, L913-L941, L1179-L1209`
- **Evidence:** `apply_batch_mutations` (`L913`) checks `if retry_positions and self.cfg.max_retries > 0:` once rather than looping; `LLMMutatorConfig.min_words` (`L460`) triggers a deprecation warning and is ignored by `clean_generated_proposition` (`L282-L289`); `reproduce_burst` (`L1179-L1209`) accepts and ignores `parent_scores`, `elitism`, and `branch_parents`.
- **Impact:** `max_retries > 1` silently caps at 1 retry; `min_words` has no effect; direct `reproduce_burst` calls without `injected_genomes` drop elitism.
- **Fix:** Loop `range(max(0, int(self.cfg.max_retries)))` at `L913`, unify `min_words` with `soft_min_words`, and honor `elitism` when `injected_genomes is None`.
- **Falsifies:** `max_retries` loops, `min_words` takes effect, and `reproduce_burst` honors `elitism`.

### [U14] Track 2A `sae_scrubber.py` has fragile `[:500]` vocab detection, mismatched `distinct_lemmas` set, and unguarded `pos_top_tokens` indexing (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_llm_mutator/sae_scrubber.py:L166-L168, L304-L310, L322, L337, L366-L368, L420`
- **Evidence:** `L307` checks only the first 500 keys of `get_vocab()` for `"\u2581"` (and `L167` ignores `"\u0120"` BPE prefixes despite `L139, L143`); `L366-L368` computes `lower_hits` over `ref_words` (`raw_boundary_words`) but `distinct_lemmas` over `passing_words` (including continuation subwords); `L420` indexes `bank.pos_top_tokens[i]` unconditionally despite `L337`'s length guard; `L322` copies full `W_dec` to CPU before `index_select`.
- **Impact:** Continuation fragments can pass `min_distinct_lemmas >= 2`; SentencePiece checks can silently disable; shorter `pos_top_tokens` raises `IndexError`; unnecessary PCIe copy on CUDA.
- **Fix:** Scan full `v.keys()` for `"\u2581"`/`"\u0120"`, compute `distinct_lemmas` over `ref_words`, guard `L420`, and slice `W_dec` on device before `.cpu()`.
- **Falsifies:** Continuation subwords are intentionally counted in `distinct_lemmas` and `get_vocab()` guarantees `▁` in the first 500 keys.

### [U15] Track 3 `SharedDenseMLPTwin.wrap_with_lora` mutates global RNG and `_train_multioutput_parity_model` hardcodes `parity_reached` (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L1548, L1573-L1574, L1677`
- **Evidence:** `wrap_with_lora` (`L1548`) calls global `torch.manual_seed(int(seed))` without `fork_rng`; `_train_multioutput_parity_model` takes `target_mean_r2=0.990, target_min_r2=0.960` (`L1573-L1574`) yet hardcodes `best_stats[0] >= 0.95 and best_stats[1] >= 0.90` at `L1677`.
- **Impact:** Resets global RNG 7x+ per seed during forgetting/adaptation suites, and reports `parity_reached=True` even when configured `target_*` bars fail.
- **Fix:** Wrap `L1548-L1558` in `torch.random.fork_rng`, and compare against `target_mean_r2` / `target_min_r2` at `L1677`.
- **Falsifies:** `wrap_with_lora` isolates RNG via `fork_rng` and `L1677` uses `target_*`.

### [U16] Track 2A `_generate_with_prefix_kv` runs a wasted final decode pass, distorts `top_p` via top-128 renorm, and re-encodes stop tokens per batch (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track2_llm_mutator/llm_mutator.py:L692-L717, L745-L804`
- **Evidence:** At `step_i == max_new_tokens - 1`, `L780-L803` runs a full `self.model(...)` decode forward whose logits are discarded on loop exit; `L748-L756` renormalizes `softmax` over only `top_k_fast=128` logits before `top_p` truncation; `L692-L717` re-encodes `".", "!", "?"` and rebuilds stop tensors on every batch.
- **Impact:** Wastes ~3% decode compute per max-length batch, slightly biases nucleus sampling vs `model.generate`, and repeats setup every call.
- **Fix:** Break before `L780` on the final step; normalize top-128 against full-vocab `logsumexp`; cache `eos_ids` and `stop_punct_ids` in `__init__`.
- **Falsifies:** Loop exits before the trailing decode pass and uses the full-vocab partition function.

### [U17] Track 3 `compute_functional_jacobian_modularity` leaks stale parameter `.grad` buffers and computes unneeded weight gradients (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py:L1978-L1993`
- **Evidence:** Calls `loss_c.backward(retain_graph=...)` over all `num_out` outputs while `model.parameters()` have `requires_grad=True`, never zeroing parameter gradients before or after, despite only using `hidden_tensors` grads.
- **Impact:** Mutates `model` in place with stale summed parameter `.grad` buffers and wastes `num_out` weight-gradient matmuls per call.
- **Fix:** Replace `loss_c.backward` + `retain_grad` with `torch.autograd.grad(loss_c, hidden_tensors, retain_graph=(c < num_out - 1), allow_unused=True)`.
- **Falsifies:** `torch.autograd.grad` is used or parameter `.grad` stays `None`.

### [U18] Track 1 `algo_symbol_circuit` and `make_synthetic_teacher_dataset` `func_basis` SVD is dominated by unscaled `randn` columns (`LOW` | `MATH-STATS`)
- **Location:** `track1_circuit/algo_symbol_circuit.py:L125-L130`; `track1_circuit/concept_routing_dag.py:L1371-L1375`
- **Evidence:** Concatenates sparse `[0, 1)` `concept_fields` (column variance ~0.06-0.15) with `d_epi` unit-variance IID Gaussian noise columns (~7-15x larger variance) before taking top `d_epi` left singular vectors.
- **Impact:** Affects synthetic/algorithmic Track 1 datasets (not real WikiText+LLM datasets), injecting random row-noise axes into `func_basis` and degrading cross-split stability.
- **Fix:** Orthonormalize standardized `[concept_fields, coords[:, :5]]` (plus harmonic/polynomial features) first, padding orthogonal noise only if `rank < d_epi`.
- **Falsifies:** `concept_fields` are standardized and prioritized ahead of random columns.

### [U19] Track 2 `_eval_rel_op` burns unused `used_lemmas` on clause subjects; Track 1 `extract_teacher_corpus_dataset` re-encodes calibration texts 3x (`LOW` | `OPTIMIZATION`)
- **Location:** `track2_concept_dag/realizer.py:L691-L730`; `track1_circuit/concept_routing_dag.py:L1136-L1234`
- **Evidence:** `realizer.py:L691,L707` resolves `rel_entry` and `conj_entry` (burning `used_lemmas`) even in branches where they are never emitted; `concept_routing_dag.py` encodes the first `cal_n=1024` texts in Pass 1a (`L1139`), inside `curate_concept_bank` (`L1157`), and again in Pass 2 (`L1214`).
- **Impact:** Avoidable deterministic lemma exhaustion in nested-clause DAGs and ~25-50% redundant LLM forward passes on `cal_texts`.
- **Fix:** Resolve `rel_entry`/`conj_entry` lazily inside emitting branches; reuse Pass 1a hidden states for `cal_texts` in Track 1 extraction.
- **Falsifies:** `resolve_entry` is deferred to emitting branches and Pass 2 skips already-encoded `cal_texts`.

### [U20] Cross-track structural hygiene: incomplete `__all__` exports, Track 1 `fixed_goal` edge cases, `alpha_rename_and_commute_ast` double-swap hazard, and NEAT/Stitch duplication (`LOW` | `IMPROVEMENT`)
- **Location:** `substrates/__init__.py:L5`; `track1_circuit/__init__.py:L33-L50`; `track1_circuit/concept_routing_dag.py:L403,L435,L1975,L2069-L2074,L2096,L2153,L2239`; `track2_concept_dag/stitch_macros.py:L883`; `track2b_dsl/alpha_eot.py:L199-L218`; `track2b_dsl/executor.py:L560-L562`; `track2_llm_mutator/llm_mutator.py:L42,L1066-L1086,L1143-L1147`
- **Evidence:** `substrates/__init__.py` exports only `["track1_circuit"]` and `track1_circuit/__init__.py` omits `algo_symbol_circuit`; Track 1 `fixed_goal` averages all `u_dets` instead of `u_dets[:8]`, exceeds `total_eval_budget` when `< len(targets) * pop_size`, retains dead `burst_elite_ids`, and counts disabled edges toward `max_conns`; `alpha_rename_and_commute_ast` mutates `cloned` AND returns `flips` (passing both to `render_ast_expression` double-swaps back); `executor.py:L561` prints unclamped `SHIFT_STEP`; `_CLAUSE_SPLIT_RE` duplicates `"while"`, `init_population` wastes genome IDs, and `conceptual_bridge` can pair duplicate parents; `stitch_macros.py:L883` bills nested macros at `v_bits_raw` instead of `v_bits_lib`; ~600 lines of NEAT-DAG/Stitch logic are duplicated across Tracks 2 and 2B (driving `[U6]`).
- **Impact:** Maintenance drift across tracks and edge-case bugs under custom budgets or direct helper calls.
- **Fix:** Complete `__all__` exports, slice `u_dets[:8]`, remove `burst_elite_ids`, clamp `SHIFT_STEP` in rendering, clarify `alpha_rename_and_commute_ast`, deduplicate `conceptual_bridge`, bill nested macros at `v_bits_lib`, and share NEAT-DAG/Stitch primitives.
- **Falsifies:** Cross-track independence is explicitly required and none of these edge cases are invoked.

## Section G: Paper 2 Phase Scripts & YAML Configurations (`p2-scripts`)

**Scope:** 14 YAML configs (`tier1_gemma3_1b_track1{,_10seed}.yaml`, `phase{2,3,3b,5b,6,7}_*{,_10seed}.yaml`) and 10 scripts (`draw_phase3_targets.py`, `run_phase{0,1,2,3,3b,5b,6,7}_*.py`, `run_wave_c_p2_p3_reverify.py`).
**Unique Counts:** 25 findings (1 CRITICAL, 8 HIGH, 12 MEDIUM, 4 LOW | 11 BUG, 3 MATH-STATS, 8 CONFIG-WIRING, 2 OPTIMIZATION, 1 IMPROVEMENT).

### [P2-1] `run_wave_c_p2_p3_reverify.py`: `run_lc04` crashes unconditionally with `TypeError` (`tau` missing) and reads wrong Phase 3B YAML key (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_wave_c_p2_p3_reverify.py:L602-L604`, `llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py:L1655-L1665`, `llm_efe_picbreeder/configs/phase3b_deepity_cure.yaml:L160`
- **Evidence:** `run_wave_c_p2_p3_reverify.py:L602-L604` calls `p3b.run_cross_family_transfer_audit(enc_g3, clean_bank_3b, w_g3, runs_3b, ref_texts_3b, SEEDS, cfg_3b.get("phase5_audits", {}))`. `run_phase3b_deepity_cure.py:L1663-L1664` requires keyword-only `*, tau: float` with no default, and `phase3b_deepity_cure.yaml:L160` names the section `phase5_validation` (not `phase5_audits`), so `cfg_3b.get("phase5_audits", {})` always evaluates to `{}`.
- **Impact:** Any `--only lc04` or `--all` execution aborts unconditionally at Stage 2b with `TypeError: missing 1 required keyword-only argument: 'tau'`; even with `tau` supplied, `cross_family_models` would evaluate to `[]`.
- **Fix:** Pass `cfg_3b.get("phase5_validation", {})` and `tau=float(cfg_3b["teacher"]["tau"])`.
- **Falsifies:** Adding a default `tau` in `run_phase3b_deepity_cure.py` and renaming `phase5_validation` to `phase5_audits` in `phase3b_deepity_cure.yaml`.

### [P2-2] `run_phase6_track2b_dsl.py`: Report Section 6 reads nonexistent summary keys, emitting `UNKNOWN`, `0/0`, and 10 `N/A`s (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py:L1500-L1515, L1955-L1983`
- **Evidence:** `write_phase6_report` (`L1955-L1983`) reads `summary.get("arm_summary", {})` and `summary.get("verdict", {})` (`overall_verdict`, `gates_passed`, `gates_total`), whereas `aggregate_benchmark` (`L1500-L1515`) produces `"arms"` (`summary["arms"][arm]["metrics"][metric]`) and `"go_nogo"` (`"verdict"` and `"gates"` bool dict).
- **Impact:** Every 5-seed and 10-seed Phase 6 run writes `Overall Phase 6 Verdict: UNKNOWN (0/0 gates passed)` and `N/A` for all 10 arm metrics in Section 6 of `PHASE6_TRACK2B_DSL_REPORT.md`.
- **Fix:** Read `summary.get("arms", {})[arm_k]["metrics"][m_k]` and derive verdict and gate counts from `summary["go_nogo"]`.
- **Falsifies:** `aggregate_benchmark` emits top-level `"arm_summary"` and `"verdict"` dicts with those subkeys.

### [P2-3] `run_phase2_observer_ablation.py`: Wrong dict key in `_w()` prints `0/5` (or `0/10`) for all 11 paired win counts in Section 3 (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py:L2079-L2120`, `llm_efe_picbreeder/src/llm_efe_picbreeder/diagnostics/ufr_suite.py:L1147-L1164`
- **Evidence:** `_w()` (`L2081`) executes `return f"{d.get('wins_a', d.get('wins', 0))}/{d.get('n', 0)}"`, whereas `PairedSeedStats.to_dict()` (`ufr_suite.py:L1158`) emits `"a_wins"` (neither `"wins_a"` nor `"wins"` exists).
- **Impact:** Every 5-seed or 10-seed Phase 2 report prints `0/5` (or `0/10`) for all 11 paired win ratios in Section 3, contradicting Section 2 tables and H1 gate verdicts.
- **Fix:** Change `L2081` to `return f"{d.get('a_wins', 0)}/{d.get('n', 0)}"`.
- **Falsifies:** `PairedSeedStats.to_dict()` or Phase 2 aggregation renames `"a_wins"` to `"wins_a"` or `"wins"`.

### [P2-4] `run_wave_c_p2_p3_reverify.py`: Wrong dict/YAML keys and hardcoded stale numbers corrupt Phase 5B cross-family audit and report (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_wave_c_p2_p3_reverify.py:L485, L777-L783, L811, L1347-L1356, L1493, L1526, L1533, L1563, L1569-L1581`
- **Evidence:** (1) `L777-L783` reads `cfg_5b.get("phase5_audits", {})` instead of `audit`, falling back to `pythia_160m`/`gpt2` instead of YAML `pythia-160m`/`gpt2-small`. (2) `L811` reads `"cross_family_audit"`/`"cross_family"` instead of `"cross_family_audits"` (`run_phase5b:L3828`), so `xfam_pre` is always `None`. (3) `L1356` reads `mean_z`/`z_score_mean` instead of `"mean_target_zscore"` (`run_phase5b:L2038`), printing `N/A`. (4) `L485` hardcodes `tau_nz = 5.0` vs Phase 3 YAML `tau = 15.0`. (5) `run_report` hardcodes ISTA percentages (`L1563`), `pre5b_au` AUROCs and `(p1=9.999e-5)` (`L1569-L1581`), `2.31x` (`L1526`), `11/12` vs `10/12` (`L1533`), and commit `75e4bb3` (`L1493`).
- **Impact:** Re-running `run_wave_c_p2_p3_reverify.py` emits stale/`N/A` cross-family metrics and hardcoded numbers in `WAVE_C_REVERIFICATION_REPORT.md`.
- **Fix:** Use `cfg_5b.get("audit", {})`, `pre_5b_sum.get("cross_family_audits")`, `fix_xf.get("mean_target_zscore")`, Phase 3 YAML `tau`, and dynamically formatted report cells + live `git rev-parse --short HEAD`.
- **Falsifies:** `run_phase5b` renames its YAML/JSON keys and `run_report` reads all numbers dynamically.

### [P2-5] Hardcoded `>= 4` win gates and `/5` verdict strings break 10-seed evaluation in Phases 3, 3B, and 5B (plus `n-1` drift in Phases 1 & 7) (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `run_phase3_sae_eot_ablation.py:L2203,L2230-L2232,L2250-L2251,L2282,L2294`; `run_phase3b_deepity_cure.py:L2541-L2563`; `run_phase5b_tier2_and_horizon.py:L2666-L2706`; `run_phase1_track1_ufr.py:L815`; `run_phase7_shared_bridge.py:L790`
- **Evidence:** Phase 3 (Gates 2, 3, 5, 6), Phase 3B (H3, H5), and Phase 5B (Exp A, Exp B) hardcode `>= 4` win gates and `/5` verdict format strings (`[{t8_wins}/5]`, `1,200 EVALS`, etc.). Meanwhile Phase 1 (`L815`) and Phase 7 (`L790`) use `n - 1` (9/10 = 90% at `n=10`), diverging from `h4_gates.py:L86-L88` and Phase 2 (`L1479`), which scale as `ceil(0.8 * n)` (4/5 at `n=5`, 8/10 at `n=10`).
- **Impact:** On `*_10seed.yaml` runs (`n=10`), Phases 3, 3B, and 5B pass majority gates at 4/10 (40%) and emit malformed strings like `[10/5]`; on `<4`-seed debug runs `>= 4` is unreachable; Phases 1 and 7 silently tighten 80% to 90% at `n=10`.
- **Fix:** Replace all hardcoded `>= 4` and `n - 1` majority bars with `max(1, math.ceil(0.8 * n - 1e-9))` and interpolate `/{n}` and actual eval budgets into all gate strings.
- **Falsifies:** Dynamic `n`-scaled thresholds are already wired into Phases 3, 3B, and 5B verdict functions.

### [P2-6] `run_phase5b_tier2_and_horizon.py`: Cross-family `null_ref` lacks size/rank guards and can crash `FrozenWhiteningProjection.fit` on 10-seed runs (`HIGH` | `BUG` | spot-checked; caveat noted)
- **Location:** `llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py:L2016-L2020, L3658-L3664`; `llm_efe_picbreeder/scripts/run_wave_c_p2_p3_reverify.py:L776`; `llm_efe_picbreeder/src/llm_efe_picbreeder/teacher/whitening.py:L305-L316`
- **Evidence:** `cf_used_pos` (`L3658-L3664`) unions positive reference passages (`top_k_ref = 12` per occupied concept) across all 4 arms spanning 3 SAE banks out of `n_ref = 1,024` passages. Unlike Phase 3B (`L1727-L1740`) and Phase 6 (`L1211-L1223`), Phase 5B checks only `if not null_ref:` (no `< 128` disjoint half-split fallback), and `evaluate_cross_family_models` (`L2017-L2019`) sets `r_rogue=4, d_out=min(128, int(null_raw.shape[-1]) // 2)` without bounding `d_out` by `len(null_list) - r_rogue - 1`. **Spot-check caveat:** because `L2018` sets `r_rogue=4` (rather than `3`), `FrozenWhiteningProjection.fit` (`whitening.py:L311-L316`) raises `ValueError` whenever `len(null_ref) <= 132` (slightly stricter than the initial `<= 131` estimate). Same unguarded slice occurs in `run_wave_c_p2_p3_reverify.py:L776`.
- **Impact:** On `phase5b_tier2_and_horizon_10seed.yaml`, discovering >100 concepts across 4 arms and 3 SAE banks can deplete `null_ref` to `<= 132`, crashing a multi-hour run at the final audit step.
- **Fix:** Add Phase 3B's disjoint half-split fallback when `len(null_ref) < 256` (or raise `n_ref` to 2,048), and clamp `d_out = min(128, d_model // 2, max(8, len(null_list) - r_rogue - 2))`.
- **Falsifies:** `FrozenWhiteningProjection.fit` auto-clamps `d_out` or Phase 5B enforces a disjoint split when `len(null_ref) < 256`.

### [P2-7] Concurrent 5-seed / 10-seed shared cache races, non-atomic `.pt` saves, and incomplete cache keys in Phases 3 and 5B (`HIGH` | `BUG`; partial overlap with `[S7]`)
- **Location:** `configs/phase5b_tier2_and_horizon_10seed.yaml:L143`, `scripts/run_phase5b_tier2_and_horizon.py:L1774`; `configs/phase3_sae_eot_ablation_10seed.yaml:L121`, `scripts/run_phase3_sae_eot_ablation.py:L353-L363, L399`
- **Evidence:** Both 5-seed and 10-seed Phase 5B YAMLs share `gemma2_2b_shared_prep.pt` written via non-atomic `torch.save` (`L1774`). Both Phase 3 YAMLs share `naive_zscore_moments.pt` (also flagged in `[S7]`), written via fixed `.pt.tmp` (no PID/UUID suffix, `L399`), and `cache_config` (`L353-L363`) omits `sae_repo_id`, `apply_b_dec_to_input`, and `corpus_source` (caching synthetic fallback corpora as real WikiText-2).
- **Impact:** Mid-write crashes corrupt `gemma2_2b_shared_prep.pt` permanently; concurrent 5-seed/10-seed runs race on `.pt`/`.pt.tmp`; Phase 3 reuses mismatched or synthetic moments silently.
- **Fix:** Use PID+UUID temp filenames + `os.replace`, add `sae_repo_id`/`apply_b_dec_to_input`/`corpus_source` to Phase 3 `cache_config` (refusing to cache synthetic fallbacks), and isolate caches per `output_dir` or under `outputs/shared/`.
- **Falsifies:** `torch.save` is atomic on Windows and 5-seed/10-seed YAMLs use distinct cache paths.

### [P2-8] Stale and unfingerprinted checkpoint / audit cache reuse across Phases 3, 3B, 5B, and 6 (`HIGH` | `BUG`)
- **Location:** `run_phase3b_deepity_cure.py:L2842-L2852,L3000-L3009`; `run_phase5b_tier2_and_horizon.py:L3220-L3235,L3423,L3598,L3678-L3687`; `run_phase3_sae_eot_ablation.py:L3244-L3253`; `run_phase6_track2b_dsl.py:L2123-L2141`
- **Evidence:** (1) Phase 3B final aggregation (`L3000-L3009`) loads every `ALL_ARMS` checkpoint on disk without `--arms` filtering or `_can_resume_p3b(cp, cfg_fp)`, and `L2842-L2852` reads `casc_cp` without checking its fingerprint (and ignores `casc_cp` if `--arms llm_mut_flat_efe` runs without `--resume`). (2) Phase 5B `ista_audits.json` (`L3220-L3235`) has no config/seed fingerprint, `L3423`/`L3598` leak unclosed file handles (`json.load(open(...))`) without fingerprint checks, and `L3678-L3687` loads all disk arms unfingerprinted. (3) Phase 3 `--aggregate-only` (`L3244-L3253`) skips `cfg_fp` checks. (4) Phase 6 (`L2123-L2141`) reads `casc_cp` for `matched_flat_gens` without fingerprint checks.
- **Impact:** Config edits or partial `--seeds`/`--arms` runs silently blend incompatible checkpoints or reuse stale `ista_audits.json`.
- **Fix:** Validate `config_fingerprint` on every checkpoint load (including `--aggregate-only` and `casc_cp` lookups), attach config+seeds fingerprints to `ista_audits.json`, and use `with open(...)` context managers.
- **Falsifies:** `_can_resume_*` is enforced at all aggregation/`casc_cp` sites and `ista_audits.json` verifies a seed+config fingerprint.

### [P2-9] `run_phase5b_tier2_and_horizon.py`: YAML `exp_a_arms`/`exp_b_arms` are read for pending checks but ignored during execution, and `apply_b_dec_to_input` is never asserted (`HIGH` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py:L1747-L1760, L3200-L3201, L3253, L3356-L3410, L3543-L3546, L3677`
- **Evidence:** `L3200-L3201` reads `exp_a_arms`/`exp_b_arms` from YAML for pending checks, yet Stage 1 (`L3356-L3410`), Stage 2 (`L3543-L3546`), and `L3677` hardcode all 4 arm names unconditionally. Also, unlike Phases 1-3B, Phase 5B never asserts `sae.apply_b_dec_to_input == bool(yaml_cfg["apply_b_dec_to_input"])` for any of its 3 SAEs.
- **Impact:** Customizing `exp_a_horizon.arms`/`exp_b_tier2.arms` mismatches skip vs run logic, and SAE `apply_b_dec_to_input` drift goes undetected.
- **Fix:** Gate each arm on membership in `exp_a_arms`/`exp_b_arms`, and assert `sae.apply_b_dec_to_input` against YAML for all three SAEs.
- **Falsifies:** Stage 1/2 branches on `exp_a_arms`/`exp_b_arms` and asserts `apply_b_dec_to_input`.

### [P2-10] `run_phase3_sae_eot_ablation.py`: `SharedCuratedTeacherCache._enc_cache` can poison `dark_matter` to `0.0`, and `atomic_write_json` writes invalid JSON on `NaN` (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py:L166-L171, L494-L578, L726, L944, L2155`
- **Evidence:** `_enc_cache` keys only on `(text, num_views)` and stores `dm_val = 0.0` when `compute_dark_matter=False` (`L944`), serving cached `0.0` to subsequent `compute_dark_matter=True` callers after LRU turnover. `atomic_write_json` (`L166-L171`) lacks `_sanitize_json` (`NaN -> None`, `allow_nan=False`), while `with_paired_t_ci` (`L2155`) emits `float("nan")` when `n < 2`.
- **Impact:** LRU cache turnover can suppress dark-matter naturalness penalties, and single-seed runs write invalid JSON `NaN` tokens.
- **Fix:** Store `dm: float | None` (cache miss when `dm is None and compute_dark_matter`), and add `_sanitize_json` + `allow_nan=False` to `atomic_write_json`.
- **Falsifies:** `_enc_cache` keys on `compute_dark_matter` and `atomic_write_json` sanitizes non-finite floats.

### [P2-11] `run_phase6_track2b_dsl.py`: Cross-family probe selection omits activation threshold, paired aggregation skips seed alignment, and report hardcodes `100%` / `5/5` (`MEDIUM` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py:L1204-L1207, L1386, L1402-L1406, L1818-L1819`
- **Evidence:** (1) `run_cross_family_transfer_audits` (`L1204-L1207`) selects top `top_k_ref` rows without requiring `col > 0.10` and `>= 4` active passages (unlike Phases 3B/5B), letting zero-activation texts into rare-feature DiffMean probes. (2) `aggregate_benchmark` (`L1386, L1402-L1406`) passes lists to `paired_seed_stats` without aligning/sorting by `r["seed"]`. (3) `write_phase6_report` (`L1818-L1819`) hardcodes `100% zero-crash execution` and `5/5 seeds exact match`.
- **Impact:** Noisy probes on rare concepts, silent seed misalignment on partial/unsorted runs, and inaccurate report text on failures or 10-seed runs.
- **Fix:** Filter `col > 0.10` with `>= 4` hits, align on sorted `common_seeds`, and compute actual crash-free rate and `n_match/n_seeds` in `L1818-L1819`.
- **Falsifies:** Phase 6 filters `col > 0.10`, aligns seeds, and formats `L1818-L1819` dynamically.

### [P2-12] `run_phase0_sanity.py`: Report hardcodes `0.0000` for Structured Concepts `R_nat` and `PASS` for standalone GS2 guards; hardcodes 12 threads and offline GPT-2 (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase0_sanity.py:L362, L788, L1081, L1217, L1233`
- **Evidence:** `L1217` prints literal `` `0.0000` `` for Structured Concepts `R_nat`; `L1233` prints literal `**PASS**` for Standalone Gemma Scope 2 checks without inspecting `gs2["all_checks_passed"]`; `L1081` hardcodes `torch.set_num_threads(12)`; `L362, L788` hardcode `local_files_only=True` for GPT-2.
- **Impact:** Degraded naturalness or failed GS2 checks still print `0.0000` / `**PASS**`, and cold caches fail on GPT-2.
- **Fix:** Format measured `r_nat` mean and `PASS`/`FAIL` dynamically, and expose `--num-threads` and `--local-files-only`.
- **Falsifies:** `L1217` and `L1233` read dynamic summary fields.

### [P2-13] `run_phase2_observer_ablation.py`: Hardcodes 6 BLAS threads before YAML load, hardcodes `DEFAULT_CONFIG_PATH` in `summary.json`, and crashes if `--regimes` omits primary arm (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py:L30-L32, L1459, L1486, L2008`
- **Evidence:** `L30-L32` overwrites `OMP/MKL/OPENBLAS_NUM_THREADS="6"` at import time; `L1459` records `DEFAULT_CONFIG_PATH` in `summary["artifacts"]["config_yaml"]` even on `--config ..._10seed.yaml`; `_evaluate_h1_verdict` (`L1486`) and `render_report` (`L2008`) unconditionally index `"full_frozen_batchbald"`.
- **Impact:** Wrong config provenance on 10-seed runs, ignored thread overrides, and `KeyError` on single-baseline `--regimes` runs.
- **Fix:** Defer thread setting to YAML load (`setdefault`), pass `cfg_path` to `aggregate_summary`, and guard when primary arm is absent.
- **Falsifies:** `aggregate_summary` accepts `cfg_path` and checks `if primary in runs_by_regime`.

### [P2-14] `run_phase3b_deepity_cure.py`: Report blanks `NO_EOT_ARM`'s cascading metrics, plotting maps omit it, BF16/FP32 concat mismatch in continual edit, and blind-import path bug (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py:L190-L202, L1306-L1312, L1595, L2299, L3135, L3174`
- **Evidence:** `L2299` sets `is_casc = (arm == "llm_mut_cascading_efe")`, omitting cascading arm `NO_EOT_ARM` (`"llm_mut_cascading_no_eot"`) and printing `0 / N/A / 0`; `ARM_SHORT_LABELS`/`ARM_COLORS` (`L190-L202`) omit `NO_EOT_ARM` despite `L3174` plotting it; `L1306` appends uncast `pooled_residual[i]` alongside `.float()` at `L1312`; `L1595` calls `paired_seed_stats` without checking non-empty `by_method_vals`; `L3135` looks for `blinded_key.json` only in default `out_dir / "blind_audit"`.
- **Impact:** Hides `NO_EOT_ARM` cascading telemetry, inconsistent plot styling, potential empty-list crash, and broken custom blind-audit import paths.
- **Fix:** Include `NO_EOT_ARM` in `is_casc`, `ARM_SHORT_LABELS`, and `ARM_COLORS`; cast `L1306` with `.float()`; guard empty `by_method_vals`; resolve `blinded_key.json` relative to ratings file or `--blind-key`.
- **Falsifies:** `NO_EOT_ARM` is flat rather than cascading or already present in `is_casc`/`ARM_COLORS`.

### [P2-15] `run_phase7_shared_bridge.py`: Report hardcodes 5-seed `phase3b` path and config filename, silent `check_zero_leaks`, CWD-relative `--config`, and `infx` ratio formatting (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py:L1174, L1296-L1300, L1384, L1547, L1564`
- **Evidence:** `L1174` hardcodes `outputs/paper2/phase3b_deepity_cure/runs/` instead of `cfg["teacher"]["phase3b_runs_dir"]`; `L1547` audits hardcoded `phase7_shared_bridge.yaml` (skipping `_10seed.yaml`); `L1564` prints but never raises on `check_zero_leaks` failure; `L1384` resolves relative `--config` against CWD instead of `REPO_ROOT`; `L1296-L1300` formats `f"{ratio:.2f}x"` without `math.isfinite` (printing `infx`) and omits direction labels.
- **Impact:** 10-seed reports cite wrong upstream corpus path, leak failures exit 0, non-root invocations fail, and zero denominators print `infx`.
- **Fix:** Interpolate `phase3b_runs_dir`, audit `cfg_path`, raise on failed leak check, resolve `--config` against `REPO_ROOT` fallback, and format non-finite ratios cleanly with direction tags.
- **Falsifies:** `L1174`/`L1547` read dynamic paths and `L1564` raises on failure.

### [P2-16] Unread YAML keys and mismatched `.get()` fallback defaults across Phases 1, 2, 3, 3B, 5B, 6, and 7 (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `tier1_gemma3_1b_track1.yaml:L16,L69` & `run_phase1_track1_ufr.py:L164-L183,L1809-L1824,L2006-L2017`; `phase2_observer_ablation.yaml:L26,L32,L42,L85`; `phase3_sae_eot_ablation.yaml:L26-L27`; `phase3b_deepity_cure.yaml:L28-L29` & `run_phase3b_deepity_cure.py:L1525`; `phase5b_tier2_and_horizon.yaml:L60,L126-L139`; `phase6_track2b_dsl.yaml:L95`; `run_phase7_shared_bridge.py:L206-L232,L274`
- **Evidence:** Unread YAML keys: Phase 1 `corpus.coord_dim`, `algo_companion.teacher_name` (and `algo_evo` hardcodes evolution params); Phase 2 `teacher.center_input_mean`, `teacher.eot_views`, `evolution.mode`, `substrate.lexicon_screen_disjoint`; Phases 3/3B `teacher.center_input_mean` and hardcoded `apply_b_dec_to_input is False`; Phase 5B `center_input_mean`, `d_sae`, `target_l0`; Phase 6 `audits.v_audit`. Mismatched `.get()` fallbacks: Phase 1 (`twin_steps`, `twin_lr`, `twin_max_restarts`, `twin_polish_steps`), Phase 3B (`lora_lr=2e-3` vs YAML `5e-4`), and Phase 7 (13 mismatched defaults including `lambda_conn`, `num_generations`, `boltzmann_beta`, `recruit_interval`, `lora_min_hidden_width`).
- **Impact:** Edits to unread YAML keys silently do nothing; imported/partial-config calls run with stale defaults.
- **Fix:** Wire live YAML keys (or delete dead metadata keys) and align all `.get()` fallbacks with canonical YAML values.
- **Falsifies:** Those YAML keys are read and propagated into runtime constructors/loops.

### [P2-17] Stale `"95% Bootstrap CI"` and hardcoded `5-Seed` / `2^5 = 32` statistical labels across Paper 2 reports (`MEDIUM` | `MATH-STATS`)
- **Location:** `run_phase1_track1_ufr.py:L1367,L1373-L1391,L1465,L1467`; `run_phase2_observer_ablation.py:L1927,L1982-L1984,L2013`; `run_phase3_sae_eot_ablation.py:L2749,L2754,L2819`; `run_phase3b_deepity_cure.py:L2285,L2319`; `run_phase5b_tier2_and_horizon.py:L2800-L2802,L2857`; `run_phase6_track2b_dsl.py:L1829,L1853-L1855`; `run_phase7_shared_bridge.py:L1289-L1291`
- **Evidence:** `paired_seed_stats` computes the paired Student-t 95% CI (`ufr_suite.py:L1190,L1254`), yet Phases 1, 2, 6, and 7 still label columns `"10,000-resample paired bootstrap 95% CIs"` / `"95% Bootstrap CI"`. All seven report writers hardcode `"5-Seed"`, `"2^5 = 32"`, or `"k/5"` (and Phase 3 `L2749` hardcodes `"252,000 evolved evals"`). Phase 1 Table 1 also prints unfiltered seed means next to parity-filtered H4 verdicts without annotating the difference.
- **Impact:** Generated reports misstate both the CI method and sample size on 10-seed reruns.
- **Fix:** Update CI headers to `"95% Paired t CI"`, interpolate `len(seeds)` / `2**n` / actual evals dynamically, and annotate Phase 1 Table 1 parity filtering.
- **Falsifies:** `paired_seed_stats` still computes bootstrap CIs or report templates already interpolate `n_seeds`.

### [P2-18] Path-resolution and `to_repo_rel_posix` inconsistency: Phase 6 YAMLs omit `llm_efe_picbreeder/` prefix, and `--out-dir` outside `REPO_ROOT` crashes Phases 1/6/7 or trips leak guards in Phases 3/3B/5B (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `phase6_track2b_dsl{,_10seed}.yaml:L6-L9`, `run_phase6_track2b_dsl.py:L137-L138,L2007,L2009,L2027`; `run_phase1_track1_ufr.py:L114-L115`; `run_phase7_shared_bridge.py:L108-L109`; `run_phase3_sae_eot_ablation.py:L153-L163`; `run_phase3b_deepity_cure.py:L210-L216`; `run_phase5b_tier2_and_horizon.py:L186-L192`
- **Evidence:** Phase 6 YAMLs omit `llm_efe_picbreeder/` and resolve via `PKG_ROOT` (all 12 other Paper 2 YAMLs resolve via `REPO_ROOT`). Phases 1/6/7 call `.relative_to(REPO_ROOT)` with no `try/except ValueError` (crashing on out-of-repo `--out-dir`), while Phases 3/3B/5B fall back to full absolute paths that immediately fail `check_zero_leaks`. `run_phase6:L2007` also calls `torch.set_num_interop_threads` without `try/except RuntimeError`.
- **Impact:** Non-uniform YAML path convention and guaranteed crashes when pointing `--out-dir` to `tmp_path` or scratch directories.
- **Fix:** Standardize Phase 6 YAMLs to `llm_efe_picbreeder/outputs/...` with compatibility fallback; redact external paths as `<external>/<name>` in `to_repo_rel_posix`; wrap `set_num_interop_threads` in `try/except RuntimeError`.
- **Falsifies:** All Paper 2 YAMLs share one root convention and handle external `--out-dir` without crashing or leaking user paths.

### [P2-19] `run_phase3_sae_eot_ablation.py`: `blind_gate_pass` hardcodes `>= 16` instead of YAML `blind_audit_top_k`; dead `SEED42_BLIND_AUDIT_FINDINGS` & unused override param (`MEDIUM` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py:L2489-L2586, L2657, L2729`
- **Evidence:** `L2657` hardcodes `n_audited >= 16` instead of reading `cfg["audit"]["blind_audit_top_k"]`. `L2489-L2586` retains ~100 lines of unused `SEED42_BLIND_AUDIT_FINDINGS`, and `write_report` (`L2729`) takes an unused `blind_audit_override` argument.
- **Impact:** Setting `blind_audit_top_k < 16` causes `blind_gate_pass` to fail permanently; dead hardcoded audit data risks accidental reuse.
- **Fix:** Pass `int(cfg["audit"]["blind_audit_top_k"])` into `blind_gate_pass` and remove dead constant and unused parameter.
- **Falsifies:** `L2657` reads `blind_audit_top_k` from `cfg` and `SEED42_BLIND_AUDIT_FINDINGS` is referenced.

### [P2-20] `run_wave_c_p2_p3_reverify.py`: Non-atomic `save_json`, permanent in-process monkeypatching of imported modules, and hardcoded 5-seed paths (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_wave_c_p2_p3_reverify.py:L53, L67-L71, L256-L315`
- **Evidence:** `save_json` (`L67-L71`) writes directly with `path.write_text(...)`; `run_ls01` (`L256-L315`) monkeypatches `ufr_suite` and `p1` module attributes without `try/finally` restoration; `SEEDS` and all paths are hardcoded to 5-seed runs.
- **Impact:** Interrupted writes corrupt JSONs; `--all` leaks monkeypatches into later stages.
- **Fix:** Use atomic temp-file + `os.replace` in `save_json`, restore monkeypatches in `try/finally`, and parameterize `--seeds`/`--out-dir`.
- **Falsifies:** `save_json` is atomic and `run_ls01` restores patched attributes in `finally`.

### [P2-21] Redundant CPU compute: `run_phase3b` evaluates 2 EoT views for `NO_EOT_ARM` (`V=1`), `run_phase3` runs `compute_diversity_suite` twice, and `run_phase5b` reloads `prep_pt` right after saving (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `run_phase3b_deepity_cure.py:L432-L450`; `run_phase3_sae_eot_ablation.py:L726,L1560-L1577`; `run_phase5b_tier2_and_horizon.py:L1774-L1775`
- **Evidence:** Phase 3B encodes both `vb0` and `vb1` even when `num_views == 1` (`NO_EOT_ARM`); Phase 3 calls `compute_diversity_suite` twice solely for RBF Vendi score and computes full-dictionary `dark_matter` for `pure_epistemic`; Phase 5B calls `torch.save(saved, prep_pt)` and immediately calls itself recursively to reload from disk.
- **Impact:** 2x CPU transformer inference time on `NO_EOT_ARM`, wasted audit/dark-matter compute in Phase 3, and double I/O + peak RAM in Phase 5B.
- **Fix:** Skip `vb1` when `num_views < 2`; call `vendi_score(..., kernel="rbf")` directly in Phase 3; return in-memory objects directly in `load_or_build_gemma2_2b_prep`.
- **Falsifies:** `NO_EOT_ARM` skips `vb1` and Phase 3 calls `vendi_score` directly.

### [P2-22] `run_phase1_track1_ufr.py`: Per-output-dir `cache/` forces 10-seed runs to re-extract identical 4,096-doc corpora (`LOW` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase1_track1_ufr.py:L1871`
- **Evidence:** `cache_dir = out_dir / "cache"` isolates `phase1_track1_10seed` from `phase1_track1`, even though corpus extraction depends only on `corpus.seed`, `n_docs`, and model/SAE (not `evolution.seeds`).
- **Impact:** Re-runs full 4,096-doc Gemma-3-1B and Gemma-2-2B extractions on every 10-seed or alternate `--out-dir` run.
- **Fix:** Add optional `corpus.cache_dir` defaulting to `llm_efe_picbreeder/outputs/shared/phase1_track1_cache` guarded by the existing SHA-256 metadata check (`L1827`).
- **Falsifies:** `run_phase1_track1_ufr.py` probes a shared cache before re-extracting.

### [P2-23] `phase5b_tier2_and_horizon{,_10seed}.yaml`: Header comments contradict actual evaluation budgets (`LOW` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/configs/phase5b_tier2_and_horizon.yaml:L7-L8, L16`; `llm_efe_picbreeder/configs/phase5b_tier2_and_horizon_10seed.yaml:L7-L8, L18`
- **Evidence:** Comments claim Exp A is `90x24 + 6x10x24` and Exp B is `1,200 evals`, whereas actual YAML keys configure Exp A as `64x36 + 6x9x24 = 3,600` and Exp B as `24x24 + 4x8x12 = 960`.
- **Impact:** Misleads reviewers/operators inspecting YAML configs about actual eval schedules.
- **Fix:** Update header comments in both YAMLs to `64x36 + 6x9x24 = 3,600` and `24x24 + 4x8x12 = 960`.
- **Falsifies:** Runtime code overrides YAML budgets with `90x24` or `1,200`.

### [P2-24] Hardcoded optimizer learning rates in Phase 1 and Phase 7 report/figure strings (`LOW` | `CONFIG-WIRING`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase1_track1_ufr.py:L1400`, `llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py:L1067-L1068`
- **Evidence:** Phase 1 report prose hardcodes `Adam lr=5e-3` vs `Vanilla SGD lr=8e-2`, and Phase 7 figure legends hardcode LRs instead of formatting configured `forgetting_lr_adam` / `forgetting_lr_sgd`.
- **Impact:** Stale LR labels whenever YAML learning rates change.
- **Fix:** Interpolate configured `lr_adam` and `lr_sgd` from `summary` / `cfg`.
- **Falsifies:** Both lines dynamically format `cfg["audit"]["forgetting_lr_*"]`.

### [P2-25] Cross-script duplication of ~12 shared utilities caused divergent bugfixes across Phases 0-7 (`LOW` | `IMPROVEMENT`)
- **Location:** `llm_efe_picbreeder/scripts/run_phase{0,2,3,3b,5b,6,7}_*.py`
- **Evidence:** ~12 substantial helpers (`load_reference_corpus`, `load_phase0_whitening_and_bank`, `smoothllm_*_perturb`, `Shared*TeacherCache`, `UniformPhase*Auditor`, `check_zero_leaks`, `to_repo_rel_posix`, `atomic_write_json`, `paired_t_ci95`, `_encode_generic_hf_residuals`, `build_concept_dag_hooks`) are copy-pasted across Paper 2 scripts, directly driving `[P2-6]`, `[P2-10]`, `[P2-11]`, and `[P2-18]`.
- **Impact:** Recurring regressions when a fix lands in one script and misses sibling copies.
- **Fix:** Extract shared I/O, JSON sanitization, path redaction, corpus loading, cross-family auditing, and `UnifiedBatchLLMMutator` into `llm_efe_picbreeder/src/llm_efe_picbreeder/utils/`.
- **Falsifies:** Scripts already import these helpers from a shared library module.

## Section H: Paper 3 Adapter Grafting (`p3-grafting`)

**Scope:** All 21 owned Paper 3 files: `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/` (all 10 modules), `llm_efe_picbreeder/scripts/run_p3_{phase0_sanity,suite_a_gemma2,suite_a_gemma3,suite_b_gemma2,suite_b_gemma3}.py`, Paper 3 and shared sections of `run_r2_verify_p3_p4.py`, and all 5 `p3_*.yaml` configs.
**Unique Counts:** 34 findings (6 CRITICAL, 14 HIGH, 11 MEDIUM, 3 LOW | 18 BUG, 8 MATH-STATS, 4 CONFIG-WIRING, 2 OPTIMIZATION, 2 IMPROVEMENT). Absorbs exact duplicates `[P4-3]` (into `[P3-5]`) and `[P4-2]` (into `[P3-6]`) from Section I.

### [P3-1] Gemma-2 Suite B ignores YAML `experiment.seeds` (breaking 10-seed preset) and hashes full raw YAML in per-seed fingerprints (`CRITICAL` | `CONFIG-WIRING` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L421, L4642, L4714, L4768-L4770`; `llm_efe_picbreeder/configs/p3_gemma2_2b_full_10seed.yaml:L11-L12`; `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L4078, L4115-L4116`
- **Evidence:** `run_p3_suite_b_gemma2.py:L4642` sets `--seeds` `default=list(DEFAULT_SEEDS)` (`[42, 137, 256, 512, 1024]`) instead of `None`, and `L4714-L4770` reads only `exp.get("num_threads", 6)` without ever reading `exp.get("seeds")` (unlike Gemma-3 `L4078, L4115-L4116`). Additionally, `compute_run_fingerprint` (`L421`) hashes the full raw YAML dict (`"config": cfg or {}`), including `experiment.name` and `experiment.seeds`.
- **Impact:** Running `run_p3_suite_b_gemma2.py --config ...p3_gemma2_2b_full_10seed.yaml` silently runs only 5 seeds; once fixed, `--resume` on the 10-seed YAML still rejects all 5 completed seeds (`fingerprint mismatch in: config[experiment]`) and recomputes them from scratch.
- **Fix:** Default `--seeds` to `None`, load `exp.get("seeds", DEFAULT_SEEDS)` when `None`, and strip run-level metadata (`experiment.name`, `experiment.seeds`, `experiment.output_dir`) from `compute_run_fingerprint` (matching Gemma-3).
- **Falsifies:** `parse_args()` with `--config p3_gemma2_2b_full_10seed.yaml` returns 10 seeds and `compute_run_fingerprint("b2", 42, ...)` returns the same SHA-256 across 5-seed and 10-seed YAMLs.

### [P3-2] Gemma-3 Suite B mixes FP32-head arm logits against BF16-head cached `base_logits` in Integrity-32, Suite B1 `untouched_kl_vs_base`, and row-anomaly guards (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L654, L726-L728, L760-L777, L1194-L1207, L1267-L1279, L1310-L1346, L1987-L1993, L2076-L2078, L4099, L4321, L4373, L4417`; `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/tail_runner.py:L673-L756`
- **Evidence:** Under default `eval_fp32_lm_head=True` (`L4099`), `splits` are cached once with BF16 head (`fp32_head=False`; `CachedTailRunner.cache_prefix` lacks a `fp32_head` parameter). Three paths compare FP32-head outputs against BF16-head references: (1) `base_integrity` (`L760-L777, L4321`) scores BF16 `base_logits` while `eval_integrity_probe` (`L1310-L1346`) scores arms with FP32 `safe_eval.forward_tail_safe`; (2) Suite B1 `L1987-L1993, L2076-L2078` pass BF16 `b1_untouched` `base_logits` into `compute_kl_divergence` against FP32 logits; (3) `_eval_continuation_split_once` (`L1203`), `_eval_wiki_off_topic_once` (`L1276`), and `eval_integrity_probe` (`L1315, L1325`) pass BF16 `base_logits` into `forward_tail_safe(..., base_logits=...)` despite computing FP32 `sub_base`/`base_w`.
- **Impact:** If even 1 of 32 integrity pairs flips between BF16 and FP32 `lm_head` on the base model, every arm (including `no_adapter` and 100%-dormant grafts) gets `delta_vs_base = -0.03125`, failing registered P3-H5 gate `zero_integrity_drop_all_steps` (`>= -1e-6`). B1 `untouched_kl_vs_base` gets a spurious ~`1e-4` to `1e-3` floor instead of `0.0`, and row-anomaly checks compare mismatched precisions.
- **Fix:** Add `fp32_head: bool = False` to `CachedTailRunner.cache_prefix` / `cache_prefix_texts` and cache all Gemma-3 eval/integrity base logits with `fp32_head=bool(args.eval_fp32_lm_head)` (or route all three paths through `safe_eval.base_logits_for(...)`).
- **Falsifies:** Evaluating `FrozenBaseAdapter` (`no_adapter`) with `eval_fp32_lm_head=True` yields exact `0.0` for `untouched_kl_vs_base` and `integrity_delta_vs_base == 0.0`, and `forward_tail_safe` receives FP32 reference logits.

### [P3-3] Gemma-3 Suite B Markdown report hardcodes stale 5-seed `NO-GO (REFUTED)` synthesis numbers verbatim (plus stale hardcoded literals & mislabeled Bootstrap CI in Gemma-2) (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L3558, L3624, L3657, L3662, L3808-L3813, L3854, L3902, L3989-L3994`; `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L528-L547, L4436, L4476, L4552-L4554, L5408-L5409`
- **Evidence:** `run_p3_suite_b_gemma3.py:L3989-L3994` writes two full synthesis sections as static non-f-strings containing historical pre-unification 5-seed results (`max|Δ| <= 1.79e-07`, `97.1% ± 6.4%`, `95.2% ± 7.1%`, `69.0x`, `0.00804 vs 0.00230`, `51`-param graft, `1,390x-1,683x`, `0.594`, `CurTop1 = 0.253-0.261`, `48.0%` of LoReFT-r4 `0.530`, `31.5%` of O-LoRA `0.808`, `NO-GO (REFUTED)`), while `L3558..L3902` hardcode `n=5`, `5/5`, and `2^5`. `run_p3_suite_b_gemma2.py` hardcodes `rho_cal=0.0650, mu_D=0.1595` (`L4436, L5408-L5409`), `rho=0.10` and unclamped margin formula (`L4476`), and `n = 5` + `"10k Bootstrap 95% CI"` / `"95% Bootstrap CI"` (`L4552-L4554`) despite `rich_paired_stats` (`L528-L547`) computing a paired Student-t CI via `efe_picbreeder.stats.paired_comparison`.
- **Impact:** Every new Gemma-3 Suite B run (including unified dormancy or 10-seed reruns) prints fabricated pre-unification numbers and a hardcoded `NO-GO (REFUTED)` narrative contradicting its own tables; Gemma-2 mislabels its inferential CI method and `n` on 10-seed runs.
- **Fix:** Replace `L3989-L3994` with dynamically formatted prose from `summary`, interpolate `n_seeds` across all titles/headers, read `rho_cal`/`mu_D`/`rho_cap` dynamically in Gemma-2, fix `L4476`'s clamped margin formula, and rename Gemma-2's CI label to `"95% Paired-t CI"`.
- **Falsifies:** No static numeric result literal remains in `write_markdown_report` or figure titles in either script.

### [P3-4] `p3_suite_a_protocol.py` (and `run_r2_verify_p3_p4.py`) crash during aggregation/scoring on `_json_safe` `None` round-trip (`TypeError`), dropped `numeric_keys`, and non-finite plot limits (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L201-L205, L3464-L3465, L3508, L3543-L3544, L3632-L3647, L3721-L3722, L4226, L4534, L4552, L4561-L4576, L4588-L4590`; `llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py:L1834-L1835`
- **Evidence:** Sibling of PR #26. `_atomic_write_json` (`L4534`) sanitizes non-finite floats via `_json_safe` (`L201-L205`) to JSON `null` (`None` on reload at `L4552`, expected on diverged `unconstrained_soft_prompt` seeds). Then: (a) `numeric_keys` (`L4561-L4565`) checks only `seed_runs[0]["arms"]["ufr_efe_graft"]`, dropping any key whose seed-0 value is `None` (`KeyError` downstream); (b) `L4569, L3465, L3508, L3543-L3544, L3721-L3722, L4226, L4588-L4590` (and `run_r2_verify_p3_p4.py:L1834-L1835`) call unchecked `float(...)`, raising `TypeError: float() argument must be a string or a real number, not 'NoneType'`; and (c) `L4573` invokes `make_suite_a_figure` before writing `summary.json`/`summary.csv`/`report.md`, passing raw `min`/`max` directly to `ax.set_xlim`/`ax.set_ylim` (`L3644-L3647`, Matplotlib `ValueError` on `NaN`/`Inf`).
- **Impact:** Any single diverged baseline seed crashes Suite A aggregation before any summary or report is saved.
- **Fix:** Map `None` to `math.nan` via `_as_float(v)` at all JSON-reloaded comprehensions, take `numeric_keys` across the union of seeds/arms, filter non-finite points before computing axis limits, and write `summary.json`/`summary.csv`/`report.md` before plotting (with plotting guarded in `try/except`).
- **Falsifies:** Reloading a `seed_*.json` where `unconstrained_soft_prompt` has `null` lift/KL completes aggregation, writes all reports, and flags `soft_prompt_diverged = True`.

### [P3-5] `run_r2_verify_p3_p4.py` `aggregate_all()` crashes unconditionally with `KeyError: 'mean_diff'` on Block B paired tests (`CRITICAL` | `BUG` | spot-checked; consolidates duplicate `[P4-3]`)
- **Location:** `llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py:L1833-L1837, L1994-L2000`; `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:L1073-L1113`
- **Evidence:** Sibling of PR #26. `L1836` sets `paired[pname] = full_paired_comparison(va, vb, n_resamples=10000, seed=42)`, which returns nested sub-dicts (`summary_a`, `summary_b`, `sign_flip`, `wilcoxon`, `ci95_paired_t`, `bootstrap_95ci`). `L1995-L2000` directly indexes six nonexistent flat keys: `pt['mean_diff']`, `pt['sd_diff_ddof1']`, `pt['sign_flip_p']`, `pt['wilcoxon_p']`, `pt['ci_95_low']`, and `pt['ci_95_high']` (and `L1994` mislabels the CI header as `10k Bootstrap CI` despite paired Student-t CI preference).
- **Impact:** Every execution of `run_r2_verify_p3_p4.py` with `--block b`, `--block all`, or `--block aggregate` crashes unconditionally with `KeyError: 'mean_diff'` before writing `R2_VERIFY_P3_P4_REPORT.md` or running `check_hygiene()`.
- **Fix:** Index `pt['sign_flip']['diff_mean']`, `pt['sign_flip']['diff_sd_ddof1']`, `pt['sign_flip']['p_two_sided']`, `pt['wilcoxon']['p_two_sided']`, `pt['ci95_paired_t']['ci_low']`, and `pt['ci95_paired_t']['ci_high']` via `_fmt(...)`, and update `L1994` to `"Paired Student-t 95% CI"`.
- **Falsifies:** Running `aggregate_all()` on Block B JSON payloads produces `R2_VERIFY_P3_P4_REPORT.md` without raising `KeyError`.

### [P3-6] `run_r2_verify_p3_p4.py` missed PR #29 output reorganization across all 7 hardcoded paths (`FileNotFoundError` on startup) (`CRITICAL` | `CONFIG-WIRING` | spot-checked; consolidates duplicate `[P4-2]`)
- **Location:** `llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py:L21, L144, L157-L159, L174-L176, L316, L617, L1308, L1364`
- **Evidence:** `git show cfedb32 --stat` confirms PR #29 never updated `run_r2_verify_p3_p4.py`. All 7 hardcoded paths remain pre-PR #29 flat paths: `OUT_DIR = PKG_ROOT / "outputs" / "r2_verify_p3_p4"` (`L144`, docstring `L21`, outside `.gitignore`'s `outputs/*/*/` depth rule), `p4_runs_dir` (`outputs/p4_gemma{3_1b,2_2b}/runs`, `L157, L174`), `p3_phase0` (`outputs/p3_phase0_sanity/{gemma3_1b,gemma2_2b}_artifacts.pt`, `L158, L175`), and `p3_suite_a_ckpts` (`outputs/p3_suite_a_gemma{3_1b,2_2b}/checkpoints`, `L159, L176`).
- **Impact:** Immediate `FileNotFoundError` on `--block a`, `--block b`, or `--block all` against PR #29-organized outputs, and outputs write to an un-ignored flat directory.
- **Fix:** Move `OUT_DIR` (and `L21`) to `PKG_ROOT / "outputs" / "shared" / "r2_verify_p3_p4"`, update `p4_runs_dir` to `outputs/paper4/...`, and update `p3_phase0`/`p3_suite_a_ckpts` to `outputs/paper3/...` (or derive from each model's `p4_*.yaml`).
- **Falsifies:** All 7 paths resolve against PR #29's `outputs/{paper3,paper4,shared}/` layout without `FileNotFoundError` (or legacy symlinks are maintained).

### [P3-7] `stage2_controls.py` `pareto_frontier` collapses flat/zero-KL sweeps to a single point, breaking `matched_lift_targets` and `interpolate_at_lift` across Suite A and Suite B (`HIGH` | `MATH-STATS` | spot-checked; sibling copy of `[L2]`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/stage2_controls.py:L152-L212, L230-L257` (invoked by `p3_suite_a_protocol.py:L3284,L3733,L4474-L4484`, `p3_suite_b_protocol.py:L966,L1137-L1138`, `run_p3_suite_b_gemma2.py:L3542`, `run_p3_suite_b_gemma3.py:L3151`)
- **Evidence:** `pareto_frontier` (`L160-L167`) sorts descending by lift and retains a point only under strict `if mf < best_metric:`. When UFR achieves Theorem 1 `collateral_kl == 0.0` at every `rho_mult` in `--pareto-sweep`, every lower-lift point fails `0.0 < 0.0` and is discarded, collapsing the frontier to `[(l_max, 0.0)]`. `interpolate_at_lift` (`L179`) returns `NaN` for all `target_lift < l_max`, and across seeds with distinct `l_max` values `matched_lift_targets` (`L206-L208`) computes `lo > hi` and returns `[]`. (Distinct file from sibling `[L2]` in `diagnostics/stage2_controls.py`.)
- **Impact:** `compare_at_matched_lift(ufr, baseline, metric="collateral_kl")` returns `targets: []` precisely when UFR achieves exact zero-KL dormancy, and `interpolate_at_lift` emits spurious `NaN`s inside swept lift ranges.
- **Fix:** Retain the lowest-lift swept endpoint on flat plateaus (or evaluate the monotone lower envelope `min_{l' >= t} m(l')` across `[min_swept_lift, max_swept_lift]`).
- **Falsifies:** Sweeps `[(0.1, 0.0), (0.3, 0.0)]` and `[(0.1, 0.0), (0.25, 0.0)]` return `interpolate_at_lift(..., 0.2) == 0.0` and non-empty `matched_lift_targets` over `[0.1, 0.25]`.

### [P3-8] P3-H5 `_matched_dominance` combines two independent 1D Pareto frontiers into a chimeric non-existent operating point, and `loreft_r1` is omitted from the default B2 Pareto sweep (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_b_protocol.py:L1099, L1117-L1149, L1303-L1315`; `run_p3_suite_b_gemma2.py:L3508, L3534-L3546`; `run_p3_suite_b_gemma3.py:L3117, L3143-L3155`
- **Evidence:** `_matched_dominance` (`L1137-L1143`) independently calls `interpolate_at_lift(pts, sp_lift, metric="neg_bwt_top1")` and `interpolate_at_lift(pts, sp_lift, metric="collateral_kl")` and checks `c_bwt >= sp_bwt and c_kl <= sp_kl`, allowing `c_bwt` and `c_kl` to come from two incompatible `(steps_mult, lr_mult)` settings. Meanwhile `H5_KILL_DOMINATORS` includes `"loreft_r1"` (`L1099`) yet `B2_SWEEP_BASELINES_DEFAULT` in both scripts omits `"loreft_r1"`, and single-point `_b2_pareto_records(..., "main", 1.0)` mislabels unswept arms as `mode="matched_current_task_lift"`.
- **Impact:** Registered P3-H5 kill rule `loreft_or_olora_dominates_ge_kill_bar` can fire against a chimeric `(bwt, kl)` pair unachievable by any single operating point.
- **Fix:** Test joint dominance per feasible point (or per 1D sweep knob without mixing knobs), add `"loreft_r1"` to `B2_SWEEP_BASELINES_DEFAULT`, and require `len(pts) >= 2` to mark an arm as swept.
- **Falsifies:** Given `A=(0.20, bwt=-0.01, kl=0.50)` and `B=(0.20, bwt=-0.30, kl=0.001)` vs Sparse-DAG `(0.20, -0.02, 0.01)`, `_matched_dominance` returns `dominated=False`.

### [P3-9] `p3_suite_a_protocol.py` `--resume-allow-commit-mismatch` unconditionally rejects every normal-run seed (plus unguarded `torch.load` & missing Phase 0 file hash) (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L539-L563, L4281-L4314, L4638`
- **Evidence:** Normal runs hash `{"hyperparams": fp_hyper, "git_commit": "<sha>"}` (`L542-L544, L4293`). `--resume-allow-commit-mismatch` sets `include_commit=False`, hashing `"git_commit": None` (a different SHA-256 even on the identical commit), and `fingerprint_matches` (`L556`) plus `L4638` compare only `stored["sha256"] == current["sha256"]`. Also `L4309` calls `torch.load(cp)` outside `try/except`, and `fp_hyper` (`L4281-L4292`) omits the SHA-256 of the Phase 0 `.pt` file.
- **Impact:** `--resume-allow-commit-mismatch` rejects every normal seed and poisons `seed_fingerprints_all_match_current`; truncated `.pt` checkpoints crash `--resume`; rebuilt Phase 0 artifacts silently mix across seeds.
- **Fix:** Store `hyperparams_sha256` alongside `sha256` (comparing `hyperparams_sha256` when `not commit_in_hash`), wrap `torch.load(cp)` in `try/except`, and hash `spec.phase0_artifact_path` into `fp_hyper`.
- **Falsifies:** Normal-run seeds resume cleanly under `--resume-allow-commit-mismatch` on another commit with matching hyperparameters.

### [P3-10] `p3_suite_a_protocol.py` `u_mod_eval` slices right-padded `<pad>` tokens (`[:, -4:, :]`) for P3-H3 modularity, drops 100% of `off_test_wiki` via `[:256]`, and evaluates asymmetric row counts (320 vs 256) (`HIGH` | `BUG` | spot-checked; call-chain link to `[U2]`)
- **Location:** `grafting/p3_suite_a_protocol.py:L2421-L2427, L2441, L2456, L2665`; `grafting/tail_runner.py:L462-L472`; `grafting/benchmark_suites.py:L866, L872`; `track3_shared_bridge/shared_concept_router.py:L1943, L2059`
- **Evidence:** `tail_runner.py:L464-L471` right-pads every batch, so `u_mod_eval` (`L2421-L2427`) slicing `[:, -4:, :]` extracts `<pad>` coordinates for prompts shorter than batch max (unlike `L2005-L2007`, which slices `[max(1, L-4):L]` via `seq_lengths`). `test_std` yields `64 * 4 = 256` rows placed ahead of `64` `off_test_wiki` rows (`320` total), and both `compute_functional_jacobian_modularity(..., max_samples=256)` (`[U2]`) and `_analyze_dense_mlp_router` (`coords[:256]`, `L2665`) slice `[:256]` unshuffled, dropping 100% of `off_test_wiki`, while DAG novel-map dedup uses 320 rows vs DenseMLP's 256.
- **Impact:** P3-H3 `Q_func_norm` (`L3547-L3548`) evaluates largely on `<pad>` tokens with zero off-topic coverage, and `num_novel_maps` compares 320 vs 256 rows across arm classes.
- **Fix:** Gather the last 4 valid non-pad tokens per prompt via `seq_lengths`, build a balanced on-topic + off-topic matrix, and pass identical row counts (`max_samples=len(u_mod_eval)`) to both DAG and DenseMLP analyzers.
- **Falsifies:** Every row in `u_mod_eval` comes from `content_mask == True`, `off_test_wiki` enters Jacobian modularity, and both analyzers consume equal `N`.

### [P3-11] `p3_suite_a_protocol.py` `score_p3_h2` blocks `GO` when UFR beats static baselines' max achievable lift, omits `(0, 0)` anchor, and lacks a `ufr_lift > 0` guard (`HIGH` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L2602-L2626, L3281-L3346, L3503-L3523`
- **Evidence:** `run_static_strength_sweep` (`L2602-L2626`) omits `(m=0.0, lift=0.0, collateral_kl=0.0)`. `matched_lift_kl` (`L3284`) returns `NaN` when `ufr_lift > front[-1][0]` or `ufr_lift < front[0][0]`, and `score_p3_h2` (`L3328`) requires `len(defined) == n` for `go_ratio[arm]`. Additionally, `score_p3_h2` never checks `ufr_lift[i] > 0`, letting a `ufr_lift <= 0` seed with `ufr_kl == 0` count as a `>= 10x` win if static spans non-positive lifts.
- **Impact:** Falsely downgrades a dominant UFR run from `GO` to `PARTIAL`/`NO-GO` when UFR exceeds static baselines' max lift, leaves small positive lifts undefined, and fails to reject non-positive UFR lifts.
- **Fix:** Prepend `(0.0, 0.0, 0.0)` to `run_static_strength_sweep`, use static KL at `front[-1][0]` as a conservative lower bound when `ufr_lift > front[-1][0] > 0` (logging `ufr_exceeds_static_max_lift_seeds`), and require `ufr_lift[i] > 0`.
- **Falsifies:** A UFR run exceeding static max lift at `0.0` KL passes `P3-H2 GO`, while `ufr_lift <= 0` cannot pass.

### [P3-12] `p3_suite_a_protocol.py` `no_eot_v1` ablation confounds EoT (`V=2` vs `V=1`) with dropping `off_dorm` (4x fewer off-topic samples), halving on-topic data/templates, and scoring gap solely on `evo0` (`HIGH` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L1294-L1297, L1501, L2292, L2307, L3540-L3541`
- **Evidence:** `run_graft_evolution_arm` (`L1294-L1297`) gives `no_eot_v1` `[evo0]`, `[off_evo0]`, and `extra_off_for_inner = None`, simultaneously removing all 32 `off_dorm` passages (16 vs 64 off-topic prompts), removing `evo1` (half the on-topic prompts and an entire syntax family), halving live prompts/gen (`L1501`), and scoring P3-H3's `paraphrase_gap_evo0_vs_para` (`L3540-L3541`) solely on `evo0` (100% of `no_eot_v1`'s training set vs 50% of `ufr_efe_graft`'s).
- **Impact:** Confounds causal attribution of P3-H3's `cuts_para_gap_2x_vs_noeot_all_seeds` to Split-Prompt EoT variance rather than sample size, template diversity, or 4x dormancy data.
- **Fix:** Pass `extra_off_for_inner = off_dorm` to `no_eot_v1` identically, and add a data-matched `mean_v2_no_eot` ablation trained on pooled `[evo0, evo1]` with `kappa_amb = 0` (computing train-to-paraphrase gap over each arm's full training split).
- **Falsifies:** `no_eot_v1` and `ufr_efe_graft` receive identical dormancy data and matched on-topic budgets, differing only in the EoT operator.

### [P3-13] Falsy-zero bug (`best_val_score or -math.inf`) corrupts Suite B2 LR-grid selection whenever a candidate achieves `0.0` validation lift (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L2707`; `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L2351` (interacting with `p3_suite_b_protocol.py:L805, L816`)
- **Evidence:** Both scripts execute `float(info_c[...].get("best_val_score") or -math.inf)`, where `0.0 or -math.inf` evaluates to `-math.inf`, causing `run_lr_grid` to rank a `0.0`-lift candidate strictly below any negative finite lift (e.g., `-0.02`) and log `"val_score": None`.
- **Impact:** Under default `b2_lr_grid=True`, any dormant or step-0 identity candidate achieving `0.0` val lift is rejected in favor of a negative-lift candidate across all 6 `B2_LR_GRID_ARMS`.
- **Fix:** Replace `raw or -math.inf` with `float(raw) if raw is not None else -math.inf` in both scripts.
- **Falsifies:** Passing `best_val_score = 0.0` and `-0.05` into `run_lr_grid` selects `0.0` and logs `"val_score": 0.0`.

### [P3-14] Gemma-2 Suite B validation early stopping & default LR-grid compare unguarded BF16 logits against FP32 `val` `base_logits` (and off-topic KL training skips softcap guard) (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L929-L940, L986-L990, L1775-L1778, L1808-L1809, L1886-L1887, L1916-L1917, L2676-L2691, L5095, L5115`
- **Evidence:** `packs[f"t{i}_val"]` (`L5115`) and `_build_off_pack` (`L986-L990`) compute `base_logits`/`base_log_probs` via FP32 `safe_forward_tail`, yet `_s2_stopper._fn` (`L2678`), `_grid_stopper._fn` (`L2690`), and `ValEarlyStopper._val_logits` (`L1776, L1887`) call raw BF16 `runner.forward_tail(...)` with no `fp32_head` and no Windows oneDNN glitch guard. Lines `L1808-L1809` and `L1916-L1917` also skip `_bad_train_logits_reason` on `out_off.logits` and compute KL against FP32 `o_sub.base_log_probs`.
- **Impact:** Every Gemma-2 LR-grid / early-stop decision compares BF16 logits against FP32 reference logits (spurious lift bias at zero edit, vulnerable to transient BF16 glitches locking in a bad checkpoint), and softcap-violating off-topic glitches backpropagate unskipped.
- **Fix:** Route all validation forwards through `safe_forward_tail` matching `fp32_head`, and check `_bad_train_logits_reason(out_off.logits, runner)` before `loss_kl` in `train_loreft_task` and `train_tail_lora_task`.
- **Falsifies:** An identity adapter yields `0.0` lift in `_grid_stopper._fn()`, and `out_off.logits > 30.5` increments `skipped_steps` with `"softcap_exceeded"`.

### [P3-15] `RandomSparseMaskControl` $T_0$ distillation silently drops 100% of `off_dorm` tokens in Gemma-3 and 100% of skills `S5..S8` in Gemma-2 (`HIGH` | `MATH-STATS` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L1823-L1829, L2187-L2193`; `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L4943-L4945, L5133-L5135`
- **Evidence:** `t0_evo` / `a_train` concatenates `S1..S8` sequentially (~2,100-2,500 content tokens, ~270+/skill). Gemma-3 (`L1823-L1829, L2187-L2193`) slices `torch.cat([t0_evo_u, off_dorm_u], dim=0)[:2048]`, dropping 100% of `off_dorm` (and the tail of `S8`). Gemma-2 (`L4943-L4945, L5133-L5135`) slices `u_tr_cm[:1024]`, covering only `S1..S4` and dropping 100% of `S5..S8` (and reuses seed-42 `off_dorm` across all seeds under `--dataset-seed-follows-run-seed`).
- **Impact:** Breaks $T_0$ behavioral parity of `RandomSparseMaskControl` against `Sparse-DAG UFR`: zero off-topic dormancy supervision on Gemma-3 and zero supervision on half of untouched skills on Gemma-2.
- **Fix:** Stratify on-topic distillation tokens equally across all 8 skills (e.g., 128/skill = 1,024) plus a dedicated per-seed `off_dorm` slice (512-1,024) identically in both scripts.
- **Falsifies:** Per-skill (`S1..S8`) and `off_dorm` token counts in `u_distill` are strictly positive and balanced in both scripts.

### [P3-16] Suite B finalize/aggregate tables, paired tests, CSV, and plots read frozen legacy B1 `matrix`/`cells` instead of `dormancy_cells[headline_cell]`, and missing headline validation crashes post-compute (`HIGH` | `BUG` | spot-checked)
- **Location:** `run_p3_suite_b_gemma2.py:L2428-L2429, L3595, L3615-L3622`; `run_p3_suite_b_gemma3.py:L2113-L2114, L3190-L3220, L3278`; `grafting/p3_suite_b_protocol.py:L1083-L1084`
- **Evidence:** Both scripts freeze top-level B1 `matrix`/`cells` at B1 time from `view_cell` (defaulting to `margin_fixed__ste_global` when run with `--headline-dormancy-cell undecided`). During aggregation, `score_h4_from_payloads(..., headline_cell=...)` reads `dormancy_cells[headline_cell]`, while `b1_agg`, `b1_paired`, CSV, plots, and tables read the frozen top-level `matrix`/`cells`. Neither `main()` validates upfront that `headline_dormancy_cell` is in `b1_dormancy_cells`, crashing only after hours of compute at `p3_suite_b_protocol.py:L1084`.
- **Impact:** Decision 10's `--stage b1 --headline-dormancy-cell undecided` -> `--stage finalize --headline-dormancy-cell margin_per_channel__ste_selective` workflow produces a self-contradictory report (verdict from one cell, tables/CSV/plots from another).
- **Fix:** Resolve the active B1 cell dynamically from `dormancy_cells[headline_cell]` during aggregation in both scripts, and validate `headline_dormancy_cell` upfront in `main()`.
- **Falsifies:** Finalizing an `"undecided"` B1 run with `--headline-dormancy-cell margin_per_channel__ste_selective` shows identical metrics across Table 1, CSV, paired tests, and `verdicts["P3-H4"]`.

### [P3-17] Gemma-2 Suite B `det_gen_cache` silently reuses stale disk generations across non-resume runs, per-seed dataset seeds, and `--repair-arms` (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py:L3113-L3126, L4947-L4952, L5213-L5218`
- **Evidence:** `--repair-arms` (`L4947-L4952`) and Stage B2 (`L5213-L5218`) unconditionally populate `det_gen_cache["base"]` and `det_gen_cache["conditional_cast"]` from the first `seed_*.json` on disk without checking `args.resume`, `run_fingerprint`, `gen_max_new_tokens`, or `dataset_seed_follows_run_seed`. Inside `run_suite_b2_for_seed` (`L3113-L3114`), `"conditional_cast"` copies straight from `det_gen_cache`.
- **Impact:** `--repair-arms 42:conditional_cast` rewrites the broken generation unchanged; non-resume runs reuse stale completions; multi-seed runs copy seed 42's `conditional_cast` completions across later seeds even when checkpoints or `off_dorm` differ.
- **Fix:** Never pre-populate `det_gen_cache` from disk without a verified fingerprint match (and never for repaired arms); restrict `det_gen_cache` to `"base"` keyed by `(gen_max_new_tokens, ds_seed)` and generate `"conditional_cast"` per seed.
- **Falsifies:** `--repair-arms 42:conditional_cast` invokes `_generate_48tok_b2_arm` and non-resume runs with altered `--gen-max-new-tokens` never reuse disk strings.

### [P3-18] Gemma-3 Suite B calls `lora_ctl.attach()` outside `try...finally`, risking permanent base-model corruption on exception (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py:L2438-L2459, L2481-L2716` (compare Gemma-2 `L2792-L2799, L3127-L3130`)
- **Evidence:** `lora_ctl.attach()` (`L2439, L2449`), `lora_t0_weights` copying (`L2440-L2454`), and `record_task_subspace()` (`L2456`) run before `try:` opens at `L2481` (fixed in Gemma-2 as `LG-15`, missed in Gemma-3).
- **Impact:** Any exception or interrupt before `L2481` leaves LoRA/O-LoRA wrappers permanently attached to `runner.model`'s tail `q_proj`/`v_proj` layers.
- **Fix:** Move `attach()`, weight copy, and `record_task_subspace()` inside `try: ... finally: lora_ctl.detach()`.
- **Falsifies:** An exception during `lora_t0_weights` copy leaves `lora_ctl.is_attached == False` and all tail blocks restored to bare `nn.Linear`.

### [P3-19] Suite B `--pareto-sweep` drops `val_stop` in both scripts, breaks matched-$T_0$ parity by scaling LoRA $T_0$ warm-start LR, and wastes heavy compute in Gemma-3 (`HIGH` | `CONFIG-WIRING`)
- **Location:** `run_p3_suite_b_gemma2.py:L2627-L2655, L5257, L5261-L5282`; `run_p3_suite_b_gemma3.py:L2194-L2296, L4444, L4453-L4473`
- **Evidence:** (1) Main B2 passes `val_stop=val_stop_cfg`, while `--pareto-sweep` omits `val_stop` (and Gemma-3 omits `use_val_early_stop`/`val_every`). (2) Both scripts pass `lr_lora = args.lr_lora * lr_m`, retraining the 120-step $T_0$ LoRA warm-start at the scaled LR while `dense_mlp`/`loreft` keep fixed $T_0$ checkpoints. (3) Every Gemma-3 sweep call unconditionally runs 3,600-step RSM distillation, 120-step LoRA $T_0$ warm-start (even on UFR-only `rho_mult` calls), and 16x48-token `base` generation (ignoring `do_generate=False`).
- **Impact:** Mismatched stopping rules between `1.0` and swept points, broken $T_0$ parity for LoRA/O-LoRA `lr_mult` sweeps, and wasted tens of thousands of steps + 10x16x48-token generations per seed on Gemma-3.
- **Fix:** Thread `val_stop=val_stop_cfg` into sweeps, reuse a single `lora_t0_weights` per seed trained at `args.lr_lora`, and gate Gemma-3 RSM/LoRA-$T_0$/`base` generation on `arms` and `do_generate`.
- **Falsifies:** Swept points carry matching `val_selection`, LoRA $T_0$ runs once/seed, and `do_generate=False` makes 0 `generate_grafted` calls.

### [P3-20] Widespread silent YAML ignores and CLI/config wiring defects across Phase 0, Suite B, Suite A, and R2 verify (`HIGH` | `CONFIG-WIRING`)
- **Location:** `run_p3_phase0_sanity.py:L655,L1172-L1236`; `configs/p3_phase0_sanity.yaml:L7-L90`; `run_p3_suite_b_gemma3.py:L1813-L1820,L1955,L2209,L2438,L2448,L4097-L4144`; `run_p3_suite_b_gemma2.py:L2012-L2031,L4706-L4770`; `p3_suite_a_protocol.py:L1467,L4054-L4056,L4126-L4131`; `configs/p3_gemma{2_2b,3_1b}_full{,_10seed}.yaml`; `run_r2_verify_p3_p4.py:L160-L182`
- **Evidence:** (1) `run_p3_phase0_sanity.py` reads only `num_threads` and `seed` from `p3_phase0_sanity.yaml` (ignoring ~44 keys), silently ignores missing `--config`, and hardcodes `rho_cap_min = 0.05` vs Suite A's `0.038`. (2) Gemma-3 Suite B hardcodes `rank=4, alpha=8.0`, `batch_size=16`, `atol=1e-5`, never reads `suite_b2.eval_fp32_lm_head`, shadows `suite_b1.lambda_dorm` behind `suite_b2.lambda_dorm`, and blocks `--lr-adam` from affecting B1. (3) Gemma-2 `load_wave1_models` hardcodes `steps=1500` and `atol=1e-5`; Gemma-2 YAMLs list `loreft_ranks: [4]` (unread by either script); all 4 full YAMLs have unused `experiment.output_dir` and dead `stats.bootstrap_resamples` (and `p3_gemma3_1b_full_10seed.yaml:L5` says `5-Seed`). (4) Suite A `--val-stop-every`/`--val-stop-patience` apply only when `--val-early-stop-all` is set (clobbering YAML values), and `n_top = max(4, m_live // 2)` overrides `--m-live < 4`. (5) `run_r2_verify_p3_p4.py` hardcodes mismatched B2 budgets (`gemma3_1b`: 35 steps, `bs=16`; `gemma2_2b`: 24 steps, `bs=8`) vs Decision 9's 50 steps / `bs=16`.
- **Impact:** Operators editing YAMLs or CLI flags get silently ignored overrides, undetected `--config` typos, and mismatched verification budgets.
- **Fix:** Raise `FileNotFoundError` on missing `--config`, wire all live YAML keys cleanly, default `--val-stop-*` to `None`, clamp `n_top` by `m_live`, align `loreft_ranks: [4, 1]`, and load R2 verify Block B budgets from YAML.
- **Falsifies:** Mutating any documented YAML key or CLI flag updates runtime parameters and fingerprints.

### [P3-21] `NullAnchorGraftObserver.score()` omits `raw_finite` guard, turning `NaN`/`Inf` shifts into high positive BALD scores (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/null_anchor_efe.py:L407-L418` (compare `L428-L435, L512-L532` and `rff_blr.py:L113-L118, L148-L162`)
- **Evidence:** Unlike `update` (`L428`) and `select_batch_parents` (`L512`), `score()` omits `raw_finite`: `NaN`/`Inf` shifts become `0.0` in `self.rff.features(z)`, an unvisited origin far from pre-seeded `e_null = (0,...,1)`, returning a high finite BALD score instead of `-inf`.
- **Impact:** Breaks `RffBlrObserver`'s `VC-04` non-finite rejection invariant for any caller using `NullAnchorGraftObserver.score()`.
- **Fix:** Check `raw_finite` (and finite `psi`/`alea`) in `score()`, setting invalid rows to `epistemic = 0.0, score = -inf`.
- **Falsifies:** Passing a `NaN` row to `NullAnchorGraftObserver.score()` returns `score == -inf` and `epistemic == 0.0`.

### [P3-22] Python `min(20.0, nan)` / `max(_EPS_KL, nan)` silently masks `NaN`s into finite metrics and p-values across 4 modules (`MEDIUM` | `BUG`)
- **Location:** `grafting/benchmark_suites.py:L1747, L1831`; `grafting/atom_curator.py:L242, L577`; `grafting/p3_suite_a_protocol.py:L2569`; `grafting/p3_suite_b_protocol.py:L943, L948-L949, L1180, L1220`
- **Evidence:** In Python, `min(20.0, nan) == 20.0` and `max(1e-12, nan) == 1e-12`. `benchmark_suites.py`, `atom_curator.py`, and `p3_suite_a_protocol.py` turn `NaN` NLL into finite `exp(20) = 4.85e8`, while `p3_suite_b_protocol.py` turns `NaN` KLs into `1e-12` (`log = -27.63`) inside `paired_comparison`.
- **Impact:** Corrupted `NaN` NLLs/KLs masquerade as extreme finite metrics or valid paired p-values instead of propagating `NaN` / raising `ValueError`.
- **Fix:** Check `math.isfinite(x)` before clamping and propagate `math.nan` on non-finite input.
- **Falsifies:** Passing `float("nan")` into those helpers returns `nan` or raises `ValueError`.

### [P3-23] CUDA device-mismatch bugs in `p3_suite_b_protocol.py` & `sae_span_graft.py`, plus Gemma-3 `_fuse_prefix_batches` `cache_position`/`position_ids`/`None`-mask bugs (`MEDIUM` | `BUG`)
- **Location:** `grafting/p3_suite_b_protocol.py:L507-L511, L576-L590`; `grafting/sae_span_graft.py:L446`; `scripts/run_p3_suite_b_gemma3.py:L837-L880`
- **Evidence:** (1) `p3_suite_b_protocol.py` passes CPU `idx` directly to `tv["u"].index_select(0, idx)` / `tv["pp"]` / `tv["tgt"]`, crashing on CUDA packs. (2) `sae_span_graft.py:L446` does not move caller-provided `u_coords` to `self.mu_ref.device`. (3) Gemma-3 `_fuse_prefix_batches` (`L837-L880`) concatenates any `tail_ctx` tensor matching `v1.shape[0] == on_batch.batch_size` without exempting `_NON_BATCH_TAIL_CTX_KEYS` (corrupting 1D `cache_position` when `batch_size == seq_len == 32` or `position_ids` when `batch_size == 1`), drops `off_batch` padding masks when `mv1 is None`, and raises `TypeError` when `mv2 is None`.
- **Impact:** Breaks CUDA execution of `train_sae_span_graft` and `SAESpanResidualGraft(..., u_coords=...)`, and causes latent crashes/mask drops in Gemma-3 Suite B at `batch_size in {1, 32}` or mixed padded/unpadded batches.
- **Fix:** Move `idx` and `u_coords` to target devices; in `_fuse_prefix_batches`, exempt `_NON_BATCH_TAIL_CTX_KEYS`, require `ndim >= 2`, and rebuild `fused_ctx` via `runner._build_layer_ctx` on mask `None`-ness mismatch.
- **Falsifies:** `train_sae_span_graft` succeeds on CUDA and `_fuse_prefix_batches` matches unfused `forward_tail` at `batch_size in {1, 32}` and mixed padding.

### [P3-24] `p3_suite_a_protocol.py` converts `math.inf` to `"n/a"` in `report.md` and emits `999999.0` on `0/0` ties / mis-signs negative ratios in `paired_comparison` (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L201-L205, L3171-L3182, L3276-L3277, L3376-L3377, L3806-L3815, L3962, L4644`
- **Evidence:** `L4644` passes `_json_safe(summary)` to `write_markdown_report`, converting `math.inf` (zero-KL/zero-gap wins) into `None` so `_fmt`'s `math.isinf` branch is dead and prints `"n/a"` identically to `NaN`. `paired_comparison` (`L3171-L3182`) converts `abs(den) <= 1e-12` to `999999.0` (including `0/0` ties and `negative/0` losses) and prints `+2.0` for `-0.10 / -0.05`.
- **Impact:** Exact zero-KL wins appear as `"n/a"` in `report.md`, and degenerate ratios display `999999.0x` or inverted signs.
- **Fix:** Pass raw `summary` to `write_markdown_report`; in `paired_comparison`, return `1.0` for `0/0`, `math.nan` if either operand `< 0`, and `math.inf` only when `num > 1e-12` and `abs(den) <= 1e-12`.
- **Falsifies:** Zero-KL wins print `"inf"` in `report.md` and `paired_comparison([0.0]*5, [0.0]*5)` yields `1.0`.

### [P3-25] Suite B telemetry loss (`skipped_train_reasons`), `--repair-arms` gaps, Gemma-3 non-strict JSON / `--b1-steps 1` crash / unsorted `me_ppl`, and over-broad B2 resume fingerprints (`MEDIUM` | `BUG`)
- **Location:** `run_p3_suite_b_gemma2.py:L364,L373-L404,L4787-L4817,L4954-L5018,L5368-L5375`; `run_p3_suite_b_gemma3.py:L207-L212,L447,L1770,L3216,L4203-L4248,L4504`
- **Evidence:** (1) Both guards discard `skipped_train_reasons` (always `{}` in JSON). (2) Gemma-2 `--repair-arms` omits `val_stop`, uses fixed seed-42 `packs`, updates `sanity_guard_seed` while `finalize` prefers `sanity_guard_b2_only`, and omits `clear_fp32_head_cache()` (~2.4 GB pinned). (3) Gemma-3 `_atomic_write_json` lacks NaN sanitization/`allow_nan=False`, indexes `awakening["step2"]` unconditionally (`KeyError` on `--b1-steps 1`), and leaves `seed_runs` unsorted while `cross_family` `per_seed` is sorted (misaligning `me_ppl_seed[i]` on unsorted `--seeds`). (4) Both scripts hash B1-only keys into B2 fingerprints, and Gemma-2 hashes `git_is_dirty` with no `--resume-allow-commit-mismatch`.
- **Impact:** Lost skip diagnostics, buggy `--repair-arms`, invalid JSON on `n=1`/NaN, crash on `--b1-steps 1`, misaligned `me_ppl`, and unnecessary B2 cache invalidations.
- **Fix:** Diff `skipped_train_reasons`, align `--repair-arms` with B2 runner + cache cleanup, sanitize Gemma-3 JSON, guard `step2`, sort `seed_runs` by seed, exclude B1 keys from B2 fingerprints, and add `--resume-allow-commit-mismatch` to Gemma-2.
- **Falsifies:** Skipped steps record reasons, Gemma-3 `--b1-steps 1` passes, and changing `--b1-steps` preserves B2 cache hits.

### [P3-26] Cross-architecture parity drift between Gemma-2 and Gemma-3 (Suite B 6-front drift, Suite A asymmetric `subspace_orth_leak_rel`, and hardcoded Gemma-3 `9220` DenseMLP size) (`MEDIUM` | `MATH-STATS`)
- **Location:** `run_p3_suite_b_gemma2.py:L1243-L1256,L1317-L1326,L2070-L2080,L2521,L2948-L3019,L3149,L3276,L3404`; `run_p3_suite_b_gemma3.py:L939,L975,L991-L1031,L1516-L1522,L2644,L2730,L2870,L3025`; `p3_suite_a_protocol.py:L1940,L2258-L2272`; `baselines_graft.py:L800-L801`
- **Evidence:** (1) Suite B G2 vs G3 drift on 6 fronts: `static_caa` routing/direction averaging; `conditional_cast` quantile (`0.92` vs `0.95`) and G3 ignoring `self.gate_mode`; `max_wiki_ppl_ratio` range (`T_1..T_6` vs `T_0..T_6`); `orth_leak` split/denominator (`T_0` local vs `T_1` global) and non-LoRA `intruder_frac` (`None` vs `0.0`); Step-$T_6$ cross-family BOS/prompts/collapse rules/RSM inclusion/`blind_gen_audit.json`; RSM distill steps/clip/selection (1,500 final vs 1,800 best-MSE). (2) Suite A `subspace_orth_leak_rel` uses FP32 design delta (`~1e-7`) for `SAESpanResidualGraft` vs BF16 realized `(h_g - h_base)` (`~1e-3`-`1e-2`) for `StaticSteeringBaseline` and `ConditionalCASTBaseline`. (3) `DenseMLPResidualAdapter(capacity="matched_loreft")` hardcodes `9220` (Gemma-3 rank-4 LoReFT size, half of Gemma-2's `18,436`).
- **Impact:** Cross-architecture Gemma-2 vs Gemma-3 comparisons are confounded by differing formulas, audit rules, and capacity scaling.
- **Fix:** Unify all 6 Suite B helpers in `p3_suite_b_protocol.py`, report symmetric realized and design `orth_leak` in Suite A, and scale `matched_loreft` dynamically by `4 * (2 * d_model + 1)` (or rename fixed `9220`).
- **Falsifies:** Gemma-2 and Gemma-3 invoke identical shared helpers and symmetric `orth_leak` calculations.

### [P3-27] Protocol/statistical edge cases: geometric-mean `me_ppl` hides single-prompt collapse, B1 step-0/1 clipping asymmetry, and R2 verify `forget_kl_per_nat_lift` clamp & seed-0 `active_params` (`MEDIUM` | `MATH-STATS`)
- **Location:** `grafting/p3_suite_b_protocol.py:L64, L387-L393, L564, L595, L1202`; `scripts/run_r2_verify_p3_p4.py:L1663, L1818`
- **Evidence:** (1) `score_p3_h5:L1202` checks geometric-mean `me_ppl < 1000.0`, where 1 collapsed prompt (`PPL=50,000`) + 7 fluent prompts (`PPL=15`) yields `me_ppl = 41.3 < 1000` (passing `zero_me_ppl_collapse`). (2) `clip_max_norm_for_step` disables `grad_clip=2.0` on steps 0-1 only for `dense_ufr_x` (`tracking_awakening=True`), leaving other B1 arms clipped. (3) `run_r2_verify_p3_p4.py:L1663` clamps `max(diag_t1_t6_lift, 1e-6)`, blowing up non-positive lift ratios to `~1e4`-`1e5`, and `L1818` reports `active_params` from `seed_runs[0]` only.
- **Impact:** `zero_me_ppl_collapse` misses per-prompt collapse; minor B1 SGD clip asymmetry; distorted `forget_kl_per_nat_lift` means on non-positive lift seeds.
- **Fix:** Check `max_prompt_ppl < 1000` (or `collapse_rate == 0.0`) in `score_p3_h5`, measure unclipped awakening on a shadow clone, return `None` when `diag_t1_t6_lift <= 0`, and aggregate `active_params` across all seeds.
- **Falsifies:** Single collapsed prompt fails `zero_me_ppl_collapse`, all B1 arms share `grad_clip`, and non-positive lift yields `None`.

### [P3-28] `benchmark_suites.py` benchmark & audit gaps: `T3` shares `"Therefore, by"` (3/4 target tokens) across 100% of splits, `B1_incompat` has `n_val=0`, and `verify_zero_leakage` skips Suite A continuations & `integrity_probe_32` (`MEDIUM` | `MATH-STATS`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/benchmark_suites.py:L1172-L1223, L1439-L1448, L1521-L1670`
- **Evidence:** (1) All 40 `T3` continuations across train/val/test begin with `"Therefore, by "` (`L1176-L1217`), occupying 3 of the 4 scored target tokens (`max_target_tokens=4`), so memorizing a 3-token constant achieves 75% top-1 accuracy without learning logic rules. (2) `B1_incompat_4skill_xor` sets `n_val=0`, crashing `tokenize_prompt_and_continuation([], [])` if wired to validation stopping. (3) `verify_zero_leakage` (`L1552-L1558`) checks only Suite A prompts (skipping continuations and `integrity_probe_32`).
- **Impact:** Inflated `T3` top-1/lift metrics distorting Suite B2 plasticity ratios, latent crash on B1 validation stopping, and incomplete Suite A leakage checks.
- **Fix:** Vary `T3` deductive signposts across splits (or score beyond the prefix), add a disjoint `n_val=16` pool to `B1_incompat_4skill_xor`, and hash Suite A continuations + `integrity_probe_32` in `verify_zero_leakage`.
- **Falsifies:** `test_cont_first2_shared_frac < 0.5` on `T3`, `len(b1.incompatible_task.val) > 0`, and duplicate Suite A continuations fail `verify_zero_leakage`.

### [P3-29] `OLoRAAdapterLayer.forward` runs full dense FP32 matmuls in forward & backward instead of low-rank stacking, and `compute_intruder_dimension_svd` recomputes full dense `svd(W_base)` every call (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `grafting/baselines_graft.py:L427-L463`; `grafting/benchmark_suites.py:L1867-L1868`
- **Evidence:** After Task 1, `OLoRAAdapterLayer.forward` (`L461-L462`) computes dense FP32 `F.linear(x_f32, self.frozen_delta)` (`2048 x 2304` on Gemma-2-2B) in both forward and backward across 10 tail Q/V layers, even though `frozen_delta` has `rank <= 20` (~100x more FLOPs than stacked `(A_frozen, B_frozen)`). `compute_intruder_dimension_svd` (`L1867-L1868`) recomputes full `torch.linalg.svd(wb, full_matrices=False)` on frozen base weights on every task step, arm, and seed.
- **Impact:** Roughly doubles O-LoRA tail compute in slower FP32 and wastes minutes of CPU time per run on repeated base SVDs.
- **Fix:** Store stacked low-rank buffers `(A_frozen, B_frozen)` and compute `F.linear(F.linear(x_f32, A_frozen), B_frozen)`; cache `base_svd=(ub, sb)` per base layer.
- **Falsifies:** Stacked O-LoRA matches `frozen_delta` to `< 1e-5` with `> 50x` lower FLOPs and base SVD runs once per layer per process.

### [P3-30] High-impact memory & runtime hotspots across Suite A and Suite B runners (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `grafting/p3_suite_a_protocol.py:L1205-L1220,L1407-L1465,L1735,L1826,L2138-L2164,L2992-L3014,L4440,L4466-L4495`; `run_p3_suite_b_gemma3.py:L648-L664,L1187-L1208,L1266-L1329,L2487,L2998-L3012`; `run_p3_suite_b_gemma2.py:L1004,L1772-L1786,L1883-L1895,L3392-L3400`
- **Evidence:** Suite A discards final inner-gen scores and re-runs `score_inner_population_causal` (`180` redundant evals/arm/seed), repeats `off_dorm` per view, omits cached `u_coords=pack["u"]`, computes external `on_nlls` twice per arm and audits `"base"` twice, and re-runs full 8-split+Jacobian eval per Pareto point. Suite B Gemma-3 caches 3 FP32 `(B, 4, 262144)` tensors on all train splits (~5-11 GB RAM; Gemma-2 also eagerly builds unused `base_probs`), lacks Gemma-2's `dh == 0` dormancy skip, $T_0$ twin cache, and `ref_logits_at_diag.clear()` (~1.34 GB), both scripts run external `on_nlls` twice, and Gemma-2 runs legacy `ValEarlyStopper.check(0)` before discarding it.
- **Impact:** 5-11 GB avoidable peak RAM on Gemma-3 Suite B and hours of avoidable CPU wall time across 5- and 10-seed runs.
- **Fix:** Reuse final inner-gen scores, hoist `off_dorm`, pass `u_coords=pack["u"]`, memoize external `on_nlls`, add `compute_base_tail=False` on Gemma-3 train splits, drop eager `base_probs`, port Gemma-2's `dh==0` skip and `ref_logits_at_diag.clear()`, and guard legacy `ValEarlyStopper` behind `stage2_stopper is None`.
- **Falsifies:** Peak RAM drops >5 GB on Gemma-3 Suite B, external NLL runs once per `(auditor, seed, arm)`, and `no_adapter` performs 0 tail forwards once base logits are cached.

### [P3-31] Massive 10,115-line duplication & dead code across `run_p3_suite_b_gemma2.py` (5,481 L) and `run_p3_suite_b_gemma3.py` (4,634 L) vs `p3_suite_b_protocol.py` (1,456 L) (`MEDIUM` | `IMPROVEMENT`)
- **Location:** `scripts/run_p3_suite_b_gemma2.py` (5,481 L), `scripts/run_p3_suite_b_gemma3.py` (4,634 L), `grafting/p3_suite_b_protocol.py` (1,456 L; `L1406`)
- **Evidence:** Unlike Suite A's ~73-line wrappers, Suite B duplicates 10,115 lines of FP32 guards, pack builders, RSM distillation, LoReFT/LoRA training, CAST/CAA, B1/B2 orchestrators, cross-family audits, aggregation, figures, reports, and CLI logic across two scripts, plus ~200 lines of overwritten legacy H4/H5 scorers (`gemma2:L3740-L3938`, `gemma3:L3327-L3421`), unused per-arm `opt` creation (`gemma3:L2363-L2458`), `val_early_stop_used=False` under `b2_lr_grid=True` (`gemma2:L3237`), hardcoded `reshape(-1, 16)`, and hardcoded `"4/5 bar (port 5/5)"` (`p3_suite_b_protocol.py:L1406`).
- **Impact:** Directly drove one-sided bug regressions (`[P3-1]`, `[P3-2]`, `[P3-3]`, `[P3-14]`, `[P3-18]`, `[P3-26]`).
- **Fix:** Extract `SuiteBModelSpec` + unified `run_suite_b(spec, argv)` into `p3_suite_b_protocol.py`, reducing both scripts to ~70-line wrappers, and delete dead legacy blocks.
- **Falsifies:** Both Suite B scripts delegate to one shared implementation with zero duplicated training/eval/reporting logic.

### [P3-32] `FrozenBaseAdapter` docstring promises `forward_detailed(...)` without implementing it; minor contract & dead-code issues in `sae_span_graft.py` and `atom_curator.py` (`LOW` | `BUG`)
- **Location:** `grafting/stage2_controls.py:L42-L58`; `grafting/sae_span_graft.py:L130-L158, L428-L437, L684-L690`; `grafting/atom_curator.py:L309-L311, L678-L683`
- **Evidence:** `FrozenBaseAdapter` docstring (`L46`) claims `forward_detailed(...)` support without implementing it; `invert_cap_amplitude` treats `cap_mode="spherical_lock"` as `"unbounded"`; `extract_coords` applies `p_in` after unit-norm division without re-normalizing onto $S^{r-1}$; `measure_layerized_off_support_awakening` constructs unused `up_all_deltas`; `atom_curator.py` has misleading comments at `L310` and `L679`.
- **Impact:** Latent `AttributeError` on documented API, misleading comments, and minor dead code.
- **Fix:** Implement `FrozenBaseAdapter.forward_detailed` (or update docstring), raise `NotImplementedError` for `spherical_lock` in `invert_cap_amplitude`, re-normalize after `p_in` if required, remove `up_all_deltas`, and update stale comments.
- **Falsifies:** `FrozenBaseAdapter().forward_detailed(h, cm)` works (or docstring omits it) and dead code/stale comments are removed.

### [P3-33] `p3_suite_a_protocol.py` Table 6 `Blind fluency pass` silently reports Pythia-160M only, omitting GPT-2 (`LOW` | `BUG`)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py:L3014-L3018, L3971, L3985`
- **Evidence:** `run_cross_family_generation_audit` computes `blind_fluency_pass_rate` for both Pythia-160M and GPT-2, yet Table 6 (`L3971, L3985`) renders only `pa['blind_fluency_pass_rate']['mean']` alongside `Pythia / GPT-2` in the adjacent Collapse column.
- **Impact:** Hides GPT-2's blind fluency pass rate from `report.md`.
- **Fix:** Render both `Pythia / GPT-2` blind fluency pass rates side-by-side in Table 6.
- **Falsifies:** Table 6 displays both auditors' blind fluency pass rates.

### [P3-34] `p3_suite_a_protocol.py` & `run_p3_phase0_sanity.py` code-hygiene and safety defects (`_RT` global state, `.grad` leaks, missing `try/finally`, unsanitized Phase 0 JSON) (`LOW` | `IMPROVEMENT`)
- **Location:** `grafting/p3_suite_a_protocol.py:L525-L532, L1285, L1804-L1856, L2146, L2682-L2691, L4320-L4329`; `scripts/run_p3_phase0_sanity.py:L1260`
- **Evidence:** `_RT` is a mutable process-global dict causing `KeyError` if functions are called before `configure_runtime`; `_analyze_dense_mlp_router` calls `.backward()` without `torch.autograd.grad` or `zero_grad()`, leaking `.grad` on `mod.router`; `train_baseline_arm` mutates `leaky_ste_eps` without `try/finally` and `_apply_arm_on_batch` mutates `StaticSteeringBaseline.active_weights` in place; `run_suite_a` never asserts `runner.final_logit_softcapping == spec.final_logit_softcapping`; `run_p3_phase0_sanity.py:L1260` writes `allow_nan=False` without sanitizing non-finite values.
- **Impact:** Non-reentrant state, residual `.grad`/attribute mutation, missing softcap assertion, and lost Phase 0 failure JSON on `NaN`.
- **Fix:** Pass explicit `RuntimeConfig`, use `torch.autograd.grad` in `_analyze_dense_mlp_router`, wrap `leaky_ste_eps` in `try/finally`, assert `final_logit_softcapping`, and sanitize Phase 0 JSON before writing.
- **Falsifies:** Library functions run without global `_RT`, leave zero `.grad` tensors, and persist diagnostic JSON on `NaN` gate failures.

## Section I: Paper 4 Plasticity & Continual Grafting (`p4-plasticity`)

**Scope:** All 8 modules in `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/` (`__init__`, `baselines_p4`, `dark_matter_audit`, `dynamic_sae_graft`, `kv_residual_graft`, `p4_runner_core`, `stress_tasks_p4`, `trigger_routing`), `llm_efe_picbreeder/scripts/run_p4_{all_gemma2,all_gemma3,phase0_preflight,plasticity_diag}.py`, Paper 4 sections of `run_r2_verify_p3_p4.py`, and all 4 `p4_*.yaml` configs.
**Unique Counts:** 17 findings (2 CRITICAL, 5 HIGH, 8 MEDIUM, 2 LOW | 9 BUG, 3 MATH-STATS, 2 CONFIG-WIRING, 1 OPTIMIZATION, 2 IMPROVEMENT). Exact duplicates `[P4-2]` and `[P4-3]` consolidated into `[P3-6]` and `[P3-5]` in Section H.

### [P4-1] 10-Seed Paper 4 Configs Crash Immediately on Strict Paper 3 Checkpoint Gate + Seed-List Drift (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L2229-L2248, L5752-L5760, L5797-L5805`; `llm_efe_picbreeder/configs/p4_gemma2_2b_10seed.yaml:L13, L17`; `llm_efe_picbreeder/configs/p4_gemma3_1b_10seed.yaml:L12, L16`; `llm_efe_picbreeder/configs/p3_gemma{2_2b,3_1b}_full_10seed.yaml:L11-L12`
- **Evidence:** Both Paper 4 10-seed configs specify `seeds: [42, 137, 256, 512, 1024, 2048, 3001, 4093, 5003, 6007]` and `p3_suite_b_runs_dir: .../outputs/paper3/p3_suite_b_{model}/runs`. `run_p4_cli` (`L5759-L5760`) derives `p3_a_ckpt_dir = .../outputs/paper3/p3_suite_a_{model}/checkpoints`. However, both Paper 3 10-seed configs use `[42, 137, 256, 512, 1024, 2048, 3141, 4096, 5555, 8192]` (4 mismatched extra seeds). Although `run_suite_c1_seed` (`L2229-L2248`) implements a fallback (`create_initial_graft_genome`) for missing checkpoints, `run_p4_cli` (`L5800-L5804`) unconditionally loops over every `s in seeds` (not scoped to `need_c1 | ver_c1`) and raises `FileNotFoundError`.
- **Impact:** Both 10-seed Paper 4 configs crash immediately with `FileNotFoundError` on `--suite c1`, `--suite all`, and `--dry-run`, even when resuming existing seeds.
- **Fix:** Align Paper 4 10-seed extra seeds with Paper 3 (`3141, 4096, 5555, 8192`), point `p3_suite_a_ckpt_dir` to the 10-seed Paper 3 checkpoint directory, scope `L5800-L5804` to `sorted(set(need_c1) | set(ver_c1))` (or all `seeds` on `--dry-run`), and expose the `L2240` fallback behind an explicit flag if desired.
- **Falsifies:** Paper 3 Suite A checkpoints for seeds `3001, 4093, 5003, 6007` exist in `outputs/paper3/p3_suite_a_{gemma2_2b|gemma3_1b}/checkpoints/`.

### [P4-2] Cross-Referenced Duplicate
- Exact duplicate of `[P3-6]` in Section H (`llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py:L21,L144,L157-L159,L174-L176,L316,L617,L1308,L1364`, all 7 hardcoded paths missed PR #29). Consolidated under `[P3-6]` to avoid double counting.

### [P4-3] Cross-Referenced Duplicate
- Exact duplicate of `[P3-5]` in Section H (`llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py:L1836,L1994-L2000`, guaranteed `KeyError: 'mean_diff'` on nested `full_paired_comparison` output). Consolidated under `[P3-5]` to avoid double counting.

### [P4-4] Guaranteed Crash in `run_p4_plasticity_diag.py` Multi-Layer Parity Check (`layer_grafts={}` Skips Layers 14-17) (`CRITICAL` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L326-L328, L2706-L2714`; `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/dark_matter_audit.py:L663-L680`
- **Evidence:** `L2706-L2711` calls `safe_eval._run_tail_once(splits["t1_test"]["h_layers"][13], c1, layer_grafts={}, position_indices=splits["t1_test"]["pp"])`. In `SafeTailEvaluator._run_tail_once` (`dark_matter_audit.py:L663`), `if not layer_grafts:` treats `{}` as falsy and executes `r._run_layers(h_start, r.num_prefix_layers, r.num_layers)` (`r.num_prefix_layers == 18` on Gemma-3-1B `hook_layer=17`), routing Layer-13 states straight to Layer 18 and skipping Layers 14-17 completely, deterministically failing `assert ml_diff < 5e-2` (`L2714`).
- **Impact:** `run_p4_plasticity_diag.py` crashes at startup right after split caching, before any arm trains or evaluates.
- **Fix:** Pass a non-empty identity `layer_grafts={13: _NoOpGraft(), 17: _NoOpGraft(), 22: _NoOpGraft()}` (matching `run_p4_phase0_preflight.py:L294-L303`) or invoke `runner._run_layers(h13, 14, runner.num_layers, ...)` directly.
- **Falsifies:** `_run_tail_once` checks `if layer_grafts is None:` with an explicit `start_layer` or `h_layers[13]` matches `h_layers[17]` within `5e-2` logits.

### [P4-5] BF16 vs FP32 `lm_head` Mismatch Under `--force-consensus-evals` and `--verify-consensus-seed` (`HIGH` | `BUG` | spot-checked)
- **Location:** `plasticity/p4_runner_core.py:L684-L691, L744-L751, L1055-L1058, L1148-L1244, L1248-L1289, L5733-L5740, L5834-L5838, L5906-L5911, L5952-L6059`; `plasticity/dark_matter_audit.py:L539-L547, L740-L795`
- **Evidence:** `SafeTailEvaluator.__init__` (`L546-L547`) stores `self.continuation_force_consensus` and `self.continuation_fp32_lm_head`, but `forward_tail_safe` (`L751-L752`) defaults both arguments to `False` and never reads those instance attributes; only `eval_continuation_split` (`L1055-L1058`) reads them. Thus: (1) `cache_prompt_continuation_split` (`L684`) and `cache_off_topic_split` (`L744`) always cache `base_logits` in BF16; (2) `base_step0_cache` (`L5906-L5911`) caches BF16 step-0 `t0_logits` before `--verify-consensus-seed` enters strict mode (`L5954`); (3) `eval_off_topic_kl` omits `eval_fp32_lm_head`, and `eval_integrity_probe` (`L1267-L1288`) omits both flags (single-pass BF16).
- **Impact:** Under `--force-consensus-evals` or `--verify-consensus-seed`, FP32 arm continuation logits are compared against BF16 `base_logits` and `t0_logits`, breaking `torch.equal(b_f, g_f)` on dormant tokens and injecting BF16-vs-FP32 noise into `t0_final_forget_kl`, `mean_logprob_lift`, and `unchanged_at_1e-3`, while off-topic KL and integrity probes never use FP32 `lm_head`.
- **Fix:** Default `force_consensus: bool | None = None` and `eval_fp32_lm_head: bool | None = None` in `forward_tail_safe` to fall back to instance flags, forward `eval_fp32_lm_head` in caching/off-topic/integrity paths, and re-cache FP32 `base_logits`/`base_step0_cache` when entering `--verify-consensus-seed`.
- **Falsifies:** BF16 and FP32 `lm_head` outputs match bitwise or `forward_tail_safe` reads instance flags automatically.

### [P4-6] `--resume` Fingerprint Ignores `--force-consensus-evals` (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L285-L305, L5708-L5785`
- **Evidence:** `p4_config_seed_fingerprint` hashes `cfg`, `seed`, `suite`, `upstream`, and `P4_FINGERPRINT_SCHEMA`, omitting `args.force_consensus_evals`, and `_resume_ok` (`L5774-L5780`) reuses any matching seed JSON.
- **Impact:** Running `run_p4_all_gemma{2,3}.py --resume --force-consensus-evals` atop a default BF16 run marks every BF16 JSON `"current"` and silently skips recomputation.
- **Fix:** Include `"force_consensus_evals": bool(args.force_consensus_evals)` inside the fingerprinted payload (or merge it into `cfg["eval_policy"]` before fingerprinting).
- **Falsifies:** `--force-consensus-evals` is merged into `cfg` prior to `_expected_seed_fp`.

### [P4-7] Stateful `_ctx` Leak and Silent `TokenDecayGate` No-Op in `RoutedPerTaskTailLoRA` (`HIGH` | `BUG`)
- **Location:** `plasticity/baselines_p4.py:L873-L895, L927, L989-L1015`; `plasticity/dark_matter_audit.py:L1199-L1208`
- **Evidence:** (1) `RoutedPerTaskTailLoRA.forward` (`L1013`) and `forward_active_task_train` (`L1001`) set `self._ctx = (idx, gate)` and never clear it after the tail pass; `_RoutedLoRALinear.forward` (`L876-L884`) consumes `owner._ctx` on every tail call while attached. (2) `RoutedPerTaskTailLoRA` declares `self.token_decay: TokenDecayGate | None = None` (`L927`) without implementing `set_token_decay`, `set_autoregressive_context`, or `forward_delta`. In `generate_grafted_with_decay` (`dark_matter_audit.py:L1199-L1208`), `mod(h, cm)` returns `h` unchanged while writing undecayed `gate` to `self._ctx`, so `dh == 0` and `_RoutedLoRALinear` applies undecayed LoRA at every generated token.
- **Impact:** Subsequent tail forwards while attached either corrupt outputs with stale `_ctx` or raise `RuntimeError` (`L881`), and pairing `RoutedPerTaskTailLoRA` with `TokenDecayGate` silently disables token decay.
- **Fix:** Clear `self._ctx = None` via a context manager or post-tail hook; implement `set_token_decay` / `set_autoregressive_context` to scale `gate` inside `RoutedPerTaskTailLoRA.forward` (or raise `NotImplementedError` when `decay_gate is not None`).
- **Falsifies:** `_RoutedLoRALinear` clears `owner._ctx` on the last tail layer or `RoutedPerTaskTailLoRA` scales `gate` by `token_decay`.

### [P4-8] Hardcoded `atoms_per_task` (`[64]`), `m_grid_all` Omissions, and `multilayer_sae_m64` Name Break Config-Driven Runs (`HIGH` | `CONFIG-WIRING` | spot-checked)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L2552, L2564-L2565, L4051-L4054, L4075, L5765, L5913`; `llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py:L585`
- **Evidence:** `run_suite_c3_seed` passes `atoms_per_task=int(c3_cfg["atoms_per_task"])` (`L4054`) then hardcodes `recruited_atoms_primary[t_idx][64]` (`L4075`, also `run_r2_verify_p3_p4.py:L585`); `m_grid_all` (`L5913`) omits `suite_c3.atoms_per_task` and `suite_c1.multilayer_m`; `L2564-L2565` hardcodes arm key `"multilayer_sae_m64"` despite `ml_m = int(c1_cfg.get("multilayer_m", 64))`; `build_suite_c3_stream(suite_a)` (`L5765`) ignores `c3_cfg["n_tasks"]`.
- **Impact:** Non-default `atoms_per_task` or `multilayer_m` causes `KeyError`, shape-mismatch `ValueError` at `populate_task_slot:L748`, or mislabeled `multilayer_sae_m64` outputs.
- **Fix:** Add `atoms_per_task` and `multilayer_m` to `m_grid_all`, replace `[64]` with `[int(c3_cfg["atoms_per_task"])]` in both files, parameterize `f"multilayer_sae_m{ml_m}"`, and validate `len(c3.tasks) == int(c3_cfg["n_tasks"])`.
- **Falsifies:** `atoms_per_task` and `multilayer_m` are enforced as constants equal to `64`.

### [P4-9] Unread YAML Config Keys and Hardcoded Overrides Across All Four `p4_*.yaml` Files and Preflight (`HIGH` | `CONFIG-WIRING`)
- **Location:** `configs/p4_*.yaml`; `plasticity/p4_runner_core.py:L281,L551-L585,L1824,L2732,L2743-L2744,L3457,L4168-L4179,L5895-L5905,L6012-L6020`; `scripts/run_p4_phase0_preflight.py:L41,L400-L407,L567,L612,L634-L651`
- **Evidence:** Unread YAML keys across all four `p4_*.yaml` files: `experiment.preflight_dir`, `model.primary_sae.layers`, `model.{primary_sae,control_saes[*]}.{apply_b_dec_to_input,center_input_mean}` (never asserted despite preflight table `L567` printing `Exact flags | PASS`), `model.auditors` (`BlindCrossFamilyEvaluator` uses hardcoded defaults), `suite_c{1,2,3}.max_target_tokens`, `suite_c3.max_length`, `suite_c2.gen_batch_size` (`L3457` hardcodes `8`), `stats.seed_ddof`, and `stats.alpha`. Hardcoded overrides: `verify_decay_4tok_parity:L1824` hardcodes `+ 3` instead of `s0`; `decay_gate_s0:L2732` hardcodes `mode="exponential"` and omits `min_alpha_cutoff`; preflight hardcodes `num_threads=8` (ignoring YAML `6`), skips `control_saes[1]` (`gs1_16k_l0_71`), and prints `"Gemma-3-1B PASS"` / `"Gemma-2-2B PASS"` (`L636, L646`) unconditionally before checking `g3_go`/`g2_go`.
- **Impact:** Editing those YAML keys silently does nothing (or trips parity assertions); preflight exceeds the 6-core thread budget, skips verifying one control SAE, and logs `PASS` even on `NO-GO`.
- **Fix:** Wire all live YAML keys into code, assert SAE flags against YAML in `load_model_saes_from_cfg`, verify every `control_saes` entry in preflight, gate preflight `PASS`/`FAIL` logs on `g3_go`/`g2_go`, parameterize `verify_decay_4tok_parity` by `s0`/`max_target_tokens`, and drop redundant keys.
- **Falsifies:** Any downstream reader consumes these keys outside audited Paper 4 code.

### [P4-10] Emergency `> 300.0` Logit Fallback Bypasses `SafeTailEvaluator` Verification, Counters, and Event Logging (`MEDIUM` | `BUG`)
- **Location:** `plasticity/p4_runner_core.py:L1105-L1130, L1200-L1226, L1836-L1844`; `plasticity/dark_matter_audit.py:L722-L737, L840-L866`
- **Evidence:** Three callers mutate `safe_eval.stats["triggered"]` and `fp32_lm_head_fallbacks` directly and run a single unverified `_run_tail_once(..., fp32_lm_head=True)`, skipping `fp32_fallback_verified`/`fp32_fallback_unverified` and `_log_event`, while `SafeTailEvaluator._check_anomaly` never checks `abs().max() > 300.0`.
- **Impact:** Breaks guard counter invariants, drops anomaly events from provenance, and leaves triggered FP32 fallbacks unverified.
- **Fix:** Move `abs().max() > 300.0` into `SafeTailEvaluator._check_anomaly` so all anomalies flow through `forward_tail_safe`.
- **Falsifies:** `snapshot_stats` and reports do not rely on `fp32_fallback_verified` accounting or event completeness.

### [P4-11] Suite C2 Missing Stage-2 Controls, Non-Atomic `leaky_ste_eps` Mutation, and Minor C3/Preflight Edge Bugs (`MEDIUM` | `BUG`)
- **Location:** `plasticity/p4_runner_core.py:L1700-L1728, L2902-L2925, L3792-L3870, L3886-L3931, L4489, L5997-L6002`; `scripts/run_p4_phase0_preflight.py:L136, L272, L339, L443, L511, L573-L575`
- **Evidence:** (1) `run_suite_c2_seed` omits `persistence_windows` and `"controls": ctl` from `c2_seed_*.json` even when `controls.token_decay_persistence=True`. (2) `train_shared_bank_task` and `_compute_c3_mechanistic_grad_audit` mutate `smod.cap.leaky_ste_eps` without `try...finally`. (3) `P4-H2` kill check (`L4489`) uses `mean(kv_dec_rep3) >= mean(kv_rep3)`, firing `NO-GO` on a `0.0 == 0.0` tie. (4) `run_p4_cli:L5997-L6002` omits `attach_fingerprint` on `consensus_verify/c3_seed_*.json`. (5) Preflight caches `wiki_eval.base_logits` in single-pass BF16 while `natural_dormancy_check` uses `force_consensus=True`, and `L575` duplicates `L573`'s off-topic KL row with contradictory `PASS/WARN`.
- **Impact:** Missing C2 persistence controls, false `P4-H2` failure on `0.0` repetition tie, unfingerprinted C3 verification JSONs, and preflight single-pass BF16 glitch risk.
- **Fix:** Add `persistence_windows` + `"controls"` to C2, wrap `leaky_ste_eps` in `try...finally`, tighten `L4489` to `>` (or require `mean(kv_rep3) > 0`), call `attach_fingerprint` for C3 verify, use `force_consensus=True` for preflight `wiki_eval.base_logits`, and remove duplicate `L575`.
- **Falsifies:** Stage-2 persistence controls are intentionally C1-only (and documented as such).

### [P4-12] `run_p4_plasticity_diag.py` Self-Fails Its Own `audit_zero_leaks` Gate and Contains Multiple Legacy Drift Bugs (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L224, L383, L417, L454, L468-L490, L555-L559, L1113, L1331-L1481, L2154-L2168, L2465, L2547-L2548, L2585-L2589, L3366-L3371`
- **Evidence:** (1) `write_markdown_report:L2465` emits a standalone `"---"` line that `audit_zero_leaks:L2587` rejects as `"em_dash"`, guaranteeing `zero_leak_pass == False`. (2) `_off_ppl_ratio` omits right-pad `attention_mask` masking. (3) `fit_layer_background_stats` fits on all of `off_dorm`, leaking `x_cal`. (4) `run_step6_cross_family_audit` computes `rep3` on prompt+completion, computes external NLLs twice, and gates/reports only `pythia_160m`. (5) Evals/base caching run single-pass BF16 (`force_consensus=False`). (6) `populate_task_slot:L1113` lacks rank-deficiency zero-padding, and `deserialize_genome:L224` crashes on dict-keyed checkpoints.
- **Impact:** Even after fixing `[P4-4]`, the diagnostic script fails its own hygiene gate, leaks calibration data into SAE stats, scores `<pad>` tokens, and misses F2 consensus fixes.
- **Fix:** Replace duplicated classes/helpers with direct imports from `llm_efe_picbreeder.plasticity` and delete the `"---"` line at `L2465`.
- **Falsifies:** `run_p4_plasticity_diag.py` is deprecated/archived rather than runnable.

### [P4-13] `analytic_isotropic_null` Overestimates `E[cos psi]` via Jensen's Inequality (`MEDIUM` | `MATH-STATS`)
- **Location:** `plasticity/dark_matter_audit.py:L82-L90, L111, L170, L181-L184`; `plasticity/p4_runner_core.py:L4707, L4842-L4847`
- **Evidence:** `analytic_isotropic_null` sets `null_cos = math.sqrt(r / d)` (RMS `sqrt(E[cos^2 psi])`), which strictly exceeds exact `E[cos psi] = exp(lgamma((r+1)/2) + lgamma(d/2) - lgamma(r/2) - lgamma((d+1)/2))` by Jensen's inequality (~20.2% high at `r=1`, ~3.2% at `r=8`, ~0.4% at `r=64`). `dark_matter_audit.py:L111` claims this is the exact isotropic null, and `P4-H5` (`L4842-L4847`) gates `both_above_null` on `cos_psi - sqrt(r/d) > 0`. (`null_sin2 = 1 - r/d` is exact.)
- **Impact:** Slightly conservative `cos_psi_excess_over_null` and `P4-H5` gate (especially at small `r`), plus inaccurate exact-null claim in `dark_matter_audit.py`.
- **Fix:** Compute exact Beta expectation via `lgamma` as `null_cos` (retaining `null_cos_rms = math.sqrt(r / d)` optionally), or gate `P4-H5` on exact linear `cos^2 psi = 1 - sin^2 psi` vs `r / d`.
- **Falsifies:** Downstream proofs explicitly define `null_cos` as RMS `sqrt(E[cos^2 psi])`.

### [P4-14] Step-0 Gradient Spike (`O(n_ref / eps) ~ 1e7-1e9`) in `NormMatchedFreeResidualGraft` (`MEDIUM` | `MATH-STATS`)
- **Location:** `plasticity/kv_residual_graft.py:L61, L268-L278, L346-L384`; `plasticity/p4_runner_core.py:L1462-L1464`
- **Evidence:** `FreeResidualTaskValueModule` zero-initializes `W_val` (`L61`). At step 0, `dh_free == 0`, so `match_edit_norm` (`L380-L381`) divides by constant `eps = 1e-6`, multiplying step-0 gradients by `n_ref / 1e-6 ~ 1e7-1e9`. `p4_runner_core.py:L1463` masks this via `clip_grad_norm_(..., 2.0)`, but any caller without tight clipping suffers an immediate `1e14` Adam `v_t` spike freezing learning.
- **Impact:** Fragile training dynamics for the Stage-2 `norm_matched_free` control outside tight gradient clipping.
- **Fix:** Initialize `W_val` for `NormMatchedFreeResidualGraft` with small isotropic noise (`1e-3 / sqrt(d)`) while gating `dh == 0` where `n_ref == 0`.
- **Falsifies:** `W_val` is non-zero initialized before step 0 or `match_edit_norm` normalizes step-0 gradients.

### [P4-15] `GRACEAdapter` vs `GraceCosineBallGate` Geometry Divergence and Docstring Mismatch (`MEDIUM` | `MATH-STATS`)
- **Location:** `plasticity/baselines_p4.py:L65-L67, L84, L111-L116, L229-L237`; `plasticity/trigger_routing.py:L448-L615`
- **Evidence:** `GRACEAdapter` (`L84, L111-L116`) defaults `center_by_bg_mean=True` (centering residual streams by `mu_off`), whereas `GraceCosineBallGate` (`trigger_routing.py:L448-L615`, used in C1/C2 routing ablations and `N=16` scaling) computes balls on uncentered `unit_norm_h(h)`. Separately, `GRACEAdapter` docstring (`L65-L67`) claims conflict shrinkage halves radius to `0.5 * ||k_new - k_old||_2`, whereas `L231` shrinks to `0.95 * d_p` (relying on Voronoi `argmax`).
- **Impact:** Comparing `grace_codebook` against `grace_tight_key`/`grace_loose_key` conflates background centering with write-space/deferral differences, and the docstring misstates the conflict-shrinkage factor.
- **Fix:** Expose and match `center_by_bg_mean` across both classes (or document explicitly in metadata), and fix `baselines_p4.py:L65-L67` to state `0.95 * d_p` with Voronoi tie-breaking.
- **Falsifies:** Intentional design separates centered vs uncentered geometries (docstring contradiction at `L65-L67` still remains).

### [P4-16] Redundant Prefix Passes, Unmasked Full-Batch Baseline Projections, and Repeated Auditor/Router Compute (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `plasticity/p4_runner_core.py:L820-L850, L5941-L5950, L6021-L6024`; `plasticity/baselines_p4.py:L807-L812, L887-L893`; `plasticity/dark_matter_audit.py:L1468-L1474`; `plasticity/kv_residual_graft.py:L402-L406`; `scripts/run_p4_phase0_preflight.py:L267-L268`
- **Evidence:** (1) `_pad_split_to_seq_len` reruns ~19 full model prefix passes solely to right-pad zeros onto causal hidden states. (2) `RoutedPerTaskLoReFTGraft.forward_delta` (including per-task `qr`) and `_RoutedLoRALinear.forward` project full `(B, S, d)` for every active task (up to 12x in C2) instead of gathering active rows via `index_select`. (3) `BlindCrossFamilyEvaluator.evaluate_generations` recomputes Pythia-160M/GPT-2 NLLs over identical dormant `off_full` completions 10+ times/seed. (4) `NormMatchedFreeResidualGraft.forward_delta` calls `self.router.route(h_at_hook)` twice. (5) Preflight extracts unused `h17` and `h22`.
- **Impact:** Significant avoidable CPU wall-time overhead across Gemma-2-2B/Gemma-3-1B caching, C2 routed baselines, blind audits, and preflight.
- **Fix:** Right-pad cached tensors directly in `_pad_split_to_seq_len`; index active rows and cache `R` in eval mode for routed LoReFT/LoRA; memoize auditor NLLs by `(auditor_key, text)`; route once in `NormMatchedFreeResidualGraft`; remove dead `h17`/`h22` extraction.
- **Falsifies:** Right-padding alters causal Gemma RoPE hidden states or `RoutedPerTaskLoReFTGraft` already gathers active positions.

### [P4-17] Extreme Monolith Size and Duplicated Core Logic Driving Code Drift (`MEDIUM` | `IMPROVEMENT`; spot-check correction applied)
- **Location:** `llm_efe_picbreeder/src/llm_efe_picbreeder/plasticity/p4_runner_core.py:L1-L6121` (270 KB); `llm_efe_picbreeder/scripts/run_p4_plasticity_diag.py:L1-L3512` (165 KB)
- **Evidence:** `p4_runner_core.py` packs CLI, fingerprinting, caching, 8 training loops, C1/C2/C3 suites, blind audits, hypothesis verdicts, plotting, and reporting into one 6,121-line module. `run_p4_plasticity_diag.py` duplicates ~1,800+ lines of `plasticity/` classes and helpers (`DynamicModularSAEGraft`, `KVFreeResidualGraft`, `SharedBankPlasticityRouter`, `BlindCrossFamilyEvaluator`, `fit_layer_background_stats`, `_off_ppl_ratio`), directly driving `[P4-4]` and `[P4-12]`. *(Spot-check correction: `run_p4_plasticity_diag.py:L326-L328` now imports `SafeTailEvaluator` from `dark_matter_audit`, so `SafeTailEvaluator` is no longer among the duplicated classes.)*
- **Impact:** High maintenance risk and recurring drift when fixes miss monolithic copies.
- **Fix:** Split `p4_runner_core.py` into focused submodules (`p4_caching`, `p4_training`, `p4_suites`, `p4_hypotheses`, `p4_reporting`, `p4_cli`) with thin re-exports, and make `run_p4_plasticity_diag.py` import shared components from `llm_efe_picbreeder.plasticity`.
- **Falsifies:** Single-file packaging constraints exist (`plasticity/` already has 8 modules).

### [P4-18] `_apply_eval_module` Omits `RoutedPerTaskLoReFTGraft` from `prompt_last_positions` Dispatch (`LOW` | `BUG`)
- **Location:** `plasticity/p4_runner_core.py:L1029-L1035`; `plasticity/baselines_p4.py:L821-L826`
- **Evidence:** `RoutedPerTaskLoReFTGraft.forward` accepts `prompt_last_positions`, yet `_apply_eval_module` (`L1029`) dispatches `prompt_last_positions` only for `(DynamicModularSAEGraft, KVFreeResidualGraft, GRACEAdapter, WISEAdapter)`.
- **Impact:** Dormant today (C2 runs `routed_loreft_r4_hybrid` without `TokenDecayGate`), but silently drops `prompt_last_positions` if paired with `TokenDecayGate`.
- **Fix:** Add `RoutedPerTaskLoReFTGraft` to the `isinstance` tuple at `L1029`.
- **Falsifies:** `RoutedPerTaskLoReFTGraft` does not support `TokenDecayGate` (contradicted by `baselines_p4.py:L768, L813-L825`).

### [P4-19] `token_decay_persistence` Re-Tokenizes Decoded Strings Instead of Slicing Exact Generated Token IDs (`LOW` | `IMPROVEMENT`)
- **Location:** `plasticity/p4_runner_core.py:L2912-L2925`; `plasticity/dark_matter_audit.py:L1256-L1270`
- **Evidence:** `p4_runner_core.py:L2913` decodes generated tokens and re-encodes `runner.tokenizer.encode(str(comp), add_special_tokens=False)`, where SentencePiece/BPE seam merges can shift token boundaries by +/-1 token relative to exact step-by-step `new_ids`.
- **Impact:** Minor +/-1 token boundary fuzz at the `[0, s0+1)` decay cutoff in Stage-2 persistence window audits.
- **Fix:** Add `return_token_ids: bool = False` to `generate_grafted_with_decay` and pass exact `new_ids` to `split_completion_windows`.
- **Falsifies:** Gemma SentencePiece round-trips all completion substrings with 100% token-count identity.

## Section J: Visual and LLM Test Suites (`test-auditor`)

**Scope:** All 49 test files (`tests/`: 27 files; `llm_efe_picbreeder/tests/`: 22 files) cross-checked against source modules, scripts, YAML configs, and PR #15-#29 git history.
**Unique Counts:** 19 findings (0 CRITICAL, 7 HIGH, 9 MEDIUM, 3 LOW | 8 BUG, 0 MATH-STATS, 0 CONFIG-WIRING, 1 OPTIMIZATION, 2 IMPROVEMENT, 8 TEST-GAP).

### [T1] Unmarked HuggingFace Foundation-Model Downloads in Non-`slow` Tests (`HIGH` | `BUG` | spot-checked)
- **Location:** `tests/test_multi_encoder.py:L109-L142`, `tests/test_picbreeder_preset.py:L226-L269`
- **Evidence:** `test_real_dinov2_clip_build_encoder_and_rff_observer` (`test_multi_encoder.py:L109`) instantiates live `facebook/dinov2-small` and `openai/clip-vit-base-patch32` models, and `test_picbreeder_exact_2gen_evolution_smoke` (`test_picbreeder_preset.py:L226`) runs `EvolutionRunner` on `configs/picbreeder_exact_rff.yaml` (loading `dinov2`). Neither carries `@pytest.mark.slow`.
- **Impact:** `pytest -m "not slow"` still downloads/loads DINOv2 and CLIP on CPU, breaking offline/CI runs.
- **Fix:** Decorate both tests with `@pytest.mark.slow` (and optionally add a fast `PixelEncoder`-backed 2-gen preset smoke test).
- **Falsifies:** Both tests mock `build_encoder` or skip automatically when models are absent.

### [T2] Vacuous Seed-Independence Test Passes `seed=42` Twice (`HIGH` | `BUG` | spot-checked)
- **Location:** `llm_efe_picbreeder/tests/test_p3_suite_a_unified.py:L389-L394`
- **Evidence:** `test_generation_audit_prompts_are_fixed_and_do_not_depend_on_dataset_seed` calls `build_suite_a_dataset(seed=42, use_wikitext=False)` twice identically (`L390` and `L391`), testing only determinism rather than seed independence.
- **Impact:** Any regression where `build_fixed_gen_audit_prompts` varies with `dataset_seed` passes undetected.
- **Fix:** Pass `seed=137` on the second call and assert `a == b`.
- **Falsifies:** `build_suite_a_dataset` ignores `seed` completely across all splits.

### [T3] Shift-Invariant Fake Logits & Uncovered Conditional-Dormancy Contract in Paper 4 Preflight Tests (`HIGH` | `BUG`)
- **Location:** `llm_efe_picbreeder/tests/test_audit_p3_p4_regressions.py:L2340-L2387`, `llm_efe_picbreeder/tests/test_p4_conditional_dormancy.py:L1-L54`
- **Evidence:** (1) `_FakeSafeEval.forward_tail_safe` (`L2348`) adds a 0-D scalar equally across all vocab logits; because `compute_kl_divergence` applies `F.log_softmax(..., dim=-1)`, softmax shift invariance makes the resulting KL identically zero regardless of `shift`. (2) `test_preflight_natural_dormancy_fails_when_router_leaks_on_offtopic_text` (`L2377-L2386`) marks every passage active, failing solely because `quiet` is empty rather than because of KL drift or inactive-token edits. (3) `test_p4_conditional_dormancy.py` unit-tests only `conditional_dormancy_verdict`, never calling `natural_dormancy_check`.
- **Impact:** Regressions in `natural_dormancy_check`'s inactive-token or per-passage KL wiring pass undetected.
- **Fix:** Perturb logits non-uniformly across vocab indices in `_FakeSafeEval`, and add end-to-end `natural_dormancy_check` tests for mixed active+quiet passing, inactive-token edit leak failing, and trigger-free KL drift failing.
- **Falsifies:** `compute_kl_divergence` is not shift-invariant across vocab logits.

### [T4] Zero Test Coverage for Gemma-2/Gemma-3 Suite B Distillation (`no_grad`) and Summary Writers (PR #23 & PR #26 Crash Surface) (`HIGH` | `TEST-GAP`)
- **Location:** `scripts/run_p3_suite_b_gemma2.py:L520-L548,L1093-L1150,L3997-L4500`; `scripts/run_p3_suite_b_gemma3.py:L3671-L3900`; `tests/test_p3_suite_b_unified.py`
- **Evidence:** Zero test references exist across `llm_efe_picbreeder/tests/*.py` to `distill_random_sparse_to_t0_parity` (PR #23 `@torch.no_grad()` crash), `rich_paired_stats`, `write_summary_csv`, or `write_markdown_report` (PR #26 `KeyError: 'diff_mean'` crash) for either Gemma-2 or Gemma-3 Suite B.
- **Impact:** Autograd or schema regressions in Suite B distillation and report writers survive pytest and crash hours into a full run.
- **Fix:** Add synthetic-tensor unit tests calling `distill_random_sparse_to_t0_parity(..., steps=3)` (asserting weight updates) and `rich_paired_stats -> write_summary_csv + write_markdown_report` for both scripts.
- **Falsifies:** Existing tests invoke those four Suite B script functions.

### [T5] Empty Dicts in Phase 3 Report Test Bypass Paired & Naive-Trap Tables (PR #19 Crash Surface) (`HIGH` | `TEST-GAP`)
- **Location:** `llm_efe_picbreeder/tests/test_audit_llm_core_regressions.py:L553-L595`
- **Evidence:** `test_phase3_h2_gate_and_report_render` (`L583-L586`) sets `"paired_vs_full": {}` and `"naive_sae_trap_summary": {}`, skipping both loops where PR #19 fixed `KeyError: 'wins'` -> `p["a_wins"]` (`run_phase3_sae_eot_ablation.py:L2806,L2910`).
- **Impact:** Leaves the schema contract between `paired_comparison` and `render_phase3_markdown_report` untested.
- **Fix:** Populate `paired_vs_full` using real `paired_comparison(...)` outputs and populate `naive_sae_trap_summary`, asserting non-empty rendered win ratios.
- **Falsifies:** Another test invokes `render_phase3_markdown_report` with populated paired and naive-trap dicts.

### [T6] Untested `--resume-interrupted` Retry Flow (PR #19), `OutputMirror`, `StateLock`, and Stale `SUPPLEMENTARY_STEPS` Drift (PR #26) (`HIGH` | `TEST-GAP`)
- **Location:** `tests/test_run_all_reruns.py:L482-L485`; `scripts/run_all_reruns.py:L895-L925,L1095-L1124,L1341-L1350,L1435-L1455`; `scripts/launch_supplementary.ps1:L56-L63`
- **Evidence:** Zero tests exercise `--resume-interrupted` (PR #19), `OutputMirror` (`--output-root`), `StateLock` contention/`--break-lock`, or `--check-only`/`--status`/`--allow-*` flags. Additionally, `SUPPLEMENTARY_STEPS` (`L482-L485`) still lists `"p1_sanity_checks"` and `"p1x_factorial_ufr"`, both removed from `launch_supplementary.ps1` in PR #26.
- **Impact:** Multi-day orchestrator recovery paths can break silently (indeed `[S3]` and `[S4]` went undetected), and tests validate a stale supplementary step list.
- **Fix:** Add targeted tests for `--resume-interrupted`, `OutputMirror`, and `StateLock`, and parse `$Steps` directly from `scripts/launch_supplementary.ps1`.
- **Falsifies:** Existing tests in `test_run_all_reruns.py` cover those flows or parse `launch_supplementary.ps1`.

### [T7] Untested `selector_ufr.audit_genome_against_twins` FP32 Roundoff-Tolerance Branch & `--reaggregate` CLI/Idempotency (PR #27 & PR #28) (`HIGH` | `TEST-GAP`)
- **Location:** `diagnostics/selector_ufr.py:L375-L387`; `scripts/run_selector_ablated_ufr.py:L348-L392,L425-L445`; `tests/test_twin_parity_p1.py:L233-L282`; `tests/test_layerize.py:L414-L423`
- **Evidence:** No test triggers `audit_genome_against_twins`'s `if max_diff >= 1e-4:` branch for either accept (`<= 4 * fp32_sensitivity`) or reject (`AssertionError`), nor second-invocation backup idempotency (`if not backup.exists()`) or `main(["--reaggregate", ...])`.
- **Impact:** Regressions in PR #27/#28 FP32 gating or `--reaggregate` CLI handling can pass pytest undetected.
- **Fix:** Add monkeypatched accept/reject unit tests on `audit_genome_against_twins`, plus a double-run idempotency test and `main(["--reaggregate", ...])` test.
- **Falsifies:** Existing tests enter `max_diff >= 1e-4` inside `audit_genome_against_twins`.

### [T8] Import-Time and Unrestored PyTorch Thread-Count, Environment-Variable, and Module-Global Leaks (`MEDIUM` | `BUG`; partial overlap with `[S14]`)
- **Location:** `tests/test_wide_control.py:L40`, `tests/test_stage1_visual_fixes.py:L84`, `llm_efe_picbreeder/tests/test_stage2_p4_controls.py:L42`, `test_p3_suite_a_unified.py:L41,L53,L413`, `test_p3_suite_b_unified.py:L31`, `test_stage2_p3_controls.py:L51`, `test_audit_p3_p4_regressions.py:L1168,L1547,L1913,L2173,L2240`
- **Evidence:** Collection-time and test-body `torch.set_num_threads(...)`, `matplotlib.use("Agg")`, `P.configure_runtime(...)` (`_RT`), transitive top-level `os.environ`/thread mutations when `importlib`-loading scripts (`run_p3_suite_b_gemma2.py`, `run_p4_phase0_preflight.py`, `run_p4_plasticity_diag.py`, `run_r2_verify_p1.py`, see `[S14]`), and 15+ unrestored `sys.modules` injections leak state across tests.
- **Impact:** Test execution order changes CPU thread counts (destabilizing timing tests like `[T11]`), mutates env vars, and leaves stale `_RT` globals.
- **Fix:** Remove import-time `torch.set_num_threads`; add an autouse `conftest.py` fixture restoring thread count, `os.environ`, and `_RT`; guard script top-level pinning under `if __name__ == "__main__":`.
- **Falsifies:** Pytest isolates every test file in a separate subprocess (not configured in `pyproject.toml`).

### [T9] Unscoped Global RNG Mutation (`torch.manual_seed`) Paired with Unseeded Random Calls (`MEDIUM` | `BUG`)
- **Location:** `tests/test_audit_regressions.py:L169`, `tests/test_stage2_p1_controls.py:L512`, `llm_efe_picbreeder/tests/test_audit_llm_core_regressions.py:L427`, `test_audit_p3_p4_regressions.py:L110,L153,L482,L1719-L1952`, `test_p3_grafting.py:L138-L924`, `test_p4_plasticity.py:L136,L162,L327`, `test_phase0.py:L52-L755`, `test_stage2_p4_controls.py:L66,L214-L237`, `test_track2_engine.py:L155,L1023`
- **Evidence:** 30+ unscoped global `torch.manual_seed(...)` calls across 12 test files coexist with unseeded global-RNG draws (`test_p3_grafting.py:L833,L901,L924`, `test_p4_plasticity.py:L327`, `test_phase0.py:L141`, `test_stage2_p4_controls.py:L214,L230,L237`).
- **Impact:** Order-dependent pass/fail flakiness under `-k` filtering or randomized test ordering.
- **Fix:** Use explicit local `torch.Generator` instances and add an autouse `conftest.py` fixture saving/restoring RNG state via `torch.random.fork_rng()`.
- **Falsifies:** All random draws use explicit local generators or an autouse RNG fixture already exists (neither suite has `conftest.py`).

### [T10] CWD-Dependent Config Path & Cross-Test-File Imports Break Non-Root / `importlib` Invocation (`MEDIUM` | `BUG`)
- **Location:** `tests/test_branching_efe.py:L239`, `tests/test_stage2_p1_controls.py:L370`, `llm_efe_picbreeder/tests/test_stage2_p4_controls.py:L348-L354`
- **Evidence:** `test_branching_efe.py:L239` loads relative `"configs/semantic_branching_efe.yaml"`; `test_stage2_p1_controls.py:L370` runs `import test_cascading_exaptation` (breaks under `--import-mode=importlib`); `test_stage2_p4_controls.py:L348-L354` executes the entire 2,462-line `test_audit_p3_p4_regressions.py` via `importlib` on every `_mock_runs` call.
- **Impact:** Fails when invoking pytest outside repo root or with `--import-mode=importlib`, and repeatedly re-executes a 2.4k-line test file.
- **Fix:** Resolve config via `Path(__file__).resolve().parents[1]`, and move shared mock builders into `tests/_helpers.py` / `llm_efe_picbreeder/tests/_helpers.py`.
- **Falsifies:** Pytest is supported only from repo root with `prepend` mode and `_mock_runs` is cached.

### [T11] Flaky Wall-Clock Latency & Subprocess-Sleep Overlap Assertions (`MEDIUM` | `BUG`)
- **Location:** `llm_efe_picbreeder/tests/test_phase0.py:L436`, `test_track2_substrate.py:L410-L411`, `test_track2b_dsl.py:L149`, `tests/test_run_all_reruns.py:L310-L416`
- **Evidence:** Tight wall-clock assertions (`< 5.0 ms` float64 BatchBALD, `< 0.5 ms` per genome/program, `< 15.0 ms` batch) and `0.2-0.6 s` real subprocess sleep-overlap checks (`assert 2 <= _max_concurrency(iv) <= 3`).
- **Impact:** Spurious failures on Windows (where Python process spawn routinely takes 0.25-0.5 s under load or after `[T8]` cuts threads to 2).
- **Fix:** Mark strict micro-benchmarks `@pytest.mark.slow` (or relax limits 5-10x) and replace fixed-sleep overlap tests with deterministic file-barrier synchronization.
- **Falsifies:** Tests run exclusively on idle benchmark hardware with `< 50 ms` spawn latency.

### [T12] Weak & Tautological Assertions: Pure-Math Checks, Conditional Contract Branching, Forced Thresholds, and `ImportError` Stub (`MEDIUM` | `IMPROVEMENT`)
- **Location:** `llm_efe_picbreeder/tests/test_p4_plasticity.py:L217-L240,L280-L296,L429-L432,L505,L560,L771,L1027`, `test_audit_p3_p4_regressions.py:L2411-L2415`, `test_stage2_p4_controls.py:L380`, `test_track2_engine.py:L733-L735`, `tests/test_observers.py:L19-L26`
- **Evidence:** (1) Pure local math assertions calling zero production code (`test_p4_plasticity.py:L217-L240,L280-L296,L429-L432`). (2) Tautological `if "--force-consensus-evals" in supported ... else: raises(SystemExit)` (`L2411-L2415`) passing even if CLI flags are removed. (3) Forced thresholds (`fill_(1e6)` / `fill_(-10.0)`) instead of testing calibrated deferral (`L505, L560, L771, L1027`). (4) Permissive `is None or "mean" in ...` (`L380`). (5) Guarded `if res.burst_records[0].target_concept == "concept_0":` (`L733-L735`). (6) Silent `ImportError` local stub for `EncodedBatch` (`test_observers.py:L19-L26`).
- **Impact:** Regressions in CLI flags, calibrated routing, analytic null reporting, and encoder exports can pass silently.
- **Fix:** Assert unconditionally that required CLI flags and analytic-null dicts exist, test actual `HybridSAEKeyGate` overshoot and natural calibrated thresholds, remove silent `if` skips, and delete the `ImportError` stub.
- **Falsifies:** Those behaviors are intentionally optional in production contracts.

### [T13] Explorer App Tests Miss PR #29 `outputs/paper1/` Preference & Only Exercise Flat `outputs/` Fallback (`MEDIUM` | `TEST-GAP`)
- **Location:** `tests/test_explorer_app.py:L148-L226, L291-L343, L469-L494`; `src/efe_picbreeder/app/server.py:L253-L257, L315`
- **Evidence:** `test_explorer_app.py` builds only a flat `outputs/hero_run/...` fixture with no `outputs/paper1/` directory, never verifies `c["path"].startswith("outputs/paper1/")`, and never tests Windows-backslash traversal (`..\README.md`) in `/api/artifact`.
- **Impact:** The primary PR #29 layout is unexercised across `/api/checkpoints`, `/api/gallery`, and `/api/artifact`.
- **Fix:** Parametrize fixtures over both `outputs/paper1/` (including precedence over flat siblings) and legacy `outputs/`, and test `..\README.md` traversal rejection.
- **Falsifies:** `test_explorer_app.py` creates `outputs/paper1/` in any test case.

### [T14] Untested Paths in `factorial_ufr.py` & `run_factorial_ufr.py` (PR #21-#22): Open-Ended EFE Cells, `ProcessPoolExecutor` Workers, and Full `main()` Pipeline (`MEDIUM` | `TEST-GAP`)
- **Location:** `diagnostics/factorial_ufr.py:L573,L788,L814,L864,L1096`; `scripts/run_factorial_ufr.py:L252-L490`; `tests/test_factorial_ufr.py:L1-L561`
- **Evidence:** Zero tests invoke `open_ended_config`, `run_open_ended_efe`, `load_lineage_winner`, `load_object_genome`, `training_units`, `metric_units`, `collect_records`, `h4_block`, `run_units(..., workers>1)`, or `run_factorial_ufr.main()`.
- **Impact:** Open-ended EFE cells, Windows `spawn` pickling in `ProcessPoolExecutor`, and `main()` CLI orchestration have zero regression coverage.
- **Fix:** Add a tiny-budget `PixelEncoder` end-to-end test covering open-ended cells, `main()`, `h4_block`, and `workers=2` on Windows `spawn`.
- **Falsifies:** Existing tests call `run_open_ended_efe`, `run_factorial_ufr.main`, or `workers > 1`.

### [T15] Zero Static/Mock Coverage for CUDA/AMP Branches, `launch_deterministic.py`, and 13 Unreferenced Source/Script Modules (`MEDIUM` | `TEST-GAP`)
- **Location:** `scripts/launch_deterministic.py`, `scripts/check_determinism.py`, `encoder/dinov2.py`, `encoder/clip_enc.py`, `diagnostics/visualize.py`, and 10 other unreferenced scripts (listed in Section K)
- **Evidence:** `test_run_all_reruns.py` checks only the string `"launch_deterministic.py"` in `--dry-run` output (never executing it, which missed `[S12]`); CUDA BF16/FP16 AMP selection and `check_determinism.py` have zero tests; 13 source/script files have 0 test hits across all 49 test files.
- **Impact:** Regressions in `launch_deterministic.py`, `check_determinism.py`, or CUDA AMP dtype selection are caught only during GPU runs.
- **Fix:** Add fast CPU unit tests with mocked `torch.cuda.is_available`/`is_bf16_supported` and subprocess echo checks for `launch_deterministic.py`, `check_determinism.py --device cpu --passes 2`, and encoder AMP selection.
- **Falsifies:** Existing tests import/invoke `launch_deterministic.py` or mock CUDA AMP branches in `dinov2.py`/`clip_enc.py`.

### [T16] Heavy Multi-Thousand-Step CPU Training Loops Inside Unmarked Non-`slow` Unit Tests (`MEDIUM` | `OPTIMIZATION`)
- **Location:** `llm_efe_picbreeder/tests/test_phase1_track1.py:L405-L457`, `tests/test_layerize.py:L200-L227`, `tests/test_weight_space.py:L138-L147`, `llm_efe_picbreeder/tests/test_track3_shared_bridge.py:L284-L293`, `test_audit_p3_p4_regressions.py:L907-L1160`, `test_stage2_p4_controls.py:L444-L580`
- **Evidence:** Unmarked non-`slow` tests execute up to 14,400 twin training steps (`test_phase1_track1.py`), 8,000 twin steps (`test_layerize.py`), 3,600 steps (`test_weight_space.py`), 2,000 steps (`test_track3_shared_bridge.py`), and two independent full 6-task synthetic Gemma-3 C1+C3 pipelines.
- **Impact:** Inflates default `pytest -m "not slow"` CPU wall time, discouraging frequent local runs.
- **Fix:** Shrink synthetic grid sizes/step counts/task counts for fast unit tests (or move full-budget convergence checks to `@pytest.mark.slow`) and share a module-scoped synthetic C1/C3 fixture.
- **Falsifies:** All six tests finish in `< 1 s` each on standard CPU hardware.

### [T17] Fragile `max_gen` Lookup in Local-Checkpoint Hero Test (`LOW` | `BUG`)
- **Location:** `tests/test_layerize.py:L374-L411`
- **Evidence:** Hardcodes `gen_0199.pt` / `gen_0149.pt` (`L380-L382`) while looking up `top_id` from `max_gen = max(int(e["gen"]) for e in lineage)` (`L394-L401`), raising `StopIteration` if `lineage.json` extends past the hardcoded checkpoint generation.
- **Impact:** Spurious `StopIteration` whenever local runs exceed gen 199/149.
- **Fix:** Match `ckpt_gen = int(ckpt["generation"])` against `lineage` (falling back to `ckpt["population"][0]`).
- **Falsifies:** `lineage.json` can never contain entries past `ckpt["generation"]`.

### [T18] Config-Hygiene Tests Omit 10-Seed Paper 3/4 YAMLs (`LOW` | `TEST-GAP`)
- **Location:** `llm_efe_picbreeder/tests/test_p3_grafting.py:L929-L947`, `llm_efe_picbreeder/tests/test_p4_plasticity.py:L974-L1002`
- **Evidence:** Both config-hygiene tests hardcode only the 5-seed YAML filenames, omitting `p3_gemma{2_2b,3_1b}_full_10seed.yaml` and `p4_gemma{2_2b,3_1b}_10seed.yaml` (so raw comments in 10-seed YAMLs are never scanned for path leaks).
- **Impact:** Path leaks or invalid flags in 10-seed Paper 3/4 YAMLs bypass hygiene checks.
- **Fix:** Glob `p3_*.yaml` and `p4_*.yaml` dynamically.
- **Falsifies:** Another test scans raw text/comments of all `*_10seed.yaml` files for path leaks.

### [T19] Extensive Helper/Fixture Duplication & Zero `conftest.py` Across 49 Test Files (`LOW` | `IMPROVEMENT`)
- **Location:** `tests/` (27 files) and `llm_efe_picbreeder/tests/` (22 files), specifically `test_audit_p3_p4_regressions.py:L1,L1525,L1880,L2218` and `test_stage2_p4_controls.py:L451-L536`
- **Evidence:** Neither test suite has a `conftest.py`; `importlib` script loaders are duplicated 18+ times, mock tokenizers/tiny Gemma builders 8+ times, synthetic dual encoders 5+ times, and `test_audit_p3_p4_regressions.py` (2,462 lines) concatenates four standalone files and duplicates ~120 lines of 6-task C1+C3 setup with `test_stage2_p4_controls.py`.
- **Impact:** Mock fixes (such as `[T3]` and `[T8]`) must be patched in many places, obscuring ownership.
- **Fix:** Add `tests/conftest.py` and `llm_efe_picbreeder/tests/conftest.py` with autouse thread/env/RNG guards, one shared `load_script(path)` utility, and shared fixtures; split `test_audit_p3_p4_regressions.py` by paper/suite.
- **Falsifies:** Shared `conftest.py` or helper fixture modules already exist.

## Section K: Checked and Clean Summary & Aggregated Coverage Gaps

### Checked and Clean Summary

- **Paper 1 Core Math, CPPN-NEAT, Encoders & Observers (`p1-math-core`):** Multi-scale RFF-BLR scaling, float64 Woodbury triangular Cholesky downdate (VC-20), BALD formula, and VC-04 non-finite masking (`rff_blr.py`); Exact GP prior/noise matching (`exact_gp.py`); RND orthogonal init, population-variance BALD upper bound, and Seitzer et al. (2022) `beta`-NLL (`rnd_ensemble.py`); Algorithm R stratified reservoir sampling (`replay.py`); EoT broad log-odds and view-consistent `eot_margin` (`semantic_efe.py`); CPPN-NEAT cycle prevention across enabled+disabled edges, double-split guard (VC-13), topological depths, and activation formulas (`genome.py`, `neat.py`, `activations.py`); `CPPNRenderer` depth-ordered batching and branchless `hsv_to_rgb` (`renderer.py`); Gumbel-top-M Plackett-Luce sampling and adaptive beta solver (`selection.py`); sub-pixel jitter grids and `MultiBackboneEncoder` 50/50 spherical dispersion (`encoder/*`); Holm step-down correction and `_BUILTIN_PRESETS` vs `presets.yaml` alignment (`stats.py`, `seeds.py`).
- **Paper 1 Engines, Explorer & Diagnostics (`p1-engines`, `p1-diagnostics`):** PR #29 `ExplorerState.outputs_dir` preference for `outputs/paper1/` and path-traversal checks (`server.py`); NEAT ID rebasing (`rebase_burst_genome_to_outer_tracker`), matched-injection parity (`matched_injection.py`), branching+burst slot protection, and zero-mutation clone cascade gating (`cascading_exaptation.py`); Hybrid EFE `0 * (-inf)` guards and `beta` scale invariance (`hybrid_efe.py`); HTTP locks, `safe_load_checkpoint` allowlist, and Windows lingering socket close (`server.py`); detached `.clone()` on archive checkpoints; `LayerizedCPPN._compile_from_genome` DAG-to-MLP porting and non-mutation; `GrowingCPPN.insert_next` function-preserving insertion and NEAT scheduled growth/edge caps (`factorial_ufr.py`); disjoint prompt/view sets in `heldout_critic.py`; `rank_fidelity.py` variance decomposition and average ranks; float64 Chan parallel covariance and `effective_rank` (`metrics.py`); iterative phylogeny traversals (`gallery.py`); atomic `safe_load_checkpoint` (`logger.py`).
- **Paper 1 Scripts, Orchestrator & Notebooks (`p1-scripts`):** PR #29 `outputs/paper1/` migration across core Paper 1 scripts and `run_all_reruns.py` definitions (except `[S1]`, `[S7]`, `[S19]`); `p1_branching_1000 -> p1_picbreeder_basis` `gen_0299.pt` checkpoint parity; Windows `spawn` `effective_workers=1` guard on non-CPU devices; Windows `PYTHONUTF8=1` subprocess encoding in `run_all_reruns.py`; `Rerun_All_Colab.ipynb`, `CPU_Determinism_Check_Colab.ipynb`, `prefetch_assets.py`, `check_determinism.py`, `run_evolution.py`, `launch_explorer.py`, and `analyze_branching_500.py`. *(Note: `audit_p1-scripts.md:L217`'s clean claim on `BranchingEvolutionRunner` fingerprint resume was refuted by `[E3]` on spot-check and is intentionally omitted here.)*
- **Paper 2 Core Library, Substrates & Scripts (`p2-llm-lib`, `p2-substrates`, `p2-scripts`):** Direct layer-loop truncation with zero PyTorch forward-hook leaks (`llm_sae_encoder.py`); `try/finally` reversible LoRA teardown (`compositional_ufr.py`); exact `ddof=0` `compute_u_eot_sd` and zero single-view spike gain (`discrete_eot.py`); SAE orientation assertions and fused preprocessing algebra (`pure_sae.py`); `IsoScore`, Roy-Vetterli `erank`, All-but-the-Top whitening, and post-fit immutability (`whitening.py`); sequential Woodbury BatchBALD identity (`rff_blr_batch.py`); naive SAE baselines (`baselines.py`); symmetric archive and eval/view-forward parity checks; diversity metrics and `paired_seed_stats` (`diversity_metrics.py`, `ufr_suite.py`, `stage2_controls.py`); Track 1 `G_algo`-invariant fields, topological evaluator, phenotype-preserving split, and exact budget parity (`track1_circuit/*`); Track 2 FNV-1a lexicon screening, single-exit Stitch cones, and fluent realizer (`track2_concept_dag/*`); Track 2A neutral seeds/prefixes and `SAEScrubConfig` wiring (`track2_llm_mutator/*`); Track 2B sandboxed zero-`eval` DSL executor (`track2b_dsl/*`); Track 3 split deduplication, train-only ZCA whitening, exact Barber modularity, and Prop-6 gradient-support diagnostics (`track3_shared_bridge/*`); PR #29 paths across all 14 Paper 2 YAMLs and 10 scripts, `draw_phase3_targets.py` SAE ID keying, Phase 1 H4 gate wiring, and 5-vs-10-seed YAML structural parity. *(Qualification per `[L4]`: Phase 6's Gemma Scope 2 SAE avoids E3 cancellation because `apply_b_dec_to_input=False`, though `LLMTeacherSAEEncoder.__init__` still quantizes caller FP32 weights in-place to BF16.)*
- **Paper 3 Adapter Grafting (`p3-grafting`):** Zero orphaned `@torch.no_grad()` on any training/distillation function (PR #23 sibling sweep) and zero `torch.inference_mode()` in prefix caching; PR #29 paths across Phase 0, Suite A, Suite B, and all 5 YAMLs (except `[P3-6]`); $C^1$ deadzone + exact quadratic inverse + leaky STE, NaN-free radial cap, float64 null-anchor Woodbury/BatchBALD, LoReFT QR orthonormalization, O-LoRA orthogonality and commit timing, Gemma-2 vs Gemma-3 $\sqrt{d}$ embedding scaling, `CachedPrefixBatch.slice_batch` `_NON_BATCH_TAIL_CTX_KEYS`, and `try/finally` hook cleanup in `tail_runner.py`; Suite A -> Suite B `ckpt_version=3` contract and 5-vs-10-seed YAML symmetry; Phase 0 Theorem 1-4 gates, BWT/forgetting-KL matrix indexing, and G9 right-pad off-topic PPL masking.
- **Paper 4 Plasticity (`p4-plasticity`):** PR #16 `conditional_dormancy_verdict` math and exact `0.0` bitwise KL clamp; `AutoregressiveDecayContext` prefill-vs-decode handling and `try/finally` hook cleanup (`trigger_routing.py`, `dark_matter_audit.py`); dark-matter `apply_b_dec_to_input` parity with `PureTorchSAE` (zero double-subtraction); `DynamicModularSAEGraft` freezing, radial cap, active-row `index_select`, and `SharedBankPlasticityRouter` `fisher_dot` / zero-padded SVD / `t0_anchor_gamma` veto; `WISEAdapter` TIES-merging, `GRACEAdapter` Voronoi routing, and `ContinualPEFTController` `try/finally` teardown; SHA-256 zero-leakage splits (`stress_tasks_p4.py`); exact `2^n` sign-flip, Wilcoxon, and paired-t statistics (`dark_matter_audit.py`); Gemma-2 vs Gemma-3 wrapper symmetry and softcapping alignment.
- **Test Suites (`test-auditor`):** PR #29 `outputs/paper{1..4}/` and `outputs/shared/` test migration across existing suites (except `[T13]`); zero writes outside `tmp_path`/`tmp_path_factory`; neutral zero-leak path assertions; Windows UTF-8 subprocess test in `test_run_all_reruns.py`; genuine invariant testing in `test_neat_ops.py`, `test_cppn_renderer.py`, `test_provenance_stats.py`, `test_shared_helpers_migration.py`, `test_h4_gates.py`, `test_phase3_target_ids.py`, and `test_track2b_dsl.py`.

### Aggregated Coverage Gaps

1. **No runtime, numeric, or profiling execution:** Per standing read-only / no-concurrent-compute rules, zero pytest runs, Python scripts, notebooks, or model forward passes were executed. Empirical magnitudes (such as BF16 vs FP32 E3 cancellation on live `chanind`/`jbloom` SAEs, actual novel-map ratio shifts after fixing `[D1]`/`[D2]`, KoLeo float32 cliffs on saved archives, or wall-time shares of optimization hotspots) remain statically derived rather than empirically profiled.
2. **Hardware, browser, and third-party library runtime boundaries:** Installed PyTorch CUDA deterministic kernel behavior for all CPPN activations, CUDA/AMP BF16 vs FP16 fallback branches (`DINOv2Encoder`, `ClipEncoder`), `transformers >= 4.56` hybrid sliding-window KV-cache `deepcopy`/`batch_repeat_interleave` (`llm_mutator.py`, `gemma-3-270m`), `create_causal_mask` `None`-return behavior on unpadded SDPA batches (`[P3-23]`), `GPTNeoXLayer.forward` `layer_past=` compatibility, SentencePiece subword lengths (`[P3-15]`, `[P3-28]`), Colab environment package state, and live browser rendering of `static/index.html` were verified statically only.
3. **Excluded on-disk artifact directories:** `outputs/`, `runs/`, `.claude/worktrees/`, and `docs/archive/` were excluded by scope, so whether existing historical artifacts on disk already reflect `[U3]` cache staleness, `[P2-2]`/`[P2-3]`/`[P2-4]` report corruption, or `[D4]`/`[D6]` numerical triggers was not inspected.
4. **Zero-test-coverage source and script modules (13 files with 0 references across all 49 test files):**
   - `src/efe_picbreeder/diagnostics/visualize.py`
   - `scripts/analyze_branching_500.py`, `scripts/check_cpu_determinism.py`, `scripts/check_determinism.py`, `scripts/launch_explorer.py`, `scripts/prefetch_assets.py`, `scripts/run_branching_efe.py`, `scripts/run_evolution.py`, `scripts/run_picbreeder_basis_branching.py`
   - `llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py`, `llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py`, `llm_efe_picbreeder/scripts/run_r2_verify_p3_p4.py`, `llm_efe_picbreeder/scripts/run_wave_c_p2_p3_reverify.py`
5. **Untested recent PR #15-#29 surfaces:** PR #16 `natural_dormancy_check` integration (`[T3]`), PR #19 Phase 3 paired/naive-trap report loops and `--resume-interrupted` (`[T5]`, `[T6]`), PR #21-#22 `factorial_ufr` open-ended cells and `workers > 1` multiprocessing (`[T14]`), PR #23/#26 Suite B distillation and CSV/Markdown report writers + `launch_supplementary.ps1` sync (`[T4]`, `[T6]`), PR #27/#28 `audit_genome_against_twins` FP32 accept/reject branches and `--reaggregate` idempotency (`[T7]`), and PR #29 Explorer `outputs/paper1/` primary layout + Windows `..\` traversal (`[T13]`).
