# Peer review of the four EFE-Picbreeder manuscripts, round 2, 2026-12-10

Six read-only reviewers reread the manuscripts under `Research/manuscripts/` (`efe_picbreeder`, `llm_efe_picbreeder`, `ufr_adapter_grafting`, `p4_plasticity_frontier`) against the code at `a309367` and the round-1 documents (`docs/audit-results_2026-12-09.md`, `docs/peer-review_2026-12-09.md`). The manuscripts are unchanged since round 1, so each reviewer did four things: gave every round-1 item a status against the current code, listed where the manuscript no longer describes the code or the stage 2 decisions, compared manuscript numbers with completed re-run outputs, and made a fresh pass. The status codes are CLOSED-CODE, PENDING-RERUN, OPEN-TEXT, OPEN-CODE, OPEN-EXPERIMENT and WITHDRAWN. Nothing was executed except standard-library reads of output files and small single-thread numerical checks by the mathematics reviewer. The reports are reproduced as written and have not been adjudicated. This file is kept in the code repository and not in the vault because it quotes experimental numbers and repository paths.

At review time the campaign had completed every Paper 1 step, the Phase 0 steps and Paper 2 Phase 1; Paper 2 phases 2 and 3 were running, and Papers 3 and 4 had not started. The campaign runs with `with_controls: false`, so no stage 2 control produces output in it.

## Summary

| Section | Round-1 rows | CLOSED-CODE | PENDING-RERUN | OPEN-TEXT | OPEN-CODE | OPEN-EXPERIMENT | WITHDRAWN | New findings |
|---|---|---|---|---|---|---|---|---|
| 1. Paper 1 | 26 | 0 | 6 | 12 | 3 | 4 | 1 | see report |
| 2. Paper 2 | 28 | 8 | 11 | 14 | 6 | 5 | 1 | 8 (1 HIGH) |
| 3. Paper 3 | 26 | 8 | 10 | 15 | 3 | 1 | 0 | 10 (3 HIGH) |
| 4. Paper 4 | 29 | 1 | 8 | 18 | 1 | 1 | 0 | see report |
| 5. Novelty and falsifiability | 27 | 1 | 4 | 19 | 0 | 2 | 1 | see report |
| 6. Mathematics and statistics | 38 | 3 | 0 | 30 | 1 | 0 | 1 | see report |

Rows can carry two statuses, so counts need not add up to the row totals.

Acted on during the review. Paper 2 finding N3 (the rebuilt Phase 0 bank reorders 156 of 256 concepts, so the position-keyed Phase 3 targets of seeds 137, 256 and 1024 pointed at other SAE features) was confirmed against both artifacts and fixed in pull request 13: targets are now SAE feature ids, the first Phase 3 attempt was discarded and moved to the outputs archive, and Phase 3 reruns. Finding N1 (Phase 1 wrote to `llm_efe_picbreeder/llm_efe_picbreeder/outputs`) was fixed in the same pull request, and Phase 1 reruns.

The items that most constrain stage 4 are these. Twin parity leaves Paper 1's UFR comparisons with n = 1, 1, 0 and 0 units, so the UFR claims cannot be evaluated on the completed re-run (sections 1 and 5). Several Paper 1 statistical claims change sign or lose significance (section 1). Paper 2's registered H4 kill criterion is not a gate and fires in the completed Phase 1 re-run (section 2). The Paper 4 preflight NO-GO is a stricter gate on an unchanged measurement, and the owner's choice among the options in section 4 is pending. The Paper 3 and Paper 4 sentences claiming no post hoc revision are false against the decision record (sections 3, 4 and 5). No significance statement at n = 5 can reach p < 0.05 by the exact sign-flip test (section 6). Several stage 2 controls answer open items but are not run by this campaign.


## 1. Referee report, round 2: `efe_picbreeder` (Paper 1)

Recommendation: major revision, unchanged. The code now supports a clean rewrite, and the rewrite is large: the re-run removes or reverses most headline effects outside the BALD anti-collapse result and the Table 1 spacing result. The manuscript (saved 2026-12-09 14:35) still carries every round-1 number and all 24 figures are dated 12-02 to 12-04.

Evidence tags: [S] read in source, [O] read in an output file, [N] not checked. Verified in `runs/rerun_campaign/state.json` [O]: all 16 Paper 1 steps are `completed` with exit code 0. Twelve ran at commit `b5baa64`, four (`p1_semantic_emergence`, `p1_exaptation_bursts`, `p1_picbreeder_basis`, `p1_object_ufr`) at `a309367` under `--allow-commit-mismatch`; `git diff --stat b5baa64 a309367` touches only `scripts/run_all_reruns.py`, `scripts/run_exaptation_bursts.py` and two test files. Archived values (`EFE_Picbreeder_outputs_archive_2026-12-09/outputs`) were spot-checked for Tables 1, 5, 7, A3 and A7 and equal the manuscript, so every difference below is a real change and not a typo. One positive check: generation 999 of the fresh 2,000-generation run equals the final state of the separate 1,000-generation run on seven metrics to all printed digits [O], which is what determinism on stock memory predicts.

### Round-1 items: status

| Item | Status | Evidence | What remains |
|---|---|---|---|
| M1 provenance, mixed code states | PENDING-RERUN (re-run complete) | `state.json` [O]; per-step records in `runs/rerun_campaign/provenance/` [O] | Replace every number and regenerate every figure. "Matched-code" (l.255, 276, 280) is now true for all five regimes. Seven quoted items have no step (finding N4). |
| M2 UFR claim unsupported by Table 2 | OPEN-TEXT | Parity exclusions [O]: `kumar_alignment` 2 of 3, `phase12_object_ufr` 2 of 3, `ufr_forgetting` 3 of 3, `weight_space` 2 of 2 | Title, abstract, l.290, 333, 388, 550 (finding N1). Also OPEN-EXPERIMENT: `p1c_selector_ablated_ufr` unrun; objects still have no sparse SGD control (`per_object` holds only `sparse_dag_efe_forgetting`) [O]. |
| M3 / B1 pass-through denominators | PENDING-RERUN (complete) | `num_structural_novel` and structural `novel_map_fraction` in the Phase 10, cascading, semantic, exaptation and object summaries [O] | Replace UFR rows of Tables 3, 5, 7, A5, A7 and l.449. Table 3 row label "Fraction of Hidden Slots" must read "of structural hidden units". |
| M4 / H1 "exact" language, Proposition 1 | OPEN-TEXT | `full_exact_gp` regime and `--rank-fidelity-interval` exist (`run_ablations.py:115, 825`) [S]; `settings.with_controls=false` [O] | l.86, 95, 133, 181, 280, 550 unchanged. l.282 ranking sentence still unmeasured. The RFF-versus-GP figures were not recomputed. |
| M5a / C8 bootstrap intervals | OPEN-TEXT | `stats.py:105-117` paired t; `ci_method: paired_t` in four summaries, no bootstrap field anywhere [S, O] | l.248 and every quoted CI (l.394, 444, 523, 544). |
| M5b multiplicity | OPEN-CODE | `holm_adjust` is called only in control paths (`selector_ufr.py:616`, `run_cascading_exaptation.py:2757`, `run_exaptation_bursts.py:655`) [S]; no `p_holm` key in any completed summary [O] | Table 5 now has 78 metrics per arm pair, uncorrected. At n=5 any Holm family of two or more tests has adjusted p of at least 0.125. |
| M5c fresh seeds | OPEN-EXPERIMENT | `seed_preset: registered` [O]; `fresh10` preset exists [S] | Same five development seeds; Kumar and UFR-forgetting scripts still take three. |
| M6 cascading headline is the treatment objective | OPEN-EXPERIMENT | `--heldout-critic-model`, `--flat-matched-injection` (`run_cascading_exaptation.py:2775-2780`) [S]; not run [O] | Re-run changes the picture: see numbers table rows 68 to 80. |
| M7 / C6 "7.06x" | OPEN-TEXT | Held-out views implemented (`run_phase10_ablation.py:129-136`) [S]; held-out FP 3.04% Full vs 3.72% B, 3/5, p=0.75 [O] | Delete "7.06x" from abstract, l.413, 444. |
| M8 baseline fairness | OPEN-EXPERIMENT | `baseline_b_asal_knn_jitter` config registered (`run_ablations.py:111`) [S]; not run | Wall times now come from one session. RFF-BLR is still not the lowest-jitter regime. |
| M9 / C7 revisit across spaces | OPEN-TEXT | `uniform_dinov2_revisit_rate_late` [O]: fixed-goal 0.275 against native 0.797 | Report the single-space value at l.394, Table A5, Fig. A1. |
| M10 / C9 exaptation controls | OPEN-EXPERIMENT | `--budget-matched-controls` (`run_exaptation_bursts.py:515`) [S]; `outputs/phase11_exaptation/budget_matched` absent [O] | Concern is stronger now: controls +0.039, in-basin +0.013, cross-basin +0.098. |
| M11 single-seed causal language | OPEN-TEXT | Seed 42 only for scaling, lens, weight space, basis, bursts [O] | Eight directional single-seed claims reversed in the re-run (finding N5). |
| Minor: commit, prompts, NEAT thresholds, RFF seed | OPEN-TEXT | Not in main.tex | State commits `b5baa64` and `a309367`. |
| Minor: thread counts | OPEN-TEXT | Logged commands carry `--num-threads 8` for Tables 1, 5, 7, A5 [O] | l.248 says 3. |
| Minor: BALD 0.19 vs 0.282 | WITHDRAWN | Hero `metrics.jsonl` [O]: population mean 0.188, hero's own score 0.313. Two different quantities | Label them; update Fig. A hero caption (28 nodes, 68 edges, depth 9, 0.313). |
| Minor: Table A4 horizons, B6 population SD | PENDING-RERUN (complete) | `ufr_tests.py:114-123` ddof=1 [S]; all three seeds at `gen_0149.pt` [O] | Replace Table A4; drop "Seed 42: G199". |
| Minor: "minimizing EFE", Eq. 4 as kernel novelty | OPEN-TEXT | Unchanged | As round 1. |
| C1 stale reports | PENDING-RERUN (complete) | As M1 | As M1. |
| C2 mixed reference arm | PENDING-RERUN (complete) | Five regimes in one `summary.json` at one commit [O] | Replace Table 1. |
| C3 sparse forgetting learning rate | OPEN-CODE | `run_ufr_forgetting.py:97` `FORGET_LR = 5e-3`; `run_kumar_alignment.py:120` `3e-3` [S]; `protocol.forgetting_lr: 0.005` [O] | The matched-rate sparse arm exists only in `run_r2_verify_p1.py:75`, which is not a campaign step. The row the manuscript reports (l.327, 727) was not recomputed. |
| C11 weight-space comparison | OPEN-TEXT | Conditions unchanged (HSV generation 199 hero against RGB generation 99 arms) [O] | Headline reverses (rows 23, 24). |
| C12 niche count includes frontier genomes | OPEN-CODE | `run_phase10_ablation.py:678-682, 802-812, 1055` [S] | In the re-run the uniform count never exceeds the raw niche count (15 of 15 runs) [O], so no inflation is visible. |
| D1 species-sharing weights | PENDING-RERUN (complete) | `neat.py:452-486` [S] | l.222 already describes it. Realized archived-parent share [N]. |
| D2 frontier pool | OPEN-TEXT | Ranking on within-generation z-score (`branching_archive.py:272-276, 1325-1337`) [S]; frontier parents drawn only when fewer than k niches exist (`:455-510`) [S] | l.222 must say so. |
| D8 duplicate elites | OPEN-TEXT | `dedup_cos_threshold: None` in all three scaling summaries [O] | Elite counts in Table 6 may contain clones; count [N]. |

Counts: CLOSED-CODE 0, PENDING-RERUN 6, OPEN-TEXT 12, OPEN-CODE 3, OPEN-EXPERIMENT 4, WITHDRAWN 1.

The two unrun controls map as follows. `p1c_selector_ablated_ufr` (five selector arms, K=3 dense and sparse twins, forgetting at 3e-3) answers M2's attribution question, its twin-retraining variance point, and C3. `p1c_exaptation_budget_matched` answers M10 / C9. Given the parity failure rates measured here, the first control should be expected to lose many genomes.

### Manuscript versus current code

| main.tex | Code or output | Sentence the manuscript should carry |
|---|---|---|
| l.248 "10,000-resample 95% paired bootstrap CIs" | `stats.py:105-117` [S] | "95% paired Student-t intervals (4 d.o.f.); no multiplicity correction is applied within Tables 1, 5, 7 and A5." |
| l.248 "3 pinned threads ... 140/140 unit tests" | Logged commands [O]; 224 test functions in `tests/` by pattern count, not executed | "8 threads; commits `b5baa64` and `a309367`." Drop the test count or re-measure it. |
| l.222 "frontier pool of up to 64 highest-BALD stepping stones" | `branching_archive.py:272-276, 455-510, 1325-1337` [S] | "ranked by within-generation BALD z-score and used for branching only when fewer than three niches exist." |
| l.290, 327, 681, 709, 727 "matched lr 3e-3" for sparse forgetting | `run_ufr_forgetting.py:97` [S] | Either report 5e-3 or add the matched-rate script to the campaign. |
| l.295, 300, 338, 343, 681: no parity rule | `twin_parity.py:33-34` [S] | "A genome is excluded from novel-map and forgetting comparisons when any required twin has R^2 below 0.99 or PSNR below 38 dB; excluded: 2/3 (abstract dense), 2/3 (objects), 3/3 (sparse), 2/2 (weight space). Symmetry and sweep rows use all genomes. The rule and the 40 dB sparse-twin target were fixed on 2026-12-09, after the first-round results and before the re-run." |
| l.681 "1,500 steps" for sparse twins | `run_ufr_forgetting.py:250-282` [S] | "1,500 steps at lr 0.02 with up to 4 restarts, then 2,500 steps at 0.015 with up to 3 restarts, target 40 dB." |
| l.449, Table 6: cumulative 2,000-generation continuation, 98.9 min | `total_branches 1197`, 4,718.6 s, no resume [O] | "The 1,000- and 2,000-generation runs are independent fresh runs; the first is a bit-identical prefix of the second." |
| l.497 six stepping stones including dragonfly | `skipped_specs` [O]; attempt 1 failed with `KeyError: 'dragonfly'`, skip rule added in `8a970c5` [O] | "Five specs ran; the dragonfly spec was skipped because that niche is absent from the re-run archive, a rule added after the upstream archive was seen." |
| l.399, 413 two-view survival | `METRIC_SCOPE_NOTES` (`run_phase10_ablation.py:129-136`) [S] | "The two-view rate is in-sample for the EoT arms; four held-out view offsets are reported beside it." |
| l.238 burst selection | `exaptation.py:579`, `cascading_exaptation.py:120`: beta 2.5 [S] | State beta = 2.5 for bursts. |
| l.338 object topologies | `per_object.*.meta` [O] | eye 29/75/13 (2,619 parameters), apple 25/50/10 (876), mushroom 27/49/10 (1,140); zero duplicate edges. |
| l.394, 737 audit of 2,736 genomes | `run_semantic_emergence.py:2614` skips stage 1 in multi-seed mode [S] | No current source; remove or add a single-seed step. |

### Manuscript numbers versus re-run outputs

Sources, all `summary.json` under `outputs/`: T1 `ablations_5seed`, P10 `phase10_ablation_5seed`, CA `phase12_cascading_5seed`, B5/B10/B20 the three scaling runs, EX `phase11_exaptation`, OB `phase12_object_ufr`, KU `kumar_alignment`, UF `ufr_forgetting`, WS `weight_space`, SE `semantic_emergence_5seed`, PB `phase12_picbreeder_basis`, L5 `phase5`, HE `hero_run/hero_summary.json`. p is the exact two-sided sign-flip value; CI is the paired t interval.

| # | Claim (main.tex line) | Manuscript | New value (source) | Verdict |
|---|---|---|---|---|
| 1 | KoLeo, RFF vs pixel surprisal (abs., 280) | +2.392, 10.93x, 5/5 | +2.311, 10.08x, 5/5, p=0.0625, CI [1.96, 2.66] (T1) | holds |
| 2 | KoLeo vs ASAL | +1.992, 7.33x | +2.074, 7.96x, 5/5 (T1) | holds |
| 3 | KoLeo vs RND no replay | +0.758, 2.13x | +0.115, 1.12x, 5/5, CI [0.05, 0.18] (T1) | magnitude changes |
| 4 | Jitter vs pixel surprisal | 1.60x lower, p=0.0625 | 0.00603 vs 0.00695, 1.15x, 4/5, p=0.8125 (T1) | significance changes |
| 5 | Jitter vs ASAL | -37.6% | -55.9% (0.00603 vs 0.01366), 4/5, p=0.125, CI spans 0 (T1) | magnitude changes; not significant |
| 6 | KoLeo vs RND+Replay | -0.581 vs -0.571, p=0.75 | -0.584 vs -0.587, p=0.9375 (T1) | holds (tie) |
| 7 | Archive erank vs RND+Replay | 88.38 vs 75.96, 5/5 | 88.37 vs 75.62, 5/5 (T1) | holds |
| 8 | Final DINOv2 erank vs RND+Replay (280) | 25.34 vs 23.49, 5/5, p=0.0625 | 25.16 vs 24.46, 3/5, p=0.375 (T1) | significance changes |
| 9 | Cosine diversity vs RND+Replay (280) | 0.4485 vs 0.4088, 5/5 | 0.4431 vs 0.4453, 2/5, p=1.0 (T1) | sign changes |
| 10 | Revisits vs RND ensembles | 25.0x to 103.5x; 2 and 50 of 11,400 | 19x and 113x; 3 and 57 of 11,400 (T1) | magnitude changes |
| 11 | Wall time vs RND+Replay; vs pixel | 85.8 vs 162.2 s; "comparable", p=0.6875 | 63.9 vs 110.7 s, 5/5; 63.9 vs 81.4 s, 5/5; ASAL fastest at 40.8 s (T1) | holds; pixel comparison changes |
| 12 | ASAL smaller topologies | 14.25 vs 23.33 hidden | 20.98 vs 23.62, 4/5, p=0.3125 (T1) | significance changes |
| 13 | Table 1 bold cells | lowest jitter Baseline C 0.00224; top CLIP erank pixel | Baseline C 0.00727; lowest is RND+Replay 0.00517; top CLIP erank ASAL 23.29 (T1) | changes |
| 14 | Vendi, LapVar (abs., 255, 280) | 8.04 vs 6.79; 0.0038 | none | not re-run (no step) |
| 15 | RFF vs exact GP (282, 556); sanity table (246) | 3.09x vs 11.54x; 5.22x etc. | none | not re-run (no step) |
| 16 | Lens: alpha_jit=0 jitter (284) | 2.85x DINOv2, 2.10x CLIP | 4.89x, 7.86x (L5) | magnitude changes |
| 17 | Lens: alpha_jit=0 node growth | -22.3% | +13.9% (21.54 vs 18.92) (L5) | sign changes |
| 18 | Lens: dual backbone final DINOv2 erank | 28.98, highest | 24.80, below RGB 25.23 (L5) | sign changes |
| 19 | Lens: HSV "maximizes coverage" | KoLeo -0.454 | KoLeo -0.471 best; final DINOv2 and CLIP erank lowest of four (L5) | partly reverses |
| 20 | Hero run (284) | erank 96.58, 31.92 nodes, 305.3 s | 93.63, 27.06 nodes, 58.3 s (HE) | magnitude changes |
| 21 | Dense twin PSNR (abs., 307) | 39.3 to 41.6 dB | SGD 33.84 +/- 6.19 (34.5, 27.3, 39.7); ReLU 34.30 +/- 8.02 (KU) | changes |
| 22 | Novel maps EFE vs SGD (abs., 310) | 11.00 vs 15.67, n=3 | parity leaves seed 256: 7 vs 17 (38.9% vs 94.4%); unfiltered 10.0 vs 16.3 (KU) | direction holds on n=1 |
| 23 | Hero sweep straightness (290, Table A3) | 0.432 vs 0.237, 1.82x | 0.182 vs 0.272, SGD 1.49x higher; twin 30.5 dB, R^2 0.61, excluded (WS) | sign changes |
| 24 | Hero mid-sweep jitter | 0.0017 vs 0.0074, 4.43x lower | 0.00517 vs 0.00475 (WS) | sign changes |
| 25 | Random-direction sweeps (290, Table A4) | 1.46x straighter, 2.05x lower jitter; +0.220 identity on S42 | 1.21x, 1.07x; -0.152 on S42 (UF) | magnitude changes; S42 sign changes |
| 26 | Sparse forgetting (abs., 290, 327, 727) | 0.78x, 2/3, p=0.75, twins 36.30 dB | 3 of 3 seeds excluded (twins 30.2, 20.0, 36.9 dB); run at 5e-3; unfiltered 0.80x, 1/3 (UF) | no admissible data |
| 27 | Dense forgetting (333) | 1.21x | seed 256 only: 1.43x; unfiltered 1.04x (KU) | n=1 |
| 28 | PCA symmetry EFE vs SGD (333) | 1.174 vs 1.264, 2/3 | 1.594 vs 1.886, 2/3 (KU) | holds in direction |
| 29 | Raw active symmetry | 1.162 vs 1.111, SGD lower | 1.803 vs 1.856, EFE lower (KU) | sign changes, toward EFE |
| 30 | Column-sweep jitter 3/3 | 0.00284 vs 0.00427 | 0.00351 vs 0.00471, 3/3 (KU) | holds |
| 31 | Column-sweep straightness | 0.210 vs 0.220, SGD higher | 0.224 vs 0.189, 3/3 EFE (KU) | sign changes, toward EFE |
| 32 | Object twin PSNR (abs., 351) | 42.50 dB; mean 38.75 | 32.0, 32.3, 42.5; mean 35.6 (OB) | changes |
| 33 | Object novel maps (abs., 354, 388) | 7.7x fewer, all slots, n=3 | parity leaves mushroom: 10/19 vs 19/19, 1.9x, structural units (OB) | magnitude changes; n=1 |
| 34 | Apple drift (abs., 368, 388) | 216x lower; held-out 41.44 dB | apple excluded (twin 32.3 dB); unfiltered drift 1.13x lower, held-out MSE 0.0142 sparse EFE vs 0.0077 dense SGD (OB) | claim gone; MSE sign changes |
| 35 | Sparse-DAG vs dense EFE, SGD, ReLU (388) | 7.9x, 1.76x, 1.89x | mushroom only: 1.93x, 1.33x, 1.44x (OB) | magnitude changes; n=1 |
| 36 | Mushroom drift (388) | sparse EFE higher, 0.4372 vs 0.1073 | 0.0201 vs 0.3612 (OB) | sign changes, toward EFE |
| 37 | Fixed-goal stall (394) | 76.58% revisit, 5/5 | 79.7% native, 27.5% in DINOv2 space, 5/5 (SE) | holds; magnitude depends on space |
| 38 | Fixed-goal DINOv2 erank | 2.19x lower | 3.37x lower (89.0 vs 26.4), 5/5 (SE) | holds |
| 39 | Fixed-goal Top-1 jitter (394, 761) | 4.29x to 5.42x DINOv2, 24.69x to 43.64x CLIP higher | lower than broad EFE: 0.0023 vs 0.0050, 0.0006 vs 0.0025 (SE) | sign changes |
| 40 | Fixed-goal sweep jitter (394, 766) | 5.34x to 7.86x worse | Top-1 0.0013 vs 0.0034 broad, 0.0015 pure (SE) | sign changes |
| 41 | Positive objectness yield | 13.22% vs 2.65%, 4.99x, 5/5 | 11.70% vs 3.57%, 3.28x, 5/5 (SE) | holds |
| 42 | Max margin (394) | 1.41x / 1.77x, 5/5 | 1.30x (3/5, p=0.25) / 1.09x (2/5, p=0.75) (SE) | significance changes |
| 43 | Novel-map reuse vs fixed-goal | 2.31x leaner, 4/5, CI excludes 0 | 66.1% vs 78.7%, 1.19x, 4/5, p=0.125, CI spans 0 (SE) | significance changes |
| 44 | Audit of 2,736 genomes (394, 737) | 4.2% positive | none | not re-run (stage skipped) |
| 45 | BALD anti-collapse (abs., 444) | erank 1.96x, CLIP 2.11x, revisit 687.7x, 5/5 | 1.56x, 1.76x, 286x, KoLeo +2.37; each 5/5 (P10) | holds; smaller |
| 46 | Niches, Full vs no-BALD (412, 444) | 39.0 vs 28.8, 5/5, CI [+5.4, +15.8] | 38.2 vs 37.2, 3/5, p=0.75, CI [-3.7, +5.7] (P10) | significance changes |
| 47 | False positives, Full vs no-EoT (abs., 413) | 7.06x fewer | in-sample 0.0% vs 1.68%, 3/5 and 2 ties, p=0.25; held-out 3.04% vs 3.72%, p=0.75 (P10) | not significant; ratio undefined |
| 48 | PCA symmetry, Full vs no-EoT (abs., 430) | -11.6%, 5/5, p=0.0625 | -8.3%, 3/5, p=0.5625, CI [-0.58, +0.36] (P10) | significance changes |
| 49 | Seed 512 collapse (444) | 44.6% revisit | 13.2%; worst is seed 137 at 21.3% (P10) | changes |
| 50 | Topology, Full vs no-BALD (426, 444) | 1.69x nodes 5/5; 2.10x edges | 1.15x, 3/5, p=0.25; 1.24x (P10) | significance changes |
| 51 | Top-8 max detail, Full vs no-BALD | +21.4%, CI excludes 0 | +8.8%, 4/5, p=0.625, CI spans 0 (P10) | significance changes |
| 52 | Margin drops, Full vs no-EoT (415-417) | 4/5 each; Top-8 multi-scale 1.50x | archive 2-view 5/5 (4.0x); Top-8 2-view 3/5, p=0.625; Top-8 multi-scale 1/5 (P10) | mixed; multi-scale reverses |
| 53 | CLIP erank, Full vs no-EoT | +3.36%, 4/5 | +2.7%, 5/5, p=0.0625, CI [-0.45, +3.56] (P10) | holds; test and interval disagree |
| 54 | Phase 10 wall time (399, 444) | 82.1 min; 283/258/355 s | 127/104/159 s per run (P10) | changes |
| 55 | Niches at 2,000 generations (abs., 465) | 61/64 | 59/64 (B20) | magnitude changes |
| 56 | Unfound concepts (449) | beetle, house, turtle | spaceship, beetle, dragonfly, ladybug, house (B20) | changes |
| 57 | "Steady" breadth growth | 53, 57, 61 | 55 (500), 50 (1,000), 59 (2,000) (B5, B10, B20) | not monotone |
| 58 | Topology falls after generation 999 (449, 474) | 34.8/103.0 to 32.0/88.9 | 24.6/47.5 to 27.9/60.1 (B10, B20) | sign changes |
| 59 | Late revisit by horizon (473) | 0.0020, 0.0069, 0.0134 | 0.0005, 0.0025, 0.0041 | magnitude changes |
| 60 | Winner positive fraction (469) | 23.5%, 29.7%, 32.0% | 14.4%, 22.6%, 24.1% | magnitude changes |
| 61 | Peak margin saturation (467, 556) | +0.0662 from generation 1,000 | 0.0546 then 0.0576 | changes |
| 62 | 120-generation column; Table A6; moon sweep (490) | 30 niches; 14.8%, 9.8% | none; the audited elites no longer exist | not re-run (no step) |
| 63 | In-basin bursts (497, 826) | 5/5 positive, +0.0125 | 4 specs (dragonfly skipped), +0.0129, all four started positive (EX) | holds on 4 |
| 64 | Apple output symmetry (497) | cut 10.4x | burst returned the source genome unchanged, gain 0.0000 (EX) | claim gone |
| 65 | Cross-basin human face to skull (497, 556 iii) | -0.0499 to -0.0145, "collapses" | -0.0599 to +0.0379, gain +0.0978 (EX) | sign changes |
| 66 | Generation-0 controls | 0/2 cross zero, gain +0.0338 | 0/2, gain +0.0392 (EX) | holds |
| 67 | Burst novel maps; output symmetry | +22.2%; -41.2% | +3.9%; -12.1%, five bursts (EX) | magnitude changes |
| 68 | Cascading Top-8 detail (abs., 513, 544) | +12.77%, 5/5, p=0.0625 | +13.73%, 4/5 (seed 137 lost), p=0.125, CI [+0.0003, +0.0099] (CA) | significance changes |
| 69 | Archive max; Top-16 detail | +13.55% 4/5; +3.79% 4/5 | +23.4% 4/5, p=0.1875; +1.1% 3/5, p=0.9375 (CA) | magnitude changes |
| 70 | Burst retention (abs., 516) | 30/30, 28 exact | 28/30 (93.3%), 25 exact (CA) | changes |
| 71 | Paired burst concepts | 28/29 | 28/30 (CA) | changes |
| 72 | Max broad margin (515, 544) | Flat leads, 0.0512 vs 0.0461 | Cascading leads, 0.0518 vs 0.0386, 4/5, p=0.125; Top-8 broad margin 5/5 (CA) | sign changes, toward cascading |
| 73 | Cross-concept cascades (abs., 530) | 29.6 final, 6.0 chains, 0 in-burst | 33.0 +/- 7.7, 7.0 +/- 3.1, 0 (CA) | magnitude changes |
| 74 | Identity retention (abs., 523) | +7.41%, 4/5 | +11.3%, 5/5, p=0.0625, CI [+0.020, +0.145] (CA) | strengthens |
| 75 | Sweep straightness (521) | +8.99%, 3/5 | +16.8%, 5/5, p=0.0625 (CA) | strengthens |
| 76 | Breadth trade-off (abs., 525, 556 v) | 40.4 vs 47.8, 0/5, p=0.0625 | 42.6 vs 45.4; 1 win, 2 losses, 2 ties; p=0.5 (CA) | significance changes |
| 77 | Matched-winner erank (526) | -3.37% / -6.07%, 0/5 | -1.37% / -2.97%, p=0.25 / 0.375 (CA) | significance changes |
| 78 | Top-3 circuit size (518-519) | cascading larger, 313.5 vs 223.1 parameters | cascading smaller, 277.9 vs 408.7 (CA) | sign changes |
| 79 | Not in manuscript | none | cascading worse on sweep symmetry energy, +20.8%, 5/5, CI [+0.15, +0.36]; output symmetry +23.2%, 5/5 (CA) | new adverse result to report |
| 80 | Cascading wall time; evaluations | 99.5 min; 177,600 | 50.4 min; 177,600, parity exact (CA) | time changes; budget holds |
| 81 | Basis niches; iconic (556 iv, 844-845) | 43 vs 35; 11 vs 8 | 37 vs 35; 9 vs 9 (PB) | magnitude changes |
| 82 | Basis achromatic share; output symmetry | 92.5%; +0.224 | 92.7%; +0.365 (PB) | holds |
| 83 | Basis max margins (846, 848) | higher for Picbreeder basis | lower: 0.0485 vs 0.0546 winners (PB) | sign changes |
| 84 | Basis complexity (856) | +3.5 nodes, +3.3 depth | -1.5 nodes, -0.5 depth (PB) | sign changes |
| 85 | Basis bursts (777) | apple, wolf face | eye, robot face (PB) | changes |

Recognizability counts in captions and galleries (l.449, 483, 540, 906) were not compared.

### New findings

#### N1. The parity rule leaves the UFR comparisons with one, one, zero and zero admissible units

Location: title; abstract; l.290, 333, 388, 550; Tables 2, 3, A3, A4.
Severity: HIGH.
Evidence: `twin_parity` blocks [O]. Abstract dense: seeds 42 and 137 excluded (SGD twins 34.5 and 27.3 dB). Objects: eye and apple excluded (32.0 and 32.3 dB). Sparse: all three excluded (30.2, 20.0, 36.9 dB), so every `probe3_*` aggregate is NaN with `n_seeds: 0`. Weight space: both twins excluded. No paired test is possible on any of them. l.333 "rules out under-fitting" is contradicted by the re-run's own twins.
Fix: retitle and rewrite the UFR section as a description of one abstract genome and one object, state the excluded counts, and withhold the sparse-topology claim until a run produces admissible twins.
Falsifies: a re-run in which at least three abstract genomes and three objects pass parity for every required twin.

#### N2. The novel-map metric is scored in opposite directions in different tables

Location: Tables 2, 3, A5 (fewer is better) against Table 5 l.429 and Table 7 l.520 (more is better).
Severity: MEDIUM.
Evidence: `run_phase10_ablation.py:1244-1245` and `run_cascading_exaptation.py:2357-2358` set `higher_is_better=True` for novel-map count and fraction; `run_semantic_emergence.py:1237, 1248, 1256` set it False [S]. Table 5 counts "5/5 (2.10x)" more maps as a Full win while Table 2 counts fewer maps as UFR evidence. In the re-run Full has a lower structural fraction than no-BALD on 5/5 seeds (0.756 vs 0.826), which the Phase 10 summary scores as five losses.
Fix: declare one direction for the fraction, treat the raw count as a size covariate, and align the three scripts.
Falsifies: a stated definition under which both readings follow from one quantity.

#### N3. The sign-flip test and the t interval disagree in both directions and the manuscript names no decision rule

Location: l.248 and every "5/5" or "CI" statement.
Severity: MEDIUM.
Evidence [O]: 5/5 with p=0.0625 but interval spanning zero for CLIP erank Full vs no-EoT [-0.45, +3.56], UFR novel maps Full vs no-BALD [-0.21, +3.54], Top-8 CLIP cosine [-0.035, +0.005]. The reverse for cascading Top-8 detail: 4/5, p=0.125, interval [+0.0003, +0.0099].
Fix: name one primary criterion in l.248 and print both statistics in every table cell that makes a claim.
Falsifies: none needed; this is a reporting rule.

#### N4. Seven manuscript items have no step in the campaign

Location: `scripts/run_all_reruns.py:151-224`; `docs/rerun-manifest_2026-12-09.md`.
Severity: MEDIUM.
Evidence [S, O]: no step produces Vendi, final-population cosine as quoted with Vendi, or LapVar (`run_r2_verify_p1.py`); the RFF-versus-GP comparison (l.282, 556); the sanity table (`run_sanity_checks.py`); the 120-generation column of Table 6; Table A6 and the moon sweep (`analyze_branching_500.py`); the matched-rate sparse forgetting row; the 2,736-genome audit. The orchestrator note at `:201` says stage 1 audits run, but `run_semantic_emergence.py:2614` skips them when more than one seed is passed.
Fix: add the steps or delete the items.
Falsifies: an output file for any of the seven under `outputs/` at a campaign commit.

#### N5. Single-seed claims do not survive the re-run

Location: l.284, 290, 449, 497, 556 (iii, iv), Tables 6, A2, A3, A7, A8.
Severity: MEDIUM.
Evidence: rows 17, 18, 23, 24, 58, 65, 83, 84 reverse direction on one seed each. The manuscript draws a mechanism from each (jitter penalty drives node growth; branching caps bloat; refinement requires a positive starting margin).
Fix: report these as single-run observations without mechanism, or run five seeds.
Falsifies: the same direction on at least four of five seeds.

#### N6. Parity filtering does not reach the symmetry and sweep rows, and the text is silent

Location: Tables 2, 3, A4 symmetry and sweep rows.
Severity: MEDIUM.
Evidence: `filtered_keys` lists only novel-map and forgetting keys [O]. The seed-137 sparse twin has R^2 0.59 at 20.0 dB and still enters the sweep and symmetry means; the object PCA-symmetry mean (0.775 vs 1.733) includes two twins at 32 dB.
Fix: state in each caption which rows include twins below parity and print the per-twin PSNR.
Falsifies: captions that already say this.

#### N7. Provenance flags are weaker than the text will imply

Location: `provenance.py:115-117`; `state.json` overrides.
Severity: LOW.
Evidence: every sidecar has `git_dirty: true` [O] because tracked output files were moved out of the checkout; `git status --porcelain` shows no modified source file today [O], but the flag cannot certify that for the run time. The logged commands for the hero run, Kumar alignment and UFR forgetting carry no thread flag, so script defaults apply, while the 5-seed cohorts carry `--num-threads 8` [O]. Semantic emergence and exaptation ran concurrently (`--jobs 3`), so their wall times are not comparable with the sequential steps.
Fix: restrict the dirty check to `src/`, `scripts/`, `configs/`; state both commits and the thread settings; drop wall-time comparisons across steps.
Falsifies: a sidecar with a source-only clean flag.

### Not checked

No script, test or LaTeX build was run. Checkpoint files were not opened (torch import is excluded), so the duplicate-elite count (D8), frontier `branch_uses` (D2), and the realized archived-parent share after the D1 fix are unverified. Images were not viewed: recognizability counts, gallery captions and all figure content are unchecked. The test count is a pattern count of function definitions, not a pytest result. The proofs and the bibliography were not re-read. The mapping of the manuscript's "286.4 outer descendants" to an output key is uncertain (`outer_cross_concept_event_total` gives 406.6 +/- 183.6) and is left out of the table. Rendering and update timing claims (71 ms, under 0.3 ms) and all CUDA paths are unverified. Whether Holm adjustment would be applied per table or per paper is an author choice that the code does not yet express.


## 2. Referee report, round 2: `llm_efe_picbreeder` (Paper 2)

Verdict: reject and resubmit after the re-run. The code answers most audit items, but the manuscript is unchanged, the campaign runs with every stage 2 control off, and the one completed experiment (Phase 1) moves most Table 1 entries and fires a registered H4 kill criterion that no script tests.

Evidence tags: [S] read in source or config, [O] read in an output file of a completed step, [N] not checked. Paths under `llm_efe_picbreeder/` are written `llm/`. State of the campaign [O, `runs/rerun_campaign/state.json`]: `s0_phase0_gpt2`, `s0_phase0_gemma3`, `p2_phase1` completed; `p2_phase2`, `p2_phase3` running; phases 3b, 5b, 6, 7 not started; `seed_preset: registered`, `with_controls: false`. Phase 1 ran at `b5baa64`, Phases 2 and 3 at `a309367`; the diff between them touches no file under `llm/` [S]. "OPEN-EXPERIMENT*" below means the control exists in code but the running campaign does not execute it, so no output will exist.

### Round-1 items: status

| Item | Status | Evidence | What remains |
|---|---|---|---|
| M1 EFE not shown to cause UFR | OPEN-TEXT; Track 3 part PENDING-RERUN | Control table always on: `llm/scripts/run_phase1_track1_ufr.py:903`, `diagnostics/stage2_controls.py:152` [S]. Phase 1 [O], Gemma-3: Cascading vs Fixed-Goal novel maps 0.294 vs 0.245 (p two-sided 1.0), PCA symmetry 0.320 vs 0.283, Adam forgetting 0.00520 vs 0.00521; Fixed-Goal vs its own SGD twin 4.00x fewer novel maps, 5/5 | Table 1 needs the Flat and Fixed-Goal rows; claim restated as a property of sparse NEAT students |
| M2 Forgetting not matched on adaptation | OPEN-EXPERIMENT*; OPEN-TEXT | `--matched-adaptation` exists (`run_phase7_shared_bridge.py:1380`, Phase 1 YAML `audit.matched_adaptation`) [S]; Phase 1 summary has `matched_adaptation: None` [O]; parity-filtered adaptation ratio EFE 0.415 vs SGD twin 0.101, 0/4 seeds (Gemma-3) [O] | Run the sweep; abstract must carry the vanilla-SGD reversal and the toy scale |
| M3 H4 GO vs code gates | PENDING-RERUN; OPEN-TEXT | Track 1 gates now all pass on both Gemma teachers [O]; Track 3 verdict logic unchanged (`run_phase7_shared_bridge.py:821-843`) [S] | Phase 7; see N2 for the missing gate |
| M4 Twin parity per port | OPEN-CODE; OPEN-TEXT | Per-port rule with AND: `stage2_controls.py:41-57` [S]. Excluded ports 7/30, 10/30, 13/30; SGD-twin minimum R2 0.886, -0.0001, 0.258 [O]. Gate still mean R2 or mean PSNR (`run_phase1_track1_ufr.py:804`); Phase 7 gate mean R2 at least 0.95 (`run_phase7_shared_bridge.py:793`) [S] | Gates and Table 1 on included ports; l.298 "or" becomes "and" |
| M5 Deepity Cure | OPEN-EXPERIMENT*; OPEN-TEXT; OPEN-CODE | Blinded export, two-rater import, kappa, factorial, No-EoT arm: `stage2_controls.py:448, 536, 635, 681`; `run_phase3b_deepity_cure.py:2590-2613` [S]. H2 verdict still reads only the single-rater seed-42 JSON and ignores imported ratings (`:2519-2529`, `:3158`) [S]. Text-cluster niche count always on (`:1175`) [S] | Human ratings on the new elites; verdict wired to them; "alone" and "jointly required" removed unless the factorial runs |
| M6 Mixed code states | PENDING-RERUN | All phases re-run on one Paper 2 code state [S, O] | Replace every number; cite the commit |
| M7 Statistics | PENDING-RERUN; OPEN-TEXT; OPEN-EXPERIMENT* (10 seeds) | Paired t: `src/efe_picbreeder/stats.py:105`, `diagnostics/ufr_suite.py:1178-1195`; Holm: `stats.py:164`, `stage2_controls.py:193` [S]. Holm p is 1.0 for all 56 tests per teacher in Phase 1 [O]. Ten-seed presets exist and are not run | See statistics paragraph below |
| M7 sub-claim: no registration document | WITHDRAWN | `Research/docs/research/2026-12-06-llm-latent-picbreeder/00_MASTER_RESEARCH_PLAN.md` is in the vault history at `6b04fe4`, 2026-12-06 14:07, before the first experiment commit `e52b39e` at 14:52 [S] | Cite commit and date; list deviations (N2, N7) |
| M8 Negative results under-reported | OPEN-TEXT | Manuscript unchanged. Plan line 319 kill "burst retention below 85%" fired at 80% (l.522) and 83.3% (l.630) [S] | Abstract and scorecard |
| M9 Transfer has no discriminating null | OPEN-EXPERIMENT; PENDING-RERUN | Null-text leak fixed (`run_phase3b_deepity_cure.py:1715-1739`) [S]; no new null arm; permutation floor unchanged | A null that the Mad-Libs arm cannot pass |
| Minor: "swept 5/5" (l.630, l.651) | PENDING-RERUN, resolved by data | Re-run: Cascading beats Flat on Max and Top-8 detail 5/5 on both Gemma teachers [O] | Update counts |
| Minor: operator names (l.460) | OPEN-TEXT | Code: `elaborate_detail`, `domain_pivot`, `conceptual_bridge`, `local_refine` (`substrates/track2_llm_mutator/llm_mutator.py:1036-1039`) [S] | Rename |
| Minor: Table 3 bolding, cone cosine, hyperparameter values, limitations, "matching Gemma-3-1B", LoRA negative target | OPEN-TEXT (last PENDING-RERUN) | Manuscript unchanged | Edit after re-run |
| A1 Phase 3 literals, unreachable GO | CLOSED-CODE; OPEN-TEXT | Verdict from live gates; audit keyed by seed and realized text; unmatched elites `UNAUDITED` (`run_phase3_sae_eot_ablation.py:2576-2710, 3299-3315`) [S]. `SEED42_BLIND_AUDIT_FINDINGS` (`:2476`) is now unreferenced | See mismatch row for l.455 |
| A1/A10 rank join | CLOSED-CODE | `run_phase3b_deepity_cure.py:3092-3112` validates text match [S] | None |
| A3 lambda keys unread | CLOSED-CODE | `run_phase3_sae_eot_ablation.py:1791-1796` [S] | None |
| A12 three coupled factors | OPEN-TEXT; OPEN-EXPERIMENT* | Aliases confirm loose = (loose, raw, raw), tight = (tight, clean, clean) (`run_phase3b_deepity_cure.py:158-160`) [S] | l.465, l.520 |
| A13 "1-factor" regimes | OPEN-TEXT | `pure_epistemic` also drops tail gate, branching, `alpha_nat`; `fixed_single_concept` also drops branching (`run_phase3_sae_eot_ablation.py:1802-1809`) [S] | Describe arms as run |
| A2, A4, A5, A6 resume and caches | CLOSED-CODE; moot for the campaign | Resume opt-in with config fingerprint in phases 2, 3, 3b, 5b, 6 (`run_phase3...:2972, 3067-3089`; `3b:2584, 2673-2689`; `5b:3106, 3225-3247`; `6:1996, 2119, 2149`; `2:2222-2248`) [S]. Orchestrator gives Paper 2 steps no resume flag and passes `--force-extract`, `--force-reextract` (`scripts/run_all_reruns.py:226-256`) [S]. Fingerprints hash the config, not the commit | None for this campaign |
| A8 `.get()` defaults | OPEN-CODE (latent) | `run_phase7_shared_bridge.py:199-233` [S] | Index required keys |
| A9 Phase 1 output dir | OPEN-CODE | See N1 | Fix path |
| E2 frontier tail-NLL | CLOSED-CODE; PENDING-RERUN | `engine/cascading_exaptation.py:1686`, `engine/branching_archive.py:326` [S] | Numbers |
| E3 bf16 fused SAE path | CLOSED-CODE; PENDING-RERUN | `teacher/pure_sae.py:180-183, 234` [S] | Table 8; see N4 |
| E4 whitening fit on unwrapped text | OPEN-CODE (unmeasured) | `teacher/concept_curator.py:323` still `prefix_kv=None` [S] | Measure the wrapper shift |
| I2 LoRA drift dilution | CLOSED-CODE; PENDING-RERUN | `diagnostics/compositional_ufr.py:570-596` [S] | Table 6A |
| I4 awakening tautology | OPEN-TEXT; OPEN-CODE | Library adds gradient-support fractions (`ufr_suite.py:631-648`) [S]; Phase 1 summary does not emit them [O] | Report them; drop "verifying" |
| I5 verbatim fallback | CLOSED-CODE; PENDING-RERUN | `llm_mutator.py:939, 952` label `fallback_copy` [S] | Lineage counts |
| I8 Fact(r) and validity | PENDING-RERUN; OPEN-TEXT | Valid fraction now reported: EFE vs SGD twin 0.650 vs 0.700 (Gemma-3), 0.531 vs 0.678 (Gemma-2) [O] | Print beside Fact(r) |

Statistics against the manuscript. Line 97 and every caption promise bootstrap intervals; the summaries now carry paired t intervals. At n = 5 the sign-flip floor is 0.0625 two-sided, so no comparison can reach 0.05, and parity exclusion lowers n to 4 or 3 on some rows (floors 0.125, 0.25) [O]. Intervals that excluded zero under the bootstrap include it under t: Gemma-2 Sparse-DAG vs UFR+X is [-0.0091, -0.0007] at l.374 and [-0.0124, +0.0013] now; the torus SGD-twin interval is [-0.0404, 0.0000] at l.376 and [-0.0495, +0.0199] now [O].

### Manuscript versus current code

| main.tex | Code or config | Sentence the manuscript should carry |
|---|---|---|
| l.97, all captions | `stats.py:105`; `ufr_suite.py:1178` | "Intervals are 95% paired Student t intervals on per-seed differences; p-values are exact sign-flip tests (floor 0.0625 two-sided at n = 5), Holm-adjusted within each control table." |
| l.298, l.336 | `stage2_controls.py:41-57`; Phase 1 YAML `audit.parity_exclusion` | "A port enters novel-map and forgetting comparisons only if both twins reach R2 of at least 0.99 and PSNR of at least 38 dB; 7, 10 and 13 of 30 ports were excluded." |
| l.182 (p = 1024) | `llm/configs/tier1_gemma3_1b_track1.yaml` `rff_dim: 512`; `phase7_shared_bridge.yaml` `rff_dim: 256` | "p = 1024 in Track 2A, 512 in Track 1, 256 in Track 3." |
| l.262 (K = 16), l.287 (branch every 5) | `phase3b_deepity_cure.yaml`: `tail_nll_top_k: 12`, `branch_interval: 4`; Phase 5b Exp. B the same | State per-phase values |
| l.394, l.744, l.751 | Phase 0 summaries, `overall_go: false` [O] | "Gate 4 fails its 0.6 ms SAE-slice latency term on both tiers; all correctness terms pass." |
| l.455 ("2.0x threshold"; 16/16 audit) | `phase3_sae_eot_ablation.yaml` `h2_min_fp_reduction_vs_no_eot: 2.5`; `run_phase3...:2229-2238, 2643` | "The pass threshold is a 2.5x cut on at least 4/5 seeds; 2.0x is the kill line." The 16/16 audit applies to the old strings; with no audit file the re-run prints `NO-GO (... gate7_blind_audit_unaudited)`, so GO needs a new audit of the new seed-42 Top-16 |
| Fixed Single-Concept targets (not stated) | YAML map 42:7, 137:54, 256:170, 512:29, 1024:110, hand-picked; ten-seed preset adds 33, 191, 4, 68, 190 from `numpy.random.default_rng(20261209)` (`llm/scripts/draw_phase3_targets.py:35, 57-58`) | "Targets for the five original seeds were chosen by hand before the runs; targets for added seeds were drawn uniformly without replacement with a recorded seed." Ten seeds are not in this campaign |
| l.460 (four operators) | `llm_mutator.py:1036-1039` | Use the code's operator names and weights |
| l.465, l.520 ("alone", "jointly required") | `run_phase3b_deepity_cure.py:158-160` | "The tight arm changes band, bank and lexicon together." |
| l.528, l.547, l.574 ("single-step") | `phase7_shared_bridge.yaml`: `forgetting_steps_single: 120`, `forgetting_lr_adam: 0.005`, `forgetting_lr_lora_adam: 0.008` | "Single-edit (120 optimizer steps; LoRA at 0.008, others at 0.005)." |
| l.582 ("3x horizon") | Phase 5b YAML: population 36 and burst population 24, against 24 and 12 in Phase 3b | State that population sizes also change |
| l.663, l.744 ("6-core") | `docs/rerun-manifest_2026-12-09.md` l.103 (12 cores); threads pinned to 6 [O] | "12-core workstation, 6 threads; all numbers recomputed at commit X after the memory fault of `docs/cpu-nondeterminism_2026-12-09.md`." |
| l.642 ("pre-registered") | Vault commit `6b04fe4` | Cite it and list deviations |

### Manuscript numbers versus re-run outputs

Phase 1 source: `llm/llm_efe_picbreeder/outputs/phase1_track1/summary.json`. Phase 0 sources: `llm/outputs/phase0_sanity/summary.json`, `llm/outputs/phase0_sanity_gemma3_1b/summary.json`. Values are Gemma-3-1B / Gemma-2-2B unless stated.

| Claim and main.tex line | Manuscript | New value | Verdict |
|---|---|---|---|
| Lossless port bound, l.348 | 9.54e-7 / 5.36e-7 | 3.58e-7 / 4.17e-7 | holds |
| SGD twin R2 and PSNR, l.349 | 0.9943, 44.3 dB / 0.9652, 44.0 dB | 0.9936, 45.6 dB / 0.9609, 45.9 dB | magnitude changes |
| Novel maps EFE vs SGD, l.351-352 | 3.66x / 3.33x, 5/5 | 3.23x / 5.38x, 5/5 | magnitude changes |
| PCA symmetry cut, l.354-355 | 46.1% (4/5) / 62.6% (5/5) | 60.3% (5/5) / 60.0% (5/5) | magnitude changes |
| Fact(r) EFE vs SGD, l.357 | 0.327 vs 0.391 (1/5) / 0.367 vs 0.382 (3/5) | 0.312 vs 0.348 (2/5) / 0.290 vs 0.386 (0/5) | sign holds; Gemma-2 count worsens |
| Sparse-DAG Adam forgetting, l.359 | 0.00600 / 0.00300 | 0.00520 / 0.00145 | magnitude changes |
| vs Dense UFR+X, l.360, l.374 | 1.23x (3/5) / 2.52x (5/5, CI excludes 0) | 2.13x (5/5) / 4.82x (5/5, CI includes 0) | significance changes |
| vs Dense SGD twin, l.361 | 1.32x (4/5) / 2.05x (4/5) | 2.29x (5/5) / 3.82x (5/5); parity-filtered Gemma-3 n = 4, CI includes 0 | significance changes |
| SGD vs Adam on UFR+X, l.363 | 1.78x / 5.07x | 3.89x / 7.01x | magnitude changes |
| Step-1 and Step-2 awakening, l.364 | 97.9, 91.5 / 99.4, 93.4 % | 96.8, 94.9 / 99.2, 97.9 % | holds |
| Niches and outer cascades, l.367 | 54.4, 120.8 / 48.0, 91.6 | 52.0, 108.6 / 49.0, 78.8 | magnitude changes |
| Core gates passed, l.341, l.374 | 5/6 / 6/6 | 6/6 / 6/6 (all ports, unfiltered) | sign changes |
| Torus column, l.348-368 | as printed | identical to printed digits; 9.00x vs SGD twin becomes 1.86x (3/4) after parity exclusion | holds; ratio does not survive parity |
| Abstract ranges, l.84 | 3.33-3.66x; 46.1-62.6%; 1.32-2.05x (4/5); 1.23-2.52x | 3.23-5.38x; 60.0-60.3%; 2.29-3.82x (5/5); 2.13-4.82x | magnitude changes |
| Pre-flight verdict, l.751 | all four gates pass | Gate 4 NO-GO on both tiers | sign changes |
| SAE slice latency, l.778 | 0.407 ms / 0.673 ms (GPT-2 / Gemma-3) | 1.113 ms / 1.769 ms; M = 128: 0.791 / 1.220 ms | magnitude changes; fails 0.6 ms |
| GPT-2 trap ratio, naive joint MI, tail-NLL diff, l.764, l.774, l.777 | 3.72x; 10.37 (6 clusters); 4.30e-6 | 3.76x; 12.27 (8 clusters); 9.54e-7 | magnitude changes |
| Tail-NLL overhead, l.262, l.777 | below 19.5%; 19.4% / 18.2% | 20.4% / 18.6% | magnitude changes; bound in l.262 no longer true |
| Gemma-3 isotropy, trap, Loewner rows, l.759-771 | as printed | equal to printed digits (55.70x is 55.69x) | holds |
| Tables 3 to 8, C1, D1; Track 2A, 2B, 3 text; abstract transfer, Track 3 and scale-up numbers; scorecard | as printed | none | not yet re-run |

### New findings

| Title | Location | Severity | Evidence | Fix | Falsifies |
|---|---|---|---|---|---|
| N1. Phase 1 writes outside its declared folder; its provenance manifest is empty | `run_phase1_track1_ufr.py:1822-1825`; `runs/rerun_campaign/provenance/p2_phase1.json` | MEDIUM | YAML `output_dir` is repo-relative and is joined to the package root [S]; outputs sit in `llm/llm_efe_picbreeder/outputs/phase1_track1`; manifest has `"files": {}` and state has `output_files: 0` [O] | Resolve against the repository root as phases 2 to 7 do; re-hash | A non-empty manifest for `p2_phase1` |
| N2. A registered H4 kill criterion is not a gate and fires in the completed re-run | Plan l.320; `run_phase1_track1_ufr.py:885-900`; l.652 | HIGH | Plan: H4 refuted if "Fixed-Goal evolution matches UFR", and confirmation requires lower sweep jitter and higher Fact(r) [S]. Gate list has none of these [S]. Re-run [O]: Cascading vs Fixed-Goal, Gemma-3, novel maps 0.294 vs 0.245 (p 1.0), PCA 0.320 vs 0.283 (p 0.875), forgetting 0.00520 vs 0.00521 (p 0.94); Gemma-2 PCA 0.292 vs 0.209, Fixed-Goal better on 4/5; EFE loses jitter 0/5 (Gemma-3) and Fact(r) 2/5 and 0/5. Printed verdict: CONDITIONAL GO | Add the gates; score H4 on the registered criteria or disclose the deviation | Cascading beating Fixed-Goal on novel maps, PCA symmetry and forgetting on at least 4/5 seeds on both teachers |
| N3. The rebuilt concept bank is reordered, so positional Phase 3 targets and `cNNN` labels point to other features | `run_phase3_sae_eot_ablation.py:1787-1788`; `phase3_sae_eot_ablation.yaml` target map | MEDIUM | `pos_sae_indices` of new vs archived `whitening_and_concepts.pt` (read with zipfile and struct) [O]: same 256 feature ids, 156 positions differ. Index 54: SAE 3394 then, 1307 now; index 170: 1455 then, 4712 now; index 110: 10231 then, 2464 now; indices 7 and 29 unchanged. By source, the Fixed Single-Concept arm for seeds 137, 256, 1024 now optimizes features nobody selected; the YAML comment still names the old ones | Key targets by SAE feature id | Phase 3 run files for those seeds recording SAE ids 3394, 1455, 10231 |
| N4. Phase 0 returns NO-GO and nothing enforces it | `run_phase0_sanity.py:917-927`; l.744 | MEDIUM | Sole failing term is slice latency below 0.6 ms (`:925`) [S, O]; exit code 0 and later steps ran [O]. Slice latency rose 2.5 to 2.7 times while other timings moved under 10 percent, consistent with the float32 path added for E3 (inference) | Report the timing term as failed, or separate timing from correctness gates; drop "must pass" | A Phase 0 run at this commit with slice latency under 0.6 ms |
| N5. Parity exclusion and Holm exist only in an appended block; verdict, gates and Table 1 use all ports; reports mislabel t intervals as bootstrap | `run_phase1_track1_ufr.py:804-811, 1339, 1437-1439`; `run_phase2...:1984, 2013`; `run_phase6...:1853-1855`; `run_phase7...:1172, 1289-1291` | MEDIUM | Gates read unfiltered `stats` [S]. New Phase 1 report lines 11, 49, 51 say "10,000-resample bootstrap" [O]. Effect [O]: Gemma-3 Sparse-DAG vs SGD twin, all ports 5/5 with CI [-0.0118, -0.0016]; parity-filtered n = 4, p 0.125, CI [-0.0233, +0.0016] | Compute gates and Table 1 on included ports; rename labels | Gates recomputed on included ports giving the same outcomes and intervals |
| N6. Table 5 "Blind Deepity 100.0% (16/16)" for the Mad-Libs Loose Ref arm has no audit record | l.472; archived `phase3b_deepity_cure/runs/blind_audit_seed42.json` | MEDIUM | The file holds two arms, `llm_mut_cascading_efe` and `madlibs_tight_nll` [O]. The only 16/16 loose-band audit is the Phase 3 tuple, a different run (150 generations, population 48, M = 256) | Audit that arm or label the cell as taken from Phase 3 | An audit file with 16 rated rows for the Phase 3b loose arm |
| N7. Transfer models deviate from the registered plan | l.498-507, l.653; plan l.196, 306, 321 | MEDIUM | Plan names Llama-3.2-1B and Qwen2.5-1.5B; "Pythia" does not occur in it [S]. Runs use Pythia-160M and GPT-2 (`phase3b_deepity_cure.yaml`) [S]. GPT-2 Small is also the Tier-0A pre-flight model, so "strictly unseen" is inaccurate for it | Disclose; add a registered model | A dated plan revision naming these models before Phase 3b |
| N8. "34.0x to 38.0x" niche expansion divides by 1.8 plus or minus 2.5 | l.465, l.520, l.650 | LOW | Denominator SD exceeds its mean [S, manuscript]; a seed with zero tight-arm niches makes the per-seed ratio undefined | Report differences with intervals | Tight-arm niche counts above zero on all five seeds in the re-run |

### Not checked

Nothing was executed: no experiment script, no pytest, no LaTeX build. Phases 2, 3, 3b, 5b, 6 and 7 have no completed output, so Tables 3 to 8, C1, D1 and every Track 2A, 2B and 3 number are uncompared; the running folders were not read for numbers. N3 rests on the completed Phase 0 artifact and on source; the Phase 3 run files were not opened and the cause of the reordering (the 2026-12-08 curator change or numerics) was not isolated. Audit items A7, A11, A14, A15, A16 and the Phase 7 cache path were not re-read; A5 was read at the cited lines only; E4 by one grep. `git_dirty: true` in the Phase 1 provenance record is unexplained (tracked code is clean now). Figures, the PDF, proofs, the bibliography and the ten-seed presets were not examined.


## 3. Referee report, round 2: `ufr_adapter_grafting` (Paper 3)

Verdict: the manuscript does not describe the experiment the repository now runs. Every number outside Table A1 is pending, most protocol statements are false against current code, and the code still has three defects that affect verdicts (Suite A leak measurement, P3-H4 without matched CE drop, an asymmetric learning-rate grid in Suite B2). Recommendation unchanged: reject until the re-run lands and the text is rewritten around it.

Re-run state, read in `runs/rerun_campaign/state.json`: `s0_p3_phase0` completed at commit `b5baa64` (`a309367` changed only the orchestrator, `scripts/run_exaptation_bursts.py` and tests). The four suite steps have no entry, so they have not started. `settings.with_controls` is `false`: `--pareto-sweep`, `--val-early-stop-all` and `--dataset-seed-follows-run-seed` will not run. Evidence tags: [S] read in source, [O] read in an output file. Nothing was executed.

Abbreviations: A = `llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/p3_suite_a_protocol.py`; B = `.../grafting/p3_suite_b_protocol.py`; C = `.../grafting/stage2_controls.py`; G3 and G2 = `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py` and `..._gemma2.py`; Y = `llm_efe_picbreeder/configs/p3_gemma{3_1b,2_2b}_full.yaml`.

### Round-1 items: status

| Item | Status | Evidence | What remains |
|---|---|---|---|
| M1 method does not learn the tasks | PENDING-RERUN, OPEN-TEXT | `no_adapter` arm in Suite A (A:4454) and B2 (G3:176, G2:201) [S]; H5 uses raw top-1 (B:1180) | l.84, 538, 568 must call the plateau base accuracy; delete "66.9% / 64.2%" |
| M2 matched effect size: H2 | CLOSED-CODE, PENDING-RERUN | strength sweep and per-seed matched-lift KL (A:2602-2626, 3502-3523) [S] | replace l.372 ratios |
| M2: LoReFT, soft-prompt, B2 forgetting ratios | OPEN-TEXT | matched lift exists only under `--pareto-sweep` (A:4466); controls off [O] | remove unmatched ratios (l.84, 99, 367, 533, 536, 568) or schedule the sweep |
| M2: H4 at matched CE drop | OPEN-CODE | `_matched_ce` returns `possible: False` without `forget_kl_curve` (B:957-968); no script writes that key (grep) [S] | log per-step forgetting KL, or state that H4 is scored at unequal CE drop |
| M3 hybrid tables | PENDING-RERUN | one commit, no resume by default | Tables 3 to 5, A4 |
| M3 "matched T0 parity" (l.432) | OPEN-TEXT | LoReFT T0 is validation-selected; LoRA T0 is 120 fixed steps (G3:2206-2224); nothing equalizes T0 lift [S] | report T0 lift per arm |
| M4 mis-tuned baselines | CLOSED-CODE, PENDING-RERUN, OPEN-TEXT | Suite A grid and early stopping (A:1870-1920, 2059-2073); B2 grid (B:68-76, 778-821) [S] | state recipes; see N3 |
| M5 "exact zero leakage": Suite B | CLOSED-CODE, PENDING-RERUN | realized BF16 is the headline; LoRA leak is `None` (G3:1395-1438, 1491-1499; G2:1313-1325) [S] | table columns |
| M5: Suite A | OPEN-CODE | SAE-span arms get an FP32 recomputation, other arms the realized difference (A:2259-2263) [S] | measure both for every arm |
| M5: text | OPEN-TEXT | Phase 0 [O]: FP32 3.67e-7 / 5.18e-7; realized BF16 1.73e-3 / 1.69e-3 | "exact zero" at l.84, 99, 367, 544, 674 |
| M6 exact dormancy never observed | OPEN-TEXT, PENDING-RERUN | `a_off_wiki_exact_zero_frac` recorded (A:2516); Phase 0 conditional graft at exact zero on 0.31 / 0.44 of prompts [O] | report the fraction for both models |
| M7 H1 GO from a diverged control | CLOSED-CODE, PENDING-RERUN | `score_p3_h1` (A:3204-3267), call site A:3471-3484, commit `8a8190f` [S] | rewrite l.367-369, 556; see N1 |
| M8 shared dataset across seeds | OPEN-TEXT | seed 42 unless the flag is set (A:4275, 4395); controls off | disclose |
| M8 uncorrected floor p | OPEN-TEXT | `holm_adjust` (`src/efe_picbreeder/stats.py:164`) is called by no Paper 3 file [S] | say no comparison can pass 0.05 two-sided at n = 5 |
| M8 Adam or SGD per metric | CLOSED-CODE, OPEN-TEXT | `H5_PRIMARY_ARM` (B:1095) | l.536 |
| M8 BF16 floor, conditional guard | CLOSED-CODE (Suite B), OPEN-TEXT | FP32 head default (G3:4099, G2:4744); one pass, anomalies counted and accepted (G3:561-571, G2:795-801) [S] | l.309, 634 describe a guard that no longer runs; Suite A has neither FP32 head nor guard |
| M9 two experiments: Suite A | CLOSED-CODE, PENDING-RERUN | both drivers are 70-line wrappers over A [S] | text |
| M9: Suite B | OPEN-CODE, OPEN-TEXT | two scripts (5,480 and 4,634 lines); pack lengths 32 (G3:4299-4319) against 40/44 (G2:4924-4934); seed offsets (G3:1962, G2:2302); N6, N7 | list the differences; drop "replication" |
| M10 pre-registration | OPEN-TEXT | plan committed in the vault repository at `ae733cc`, 2026-12-07 14:33; first results `fa6ee1d`, 2026-12-08 00:40 [git log] | cite it; list deviations (N9); delete "without revising" (l.84, 97, 544, 549) |
| M11 awakening restates Adam; random mask 104/88 parameters | OPEN-TEXT | code unchanged | l.293, 381, 421, 565; N5 |
| M12 abstract, limitations | OPEN-TEXT | none | rewrite after re-run |
| Minor numeric inconsistencies | PENDING-RERUN | n/a | n/a |
| Minor: $L_{\text{tail}}$ never estimated | OPEN-EXPERIMENT | no estimator in `src` or `scripts` (grep) | Theorem 2 bound stays uncompared |
| G2 resume | PENDING-RERUN | `--resume` passed only under `--resume-interrupted` | n/a |
| G9 pad handling | CLOSED-CODE | `_off_ppl_ratio` (A:2541-2569) | numbers |
| G14 "strictly disjoint" | OPEN-TEXT | near-duplicate audit is report-only (C:377-441) | quote its fractions |

No item is withdrawn.

### Hypothesis criteria: manuscript, scorer, decisions

| Gate | main.tex | Scorer | Decisions or plan | Agree |
|---|---|---|---|---|
| H1 statistic | l.367: gate "KL ≤ 0.05, $P_{\text{nat}}=0$"; l.369 adds lift/(1+100 KL) | lift if $P_{\text{nat}} \le 10^{-9}$ on both test halves and on-topic PPL ratio ≤ 1.15, else 0 (A:1706-1714, 2480-2482) | decision 7 | No |
| H1 GO | l.369: Gemma-2 GO on GPT-2 z-lift 4/5, p = 0.0938 | every seed control-valid; UFR > 0 and ≥ 3x soft prompt on every seed; pooled collapse ≤ 15% and lift over base p ≤ 0.10 under both auditors (A:3235-3245) | 7, 7b | No |
| H1 kill | l.369: two "hard checks" | soft prompt ≥ UFR on ≥ 3/5 valid seeds; collapse; cross-family failure (A:3243-3244) | plan | No |
| H1 collapse | undefined | auditor PPL > 1000, 3-gram repetition > 0.30, or < 8 characters (A:3092-3097) | plan: "$P_{\text{nat}} > 0$"; no decision | No |
| H2 | l.372: unmatched 5.06x to 7.84x | per-seed matched-lift ratio ≥ 10 for CAA and SAE on all seeds, CAST Pareto on ≥ 4/5; kill at < 5 on ≥ 2/5, \|ΔPPL\| > 3% on a majority, CAST on ≥ 3/5 (A:3287-3366) | 8a | No |
| H3 gap | l.375: standard-to-paraphrase, 1.19x (2/5) | train-to-paraphrase $\max(0, \ell_{\text{evo0}} - \ell_{\text{para}})$; ratio ≥ 2 on every seed; kill < 1.5 on a majority (A:2307, 3414-3430, 3540) | 8b is silent | No (N4) |
| H3 other | l.375 | Loewner, lag-10 < 0.02, BALD > 10 on all seeds; $Q_{\text{reach}} \ge 0.45$ and both Q above Direct NEAT on ≥ 4/5 (A:3423-3434) | plan | Yes |
| H4 | l.424-426: seed-mean ratios | headline cell only; per-seed ratios ≥ 5 (dense UFR+X, dense MLP), below random mask, Step-1 awakening ≥ 90%, Adam/SGD ≥ 3, incompatible ≥ 3, each on ≥ 4/5; kills at < 2, random mask, < 1.5, floor 2.0 (B:898-911, 971-1088) | 10, 12a | No: plan requires matched CE drop; the 2.0 floor is unregistered (B:906-908) |
| H5 | l.536-538: Adam or SGD per metric | Adam only; per seed ≥ 0.90 of LoReFT r4, r1, O-LoRA top-1, strictly better BWT, T6 KL and max PPL than five comparators, PPL ≤ 1.05, on ≥ 4/5; kills on means (B:1095-1271) | 12b | No: 12b says "matched current-task accuracy"; code matches lift only with sweep points, else the trained point (B:1117-1149) |

Protocol parameters:

| Parameter | main.tex | Code and config | Agree |
|---|---|---|---|
| Evolution | l.631: Gemma-3 60 generations; Gemma-2 Taylor-screened, 16 x 12 | both: P = 24, G = 60 outer, 16 inner, 6 live evaluations, live-sensitivity search (Y; A:1393-1600) | No |
| $\rho_{\text{cap}}$, gain | 0.0382 and 0.1000 (l.307, 320, 538, 544, 576) | clamp(1.5 $\rho_{\text{cal}}$, 0.038, 0.15) = 0.0382 and 0.0975; gain = $\rho_{\text{cal}}$, so the Gemma-2 gain falls from 0.11 to 0.065 (A:431-438) | No |
| Suite A baselines | not stated | Adam, constant rate, clip 2.0, batch 32, budget 120; grid x1/3, x1, x3 around 0.022 (dense), 0.0012 / 0.00095 (LoReFT), 0.11 with init scale 0.1 or 0.5 (soft prompt); validation every 5 updates, patience 3, criterion gated lift on 64 prompts (Y; A:330-355) | Absent |
| B1 | l.381, 391, 631: 60 and 40 steps, B = 8 | 60 steps, batch 16, four dormancy cells, 64 runs per seed (Y; G3:1930-1965) | No |
| B2 | l.437, 469: 50 and 24 steps | 50 on both; LoReFT 0.002, LoRA 0.001, same grid | No |
| Margin, STE | l.279-282 scalar $\tau_{\text{margin}}$; l.426 fixed 0.10 | headline $\tau_k$ = clamp(max_off_0 + 0.01, 0.10, 0.14); selective leaky STE, ε = 0.05 (B:59-62, 251) | No |
| Intervals | l.309, 641, 696, 731: 10,000-resample bootstrap | paired t interval, exact sign flip (`stats.py:105`); Wilcoxon only in G2 | No |
| Seeds, evaluation sizes, $\tau_{\text{gate}}$, $\delta_{\text{dz}}$ | l.191, 309, 315 | 5 seeds; 128 / 32 / 96 prompts; 0.15, 0.05 | Yes |

Theorem 4. The manuscript statement (l.288-296) and the theory document (`Research/docs/research/2026-12-07-ufr-adapter-grafting/03_math_grafting_theory.md`, section 4.2; not under `llm_efe_picbreeder/`) agree, except that the manuscript drops the clause of C1 that the edited channel is active on $\mathcal{D}_j$. The implemented margin satisfies Eq. (4.3) channel by channel when max_off_0 < 0.14. It leaves the theorem in four places. (1) When max_off_0 ≥ 0.14 the clamp gives $\tau_k = 0.14 \le$ max_off_0, the hinge has nonzero gradient at Step 1, and Part 1's zero-gradient premise fails. The manuscript's own case (l.426, channel 2 at 0.59 to 0.80) is of this kind, so the headline cell does not remove the dormancy floor that l.426 blames. The decisions document's sentence that the capped margin "satisfies" Eq. (4.3) is false here. (2) `n_c1_violations` (B:252) counts Eq. (4.3), which the theory document does not call C1, and over-counts the band 0.13 to 0.14; `n_hinge_active_at_init` (B:253) is the exact count. Neither enters the verdict (B:1297 only reports). (3) The theory document's C1, untouched channels dormant on $\mathcal{D}_j$, is measured nowhere: `detect_coldstart_channels` (B:287-301) inspects primary channels only. (4) The two global-STE cells pass ε-gradient into every dormant channel (B:304-307), against Part 1. In the selective cell a cold edited channel receives gradient scaled by ε = 0.05; Adam's first step is invariant to that scale and SGD's is not, so the Adam-to-SGD contrast there contains a factor 1/ε that the theorem does not.

### Manuscript versus current code

| Line | Code | The manuscript should say |
|---|---|---|
| 309, 634 | G3:561-571, G2:795-801 | Suite B evaluations run the final norm and unembedding in FP32 in one pass; anomalies under one threshold set are counted and accepted. Suite A uses the BF16 head with no guard. `docs/rerun-manifest_2026-12-09.md` l.5 ("two-pass consensus") is wrong too. |
| 315 | A:132-146, 4454 | 13 rows per model: No-EoT on both models, plus a no-adapter row. |
| 367 | A:2259-2263 | the Suite A leak for SAE-span arms is an FP32 recomputation. |
| 381 | B:557 (margin from each arm's own outputs) | the hinge has one form for the four architectures; the margins $\tau_k$ are arm-specific. |
| 432 | B:69-76; G3:2312-2354 | LoReFT, LoRA, O-LoRA and dense MLPs get a learning-rate grid with validation selection; UFR, dense UFR+X, random mask and Direct NEAT train 50 steps at one rate. |
| 646-665 | `run_p3_phase0_sanity.py:655` | Phase 0 used $\rho_{\text{cap}}$ = 0.05 on Gemma-3, not 0.0382. |
| `GRAFTING_README.md` 43, 47 | A:4099-4114 | `--inner-pop`, `--baseline-steps`, `--rho-cap` no longer exist. |

Phase 0, the only completed step. Table A1 equals the archived 2026-12-07 output; the new output [O] differs:

| Quantity | Manuscript | New |
|---|---|---|
| Gemma-3 mean (min) causal lift; max off-topic KL | +0.1000 (+0.0731); 0.0142 | +0.1010 (+0.0750); 0.0143 |
| Port max abs Δ, Gemma-3 | 1.01e-6 | 1.07e-6 |
| FP32 leak | 2.85e-7 / 6.11e-7 | 3.67e-7 / 5.18e-7 |
| BALD separation (also l.307) | 64.27x / 121.60x | 63.11x / 125.02x |
| Loewner min eigenvalue | −3.10e-16 / −3.62e-16 | −8.17e-16 / −3.45e-16 |
| Norms, whitening cosines, $\mu(D)$, feature IDs, $\rho_{\text{cal}}$, parity, KV match, Step-2 ratio; all Gemma-2 atom rows | n/a | unchanged at printed precision |
| Not in Table A1 | n/a | realized BF16 leak 1.73e-3 / 1.69e-3; 128-prompt on-trigger lift +0.0030 / +0.0046 with per-prompt win rate 0.47 / 0.41 |

Tables and figures:

| Item | Replaced by | Structure |
|---|---|---|
| Table 1, Fig. 2, Fig. A1, Tables A2, A3 | `p3_suite_a_gemma3`, `p3_suite_a_gemma2` | add No-EoT (Panel B) and no-adapter rows, a gated-lift column and control-validity counts; A3 intervals become paired t and its "∞" row disappears; the radial sweep now exists for both models |
| Table 2 | `p3_suite_b_gemma3`, `p3_suite_b_gemma2` | does not fit: four dormancy cells per model; needs the headline cell, a 2 x 2 table, CE drops and hinge-active counts |
| Tables 3, 4 | same | 15 rows, no † rows; leak column becomes realized BF16 with empty LoRA cells; the two tables use different fifth columns and intruder units, and the shared schema (B:833-845) has neither |
| Table 5, Table A5 | same | column sets and prompts differ by model (N7) |
| Fig. 3, Fig. A2, Tables 6, A4 | all four steps | A4 loses the † pairings, gains per-seed ratios and log-ratio tests |
| Table A1 | `s0_p3_phase0` (complete) | three latency rows have no source (N8) |

### New findings

**N1. P3-H1 can reach GO only against a weak control, including an untrained one.** Location: A:3235-3245; C:311-323. Severity: HIGH. Evidence [S]: a seed is a win when the control is fluent, UFR > 0 and UFR ≥ 3x control, so a fluent control with non-positive lift loses to any positive UFR lift. The stopper scores the untrained module at update 0 and restores it if nothing beats it; under the gated criterion every non-fluent checkpoint scores 0, so a random soft prompt with small positive validation lift is selected and counts as valid. With UFR near 0.02 to 0.04 nats, GO needs a control below about 0.013 nats; a trained fluent soft prompt (+1.16 on Gemma-3 in round 1) gives NO-GO. Decision 7b removed the earlier guard on non-positive-lift controls. Fix: report per seed the control's selected step, rate, init scale and raw test lift, and state that a GO with `selected_step = 0` or non-positive control lift does not test the hypothesis. Falsifies: every valid seed has `selected_step > 0` and control lift above UFR's.

**N2. The soft-prompt control is not scale-matched across models.** Location: `baselines_graft.py:1042-1049`; Y `soft_prompt.lr_center`. Severity: MEDIUM (static analysis, unmeasured). Evidence [S, O]: its perturbation is absolute while residual norms are 16,040 and 360; one Adam grid spanning 9x serves a 45x scale gap. Round 1's divergence at 0.08 on Gemma-2 and success at 0.15 on Gemma-3 fits this. Control validity under N1 can then split by model for a reason unrelated to the hypothesis. Fix: report the selected control's relative perturbation norm per seed and model. Falsifies: comparable relative norms and `selected_step > 0` on both models.

**N3. Suite B2 tunes the comparators and not the method.** Location: B:69-76; G3:2312-2354; G2:2694-2708. Severity: HIGH. Evidence [S]: dense MLPs and the unrestricted baselines get three learning rates and best-step selection on current-task validation lift; UFR, dense UFR+X, the random mask and Direct NEAT run one rate with no selection. Forgetting is not in the criterion, so tuned arms drift toward larger steps and more forgetting. The within-span ratios (l.533) and the H5 clause "beats dense MLP on BWT and KL" then compare arms at different rates. Fix: state it; report within-span forgetting at matched lift or equal rate. Falsifies: `lr_grid.selected_mult` is 1.0 for the dense MLPs on all tasks and seeds.

**N4. The H3 paraphrase-gap statistic changed after the first results and no decision records it.** Location: A:3540-3541; `git show ae5e9ab:llm_efe_picbreeder/scripts/run_p3_suite_a_gemma3.py` l.2747-2749. Severity: MEDIUM. Evidence [S]: the old scorer accepted either gap; the manuscript judged the standard-to-paraphrase gap (1.19x, fail) and reports the train-to-paraphrase gap at 12.95x; the new scorer uses only the second. The No-EoT arm also trains on 64 prompts instead of 128, without the dormancy pool (A:1294-1297), so the ratio confounds V with data size. Fix: disclose as post hoc; report both gaps. Falsifies: a dated record of the statistic before 2026-12-08.

**N5. Awakening is a thresholded statistic with an optimizer-dependent threshold.** Location: `sae_span_graft.py:648-649`; G3:1965; G2:1726. Severity: MEDIUM. Evidence [S, O]: the threshold is 0.1 η: 5e-4 for Adam, 5e-3 for SGD. In Phase 0 at a common 1e-3, SGD moves row-j off-support weights by 6.5e-4 at Step 1 (scored 0%) and 1.26e-3 at Step 2 (scored 100%). "0% under SGD" reports threshold placement, and the manuscript never states the threshold. Fix: state it; report mean absolute ΔW for both optimizers. Falsifies: fractions unchanged under one absolute threshold.

**N6. The random-mask control is built differently on the two models, and no difference row lists it.** Location: G2:1092-1150, 2021-2031; G3:1038-1102, 1830-1838. Severity: MEDIUM. Evidence [S]: Gemma-2 uses 1,500 steps, final weights, clip 3.0, 1,536 points; Gemma-3 uses 1,800 steps, best-loss weights, clip 5.0, up to 2,048 points. Y `twin_distill_steps` is read only by G3; `loreft_ranks` by neither. This control decides an H4 kill. Fix: one function. Falsifies: equal distillation $R^2$ under either recipe.

**N7. Step-T6 audit prompts are seed-rotated on Gemma-3 and fixed on Gemma-2.** Location: G3:2234-2251; G2:2439-2460. Severity: LOW. Decision 13 reached Suite A only; the H5 ME-PPL check reads this audit. Fix: one rule. Falsifies: not applicable; read in source.

**N8. Table A1's latency rows and the l.305 speedups have no generating step.** Location: main.tex l.305, 663-665. Severity: LOW. Evidence: no timing keys in the Phase 0 summary [O]; no speedup code in `run_p3_phase0_sanity.py` (grep). Fix: remove or re-measure. Falsifies: a campaign artifact holding these numbers.

**N9. Every stage 2 decision postdates the first complete results.** Location: `docs/stage2-decisions_2026-12-09.md` l.3; commits `fa6ee1d`, `99d9f6e`, `8a8190f`. Severity: HIGH for the text. Evidence: results 2026-12-08; decisions 2026-12-09 evening; Phase 0 re-run minutes later. "None was chosen after seeing results" holds only for the re-run; decisions 7 and 10 address failures the manuscript itself reports (l.369, 426). Fix: a deviations table listing decisions 1 to 13, the collapse definition, the H3 gap, the 2.0 floor and the majority conventions, each marked as made after unblinding. Falsifies: not applicable; dates are in git.

**N10. Direct-Goal NEAT differs from the EFE arm in three ways.** Location: A:1288-1290, 1361-1366. Severity: MEDIUM. Evidence [S]: no epistemic term, no connection cost, no skill curriculum. "2.08x sparser than Direct NEAT" (l.375) follows from the connection cost. Fix: attribute it so, or add a cost-only arm. Falsifies: equal edge counts with the cost on and the epistemic term off.

Smaller: Table 1 Panel B lists 8 parameters for Static SAE Clamping against 9,216 in Panel A; the code counts $K d_{\text{model}}$ on both (A:2473-2474).

### Not checked

Nothing was run: no test, script or tokenizer. Whether Suite B Gemma-3 prompts exceed the 32-token pack and lose their final tokens (no truncation assert there, unlike A:4340-4348) is unverified. The N2 arithmetic is unmeasured. Proofs, bibliography and figure content were not read. The Suite B scripts were read at the cited ranges only, about a fifth of each. Whether the Paper 3 steps will run at 6 or 8 threads is open (state.json records a thread override to 8). The archived Suite A and B outputs were not re-read against the manuscript; round 1 did that.


## 4. Referee report, round 2: `p4_plasticity_frontier` (Paper 4)

Evidence tags: [S] source at commit a309367; [O] new output file; [A] archived pre-fix output, computed under unstable memory; [G] git history. Nothing was executed except standard-library readers on JSON files. Unprefixed `:n` locations are in `plasticity/p4_runner_core.py`, except in the next paragraph, where they are in the preflight script.

### The failed preflight

What the check computes now [S]. `natural_dormancy_check` (`scripts/run_p4_phase0_preflight.py:88-146`) builds one `HybridSAEKeyGate` per model (`sae_weight=0.35`, 32 key atoms, no T0 anchors, no union bound; `:261`, `:433`), registers one task key from the content tokens of the first four training prompts of C1 task 1 (`:194`, `:259-262`), and fits background statistics on 16 WikiText-2 dormancy-train passages at 32 tokens (`:218-231`). The graft has 64 atoms and a random, untrained write matrix, N(0, 0.15^2), seed 42 (`:264-267`). The check routes the first eight held-out WikiText-2 passages (`off_test_wikitext[:8]`, 32 tokens, last four positions scored) at Layer 17 with the 16k Gemma Scope 2 SAE or Layer 20 with the 32k Matryoshka SAE. It passes only if the maximum gate, the active-token count, the maximum absolute edit and the mean KL are all exactly zero (`:133`, `:145`). Both models feed one conjunction and one exit code (`:599-609`, `:630-631`).

What it computed before [G]. The gate was `wiki_outside_cone_mean_kl == 0.0`, measured after `dorm_router.task_taus.fill_(1e6)`, so the router could not fire and zero KL was forced (audit F10). The calibrated KL came from the same router as today, was shown against `<= 0.01` with status PASS or WARN, and was not a term of `all_go`. The old GO therefore came from the forced-threshold tautology, not from a 0.01 tolerance. The change is commit dcc2d0f (2026-12-09 11:49 -0600); no later commit touches the script. The preflight was not re-run between that commit and the campaign, so the manuscript (saved 13:41 that day) quotes the old script's output.

| Quantity | Gemma-3-1B, new [O] | Gemma-2-2B, new [O] | Gemma-2-2B, archive [A] |
|:--|--:|--:|--:|
| Calibrated tau | 0.2441 | 0.1866 | not recorded |
| Active / content tokens | 0 / 224 | 2 / 222 | not recorded |
| Maximum gate | 0 | 0.1721 | not recorded |
| Maximum absolute edit | 0 | 0.03125 | not recorded |
| Mean KL | 0 | 3.709092197823338e-05 | 3.709092197823338e-05 |
| Passages with exactly zero KL | 8 / 8 | 7 / 8 | 7 / 8 |
| Outcome | pass | fail | GO, by the forced gate |

The Gemma-2-2B value is identical to 16 digits in three runs: 2026-12-08T21:18Z (commit 03d568b [G]), 2026-12-09T05:34Z [A] and 2026-12-10T14:29Z [O]. The NO-GO is a change of gate, not of measurement, and not a memory artifact. Every other numeric cell of manuscript Table `tab:preflight` (l.650-655) reproduces in the new output. Gemma-3-1B passes every term on its own; the script has no per-model verdict.

The check does not exercise the benchmark router [S]. The benchmark uses 64 key atoms, registers T0 anchors (`:2417-2418`), fits background on all 336 dormancy passages (`:5858-5880`), builds keys from prediction-position states of all training prompts (`:2439`), and scores dormancy on held-out passages at 48 tokens (`:5861-5863`). In the archived benchmark outputs [A], dynamic-SAE arms have exactly zero off-topic KL on 93.75% of passages on Gemma-3-1B (all five seeds; WikiKL 0.0010 to 0.0039) and 84.4% on Gemma-2-2B at m=64. The C2 scaling probe records a token-level WikiText false-trigger rate for the hybrid router of 6.6% (N=6) to 8.1% (N=16) on Gemma-3-1B and 1.0% to 2.5% on Gemma-2-2B (`n16_scaling_probe.routers.hybrid_t0.*.wiki_off_fp`, identical on all seeds). At benchmark scale the router fires off-topic on both models, more often on Gemma-3-1B, the reverse of the preflight ordering. The strict gate applied to the benchmark router would fail both models. Because the preflight graft is random, its KL of 3.7e-5 says nothing about trained grafts.

| Manuscript line | Claim | Effect of the new result |
|:--|:--|:--|
| l.118, 151, 234, 596 | "When dormant, Delta h ≡ 0 bitwise"; "bitwise 0 outside trigger cone"; Theorem 3 part 3 | Conditional on no trigger, with an expected-KL bound in p_fp; not contradicted |
| l.233, 451 | Threshold schedule at alpha_fp = 0.01; false triggers "as predicted" | Not what the code runs (New findings 1) |
| l.638, 643, 654 | "all pre-flight verification gates"; row "Dormant WikiText-2 KL (forced dormant / calibrated)", 0.00000 / 0.00004 (87.5%), target ≤ 0.01, PASS | Numbers reproduce; the forced path no longer exists; the committed script returns FAIL and NO-GO |
| l.728, 740 | "off-topic exact preservation" | Contradicted as a general statement, as it already was by Off EM 92.5% to 95.0% |
| l.767 | "(Exact bitwise match)", one Gemma-3-1B example | Not contradicted |
| l.334, 526 | Dynamic grafts "trade 0.0021–0.0164 WikiText-2 KL"; "G2 WikiKL 0.0164 > 0.01" | The paper already reports nonzero off-topic KL on both models |

The theory does not need exact zero off-topic activation. Theorem 3 part 3 is an identity conditional on h lying outside the trigger cone, with expected off-topic KL bounded by a term proportional to a positive false-trigger probability. The registered criteria are tolerances: H1 `T6 WikiKL <= 0.005` with kill `> 0.01`; H3 `T12 WikiKL <= 0.008` with kill `> 0.02` and off-topic exact match at least 90% (plan `02_math_and_benchmark_plan.md:318, 320`; scorer `:4402, 4412, 4548-4550, 4586`). Registered Checkpoint 0 lists leakage and `< 1e-4` parity only (plan `:341`); no dormancy gate was registered. Neither gate matches the claims. The old one was a tautology. The new one tests zero false triggers on eight passages, which no theorem or hypothesis asserts and which Table 1 already refutes. The claims require exact zero conditional on no trigger, plus a measured false-trigger rate and KL inside the registered tolerances.

Results that inherit the issue: the Forget KL (T0-T5) ratios 27.4x, 31.6x and 130x, because round-1 M4 showed that column is mostly T0 base-skill KL, which is false triggering on prompts the T0 anchors should protect; the Wiki KL and Max PPL columns with H1 c3, the H1 kill and H3 c3; Integrity-32, where every Gemma-2-2B dynamic and free-residual arm reads 0.719 against base 0.688 (l.310-315) and Gemma-3-1B m=16 reads 0.563 against 0.594 (l.294), so the graft alters answers on probes meant to be off-topic; Off EM, near-miss KL and the N=6 to 16 probe; and the H5 statement that one rho transfers across models. On-topic token-decay results do not depend on it, and Suite C3 measures its own Wiki KL.

| Option | Consequence for the manuscript |
|:--|:--|
| A. Report Gemma-2-2B as a failed preflight; present Gemma-3-1B only | Needs a per-model verdict or an orchestrator override. Removes Panel B of Tables 1 to 4, all of P4-H5, the cross-SAE comparison, the cross-model figure and the 45.6x norm-span claim. H1 to H4 were registered "on both" models and cannot be scored as registered. The exclusion would rest on a gate added after results and on a toy router, while the archived benchmark shows Gemma-3-1B firing off-topic more often. Must be disclosed as post hoc. |
| B. Restate with a measured tolerance, both models | The gate becomes a tolerance or a report, a post hoc change that must be dated. The tolerance must come from the registration (0.005, 0.01), not from the observed 3.7e-5. Row l.654 becomes a gate, active-token and KL triple; l.728 and l.740 are reworded; a token-level false-trigger rate and exact-zero fraction per arm are added (C1 does not log the rate; only C2 does, `:3020`). |
| C. Change router thresholds | In the YAML `routing:` block this changes every C1 to C3 arm and fingerprint and trades against paraphrase recall (H3 c2) and current-task accuracy. The trigger is a failure on held-out test passages, so the new value must be chosen on dormancy-train or validation text and disclosed as post hoc. `use_union_bound: true` changed no routing metric in the archived probe. Changing only the preflight to match the benchmark router leaves the benchmark untouched; archived rates indicate the strict gate would still fail. |
| D. Split the gate: hard gate on the conditional identity (zero KL on passages with no active token), false-trigger rate reported | Tests Theorem 3 part 3 as stated, with no threshold tuning. Still a post hoc redefinition to disclose. |
| E. Keep the NO-GO | Paper 4 gets no recomputed numbers; every value stays from the unstable-memory runs. |

### Round-1 items: status

| Item | Status | Evidence | What remains |
|:--|:--|:--|:--|
| M1 scorecard not reproducible | OPEN-TEXT | H4 cannot be FAIL without a kill (`:4661-4662`) [S]; archive says PARTIAL on both models [A] | Rebuild the table from the re-run `summary.json`; Gemma-2-2B H4 is PARTIAL with 0 of 3 criteria |
| M2 H4 c3 | OPEN-TEXT | Live overlap scored (`:4655`), flagged post hoc as D5 (`:4951-4959`) | Call the registered c3 vacuous and the live analogue unregistered. The live statistic is a support count at threshold 1e-12 under leaky STE (`dynamic_sae_graft.py:959`; `:3886-3897`), consistent with the exact 6/15 and 5/15 values |
| M3 dark-matter causation | PENDING-RERUN | Random-subspace, norm-matched and empirical-null controls exist (`:460-493`); `with_controls: false` in `state.json` [O] | The running campaign will not produce them |
| M4 forgetting column | PENDING-RERUN | `final_forget_kl_t0` and `final_forget_kl_t1_t5` always written (`:2020-2024`); routed PEFT arms only under controls | Two columns; ratios restated on T1 to T5 |
| M5 arm selected on test | PENDING-RERUN | `base_ungrafted` always on (`:518-536, 2947`); `validation_select` only under controls (`:5036`) | Base row; scorecard on `dyn_sae_m256` |
| M6 BF16 evaluation | PENDING-RERUN | Consensus is the default (`:5834-5838`); cause recorded as memory | Rewrite l.271 |
| M7 pseudo-replication | OPEN-CODE | No `holm_adjust` call in `plasticity/`; no zero-variance flag (`dark_matter_audit.py:891-936`) | Probe metrics are seed-independent [A]; report once, not as 5/5 |
| M8 C3 and Theorem 4 part 3 | OPEN-TEXT | Learning-rate sweep only under controls (`:4033-4046`) | State that the measured leak lies outside the theorem's (0, 0.15) |
| M9 decay "cure" | PENDING-RERUN | Persistence windows under controls (`:4202-4229`) | Controls off |
| M10 pre-registration framing | OPEN-TEXT | D1 to D9 in code (`:4904-4998`) | Delete "without post-hoc revision" (l.91, 512, 517) |
| M11 baselines | OPEN-EXPERIMENT | One learning rate per C1 and C2 method (`:2141-2150, 2441`); no grid in code or manifest | Grid; GRACE and WISE fidelity check |
| Minor: leaky Paper 3 numbers and "confirms 79.0%" | OPEN-TEXT | Unchanged | Diagnostic is not re-run (manifest l.67) |
| Minor: inconsistent ranges | OPEN-TEXT | Unchanged | |
| Minor: three operator-norm values | OPEN-TEXT | New preflight gives 1.1594 again [O] | Label each computation |
| Minor: hybrid FgtKL worse than O-LoRA omitted | OPEN-TEXT | Unchanged (l.449) | |
| Minor: Off EM beside "bitwise 0" | OPEN-TEXT | See first section | |
| Minor: wording | OPEN-TEXT | Unchanged | |
| F1 | OPEN-TEXT | Invariant unscored (`:3950-3953, 4806`) | Remove from "Verified" (l.537) |
| F2 | PENDING-RERUN | As M6 | |
| F3 | PENDING-RERUN | Excess over analytic null scored (`:4460`) | Abstract and conclusion wording |
| F4 | OPEN-TEXT | Dagger rows unchanged | |
| F5 | OPEN-TEXT | Parity unscored (`:4480-4484, 4738-4743`) | Copied rows l.409, 424; PASS row l.653 |
| F6 | OPEN-TEXT | Script superseded | See the mismatch table |
| F7 | CLOSED-CODE | Fingerprinted resume and blind-audit cache (`:285-352, 4151-4165, 5773-5780`) | None |
| F8 | OPEN-TEXT | Failed sub-criteria still under-listed | |
| F9 and appendix ledger | OPEN-TEXT | Unchanged (l.609-632) | |
| F10 | OPEN-TEXT | Gate replaced in dcc2d0f; now NO-GO | Owner decision |
| F12 | PENDING-RERUN | Counters added (`dark_matter_audit.py:556-564`) | `register_task` calibration values still discarded (`:2439`) |
| F13 | OPEN-TEXT | Rule defined (`dark_matter_audit.py:1351-1360`); NLL still spans prompt plus completion | State the rule |

Counts: OPEN-TEXT 18, PENDING-RERUN 8, OPEN-CODE 1, OPEN-EXPERIMENT 1, CLOSED-CODE 1, WITHDRAWN 0.

### Hypothesis criteria: manuscript and scorer

| Item | Manuscript | Scorer | Agree now |
|:--|:--|:--|:--|
| Preflight gate | l.654: KL ≤ 0.01, PASS | Bitwise zero (`run_p4_phase0_preflight.py:599-609`); plan `:341` has no dormancy gate | No, three ways |
| H1, H3 backward transfer | Not stated | `max(0, -BWT)` (`:4364, 4399, 4496, 4527`), D1 | No, undisclosed |
| H1 c1 | l.334 "0/5 monotone wins", tied to FinT1 and lift; Gemma-2-2B 3/5 omitted | Per-seed CurT1 m16 < m64 < m256 (`:4378-4379`) | No |
| H1 c2 arm | l.525: m=64 on Gemma-3-1B | `dyn_sae_m256` (`:4362, 4383-4392`) | No |
| H1 c3 | l.526 lists Gemma-2-2B WikiKL only | WikiKL ≤ 0.005, combined FgtKL ≤ 0.10 (`:4398-4405`), D9 | Partly; Gemma-3-1B FgtKL 0.124 unlisted |
| H2 c1 | sin^2 under "Verified" (l.528); CurT1 ≥ 78% failure absent | `:4455-4462`, with excess over null > 0 (D3, post hoc) | No |
| H2 c3 and kill | "4-tok parity structural" (l.529) | Removed (`:4480-4490`), D4 post hoc | In substance; deviation undisclosed |
| H3 c3 near-miss | l.532 omits WISE | Four baselines (`:4539-4547`) | No |
| H3 kill 4 | Absent | Implemented (`:4558-4588`), D8; not triggered on archived means (recall gap -0.086 on Gemma-3-1B, collision gap +0.078 on Gemma-2-2B, from Table 3) | No |
| H4 c3 | Live overlap called "pre-registered" (l.504, 506, 538) | Live (`:4655`), D5 post hoc | No |
| H4 verdict, Gemma-2-2B | FAIL (l.536) | PARTIAL unless a kill fires (`:4661-4662`) | No |
| H5 c1 and kill | Coherence failure only (l.540-542) | No H1 to H4 FAIL; kill on any FAIL (`:4830-4853`), D6 | No |
| H5 c2 | Not disclosed | Both above null (`:4842-4848`), D7 post hoc | No |

### Manuscript versus current code

| Manuscript | Code or config [S] | Sentence the manuscript should carry |
|:--|:--|:--|
| l.271, 638, 691; intervals at l.387, 504, 506: "paired bootstrap CIs" | `ci95_paired_t` (`dark_matter_audit.py:1094-1110`); bootstrap kept "for compatibility" (`:1112`); no Holm in Paper 4 | "Intervals are paired Student-t 95% intervals on seed differences. P-values are exact sign-flip values with a two-sided minimum of 0.0625 at five seeds. No multiplicity correction is applied." |
| l.271: continuation evaluations "single-pass BF16"; seed-42 recheck | Consensus by default; FP32 head only with `--force-consensus-evals` (`:5834-5838`), which the orchestrator does not pass (`scripts/run_all_reruns.py:281-290`). The manifest (l.5) says FP32 head by default; the wrapper docstring says single-pass (`run_p4_all_gemma2.py:8-9`) | "Every base, off-topic and continuation evaluation runs two BF16 passes that must agree, with an FP32 output-head fallback on disagreement." |
| l.552: omega = 0.5 | `routing.sae_weight: 0.35`, both YAMLs | "omega = 0.35" |
| l.233, 451: threshold schedule | `use_union_bound: false`; rule at `trigger_routing.py:1320-1326` | "Thresholds equal the calibration maximum of the off-topic score plus 0.6 SD, blended with the 10th percentile of on-task scores. The union-bound schedule is not applied in the reported arms." |
| l.271: "identical dimensionless rho=1.0 … zero per-model radius retuning" | Gemma-3-1B multi-layer arm: rho 0.5 per site, lr 0.008 (`p4_gemma3_1b.yaml:70, 76`; `:2133, 2540`) | "The multi-layer arm uses rho = 0.5 at each of three sites." |
| l.91, 512, 517: "without post-hoc revision" | `deviations_from_registered_plan()`, written to `summary.json` (`:5566`) | A dated paragraph listing D1 to D9, with D3, D4, D5, D7 marked as made after results |
| Table 1: one forgetting column, no base row; fluency rule undefined | `:2020-2024`; `:518-536`; `dark_matter_audit.py:1351-1360` | Two forgetting columns; a base row; "A completion passes if its mean token NLL under the auditor, over prompt plus completion, lies in [1.0, 6.5] and its trigram repetition is at most 0.15." |
| l.292, 308 "Paper 3 UFR (K=8, rho_cal)"; l.247 rho = 0.0382 | Genome, rho_cal, rho_cap read from the unified Suite A checkpoint (`:2229-2238`; `grafting/p3_suite_a_protocol.py:4147-4196`); trained with fixed margin 0.10, global leaky STE 0.05, Adam 0.005, 24 to 35 steps (`:1369-1430, 2141-2144`) | "The K=8 topology and radius come from the Paper 3 Suite A run under its unified protocol; here it is trained with a fixed dormancy margin and global leaky STE, unlike the Paper 3 headline arm." |
| Abstract l.80, l.89, Table l.661-686: seed-42 diagnostic | Script superseded, not re-run (manifest l.67) | Mark as historical leaky-split values that were not recomputed, or remove |
| l.638: preflight "prior to 5-seed execution (19.9 s)" | The 19.9 s run is stamped 2026-12-09T05:34:52Z, after the last run file; the pre-run preflight took 21.8 s [G] | Replace with the re-run value and outcome |
| l.271: guard counts | Counters changed (`dark_matter_audit.py:556-564`) | Replace after the re-run |

`docs/stage2-decisions_2026-12-09.md` has no Paper 4 entry. The Paper 4 runner imports neither `p3_suite_a_protocol.py` nor `p3_suite_b_protocol.py`; its Paper 3 dependencies are the Phase 0 artifact and the Suite A checkpoint. The `grafting/` files it imports are unchanged since dcc2d0f [G].

### New findings

**1. The off-topic false-trigger rate exceeds the design rate of Theorem 3 and is not reported**
Location: main.tex l.233, l.451; `:3347-3349, 3385, 3020`; `trigger_routing.py:1407-1413`.
Severity: HIGH.
Evidence: With thresholds at mu_off + sigma_off sqrt(2 ln(N/alpha)), part 2 bounds the false-trigger probability by alpha_fp = 0.01. The probe's union-bound router has thresholds at least that high by construction, yet its token-level WikiText rate is 0.066 to 0.081 on Gemma-3-1B and 0.010 to 0.025 on Gemma-2-2B, identical to the plain router's [A]. The z values at l.451 are formula outputs (`:3385`), and the reported arms run with `use_union_bound: false`.
Fix: Report the measured rate per router and N beside the bound, and state that the sub-Gaussian model with calibration moments fails on held-out text.
Falsifies: Re-run probe rates at or below 0.01 for the union router on both models.

**2. Off-topic thresholds are calibrated at 32 tokens and tested at 48**
Location: `:5858-5863`; near-miss at `:6007-6008`.
Severity: MEDIUM.
Evidence: `off_dorm` uses `max_length=32`; `off_test_wiki` and the near-miss split use 48, so positions 33 to 48 have no calibration counterpart. Whether this causes the false triggers is unmeasured.
Fix: Calibrate and test at one length, or report the trigger rate by position.
Falsifies: A trigger rate at positions 33 to 48 no higher than at positions up to 32.

**3. Suite C3 does not run the optimizers that Theorem 4 part 3 describes**
Location: `:1691-1722, 3886-3897`; `suite_c3` in both YAMLs; main.tex l.254, l.506.
Severity: HIGH.
Evidence: Both optimizers pass through `clip_grad_norm_(max_norm=2.0)` (`:1721`). On a clipped step momentum SGD applies a normalized gradient (Pascanu et al. 2013, Sec. 3.2) and is not linear in gradient magnitude, the premise of the quadratic-suppression claim; pre-clip norms are not logged. A new optimizer is built per task (`:1691-1695`), resetting moments and momentum. Adam's per-coordinate step is about the learning rate at any gradient scale (Kingma and Ba 2015, Sec. 2.1), so the displacement available to leaked coordinates is steps times lr: 35 x 0.015 = 0.525 on Gemma-3-1B against 24 x 0.015 = 0.36 on Gemma-2-2B, a 1.46x gap that the manuscript attributes to leakage of 40% against 33%. Training and the overlap audit use a global leaky STE of 0.05, the construction stage 2 decision 10 removed from the Paper 3 headline arm because it gives dormant channels nonzero gradient. Table 4 shows plasticity is unmatched for random-sparse: CurT1 0.400 to 0.368 and 0.420 to 0.367 from Adam to SGD, against 0.400 to 0.389 and 0.411 to 0.396 for UFR. The manuscript states none of clipping, reset, STE or learning rates.
Fix: Log pre-clip norm and clipped fraction per arm, state the four settings, and compare optimizers at matched CurT1 within topology.
Falsifies: Clipped fraction zero on all SGD arms and an unchanged SGD-to-Adam ratio at equal steps per task on both models.

**4. The design cannot support a corrected family of about 40 tests at 5 or 10 seeds**
Location: `src/efe_picbreeder/stats.py:39-46, 164-182`; `configs/p4_*_10seed.yaml`.
Severity: MEDIUM.
Evidence: The exact sign-flip minimum is 2^(1-n) two-sided: 0.0625 at n = 5, 0.00195 at n = 10. Holm (1979) needs the smallest p at or below 0.05/m, so n = 10 supports at most 25 two-sided tests (51 one-sided). Round 1 counted about 40. `holm_adjust` exists but Paper 4 never calls it.
Fix: Declare a primary family of at most 25 comparisons before the re-run, or use at least 11 seeds.
Falsifies: A pre-declared primary family of 25 or fewer.

**5. Paper 4 baselines no longer follow the Paper 3 protocol, and no decision records this**
Location: `:1369-1430, 2141-2150`; stage 2 decisions 5, 9, 10.
Severity: MEDIUM.
Evidence: Paper 3 now tunes LoReFT, O-LoRA and LoRA on a three-point learning-rate grid selected on validation, trains 60 and 50 steps per task, and uses a per-channel margin with selective STE. Paper 4 trains the same families at one learning rate for 24 to 35 steps with a fixed margin and global STE, and l.271 presents them as Paper 3's baselines.
Fix: Record a decision for Paper 4 and state the differences in the protocol paragraph.
Falsifies: A dated decision entry covering Paper 4.

**6. Preflight reporting defects**
Location: `run_p4_phase0_preflight.py:582, 592, 519, 521`; `:280-281, 5757-5760`; `scripts/run_all_reruns.py:281-290`.
Severity: LOW.
Evidence: The console prints "Gemma-2-2B PASS" beside `NaturalDormancy=FAIL` in all three logs [O]. The generated report carries two rows on one quantity with opposite status. The runner never reads the preflight verdict; only the orchestrator's `needs` enforces it. Both Paper 4 steps wait on Paper 3 Suite B, whose outputs the runner does not read.
Fix: Per-model verdict, one dormancy row, and a dependency on Suite A.
Falsifies: A read of the preflight verdict inside the runner.

### Not checked

No script, test or LaTeX was run; `tests/test_stage2_p4_controls.py` is unexecuted and the control arms were read only at the dispatch level. `baselines_p4.py`, figures, proofs and the bibliography were not read. Every archived number cited here comes from the unstable-memory runs and may move. The cause of the off-topic triggers, whether the clip fires, and the router's scale and median calibration values (not logged) could not be determined. Compatibility of `_deserialize_genome` with the unified checkpoint was not traced, and no Paper 3 step has run. The Kingma and Ba, Pascanu et al. and Holm citations are from memory. The campaign state records an `--allow-commit-mismatch` override (b5baa64 to a309367); the diff between them touches no LLM code [G].


## 5. Novelty, citations and falsifiability, round 2

Evidence tags: [S] read in source (code, config, manuscript, log or output file); [W] read in a primary source on the web (arXiv listing, API or HTML, PMLR, Crossref); [D] stated in a repository document, not checked in code; [U] not checked. The four manuscripts and bibliographies are unchanged since round 1 [S]. The running campaign has `with_controls: false` and five seeds (`runs/rerun_campaign/state.json`; gating at `scripts/run_all_reruns.py:380, 442`) [S]. "PENDING-RERUN (controls off)" means the control exists and the current campaign will not run it.

### Round-1 items: status

| Item | Status | Evidence | What remains |
|---|---|---|---|
| 5a P1 selector novelty versus Earle et al. | OPEN-TEXT | P1 never mentions Earle [S]; arXiv:2605.23908 selects by prompted VLM plus epsilon-greedy [W] | Cite at l.84, 95; narrow l.75 to "closed-form posterior-variance selector" |
| 5a P1 score anticipated (Henaff; Mavor-Parker) | OPEN-TEXT | Abstracts confirm an elliptical embedding bonus and curiosity reduced by aleatoric variance [W]; Henaff section 4.1 [U] | Cite both at l.98 |
| 5a P1 "precluding limit cycles" | OPEN-TEXT | l.75, 181 unchanged [S] | Delete the clause |
| 5a P1 "induces compact UFR circuits without human feedback" | PENDING-RERUN (controls off) | `p1c_selector_ablated_ufr` is control-only (`run_all_reruns.py:218-220`) [S] | Run it; N1 removes the current evidence |
| 5a P2 "untested quadrant" | OPEN-TEXT | Earle App. C.1 repeats the weight-sweep analysis on VLM-selected CPPNs and names the NEAT-versus-SGD confound [W] | Correct Table 1; narrow l.93, 110 |
| 5a P2 naturalness floor plus SAE maximization | OPEN-TEXT | Thompson et al. reconfirmed [W]; two more priors below | Cite; narrow l.84 |
| 5a P3 l.108 and P4 l.106 "None of these ..." | OPEN-TEXT | SAE-SSV (EMNLP 2025), RILKE (ACL 2026), SCAN reconfirmed [W]; none cited [S] | Cite; drop the conjunctions |
| 5a P4 "strongest frontier", arm chosen per model | OPEN-TEXT | Scorer side closed: H1 scored on `dyn_sae_m256` only (`p4_runner_core.py:4359-4417`) [S] | l.93, 555: m=256 registered, m=64 exploratory |
| 5a Series: "internally FER LLM" | OPEN-TEXT | Kumar et al. abstract: position paper, single-image task; Lehman and Stanley text: no language-model experiment [W] | P2 l.84, 91, 93: state as hypothesis |
| 5b Five author or venue errors (P2) | OPEN-TEXT | All reconfirmed [W] | Corrections below |
| 5b `engels2024darkmatter` forms | OPEN-TEXT | arXiv: Engels, "Logan Riggs", Tegmark; v2 (2025-03) "Published in TMLR" [W] | One form; TMLR year 2024 unconfirmed |
| 5b `qiao2026mbf` | WITHDRAWN | ICLR 2026 poster page exists for arXiv:2512.23017 [W] | None; the doubt is resolved |
| 5b Five works cited for claims they do not make (Earle, Shai, Engels, Kumar and Lehman, SAILS) | OPEN-TEXT | Earle: "It may be that ... auto-sycophantic loops"; Shai: synthetic processes only; Engels: over 90% of error norm linearly predictable; SAILS: subspace used "to initialize LoRA adapters" [W] | P2 l.91, 107, 421, 649; P3 l.93, 111, 117; P4 l.109, 112 |
| 5b "UFR+X" names two constructions | OPEN-TEXT | Lehman and Stanley add GELU neurons with outgoing weights "initialized near zero"; no Adam-versus-SGD account in the text read (Appendix C truncated) [W] | Name the series' variant as its own |
| 5b P1 missing sources | OPEN-TEXT | No EoT, KoLeo, Vendi or Earle entry [S] | Add four entries |
| 5c.1 P3 forgetting ratios against an inert arm | PENDING-RERUN (`p3_suite_b_*`), partly controls off | H5 has accuracy clauses (`p3_suite_b_protocol.py:1196, 1225`); H4 ratios stay unmatched, matched CE drop is diagnostic (`:957-968`); matched-lift dominance needs `--pareto-sweep` (`:1117-1149`) [S]; no-adapter row [D] | Lead with matched comparisons |
| 5c.2 P4 dark matter at the null | PENDING-RERUN (controls off) | GO needs positive excess over the analytic null (`p4_runner_core.py:4425-4462`); kill is still raw sin^2 < 0.20 (`:4487`); empirical null under `--controls` [S] | l.80, 95, 549, 555: remove "causing" |
| 5c.3 "UFR" reduces to sparsity or a hand mask | PENDING-RERUN (controls off) | Selector-ablated step and `--matched-adaptation` are control-gated [S] | Rename arms in P3, P4 |
| 5c.4 P2 kills scored as Partial and Cured; probes swapped | OPEN-TEXT; probes OPEN-EXPERIMENT | Scorers emit "NO-GO / PARTIAL" (`run_phase2_observer_ablation.py:1627`; `run_phase3b_deepity_cure.py:2527`); plan l.196 registers Llama-3.2-1B or Qwen2.5-1.5B, code uses Pythia-160M and GPT-2 [S] | Relabel; disclose or run the registered probes |
| 5c.5 "Pre-registered" | OPEN-TEXT | 12 (P3) and 16 (P4) mentions [S] | N2 |
| 5c.6 I4 awakening fraction | OPEN-EXPERIMENT | Thresholds 0.5 lr (`ufr_suite.py:870`) and 0.1 lr (`sae_span_graft.py:648`); still a GO clause (`p3_suite_b_protocol.py:1002, 1014`) [S] | A statistic that can fail under Adam |
| 5c.6 G6, F1, F3, F5, F9 | CLOSED-CODE | `p3_suite_a_protocol.py:3232-3245`; `p4_runner_core.py:4460, 4480-4484, 4610-4655`; `dark_matter_audit.py:215-240` (fails on rank-deficient blocks only) [S] | P3 l.556 and P4 l.528, 537 still show the old readings |
| 5c.6 A1 | OPEN-EXPERIMENT | N4 | Blinded audit wired to the verdict |
| 5c.7 P1 Active Inference vocabulary | OPEN-TEXT | l.86, 207-211, 230 unchanged [S] | As round 1 |
| 5c.8 P1 headline metric near its objective | OPEN-TEXT | CLIP-space population metrics exist in the completed step (`run_ablations.py:1126-1132`) [S] | Lead with them |
| 5c.9, 5c.10 Self-citation as authority; verbs | OPEN-TEXT | P4 l.87 still quotes "681x-3,672x"; P1 l.75, 333, 550, P2 l.650, P3 l.544 unchanged [S] | As round 1 |
| 5d Four abstracts | OPEN-TEXT | Unchanged [S] | State each verdict and seed count |

### Post hoc decisions and the disclosure each needs

| Decision | Paper | Direction it can move a verdict | Disclosure sentence |
|---|---|---|---|
| P=24, G=60 on both models; one search, observer block, rho rule, tuned baselines, B1/B2 steps 60/50 (decisions 1-6, 9, 11, 13; YAML [S]) | P3 | Either way: the evolved arm gets about four times the outer generations of the withdrawn runs [D]; baselines gain a learning-rate grid. Stricter: registered per-model budgets. Owner picked the Gemma-3 budget for both. | "Both models use P=24, G=60 and Suite B steps 60/50; the plan registered P=20, G=50 and 40/40 for Gemma-2-2B, and the withdrawn runs used population 44 with 14 to 16 outer generations. Search, observer weights and baseline tuning were unified after those runs; Table X lists each change." |
| Gated-lift statistic and "control invalid" rule (7, 7b; `p3_suite_a_protocol.py:1706-1714, 3232-3245` [S]) | P3 | Both ways. It blocks GO from a failed control. It also drops the seed from the kill count: with both gated lifts at zero the plain rule counts a soft-prompt match, so NO-GO can become PARTIAL. Stricter: no verdict. Looser: the withdrawn rule. Owner picked the middle. | "P3-H1 uses a fluency-gated lift chosen after the first results. A seed whose soft-prompt control fails fluency counts toward neither wins nor kills, and GO needs all seeds valid; valid-seed counts are reported. The GO first reported for Gemma-2-2B came from a failed control and is withdrawn." |
| H2 matched lift: undefined seeds count toward neither GO nor kill (`:3309, 3325-3329`); no zero-strength sweep point [S]. Not on the list. | P3 | Both ways; a graft weaker than the weakest swept point escapes the ratio kill. Stricter: undefined counts as kill. | "Where the graft's lift lies outside a static baseline's swept range the matched ratio is undefined and the seed is dropped from both counts (k of 5)." |
| Headline dormancy cell (10; `p3_suite_b_protocol.py:119, 1064-1088` [S]) | P3 | Either way; one of four cells gives the verdict. It is the withdrawn Gemma-2 configuration up to a new cap [D], so "before any result" holds for the re-run only. Stricter: all four cells. Looser: best cell. | "P3-H4 and Suite B2 are scored in one cell of a 2 x 2 dormancy ablation, fixed from Theorem 4 after the first results; it follows the withdrawn Gemma-2-2B configuration. Table X gives all four verdicts." |
| Incompatible-control kill floor 2.0 (`:906-908`, "Not in the registered plan") [S]. Not on the list. | P3 | Against only. Stricter: 3.0. Looser: none. | "The 2x incompatible-control kill floor is not in the plan." |
| H5 on the Adam arm only (12b; `:1095`) [S] | P3 | Against or neutral versus the withdrawn best-of-two rule. | "P3-H5 is scored on the Adam arm; the withdrawn analysis took the better optimizer." |
| Twin parity R^2 0.99, PSNR 38 dB; twin target 40 dB (`twin_parity.py`) [S] | P1, P2 | Toward "not evaluable" only; conditions on images a twin can fit. Looser: keep and flag (withdrawn P1 rule). Owner picked exclusion. | "A genome enters the novel-map and forgetting comparisons only if every SGD twin reaches R^2 >= 0.99 and PSNR >= 38 dB, a rule set after the first results. It excluded k of n genomes (Table X); no test is reported below n = 3." |
| Phase 3 targets (`draw_phase3_targets.py`; 10-seed YAML l.96-112) [S] | P2 | Either way (control arm). Only five added seeds are drawn; seeds 42 to 1024 stay hand-picked and the running campaign uses no drawn target; the rebuilt bank can change the concept at each index. Stricter: draw all ten. | "Targets for seeds 42 to 1024 were chosen by hand; targets for added seeds were drawn uniformly with generator seed 20261209. Table X gives the concept at each index in the rebuilt bank." |
| Paired t intervals, sign-flip, Holm (`stats.py`) [S] | All | Against only for interval statements; no P3 or P4 scorer reads an interval or adjusted p [S]. Holm covers stage 2 control families only. Stricter: Holm across headline comparisons. | "Intervals are paired Student-t; the earlier percentile bootstrap intervals are withdrawn. Sign-flip p-values are exact (floor 0.0625 at n = 5). Holm adjustment covers the families in Table X only." |
| Exaptation spec skipped (`run_exaptation_bursts.py:182-208`; `summary.json`) [S] | P1 | None on a paired test (matched pairs are skull and butterfly); one of six lineages leaves Table A7. Committed (8a970c5, 2026-12-10) after attempt 1 failed on the recomputed archive [S], so it postdates a re-run result. Looser: substitute. | "The exaptation lineages were chosen from the first run's niches. The recomputed archive holds 59 niches and no dragonfly niche; that lineage is omitted, a rule adopted after the recomputed archive was seen." |
| NaturalDormancy preflight (`run_p4_phase0_preflight.py:88-146`) [S] | P4 | Against only. Old: thresholds forced to 1e6 and a 0.01 KL tolerance. New: calibrated thresholds, exact zero. Gemma-2-2B: gate max 0.17, KL 3.7e-5, NO-GO (`s0_p4_preflight.attempt3.log`) [S]. | "On Gemma-2-2B the calibrated router is active on off-topic text (maximum gate 0.17, mean KL 3.7e-5); the earlier preflight passed this under a 0.01 tolerance." A tolerance added now must be stated as chosen after this value. |
| Scorer edits: live-overlap c3, excess-over-null clause, parity clause removed, H3 kill 4 added on seed means (`p4_runner_core.py:4460, 4480, 4558-4588, 4610`) [S]. Not on the list. | P4 | Against only; the parity removal is neutral. | "Four scorer clauses changed after the first results; Table X gives each and its effect on the withdrawn verdicts." |

Memory fault and recomputation. Each manuscript owes a methods paragraph stating [S, `docs/cpu-nondeterminism_2026-12-09.md`]: the first results were computed on memory that failed Memtest86+ (9 errors in one pass) with 1 to 7 percent of repeated identical passes differing; everything was recomputed at default memory speed after 0 of 119 repeat passes differed in FP32 and BF16; the four-pass memory test at default speed is not yet recorded. Code and protocol changed in the same interval, so a difference between a withdrawn and a new number cannot be assigned to hardware or to code. A reader is owed one table of withdrawn and recomputed headline values and that sentence. The campaign also ran three jobs in parallel and under a commit-mismatch override (the diff touches only the orchestrator and the exaptation script) [S]. Whether cached model files were re-hashed is unrecorded [U]. P1 l.553 and P3 l.305 describe the hardware and say none of this.

### Claims no re-run outcome could contradict

| Manuscript | Line | Claim | Why |
|---|---|---|---|
| P1 | 550 | "a principled autonomous replacement for human selection" | No human arm and no criterion; no GO or NO-GO scorer found in P1 scripts by search [S] |
| P1 | 75, 181 | "precluding limit cycles" | The paper reports nonzero revisit rates; no rate refutes the clause |
| P1 | 75 | "corroborating the UFR+X capacity effect" | Written at p = 0.75, n = 3; now n = 0 (N1) |
| P2 | 660, 663 | Results "support the Principle of Representational Asymmetry" | H3 and H5 return GO or "MIXED / PARTIAL" only (`run_phase3b_deepity_cure.py:2541-2563`) [S]; "Cured (GO)", "Substrate-Dep.", "Split" are not scorer outputs |
| P2 | 653 | H5 Track 2A GO | Unrelated drift is zero by construction, as the row itself says |
| P3 | 84, 97, 544, 549 | "without revising kill criteria" | A claim about procedure, false against the decision record (N2) |
| P3 | 99, 544 | Sparsity is "the dominant within-span stabilizer" | A random mask matching reads as sparsity; a random mask losing would read as evolved topology |
| P3 | 84, 579 | "fundamental", "hard plasticity ceiling" | A failed H5 bar narrated as a finding at K=8, rho <= 0.10; P4 reports the ceiling moving with m |
| P3 | 84, 99, 565 | Step-1 awakening 97 to 100% under Adam | Threshold 0.1 lr against a first Adam step of about lr |
| P4 | 118, 151 | "When dormant, Delta h = 0 bitwise" | Conditional on a zero gate; the manuscript's own table has 87.5% exact-zero KL on Gemma-2-2B (l.654) |
| P4 | 80, 95, 549, 555 | Dark matter "causing" negative lift and looping | The geometric kill bar (0.20) sits below the isotropic null (0.78, 0.89); both signs were read as support |
| P4 | 93, 555 | "strongest ... frontier" at m = 64 to 256; UFR "paired with Momentum-SGD" | Best m per model; a two-factor conjunction (under Adam on Gemma-3-1B random sparsity forgot less, l.97) |

PARTIAL is a residual in every scorer read: any outcome that is neither GO nor a fired kill (`p3_suite_a_protocol.py:3198-3201`; `p3_suite_b_protocol.py:1086, 1230`; `p4_runner_core.py:4417, 4491, 4589, 4662`) [S]. P3-H1 returns PARTIAL with zero valid seeds if the two auditor clauses pass. The manuscripts read PARTIAL as "verified mechanisms".

Supported in the withdrawn results only through a rule since tightened: P3-H1 "GO" on Gemma-2-2B (l.556); the P4 preflight PASS (l.654); P4-H2 "Verified: sin^2" (l.528), whose excess over the null is negative at the reported values; P4-H4 overlap "0.0000 vs 0.9551" (l.537); the P1 UFR paragraph (l.75); every bootstrap interval (P1 l.248, 544; P2 l.97; P3 l.309).

### Citations

Reconfirmed wrong [W]: `luo2026rcd` is Wenshui Luo, Jialiang Tang, Jie Yang, Chen Gong; `barinpacela2026ood` is Vitória Barin-Pacela, Shruti Joshi, Isabela Camacho, Simon Lacoste-Julien, David Klindt, 42nd UAI, PMLR 337:364-412, 2026; `li2025saeillusion` begins Aaron J. Li; `choudhury2026bedllm` begins Deepro Choudhury, Sinead Williamson; `peng2025saeunknowns` is the 43rd ICML, PMLR 306, 2026.

New this round [W]: `shai2026factored` (P3, P4) second author is Loren, not "Lucas", Amdahl-Culleton; `aparin2026anglenorm` (P3, P4) first author is Georgii, not "Gleb", Aparin; `gupta2025encore` (P4) third author is Maochuan Lu, not "Lu, Maojia"; `heap2025random` (P2) carries a superseded title, now "Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers"; `sun2025transformer2` is cited at P3 l.117 as gradient-free, and its abstract describes expert vectors trained by reinforcement learning; `liapis2013delenox` is cited at P1 l.84 for pixel objectives stalling on white noise, and the paper is a novelty-search and autoencoder system for CPPN spaceships (listing read, full text not); `dinh2026graft` returns identifier 2611.18638 with published date 2026-10-14 from the arXiv API, unresolved. A further 10 entries in P1, 10 in P2, 9 in P3 and 11 in P4 matched the arXiv API, Crossref or PMLR on authors, title and date.

Newly found prior art, abstracts read [W], none cited in any manuscript [S]. Sheppard, Albalak, Lehman and Stanley, "Are UFOs Real? Introducing Unified Factored Organizers" (arXiv:2611.11862, 2026-11-09): a learned regularizer steering gradient-trained networks toward aligned representations, tested on image regression and a transformer learning modular arithmetic. It contradicts P2 l.663 ("need not await new gradient-descent regularizers") and is a route to the series' target that needs no selector. Graham et al., "ContextBench" (arXiv:2506.15735, ICLR 2026) and Cardoso et al., "ADAPT" (arXiv:2602.17867): fluent inputs optimized to activate SAE latents with fluency as a second objective, by evolutionary prompt optimization; ADAPT on Gemma-2-2B. With Thompson et al. they anticipate P2's naturalness floor plus SAE utility over evolved text; the posterior-variance term and the student-network audit remain. Wang et al., "MEMOIR" (arXiv:2506.07899, NeurIPS 2025): a residual memory whose sample-dependent masks confine each edit to its own parameter subset, selected at inference by activation matching. It anticipates P4's gated residual memory with per-task isolation, without SAEs. Five queries found no Picbreeder automation with a closed-form selector and two found no NEAT-evolved module in an SAE span, so the narrowed P1 and P3 claims survive a limited search.

### New findings

#### N1. The completed re-run leaves P1's UFR evidence without evaluable comparisons
- Location: P1 title, l.75, 287-390, 550; `outputs/ufr_forgetting/summary.json`, `outputs/phase12_object_ufr/summary.json`, `outputs/kumar_alignment/summary.json`.
- Severity: HIGH
- Evidence: Twin parity excludes 3 of 3 seeds from the forgetting comparison (twin PSNR mean 29.0 dB, R^2 min 0.59), 2 of 3 objects (eye and apple; mushroom remains) and 2 of 3 seeds from the novel-map table [S]. The manuscript reports twin PSNR of 39.3 to 42.5 dB and calls the port "lossless". Cause of the drop [U].
- Fix: Remove the UFR claim from the title, abstract and l.550, or state that the comparison could not be made.
- Falsifies: Twins at 38 dB or better on three or more genomes with the differences reproduced.

#### N2. The "no post hoc adjustment" sentences are false against the project's own decision record
- Location: P3 l.84, 97, 544, 549; P4 l.512, 517; `docs/stage2-decisions_2026-12-09.md`.
- Severity: HIGH
- Evidence: The twelve rows above were fixed after first results; the decision file's "made before any re-run" concedes this and is itself wrong for the exaptation rule.
- Fix: "Hypotheses and thresholds were specified in a private plan; the analysis rules in Table X were changed after the first results and before the recomputation", with registered and revised verdicts side by side.
- Falsifies: A dated registration containing the gated lift, the control-invalid rule, the headline cell and the 2x floor.

#### N3. Several scorers cannot return a refutation
- Location: `run_phase3b_deepity_cure.py:2524-2563`; `run_phase2_observer_ablation.py:1627-1628`; `p4_runner_core.py:4486-4490`; P2 l.649-653.
- Severity: HIGH
- Evidence: P2-H3 and P2-H5 have no NO-GO branch; P2-H1 and P2-H2 emit "NO-GO / PARTIAL" on a fired kill; the P4-H2 geometric kill sits below the isotropic null [S].
- Fix: A three-valued scorer with a reachable NO-GO per hypothesis; print only the returned string.
- Falsifies: A code path returning an unqualified NO-GO for P2-H3 or P2-H5.

#### N4. P2-H2 cannot be scored by the re-run
- Location: `run_phase3_sae_eot_ablation.py:2476-2637, 2677`; `run_phase3b_deepity_cure.py:3087-3112, 3158-3165`.
- Severity: HIGH
- Evidence: The sixteen hand-written seed-42 labels match on realized text, so new text is "UNAUDITED" and Phase 3 returns NO-GO for a missing audit; Phase 3b returns "PENDING_BLIND_INSPECTION" unless a new label file is written by hand. Imported blinded ratings go to the factorial analysis, not to `evaluate_verdicts` [S]. "Cured (GO)" rests on one seed and one unblinded rater.
- Fix: Score H2 from blinded ratings on all seeds by at least two raters.
- Falsifies: A verdict path that consumes `blind_ratings`.

#### N5. The controls answering 5c.1 to 5c.3 are not in the running campaign
- Location: `state.json` (`with_controls: false`); `run_all_reruns.py:218-290`.
- Severity: HIGH
- Evidence: Selector-ablated UFR, budget-matched exaptation, matched adaptation, the cure factorial, Pareto sweeps and the P4 empirical null are control-gated [S].
- Fix: A second campaign with `--with-controls`, or a statement of each control not run.
- Falsifies: A state file with those steps completed.

#### N6. P4's dormancy claim is contradicted by the project's own preflight
- Location: P4 l.118, 151, 654; `s0_p4_preflight.attempt3.log`; `run_all_reruns.py:282, 287`.
- Severity: MEDIUM
- Evidence: Gemma-2-2B gate max 0.17, KL 3.7e-5, NO-GO; both P4 steps need this step [S].
- Fix: Report the off-topic firing rate per model in the main text.
- Falsifies: A calibrated run on Gemma-2-2B with zero active off-topic tokens.

#### N7. Refuted hypotheses are narrated as discoveries
- Location: P3 l.84, 579; P4 l.80, 555.
- Severity: MEDIUM
- Evidence: P3-H5's failed bar becomes "a fundamental plasticity ceiling" and P4's three failed hypotheses become "three durable design principles"; accommodation after the data earns no confirmation (Lakatos 1978; Worrall 2014).
- Fix: Mark each as exploratory with the prediction it makes for a new run.
- Falsifies: A plan dated before the data that predicts them.

### Not checked

No-adapter row wiring and the P2 "EFE versus every control" tables (document only). Henaff et al. section 4.1; Schwartenbeck et al. Eqs. 5-7; Lehman and Stanley Appendix C; the tail of Earle et al. The 16% bootstrap false-exclusion figure. Venues of `chen2026januslora`, `liu2026codelora`, `abdullaev2026chars`, `dang2026selective`, `sun2026steer2edit`, `qiu2026es`, `liu2026alphaeditplus`, `gu2026ultraedit`, and about 60 entries per bibliography in P2 to P4. Full texts of the new prior art. Cause of the lower twin PSNR. Recomputed P1 headline numbers against the manuscript; proofs, figures, appendix tables. Nothing was executed.


## 6. Mathematics and statistics, round 2

Scope read: the round-1 section, the theory and proof sections of the four manuscripts (P1 to P4), the theory document `03_math_grafting_theory.md` (it lives under `Research/docs/research/2026-12-07-ufr-adapter-grafting/`, not under `llm_efe_picbreeder/`), and the code cited below at commit a309367. Basis codes: D derivation, E executed check (one numpy script, single thread, `scratchpad/review2/math_checks.py`), R reading only. The manuscripts are unchanged since round 1, so an item is closed only where the statement needs no edit. CLOSED-TEXT is used for statements that are correct and have no code counterpart that was read.

### Round-1 items: status

| Item | Status | Evidence | What remains |
|---|---|---|---|
| P1 #1 Eq. 3 | OPEN-TEXT (narrowed) | D. l.170 already says "per-dimension"; `observer/rff_blr.py:157` computes the one-output value | Eq. 1 and Eq. 3 share one symbol for the $m$-output and one-output information |
| P1 #2 Woodbury | CLOSED-CODE | D, R. `rff_blr.py:226-240` | None |
| P1 #3 Prop. 1 | OPEN-TEXT | D, E: with $\sigma^2_i = 1/(\lambda + n_i/\sigma^2)$ the argmax sequence is 0,1,0,1,... | Replace "precluding limit cycles" by "a visited point's variance never recovers" |
| P1 #4 Prop. 2(1) | OPEN-TEXT | D. Kernel-limit proof reconstructed; remainder $\le 6 r_c^2/(\lambda\ell_{\min}^2)$ | State the kernel limit in the proposition; derive or drop $O(p^{-1/2})$ |
| P1 #5 Prop. 2(2) | OPEN-TEXT | D | Demote to a remark |
| P1 #6 Remark 1 | CLOSED-TEXT | D | None |
| P1 #7 Eq. 10 | OPEN-TEXT | D (Gaussian maximum entropy plus Hadamard) | Say the bound can exceed $\log K$ |
| P1 #8 Eq. 6 | OPEN-TEXT | R. The update uses no target $Y$ (`rff_blr.py:223-228`) | Label the EFE correspondence interpretive |
| P1 #9, #11 | OPEN-TEXT | D | "$\lVert\psi\rVert^2 = 1$ in expectation"; drop the ranking sentence at l.282 |
| P1 batch over-credit, "exact GP" wording | OPEN-TEXT | D. $I(Y_S;w) \le \sum_i I_i$ by Hadamard. An exact GP observer now exists and its algebra is right (`observer/exact_gp.py:118-127, 177-196`) | l.86, 95, 198, 608 still call the rank-$p$ observer exact memory |
| P2 #13 Thm. 1(1) | OPEN-TEXT | D, E: bound 19.9 at $n = 2400$, $\bar\kappa\varepsilon = 0.305$ | Add the non-vacuity condition |
| P2 #14, #15 | OPEN-TEXT | D | State the kernel limit; drop the causal clause |
| P2 #16 | OPEN-TEXT | R. Fixed ridge at `teacher/whitening.py:338-340`; its docstring (l.184) also says Ledoit-Wolf | Rename in the abstract (l.84) |
| P2 #17 Thm. 2A | OPEN-TEXT | D | "exact sufficient statistic of the $p$-dimensional model" |
| P2 #18 Thm. 2B(i) | OPEN-TEXT | D, E. In the constructed history the increase is $(1-k^2)\,n/(\lambda(n+\lambda\sigma_0^2)) > 0$ for every $n \ge 1$; false for general histories | State as existence; "sufficiently large $n$" is not needed |
| P2 #19 Thm. 2B(ii) | OPEN-TEXT; obligation discharged | D, proof under New findings | Replace the proof; the cost lower bound is not a theorem |
| P2 #20-24 Thm. 3 | OPEN-TEXT (part 4 only) | D for parts 1, 2, 3, 5 | Part 4 has no inequality |
| P2 #25, #26 | OPEN-TEXT | D. After $\tanh$ the softmax ratio is still $e^{10}$ at $\tau = 20$ | Tail hypothesis; delete "eliminating all five failure modes" |
| P2 #27-30 | OPEN-TEXT | D | Kernel limit in Prop. 2; relabel Thm. 4 and Prop. 3 |
| P2 #31, #33 | OPEN-TEXT | D ($0.7441\eta$ reproduced) | "100%" holds only for nonzero-gradient weights; reword l.712 |
| P3 #35, #38-40 | CLOSED-TEXT | D. Lemma 1 follows from Popoviciu: $u^\top\Sigma_p u = \mathrm{Var}_p(u) \le (\max u - \min u)^2/4 \le \lVert u\rVert^2/2$ | The Böhning citation was not re-read |
| P3 #36, #37 | OPEN-TEXT | D | Attainment needs $\Delta h^* \in \mathcal{S}_D$; $d/K$ is a worst case over grafts |
| P3 #41, #42-45 | OPEN-TEXT | D. Constant 1 suffices: $\sigma^2_{\mathrm{epi}} \le \sigma_0^2/(n_{\mathrm{null}}+\lambda\sigma_0^2) + \bar\kappa\varepsilon^2/\lambda$ | State the separation assumption |
| P3 #46 Thm. 4(1) | OPEN-TEXT | D | Corrected statement in the next subsection |
| P3 #47-49 | OPEN-TEXT | D. The code meets the qualifiers (Adam, no decay, `run_p3_suite_b_gemma3.py:1943`) | State them; part 4 has no inequality |
| P4 #50, #52 | OPEN-TEXT | D. The linearized optimum is linear in $\rho$ | Restrict $\rho$; delete "explains" and "validates" |
| P4 #51 | OPEN-TEXT | D, E. The printed l.576 expression evaluates to $4.7\times 10^7$; the correct factor is $((d-\gamma r)/(d-r))^{(d-r)/2}$, giving $1.38\times 10^{-3} \le 1.57\times 10^{-3}$ | Fix the fraction |
| P4 #53, #55-56 | CLOSED-TEXT | D | Labels only |
| P4 #54 | OPEN-TEXT | D for the bound; the measured $\mu = 0.115$ was not re-run | State the non-vacuity condition |
| P4 #57 Thm. 2(2) | OPEN-TEXT | D, E. Non-vacuous counterexample in $\mathbb{R}^3$: residual 0.2 against a claimed 0.8. The dropped $\Delta h_\parallel$ term is harmless; the only gap is the support at $h$ versus $h'$ | Hypothesis $\Delta h_\perp \perp \mathrm{span}(D_{\mathrm{act}}(h)\cup D_{\mathrm{act}}(h'))$ |
| P4 #58 Thm. 2(3) | OPEN-TEXT | D. $\tilde h$ is undefined (l.216) | Upper bounds only; sum over context positions |
| P4 #59-65 | OPEN-TEXT | D, E (0.9459; null SD 0.0173; $+7.4\%$) | A fixed-edge-count mask is hypergeometric, not Bernoulli |
| Statistics: floors | CLOSED-CODE | E. `stats.py:39-46, 98, 156` attach the floor to every comparison | Text unchanged and correct |
| Statistics: "no two-sided test can reject at 0.05 with $n = 5$" | WITHDRAWN as worded | A paired $t$ test rejects when $\lvert t\rvert > 2.776$. The sentence holds for exact sign-flip and Wilcoxon tests | None |
| Statistics: multiplicity | OPEN-CODE (P3, P4) | Holm runs in P1 and P2 blocks only; no call under `grafting/` or `plasticity/` | No manuscript mentions a correction |
| Statistics: bootstrap | CLOSED-CODE | E: null rejection 16.2% (bootstrap) against 5.05% ($t$) at $n = 5$; 28% given 4/5. `stats.py` has none; `dark_matter_audit.py:1099-1110` reports the $t$ interval | `bootstrap_95ci` is still emitted (`dark_matter_audit.py:1112`) |
| Statistics: equivalence and interval claims | OPEN-TEXT | R | P1 l.280, l.394; P2 l.374 |
| Notation | OPEN-TEXT | R | All round-1 inconsistencies stand |

### The per-channel dormancy margin and Theorem 4

Notation: $m_k = \max_{\mathcal{D}^{\mathrm{train}}_{\mathrm{off}}} |f_{\theta^{(0)},k}|$, $\tau_{\mathrm{gate}} = 0.15$, $\tau_k = \mathrm{clamp}(m_k + 0.01, 0.10, 0.14)$ (`p3_suite_b_protocol.py:251`).

(i) The strict inequality $m_k < \tau_k < \tau_{\mathrm{gate}}$ holds if and only if $m_k < 0.14$. For $m_k \ge 0.14$ the clamp returns $\tau_k = 0.14 \le m_k$ and Eq. (4.3) fails; for $m_k > 0.14$ the hinge has nonzero gradient into $\mathcal{A}_k$ at step 1. The case is detected: `n_c1_violations` flags $m_k + 0.01 > 0.14$ (l.252), a superset that also flags $0.13 < m_k < 0.14$, where Eq. (4.3) still holds, and `n_hinge_active_at_init` flags $m_k > \tau_k$ exactly (l.253). The scorer does not use either count. `score_p3_h4` (l.1064-1088) reads only forgetting ratios, awakening fractions and the port error, and `score_h4_from_payloads` attaches the counts for the report table (l.1297), summed over all 16 runs of a cell. A violating run is scored as if it were inside the theorem. The label is also wrong: the count concerns Eq. (4.3) on $\mathcal{D}_{\mathrm{off}}$, whereas C1 of the theory document is dormancy of untouched channels on $\mathcal{D}_j$. No code checks C1, C2 (disjoint $\mathcal{A}_j$, $\mathcal{A}_k$) or C3. Decision 10's sentence that the capped margin "satisfies" Eq. (4.3) is false for $m_k \ge \tau_{\mathrm{gate}} - 0.01$.

(ii) No new argument is needed. The hinge is separable in $k$ and $\mathrm{ReLU}(\cdot)^2$ has zero derivative at zero, so the proof of Part 1 goes through with $\tau_{\mathrm{margin}}$ replaced by $\tau_k$ and the non-strict condition $m_k \le \tau_k$. The condition $\tau_k < \tau_{\mathrm{gate}}$ is not used in Part 1; it only makes the hinge act before a gate opens. The statement must still be rewritten, because both documents have a scalar margin and an unconditional first sentence. Corrected Part 1:

Let $E$ be the edited channels and $U$ the rest. Train $\mathrm{CE}(\mathcal{D}^{\mathrm{train}}_E) + \lambda\sum_k \overline{\mathrm{ReLU}(|f_k|-\tau_k)^2}$ on $\mathcal{D}^{\mathrm{train}}_{\mathrm{off}}$ with off-support weights held at zero, SGD or Adam with zero-initialized moments and no weight decay, and any backward-only surrogate derivative confined to channels in $E$. Assume for every $k \in U$: (H1) $|f_{\theta^{(0)},k}| \le \tau_{\mathrm{gate}}$ on every token of $\mathcal{D}^{\mathrm{train}}_E$; (H2) $m_k \le \tau_k$; (H3) $\mathcal{A}_k$ shares no parameter with $\mathcal{A}_E$. Then every parameter outside $\mathcal{A}_E$ is unchanged at every step and
$$f_{\theta^{(s)},k}(u) = f_{\theta^{(0)},k}(u) \quad \text{for all } k \in U,\ s \ge 0,\ u \in \mathbb{R}^r.$$
If in addition (H4) every $e \in E$ satisfies $|f_{\theta^{(0)},e}| \le \tau_{\mathrm{gate}}$ and $|f_{\theta^{(T)},e}| \le \tau_{\mathrm{gate}}$ on all tokens of an input $x$, the logits at $x$ are identical before and after and the forgetting KL is zero. The proof is induction on $s$: unchanged parameters give unchanged $f_k$ by H3, so H1 and H2 persist, the exact deadzone gives $\delta^{\mathrm{out}}_k = 0$, the hinge term $k$ has zero gradient, and support preservation confines the remaining gradient to $\mathcal{A}_E$. Without H3 only step 1 has zero update outside $\mathcal{A}_E$, and only the bound (4.7b) remains. The theory document claims zero gradient "for all steps" under C1 alone, which fails once a shared parameter moves $f_k$; its C3 omits the time-zero condition on $\mathcal{D}_k$; and Eq. (4.7) needs H1 to H3 for every untouched channel, not for one $k$.

(iii) Selective STE (`forward_graft_with_ste`, l.338-340) replaces $\phi' = 0$ by $\epsilon = 0.05$ only on channels in the mask and only on in-deadzone training tokens. In the compatible regime the mask is a subset of $\{0\}$ (`run_p3_suite_b_gemma3.py:1960`), so no channel for which Part 1 assumes zero gradient receives any, and the conclusion above holds with "gradient" read as "update". The update is then not the gradient of $\mathcal{L}_{\mathrm{edit}}$, and the theory document's C1 clause "channel $j$ active on $\mathcal{D}_j$" is false by definition of cold start, so a cold-start run is outside C1 as written and inside the corrected statement. Under the global STE every dormant channel gets $\delta^{\mathrm{out}}_k = \gamma_k\epsilon\sigma'\langle\hat d_k, J^\top\delta_h\rangle \ne 0$ on all in-deadzone training tokens; Part 1 fails, and under Adam the resulting steps are $\Theta(\eta)$ independent of $\epsilon$. In the incompatible regime the selective mask is $\{0,1,2,3\}$ and the untouched test set is skills 1 to 7 (l.4296), so surrogate gradient is sent into $\mathcal{A}_1$ to $\mathcal{A}_3$ where the true gradient is zero.

(iv) The finite-sample maximum is the right hypothesis for the gradient statement, because the hinge is defined on that sample and evaluated on all of it at every step (l.591). Under H1 to H3 the invariance of untouched channels holds on every input, seen or unseen, and after any number of steps. What is not guaranteed: dormancy of any channel on unseen off-topic text (a sample maximum bounds nothing deterministically; the headroom is $\tau_{\mathrm{gate}} - m_k$, at least 0.01); H4 for the edited channel, which a soft penalty on the training sample does not enforce on $\mathcal{D}_k$ or held-out text; and anything for overlapping sub-circuits after step 1. In Suite B2 the margin is recomputed at each task start, so an edited channel may creep by 0.01 per task up to 0.14. The manuscript may claim exact isolation conditional on H1 to H3 and must report held-out off-topic KL as a measurement.

Manuscript versus theory document. The manuscript (l.288-297) drops "channel $j$ active", states C3 without a time index or $\mathcal{D}_k$, and moves C2 inside Part 1; its first sentence of Part 1 is unconditional. It omits the document's unproved $\Omega(\cdot)$ lower bounds (Parts 2 and 4). Its proof (l.620) correctly restricts invariance to the disjoint case. Eq. 9 sums over tokens; the code averages over content tokens (l.276-278).

Verdict: the headline cell lies inside the corrected Part 1 only on runs where no untouched channel has $m_k > 0.14$ and H1 and H3 hold. The first is recorded but not used; the other two are not measured.

### Statistics

Implementation. `sign_flip_pvalues` (`stats.py:49-74`) enumerates all $2^n$ sign vectors including the identity, with statistic $\sum_i d_i$; E: it matches a brute-force reference, gives (0.0625, 0.03125) for five positive differences, and treats zeros correctly (one zero at $n = 5$ gives 0.125, the floor for four nonzero pairs; all zeros give 1). `paired_t_interval` uses $t_{n-1,0.975}$ and $s_d$ with `ddof=1`. `holm_adjust` (l.164-182) is the step-down rule with a running maximum; E on a four-test example. One defect: the tie tolerance has an absolute floor of $10^{-12}$, so differences of order $10^{-13}$ return $p = 0.5$ instead of 0.0625 (E). Families: per metric across arms (`selector_ufr.py:616-619`), metrics times controls (`diagnostics/stage2_controls.py:190`), levels times controls (l.346), $2^k - 1$ factorial effects (l.503), head keys per pair (`run_cascading_exaptation.py:2757`), burst specs (`run_exaptation_bursts.py:655`). Families are per block. At $n = 5$ every Holm-adjusted value is at least 0.0625; at $n = 10$ a value below 0.05 needs a family of at most 25 tests.

No manuscript contains "p < 0.05" or a Holm claim.

| Manuscript and line | Statement | $n$, family | Attainable |
|---|---|---|---|
| P1 l.75, 290, 333 | "non-significant", $p = 0.75$, 2/3 seeds | 3, none | The test cannot reject (floor 0.25); the word carries no information |
| P1 l.280 | "statistically indistinguishable", $p$ from 0.44 to 0.94 | 5, none | Equivalence is not supported by a test with floor 0.0625 |
| P1 l.248-544 (20 places); P2 l.341, 630, 633; P3 (39 places); P4 l.271 | "5/5, $p = 0.0625$" | 5, none | At the floor; never below 0.05 |
| P1 l.544; P2 l.341, 374, 633; P3 (45 places); P4 l.334, 387, 506 | $p_{\mathrm{one}} = 0.03125$ | 5, none | One-sided and unadjusted only; any family of two or more gives at least 0.0625 |
| P1 l.394, 444; P2 l.374, 576; P3 l.375 | 4/5 or 3/5 with "CI excludes 0" | 5 | Percentile bootstrap; the exact two-sided $p$ for a 4/5 pattern is at least 0.125 |
| P2 l.421-633; P3 l.424; P4 l.387, 504, 506 | 5/5 with a CI excluding 0 | 5 | A bootstrap interval excludes zero with probability 1 on a 5/5 pattern |
| P3, all 84 tests as one family at $n = 10$ | (re-run) | 10, 84 | Smallest Holm value $84 \times 0.00195 = 0.16$; unreachable |

### Scoring rules

P3-H1 (`p3_suite_a_protocol.py:3204-3267`). With gated lifts $u_s, c_s$, control validity $v_s$, $w_s = v_s \wedge u_s > 0 \wedge u_s \ge 3c_s$, $m_s = v_s \wedge c_s \ge u_s$, $A$ = every auditor has $p_{\mathrm{one}} \le 0.10$, $C$ = every pooled collapse rate $\le 0.15$:
$$\mathrm{kill} = (\#m \ge \lceil 0.6n\rceil) \vee \neg A \vee \neg C, \qquad \mathrm{go} = (\forall s\ v_s \wedge w_s) \wedge A \wedge C,$$
NO-GO if kill, else GO if go, else PARTIAL. The three outcomes are exhaustive by construction and exclusive, since $w_s \wedge m_s$ would force $c_s \ge u_s > 0$ and $u_s \ge 3c_s$. All seeds invalid gives PARTIAL when $A \wedge C$ hold. A valid seed with zero gated lift on both arms counts as a soft-prompt match. The rule matches decisions 7 and 7b and the registered kill (c); the cross-family statistic is `z_lift_vs_base` (l.3068). One inconsistency: an empty or NaN auditor entry makes $A$ false and returns "NO-GO (REFUTED)".

P3-H2 and P3-H3 (l.3287-3455) are well defined through the precedence kill, then go. In H3, go and kill are exclusive. In H2 they can coincide (a seed tied on lift and KL with higher composition lift is counted both as UFR dominating and CAST matching), and precedence gives NO-GO. With $n = 0$ both return NO-GO. H3's gap ratio $g^{V=1}/g^{V=2}$ has no floor on lift.

P3-H4 and P3-H5 (`p3_suite_b_protocol.py:971-1088, 1152-1271`). All checks true implies no kill in H4. `_ratio` computes `num / max(1e-12, den)`; E: `max(1e-12, nan)` is `1e-12`, so a NaN Sparse-DAG forgetting KL scores as a ratio of order $10^{12}$ and passes. Ties are counted against the hypothesis: `b < a` against the random sparse mask (l.988) and strict KL and PPL inequalities against the gated dense MLP (l.1184-1186). The H4 verdict uses trained-point ratios; the registered rule says matched adaptation, which is reported only.

Twin parity (`diagnostics/twin_parity.py:48-80`). $R^2 = 1 - SS_{\mathrm{res}}/SS_{\mathrm{tot}}$ over all pixels and channels, range $(-\infty, 1]$; PSNR $= 10\log_{10}(1/\mathrm{MSE})$ with peak 1. Since $R^2 = 1 - \mathrm{MSE}/\mathrm{Var}(y)$, the joint rule is
$$\mathrm{MSE} \le \min\big(10^{-3.8},\ 0.01\,\mathrm{Var}(y)\big).$$
The two bars are consistent. PSNR binds when $\mathrm{Var}(y) > 0.0158$ (pixel SD above 0.126); $R^2$ binds for low-contrast images. A constant target fails unless $SS_{\mathrm{res}} \le 10^{-12}$.

### Selector formulas: manuscript versus code

P1 agrees in all parts read. RFF map: `rff_blr.py:93-95, 119-120`. BALD $\tfrac12\log(1+\sigma^2_{\mathrm{epi}}/\hat\sigma^2_{\mathrm{alea}})$: l.155-157. Jitter variance $\tfrac1V\sum_v\lVert z_v-\bar z\rVert^2$ with the unshifted view as the embedding: `encoder/base.py:303-309`. $\alpha_{\mathrm{jit}} = 2$, $\sigma_0^2 = 0.05$: `config.py:105, 122`. EoT utility with population variance and component z-scores: `observer/semantic_efe.py:209-236, 325-328, 708-710`. Gumbel top-$M$ on the re-standardized composite: `cppn/selection.py:104-137`. The exact GP uses the same prior $\lambda^{-1}k$ and noise. Everything runs under `no_grad`; nothing is detached from anything.

P2 does not agree. For multi-view input the numerator is the view-mean feature, $\bar\psi^\top\Sigma_t\bar\psi$ (`observer/rff_blr_batch.py:150-153`), not $\psi(z(o))^\top\Sigma_t\psi(z(o))$ of Eq. 2; in the kernel limit $\lVert\bar\psi\rVert^2 = 1 - \hat V^{\psi}_{\mathrm{EoT}}$, so view variance lowers the numerator as well as raising the denominator. The noise is $\sigma_0^2 + \alpha_{\mathrm{jit}}\hat V^{\psi}_{\mathrm{EoT}} + \alpha_{\mathrm{nat}}\max(0,-R_{\mathrm{nat}})$ (`teacher/discrete_eot.py:265-271`) with $\alpha_{\mathrm{nat}} = 0.25$ in the engine (`engine/cascading_exaptation.py:92`) and 1.0 in Track 1; the manuscript (l.264) has no such term. The sequential Gram downdate and per-step z-scores are correct (l.330-388); the composite is not re-standardized before $\beta$, unlike P1.

### New findings

Title: Theorem 4 hypotheses are not enforced by the scorer. Location: `p3_suite_b_protocol.py:251-262, 1064-1088, 1297`; P3 l.288-292. Severity: HIGH. Evidence: subsection above. Fix: restate Part 1 as above; record H1 and H3 per run; report verdicts with violating runs marked. Falsifies: a code path that excludes or flags a run on these counts before the verdict.

Title: Selective STE in the incompatible regime manufactures gradient on channels 1 to 3. Location: `run_p3_suite_b_gemma3.py:1960, 4296`. Severity: MEDIUM. Evidence: (iii). Fix: report `ste_channels` beside the incompatible ratio and state that Part 4's mechanism is co-activation. Falsifies: `coldstart_channels` empty on the incompatible pack in every seed.

Title: P2 observer differs from Eq. 2 and l.264. Location: as cited. Severity: MEDIUM. Fix: state $\bar\psi$ and the $\alpha_{\mathrm{nat}}$ term. Falsifies: the reported runs pass two-dimensional input and $\alpha_{\mathrm{nat}} = 0$.

Title: Undefined inputs become verdicts. Location: `p3_suite_b_protocol.py:942-943`; `p3_suite_a_protocol.py:3238-3244`. Severity: MEDIUM. Evidence: E. Fix: refuse a verdict on non-finite or empty inputs. Falsifies: an upstream finiteness check on `untouched_forgetting_kl`.

Title: Exact ties and zero lift. Location: `p3_suite_b_protocol.py:988, 1184-1186`; `p3_suite_a_protocol.py:3369-3378`. Severity: MEDIUM. Evidence: two deadzone-gated arms can both reach KL exactly 0, the theorem's ideal case, and the tie blocks GO or fires a kill; a graft with zero lift has zero paraphrase gap and ratio $+\infty$. Fix: state the tie convention in the manuscript; add a lift floor to the gap ratio. Falsifies: no exact tie and no near-zero lift in the re-run.

Title: Parity rule against the text. Location: P2 l.298 ("or"); P1 l.290, 333, 681 (twins at 26.7 to 36.3 dB); `twin_parity.py:80` ("and", 38 dB). Severity: MEDIUM. Fix: state the conjunction; expect exclusions. Falsifies: re-run twins above 38 dB.

Title: Proof of P2 Theorem 2B(ii). Severity: LOW. Take $n \in \ker W_0 \setminus \ker W_1$ and $h_b = h_a + n$. The two one-winner histories have equal $z_0$, hence equal $\Lambda_t$, and for almost every RFF draw unequal refit precisions. No function of $\Lambda_t$ alone, linear or not, returns the refit precision. Falsifies: $\ker W_0 \subseteq \ker W_1$.

Title: Minor. Severity: LOW. Sign-flip tolerance floor (`stats.py:66`); `_log_paired` floors zero KL at $10^{-12}$ (l.948); H5 matched dominance interpolates BWT and KL on separate frontiers (l.1137-1138).

### Not checked

`LayerizedDAG` support preservation; the Gemma-2 Suite B script; whether Suite B2 persists margin summaries; `null_anchor_efe.py` inputs; the RND ensemble code; all P4 code, including `exact_wilcoxon_signed_rank`; the manuscript's case analysis for Lemma 1; round-1's $\mu = 0.115$ and $d/K$ simulations; Böhning (1992); P2 Table 9 values. No LaTeX, pytest or torch was run. Attainability at $n = 10$ assumes the re-run uses the ten-seed configurations.

