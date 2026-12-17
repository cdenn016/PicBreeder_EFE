# What remains before Papers 1 to 4 are publishable

Status on 2026-12-15, updated 2026-12-17 for Paper 1 (see the status section at the end). All four manuscripts now report the registered five-seed reruns (Paper 1 uses ten seeds). `docs/project-assessment_2026-12-15.md` sets out the evidence behind this plan, and `docs/audit-verification_2026-12-15.md` records the audit, its fixes and two protocol amendments. Compute estimates come from the campaign state files (8 threads on this CPU unless noted).

## Overall decision

The evidence supports three submissions rather than four. Paper 1 is the one positive paper. Papers 3 and 4 share a method and a largely negative outcome, so they are best merged into one negative-results paper. Paper 2 has to shrink to what survives, or wait until its blind audits are repeated. The thesis that novelty-driven search produces unified factored representations (UFRs) that make better adapters is not supported by any rerun, so no paper should be framed around it. Where UFRs appear (Paper 1), present them as a descriptive finding. Since 2026-12-16 the Paper 1 evidence points further: random sparse NEAT-style graphs that were never evolved show the same signature against gradient-trained twins, at least as strongly, so the signature is not evidence that open-ended search produces factored representations. Papers 2 to 4 should not cite Paper 1 as such evidence.

## Paper 1: Expected Free Energy Picbreeder

Target: a GECCO or ALIFE full paper, Artificial Life (journal), or an open-endedness workshop at NeurIPS or ICLR.

### Experiments

| # | Experiment | Why | Cost | Status |
|---|---|---|---|---|
| 1.1 | Retrain the selector-UFR dense twins (`run_selector_ablated_ufr.py --no-sparse`, new output folder) | The selector table's twin columns use the old structural-position count (audit D1) and the raw symmetry that includes dead units (D5); its caption carries a caveat | About 20 h | Done (2026-12-16): `outputs/paper1/selector_ablated_ufr_dense_v2`; Paper 1 Table tab:selector updated (Vault PR #282) |
| 1.2 | Held-out critic or a small human rating of the cascading and burst results | Every detail-utility comparison scores the objective the bursts optimize. Recognizability in the figures is the authors' judgment. The held-out critic is implemented but was never run | Critic: hours. Human rating: organize, e.g. 3 to 5 raters, 100 to 200 image pairs | Critic done for cascading and isolated bursts (2026-12-15/16; Vault PRs #280, #281). Human rating: pending, author decision |
| 1.3 | A redesigned factorial that separates open-ended selection from NEAT's incremental growth | The pre-registered factorial could not run, because no cell fit its targets at 30 dB. Without it, the UFR result cannot be attributed to selection | Design work first. Use a criterion that does not need gradient descent to reproduce the image, e.g. NEAT under novelty vs random vs fixed-goal selection with matched growth, scored on the evolved networks only. Then tens of hours | Done (2026-12-16): registered ten-seed run and analysis (PR #43); no hypothesis holds; twins of the random networks added (PR #44); Paper 1 reframed (Vault PRs #283, #290) |
| 1.4 | More admissible genomes for the twin comparison | Only 4 of 10 heroes have twins at parity, so the exact sign-flip floor is 0.125 | Audit several winners per seed (`--genomes-per-seed`) on existing runs: hours, no new evolution | Superseded for heroes; the analogous power increase for the random-network twins (five per seed) is running |
| 1.5 | Rerun the semantic-emergence step with float64 KoLeo | Four semantic-table entries are float32 values from encodings that were not stored | About 1.4 h for ten seeds | Done (2026-12-15): float64 values in Paper 1 (Vault PR #280) |
| 1.6 | Four-pass memory test at the corrected memory speed | Listed as not recorded in the manuscript's limitations | Minutes | Done (2026-12-15): author completed four-pass Memtest86+ clean (zero errors) at default memory speed; recorded in `docs/cpu-nondeterminism_2026-12-09.md` |

### Hypotheses to test with existing data

- **Fit difficulty and reuse (Done; not supported).** The pre-registered H4 hypothesis that genomes harder for gradient descent to fit reuse features more is not supported on the existing ten-seed twins: the correlation has the opposite sign to the prediction for the novel-map fraction but is not significant at n = 10 (rerun check: rho = +0.445, p = 0.20), and the raw novel-map count gives rho = -0.21 (p = 0.56), the predicted sign but also not significant. The fit gap tracks network size (below), which confounds a fraction-based measure. Primary 10-seed heroes (`layerized_sgd`, n=10): Spearman rho = +0.4451, p_less = 0.9051, p_two = 0.1966 (opposite to the predicted negative sign). With 3 object genomes included (n=13): rho = +0.5124, p_less = 0.9631, p_two = 0.0757. Secondary sparse `sgd_twin` (n=10): rho = +0.3232, p_less = 0.8247. ReLU twins (`relu_mlp`, `w2`, `w4`): rho = +0.177 to +0.512. Exploratory: fit gap tracks smaller `total_hidden_neurons` (rho = -0.9025, p = 0.0008 dense; rho = -0.8842, p = 0.0014 sparse) and higher `pca_active_hidden_sym_energy` (rho = +0.7697, p = 0.0134).
- **Selector specificity (Done).** RND-selected genomes show the signature at least as clearly as RFF-BLR genomes; the factorial finds no difference between RFF-BLR selection and drift at matched size (S1 fails), and random sparse DAGs reach the same levels.

### Manuscript

- **Related work.** Done (Vault PR #279): Sheppard et al. engaged, literature sweep added.
- **Abstract and framing.** Done (Vault PRs #283, #290): memory and spacing lead; the UFR result is reported as a property of sparse graphs that random networks share. Open author decision: whether the paper should lead with the selector alone and shorten the UFR section further.
- **Length.** Scaling run and isolated bursts moved to the appendix (Vault PR #283). The paper is 26 pages; choosing a venue and fitting its limit remains.
- **Selector table.** Done (Vault PR #282).
- **Memory test.** The four-pass test is recorded as clean (1.6), but Paper 1 still says it has not been recorded (protocol section and limitations). Update both sentences.

## Papers 3 and 4: merge into one negative-results paper on SAE-span adapter grafting

Target: a negative-results or failure-modes workshop ("I Can't Believe It's Not Better", workshops on mechanistic interpretability and model editing), or TMLR as a careful negative result.

### Proposed thesis

Confining residual edits to an SAE span keeps off-topic collateral low mainly by limiting plasticity. On the registered reruns, soft prompts, LoReFT and dense MLPs reach far higher lift. Every registered UFR hypothesis is refuted (P3-H1 to H5, and P4-H1 and H3; P4-H4 is partial). The one robust positive finding is that free-residual writes put most edit energy into SAE dark matter and cause repetition loops, which a target-window token decay largely cures.

### Experiments

| # | Experiment | Why | Cost | Status |
|---|---|---|---|---|
| 3.1 | Rerun Suite A with the fixed code (P3-10 modularity rows, P3-12 data-matched pooled No-EoT arm, P3-11 matched-lift bounds) on both models | Q_func, the novel-map counts and the paraphrase-gap comparison in the manuscript carry defects fixed after the rerun. The pooled arm isolates the EoT operator from the amount of data | About 6 h (Gemma-3) and 7 h (Gemma-2), plus one extra evolved arm | Pending |
| 3.2 | Rerun Suite B with the fixed random-sparse control (P3-15), joint dominance (P3-8) and FP32 validation scoring (P3-14) | The matched-sparsity random-mask comparison is affected by the truncated distillation data | About 10 h per model | Pending |
| 3.3 | Lift-matched comparisons as the headline: collateral KL at equal lift across all arms | The defensible version of the "selective edit" question. Partly computed already (static steering costs 0.8 to 6 times the KL at matched lift) | From existing sweeps. Add small-strength sweep points (P3-11) where lifts fall outside the range | Pending |
| 4.1 | Regenerate the Paper 4 figures from the rerun summaries | The manuscript's five figures are from the earlier campaign. The rerun's own figures are single-panel bar charts that match none of them | Plotting code only: hours | Done |
| 4.2 | Repeat the seed-42 three-lever diagnostic with the fixed script (P4-4) | The motivating 25.8% to 79.0% numbers come from an earlier run with no rerun counterpart | Under an hour | Done |
| 4.3 | Test whether the token-decay cure holds on more prompts and longer generations | It is the merged paper's main positive finding, and its pass criterion is now 4/5 on Gemma-3 | Hours | Pending |

### Completed diagnostics and figures

- **4.1 (Paper 4 figures):** Done. Added `llm_efe_picbreeder/scripts/replot_paper4_figures.py` and its unit test (`llm_efe_picbreeder/tests/test_replot_paper4_figures.py`), regenerated all 5 figures from registered rerun summaries (31 matched arms: accuracy rho = 0.5476, p = 0.00143; forgetting KL rho = 0.7226, p = 4.43e-6), and synced them to the Paper 4 manuscript figures.
- **4.2 (Seed-42 three-lever diagnostic):** Done (`llm_efe_picbreeder/outputs/paper4/p4_plasticity_diag/`, 52.8 min; L13->L25 parity `max|Delta| = 0.000e+00`, `total_overlap = 0`, zero-leak pass). Fixed a post-run `None` formatting crash on `t6_subspace_orth_leak` and a `---` leak-audit hit in `run_p4_plasticity_diag.py`. On clean splits, Lever 1 (`K=8`) stays at 21.9% to 22.9% FinT1 (25.5% to 28.3% CurT1), Lever 2A peaks at `m=64, rho=0.4` (CurT1 39.3%, FinT1 39.2%, Lift +0.860, BWT -0.0003, FgtKL 0.0615), and `m=256` and Lever 3 free-residual arms overfit (FinT1 34.4% to 36.1%, Lift -0.87 to -4.98; 48.6% of L17 `r=4` edit norm lies outside the top-256 SAE atoms).

### Hypotheses for the merged paper

1. At matched lift, an SAE-span graft has lower collateral KL than unconstrained adapters.
2. Free-residual dark-matter energy predicts repetition loops, and token decay removes them without lowering lift.
3. With growth and data matched, block-structured sharing does not beat random sparsity. The rerun supports this null: UFR beat random sparsity on only 2/5 seeds under momentum-SGD on Gemma-3. Report it as a result.

### Manuscript

- **Structure.** Merge the shared theory (SAE-span graft law, KL bounds, dormancy and plasticity margin), and cut the theory that only motivated the refuted claims. Then one results section per question above, and one table of registered hypotheses and outcomes.
- **Statistics and limitations.** Keep the paired-t and sign-flip conventions, and keep the limitations paragraphs on the later corrections until 3.1 and 3.2 replace those values.

## Paper 2: LLM latent Picbreeder

Target: decide after 2.1. If the Deepity claims survive, a focused paper. If not, a workshop paper on what holds.

### Experiments

| # | Experiment | Why | Cost | Status |
|---|---|---|---|---|
| 2.1 | Repeat the blind Deepity audits (Phase 3B and 5B top-16, blinded raters) | The "Deepity cure" headline has no rerun evidence; it is currently stated as pending | Rater time; the generation outputs are stored | Pending |
| 2.2 | Find the cause of the proposition library's unrelated drift (0.112, now losing to LoRA, GCG and direct evolution) | The manuscript reports no cause. It may be a code defect or a real result | Code check first, then a targeted rerun of Phase 3B, about 2.3 h | Diagnosed (no Phase 3B rerun needed) |
| 2.3 | Rerun Track 3 (Phase 7) with the U1 and U2 fixes | Arm 1's search used a noise view term, and Q_func used a skewed 256-row sample | About 10 min | Done |
| 2.4 | Rerun Phase 2 (L5 margin) and the cross-family audits with the held-out null split (L8 amendment) | Niche counts may be slightly inflated, and the AUROCs carry an in-sample bias of about +0.02 | Phase 2 about 2.4 h; cross-family within Phases 3B, 5B and 6, about 6 h total | Pending |
| 2.5 | Decide the Track 1 reporting rule and seed count | The five-seed legacy gates pass, but the ten-seed run fails under the registered gates. Report the registered rule at ten seeds as primary, or justify otherwise | Already run (about 4.2 h at ten seeds) | Decided |
| 2.6 | Rerun or drop the pre-flight table | It is labeled as earlier diagnostics that were not rerun | Minutes | Done (no rerun needed) |

### Completed checks and decisions

- **2.2 (Proposition-library unrelated drift 0.112):** Diagnosed as a benchmark-metric artifact; no Phase 3B rerun is needed. On all 5 seeds, true cross-niche library drift (`lib_u`) and forgetting (`lib_f`) are 0.0000. Commit `03d568b` (`compositional_ufr.py:828-856`) took `torch.maximum(art_diff_abs, lib_diff_abs)`, reducing `0.112` purely to off-diagonal topic shift from replacing fresh unrelated neutral seeds per step (`delta_target = +0.711`, vs. LoRA `+0.045` on 10 diagonal probes, GCG `+0.357` with stalled steps, and Direct `+0.683` with `0.291` forgetting) and creating phantom `prev_edited_forgetting = 0.108`.
- **2.3 (Track 3 rerun with U1 and U2 fixes):** Done (`llm_efe_picbreeder/outputs/paper2/phase7_shared_bridge_u1u2_rerun/`, 498 s, 5 seeds). The verdict dropped from 9/12 to 8/12 (`NO-GO / PARTIAL`): `Q_reach` vs. Direct NEAT flipped to PASS (0.493 vs. 0.263, 5/5), but single-step Adam forgetting flipped to FAIL vs. Dense UFR+X (0.00843 vs. 0.02188, 3/5, p = 0.25) and vs. Dense SGD Twin (0.00843 vs. 0.00834, 3/5, p = 0.9375). Full-corpus `Q_func` narrowed EFE vs. Direct to 0.726 vs. 0.708 (3/5, p = 0.8125), while EFE vs. Dense SGD Twin remains 4.03x (5/5) and novel maps remain 8.94x (5/5). This supports moving Track 3 to limitations or the appendix.
- **2.5 (Track 1 reporting rule and seed count):** Decided. Re-verified with PR #36's L3 directional fix (`score_h4_gates`): 10-seed Gemma-3-1B stays `NO-GO` (`R4_fixed_goal_matches` fires: novel ratio 1.263, Fixed-Goal PCA symmetry 0.2830 vs. EFE 0.3152, p_one = 0.671), Gemma-2-2B stays `PARTIAL`, and 5-seed is `PARTIAL` under registered rules. Report the registered 10-seed gates as primary.
- **2.6 (Pre-flight table):** Done; no rerun is needed. Both Dec 10 registered-rerun summaries already exist (`llm_efe_picbreeder/outputs/shared/phase0_sanity/` and `llm_efe_picbreeder/outputs/shared/phase0_sanity_gemma3_1b/`). Gates 1 to 3 and all Gate 4 numerical parity checks pass; only the `< 0.6 ms` sliced-SAE latency check misses at 1.11 to 1.77 ms at JEDEC memory speed. Update Table A1 directly from those files.

### Hypotheses that survive and could anchor a narrower paper

1. Matryoshka dictionaries support search-based steering better than JumpReLU dictionaries: more valid niches, less redundancy. This is the cleanest positive and should be replicated on a second model pair.
2. Evolved concepts transfer across model families more than the Mad-Libs control does. The test is the margin over the control under the held-out null.
3. The executable DSL companion (Track 2B, conditional go) as a self-contained result.

### Manuscript

Cut to one or two of the hypotheses above. Track 3 and the observer ablation (1 of 5 gates) belong in a limitations or appendix section. Remove the remaining claims that rest on the Deepity audits until 2.1 is done.

## Program-level tasks

- **One commit for every reported table.** Run all reruns at one code commit; the orchestrator now records the commit of each step.
- **Order.** Paper 1's 1.1 and 1.2 first, then the merged Papers 3 and 4 reruns (3.1 and 3.2, about 33 h in total on this CPU), then Paper 2 after 2.1 (2.2 is diagnosed and needs no Phase 3B rerun).
- **Seed counts.** Five seeds give an exact sign-flip floor of 0.0625, so nothing is significant at 0.05 with a single test. Where a claim needs significance, use ten seeds; Paper 3 and 4 ten-seed runs need ten-seed Paper 3 Suite A checkpoints first.
- **Compute.** Concurrent heavy runs need sign-off.
- **Vault rule 0.** The vault keeps the manuscripts only. Wiki ingest of these results needs an explicit request.

## Status update (2026-12-15, evening; superseded by the next section)

- **1.1 (selector twins):** running on 16 threads into `outputs/paper1/selector_ablated_ufr_dense_v2`, on the same genomes as the published table (`--reuse-evolution-across-commits`; the stored commits are recorded in its summary).
- **1.2a (held-out critic):** cascading archives scored with CLIP ViT-B/16 and held-out prompts and views (`scripts/score_cascading_heldout.py`). On the run's own top-8 by `u_detail_eot`, cascading does not beat flat branching under the held-out critic (4/10 seeds, p = 0.58, Holm 0.80) or the matched-injection arm (7/10, p = 0.40). The cascading claim in Paper 1 must be restated accordingly. The burst scorer (`scripts/score_bursts_heldout.py`) is written and queued.
- **1.3 (factorial):** redesigned (`docs/prereg-selection-vs-growth-factorial_2026-12-15.md`), implemented (`scripts/run_selection_growth_factorial.py`) and piloted twice. Pilot 1 found that fixed-topology cells audited generation-0 genomes and that fixed-goal growth stays at about 9 hidden nodes; both are handled by Amendment 2 (latest-generation tie-break, per-genome size-matched random null R-MATCHED). Pilot 2 confirmed the fixes. A registered 10-seed run takes about 3 hours on 4 threads.
- **Selector-table size confound:** in the stored selector runs, uniform-random drift winners have about 57 hidden nodes against 19 to 27 for EFE, so the table's drift comparison is not size matched. The factorial addresses this; the Paper 1 text should say so.
- **1.4 (more genomes per seed):** not started; it needs twin training per extra genome (about 25 minutes each on 16 threads) and a code change to the Kumar script.

## Status update (2026-12-17)

- **Paper 1 science.** Every experiment listed above is done except the human rating. The selection-versus-growth factorial (ten seeds) supports no registered hypothesis; random sparse DAGs at the matched size reach the evolved genomes' levels of feature reuse and symmetry, and their gradient-trained twins show the same novel-map gap as the RFF-BLR genomes' twins (three shared parity seeds) and a larger symmetry gap (8/10, p = 0.014). Under held-out critics (CLIP ViT-B/16 for cascading, ViT-B/32 for isolated bursts) cascading's detail gain and direct search's lead over isolated bursts both disappear; the objectness-margin gain of cascading (Holm p = 0.035) is unaffected because it was never scored by the bursts' critic.
- **Running.** Dense twins for all five random networks per seed (`scripts/run_rconstruct_twins.py --genomes-per-seed 5`, 16 threads, about 8 h) to raise the power of the random-versus-evolved novel-map comparison, which now rests on four and three parity seeds.
- **Remaining for Paper 1.** Venue and length; the memory-test sentences; the human rating (author decision); a cross-manuscript consistency check against Papers 2 to 4, which may still cite the UFR result as evidence for open-ended search.
