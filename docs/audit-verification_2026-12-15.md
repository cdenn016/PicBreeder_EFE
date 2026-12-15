# Verification of the 2026-12-15 external audit

`docs/audit-results_2026-12-15.md` (written by another model at `cfedb32`) lists 216 findings. This file checks the 14 CRITICAL findings, the HIGH findings its priority queue names as scientific or provenance risks, and the Paper 1 findings that bear on reported numbers: 48 findings in all. Each was read against the code at `6442db2` (identical to `cfedb32` in every file involved). For each we asked whether the defect exists, whether it ran in a completed campaign run whose results a manuscript reports, and whether the proposed fix is right. Where stored outputs allowed, the effect was measured: single-threaded reads of stored embeddings, saved twin weights and summaries. No experiment was rerun. The remaining 168 findings were not checked.

## Verdict

Most findings describe real code, and the audit's own spot-check ("0 refuted") holds up in that narrow sense. Two of the stated impacts are wrong, though, and five of the proposed fixes need changes. Only a handful of findings change anything a manuscript reports:

- **Paper 1, changes reported numbers:** D1, D2, D4, D5. D6 is a real defect, but its effect runs opposite to the audit's claim.
- **Paper 1, mislabeled output:** S5. The "ten-seed" RFF-versus-GP file is the five-seed result.
- **Paper 2:** U1 and U2 touch Track 3 values, and L5 possibly the Phase 2 valid-niche count. None changes a verdict.
- **Paper 3:** P3-3, P3-10, P3-12 and P3-15 touch quoted text or values. None changes a verdict.

| Finding | Verdict | Changes a reported result | Note |
|---|---|---|---|
| D1 | Confirmed | Yes (P1) | Dense twins were audited on 15 to 23 of their 46 to 156 units. Over all units they have 99.5 novel maps against the evolved networks' 9.25 (4 parity genomes), not 18.75. The comparison strengthens. |
| D2 | Confirmed | Yes (P1) | Dead ReLU units deflate the ReLU fraction. On live units the evolved networks are lower than 4x-wide twins by 0.24 (7/8, p = 0.016), so "nearly vanishes against wider twins" is wrong. |
| D3 | Confirmed | No | Stored wins and one-sided p mean "a > b". The manuscript uses two-sided p and converted wins. |
| D4 | Partly | One sentence (P1) | The gate measures an L-infinity pixel change, not an RMSE, so it is stricter than labeled. The "0.32 RMSE" sentence is wrong. |
| D5 | Confirmed | One column (P1) | Dead units score as perfectly symmetric. This biases the selector table's raw-symmetry column, and possibly the output-symmetry comparisons. |
| D6 | Defect confirmed, impact refuted | Yes (P1) | float32 inflates exact duplicates rather than zeroing them. In float64, RFF-BLR's spacing advantage over ASAL grows from 8.0x to 10.5x, and the replay ensemble's lead over RFF-BLR becomes significant (7/10, p = 0.023, was p = 0.066). ASAL archives hold about 18% exact image duplicates. |
| E1 | Confirmed | No | Phase 10 passes its own observer; every other run used the defaults. |
| E2, E3 | Partly | No | No Paper 1 step was ever resumed. |
| E4 | Confirmed | No | Explorer front end only. |
| E6 | Confirmed | No | The frontier pool is unused once three niches exist. |
| M1 | Confirmed | No | Matters only for differences near 1e-12. |
| M2 | Confirmed | No | The proposed fix is wrong: every sidecar is dirty because runs rewrite tracked outputs. Hash code-path diffs instead. |
| M4 | Confirmed | No | No config with `alpha_jit = 0` uses the affected observers. |
| S1, S2 | Confirmed | No | Colab notebook only. For S1, stage the GPU hero's own `gen_0149.pt`. |
| S3 | Partly | No | Never decided a provenance failure. The proposed fix cannot be checked (`previous_attempts` has no commit). |
| S4, S6, S8 | Confirmed | No | S4 happened once, in a session that ran no affected script. |
| S5 | Confirmed | Label only | `rff_vs_exact_gp_10seed` equals the five-seed file. `outputs/INDEX.md` lists it as ten-seed; the manuscript calls it one archive. |
| S7 | Partly | No | |
| L1, P2-1, P2-5 | Confirmed | No | |
| L2, L4, L8 | Partly | No | L8: the NaN path never fired; in-sample null reuse adds about +0.02 AUROC, equally across arms. |
| L3 | Confirmed (specification gap) | No | |
| L5 | Confirmed | Possibly (P2 Phase 2 valid niches, at most 0.004 in margin) | Phases 3B and 5B share the pattern. |
| U1 | Partly | Yes (P2 Track 3 search) | The EoT jitter term is noise. BALD itself still works. |
| U2 | Confirmed | Yes (P2 Track 3 Q_func) | The 256-row sample is 62% evolved texts against 13.7% overall. Direction unknown. |
| P3-1, P4-1 | Confirmed | No | Ten-seed only; never ran. |
| P3-2 | Partly | No | The predicted integrity failure did not occur (0 on 5/5 seeds). |
| P3-3 | Confirmed | Yes (P3 text) | Report prose contradicts its own tables. The manuscript quotes the prose. |
| P3-4, P3-7, P3-11 | Confirmed | No | Both Suite A runs completed with defined values. P3-11's proposed fix favors UFR. |
| P3-5, P3-6 | Confirmed | No | Untracked script that never ran. |
| P3-8, P4-5 | Confirmed | No | Needs flags that were never passed. |
| P3-10 | Confirmed | Yes (P3 values) | Changes Q_func and novel-map values. Direction unknown. |
| P3-12 | Confirmed | Weakens a claim (P3) | Confounds "12.95x" in the hypothesis's favor. |
| P3-14 | Confirmed | No bias | |
| P3-15 | Confirmed | Weakens a comparison (P3) | Random-sparse-mask comparison. |
| P4-4 | Confirmed | No | A later regression; the quoted diagnostic predates it. Fix at the call site. |

The sections below are the full notes, by scope.


## Paper 1 core findings checked directly (D1 to D6, E1, E6, M1, M4)

Checked against the code at `6442db2` (identical to `cfedb32` in every file involved) and, where the stored outputs allow, quantified on the completed ten-seed runs. Numerical checks ran single-threaded on stored embeddings and saved twin weights; no experiment was rerun.

### D1. Dense SGD twins are audited on the evolved network's structural positions only: CONFIRMED, and it changes Paper 1 numbers

`LayerizedCPPN.clone_model` (`layerize.py:494-508`) copies the oracle's `_is_novel` masks into the twin, and `reinitialize_lecun` (`:483-492`) replaces every weight without resetting them, so `extract_layer_maps_and_pca` (`:1624-1645`) slices the trained twin down to the 15 to 23 positions that are structural in the evolved graph. In the twin those positions are not special; every unit is trained. Recounting the ten saved twins of `kumar_alignment_10seed/models` over all units (script `scratchpad/d1/d1_recount.py`; the structural-mask counts reproduce the stored ones exactly):

| | Evolved (structural) | Dense twin, stored (structural positions) | Dense twin, all trained units |
|---|---|---|---|
| Novel maps, 4 parity genomes | 9.25 | 18.75 | 99.5 of 116.3 units (87.5%) |
| Novel maps, all 10 genomes | 10.5 | 17.9 | 82.8 of 94.4 units (89.7%) |
| PCA hidden symmetry, all 10 | 1.160 | 1.687 | 1.696; evolved lower 7/10, p = 0.029, t interval [-0.99, -0.08] |

The stored audit understated the twins' novel maps about fivefold. The evolved networks use about a tenth as many novel maps as identical-architecture twins, not half. The defect biased toward the twin, so correcting it strengthens the comparison. The selector control and the object experiment use the same twin audit and carry the same undercount. Fix as proposed: reset both masks in `reinitialize_lecun` (or an explicit audit scope); keep the structural scope for the evolved network, whose pass-through units are exact copies and are never novel anyway.

### D2. Novel-map fractions over different denominators: CONFIRMED, and it reverses one Paper 1 qualifier

The evolved network's fraction is over structural units; the ReLU twins' fractions are over all units, dead ones included (24 to 31% dead in the matched and 4x twins). Dead units are constant, never novel, and deflate the ReLU fraction. From the stored `num_active_hidden_neurons`:

| Comparison | All-unit denominator | Live-unit denominator |
|---|---|---|
| Evolved vs 4x-wide ReLU, 8 parity genomes | -0.05, 7/8, p = 0.37 | -0.24 (0.70 vs 0.93), 7/8, p = 0.016, t [-0.36, -0.12] |
| Evolved vs 2x-wide ReLU, 6 parity genomes | -0.10, 4/6, p = 0.31 | -0.20, 5/6, p = 0.063 |
| Evolved vs matched ReLU, all 10 | -0.05, 6/10, p = 0.52 | -0.13, 9/10, p = 0.064 |

The manuscript sentence that the gap "nearly vanishes against wider twins" rests on dead units in the denominator. On live units, or on raw counts (evolved 7 to 14 against 104 to 365 for 4x twins), the gap is large. The proposed fix (all-slot denominators for every dense comparison) would put the evolved network's pass-through copies in its denominator and is not right either; the fair choices are counts at matched architecture and live-unit fractions across widths. The live-unit choice is made after seeing these numbers and should be reported beside the all-unit one.

### D3. `higher_is_better=True` for every selector metric: CONFIRMED; no effect on the manuscript

`selector_ufr.py:629, 653, 658`. Stored `a_wins`, `b_wins` and one-sided p mean "a greater than b", not "a better". Two-sided p and Holm values are unaffected. The manuscript uses two-sided p, Holm, and win counts converted to the favorable direction by hand, so no reported number changes. The fix is right.

### D4. Float32 sensitivity gate: CONFIRMED in parts; one manuscript sentence is wrong

(1) The sensitivity is measured only when the layerization gap is at least 1e-4 (`selector_ufr.py:380-386`); an ill-conditioned genome whose two render paths happen to agree is not caught. (2) `float32_render_sensitivity` (`layerize.py:533-558`) returns a maximum single-pixel change (L-infinity) over weight perturbations only, compared against a cap derived from the RMSE at 38 dB. The gate is therefore stricter than an RMSE gate, not looser. (3) Twins are still trained for excluded genomes (wasted compute). (4) The parity block does not report the exclusion. Effect: one genome (uniform random, seed 1024) is excluded, as reported. The manuscript calls its sensitivity "0.32 RMSE"; it is a change of up to 0.32 in a single pixel value. Fixes (1), (3), (4) are reasonable; for (2) either rename the quantity or compute both norms.

### D5. Dead and constant units score as perfectly symmetric: CONFIRMED; one manuscript row is biased

`_map_bilateral_symmetry_energy` returns 0 for a constant map, and `raw_hidden_sym_energy` averages over all units including dead ones; the RGB output energy averages unweighted over channels, so a constant channel scores 0. The Kumar table uses the PCA "active" version, which excludes dead components, and is unaffected. The selector table's "raw hidden symmetry energy, evolved vs twins" column is biased toward the evolved genomes, which have dead structural units while their twins have none (and the twins are also cut down by D1). Output symmetry in the burst and Picbreeder-basis tables can be biased by saturated channels; the colorless Picbreeder basis cannot have a constant channel, the colorful default basis can, so the "less symmetric" Picbreeder-basis result may be partly this artifact. Not quantified; it needs the niche leaders rerendered.

### D6. KoLeo in float32: defect CONFIRMED, direction of the report's impact REFUTED

`metrics.py:92-99, 494-499` compute `2 - 2 z_i^T z_j` in float32. On the stored ten-seed archives (DINOv2-native regimes; the 2,048-point subsample the metric uses), the rounding does not snap tiny distances to zero; it inflates exact duplicates (distance about 0) to about 3.5e-4, so duplicates look farther apart than they are. ASAL archives contain about 370 exact embedding duplicates per 2,048-point sample (the jitter-penalized ASAL control about 400, RFF-BLR about 17, RND with replay about 3, the exact GP none). In float64:

| Comparison | float32 (reported) | float64 |
|---|---|---|
| RFF-BLR over ASAL | +2.081 (8.0x), 10/10 | +2.355 (10.5x), 10/10 |
| RFF-BLR over ASAL + shift penalty | +2.212 (9.1x) | +2.523 (12.5x) |
| RFF-BLR over RND without replay | +0.098 (1.10x), 10/10 | +0.087 (1.09x), 10/10 |
| RFF-BLR over RND with replay | -0.028, 4/10, p = 0.066 | -0.039, 3/10, p = 0.023 |
| RFF-BLR over exact GP | -0.074, 0/10 | -0.089, 0/10 |

No sign changes, but one verdict does: the replay ensemble's spacing lead over RFF-BLR goes from p = 0.066 (a tie by the paper's rule) to p = 0.023. float32 understated RFF-BLR's lead over ASAL and overstated it against the ensembles and the GP. The pixel-surprisal regime's DINOv2 KoLeo comes from a re-encoding that is not stored and was not rechecked. Two further points: the duplicate count shows that "2,400 distinct winners" means distinct genomes, not distinct images, and the KoLeo of an archive with exact duplicates is set partly by the arbitrary `eps = 1e-6` floor. The float64 fix is right.

### E1. Branching and cascading runners drop `lambda_epi` and `use_eot`: CONFIRMED as wiring; no effect on any completed run

The Phase 10 ablation builds its own `EoTSemanticEfeObserver` with each arm's `lambda_epi` and `use_eot` and passes it in (`run_phase10_ablation.py:2092-2106`), so Control A really ran without the score and Control B without two-view regularization. The scaling, cascading and Picbreeder-basis runs let the runner build the observer, and all used `lambda_epi = 1.0`, `use_eot = True` (their `config.json`), equal to the observer defaults (`semantic_efe.py:537-538`). The fix is right for future runs.

### E6. Frontier pool mixes raw BALD and z-scores: CONFIRMED; no effect on reported runs

The frontier pool supplies parents only when the concept niches cannot fill the three branching slots (`branching_archive.py:455-510`), and burst elites enter it only after bursts begin, when the cascading runs already hold 40 or more niches. Eviction order inside an unused pool does not reach any reported metric.

### M1. Sign-flip tie tolerance floor: CONFIRMED as described; no effect

`tol = 1e-12 * max(1, sum|d|)` matters only for paired differences near 1e-12. The smallest differences in any reported comparison are about 1e-5, so no reported p changes.

### M4. `alpha_jit = 0` disables multi-view encoding in `EvolutionRunner`: CONFIRMED; no effect on reported runs

The configs with `alpha_jit: 0` are pixel surprisal, ASAL and the random baselines, none of which uses the RND ensemble or the EoT observer the finding concerns; the lens ablation's zero-penalty arm uses RFF-BLR, whose shift sensitivity is measured afterwards by the audit.

# Verification of audit findings: Paper 1 scripts, orchestrator, engines, provenance

Report: `docs/audit-results_2026-12-15.md` (written at `cfedb32`). Checkout verified: `6442db2`. Line numbers below are at `6442db2`; only `scripts/run_ablations.py` moved (the `[S2]` call site is now L1259, was L1196).

Campaign evidence used: `runs/rerun_campaign/state.json` (commit b5baa64d), `runs/supplementary_campaign/state.json` (2e2b683b), `runs/selector_retry/state.json` (741e142), `runs/gemma2_retry/state.json` (54718cc9), each with `rerun_summary.json`, `provenance/*.json`, `logs/`, console logs. `runs/p4_campaign/` holds only `console.log`; there is no `p4_campaign/state.json`.

Campaign facts that several findings depend on:
- No Paper 1 step was ever resumed. Every P1 step record has `script_resume_used: false`; no P1 command carries `--resume`; `p1_branching_500/1000/2000`, `p1_cascading`, `p1_phase10_ablation`, `p1_picbreeder_basis` all have `attempts: 1` (picbreeder_basis and exaptation_bursts run with `--no-resume`). The only multi-attempt P1 steps (`p1_ablations_legacy`, `p1_semantic_emergence`, `p1_exaptation_bursts`) reran from scratch.
- Every P1 step in both campaigns has `output_files_not_written_by_step: 0`, so no P1 result file predating its step survived into the outputs.
- `--resume-interrupted` was used in rerun_campaign sessions 6 and 7 and gemma2_retry session 2. Resumed steps: p2_phase2, p2_phase3, p2_phase5b, p3_suite_a_gemma3 (rerun_campaign) and p3_suite_b_gemma2 (gemma2_retry). All are Paper 2/3.

## [S1] Colab GPU notebook Cell 12 paths, hero checkpoint name, bare `python`

**Verdict: CONFIRMED** (fix needs a correction).

Evidence: `notebooks/EFE_Picbreeder_Colab_GPU.ipynb` raw JSON L354 `REPO_OUTPUTS = Path("outputs").resolve()`; L388 stages into `REPO_OUTPUTS / "hero_run"` as `gen_0199.pt`; L399 stages into `REPO_OUTPUTS / "ablations" / "runs" / ...`; L410-411 and L417-418 run the scripts with bare `"python"` and `copytree` from `REPO_OUTPUTS / "weight_space"` and `"ufr_forgetting"`. The scripts read and write `outputs/paper1/...`: `scripts/run_ufr_forgetting.py:L200-202` (seed 42 reads `outputs/paper1/hero_run` at `gen_0149.pt`, `NEW_RUN_GENERATIONS = 150` at L100), `scripts/run_weight_space_experiment.py:L869, L881, L927`. Checkpoints are gitignored (`*.pt`), so on a fresh Colab clone nothing exists under `outputs/paper1/hero_run`, and the subprocess fails (CalledProcessError) before `copytree` is reached. PR #29 (`adc119d`) edited only the two comment lines (L387, L390) and the Phase 11 fallback path (L594) in this notebook; the code paths were missed. The `gen_0199`-vs-`gen_0149` mismatch predates PR #29 (`5f5b103` already staged `gen_0199.pt`). Bare `"python"` also at L222 (Cell 8) and L299 (Cell 10). Falsifies condition (scripts fall back to pre-PR-#29 paths, or `run_ufr_forgetting` reads `gen_0199` for seed 42) does not hold.

Severity: the notebook is a Colab convenience path, not part of the rerun campaign; "CRITICAL" overstates it. Omitting `--device` is harmless: both scripts default to `--device auto`, which picks CUDA when available (`run_weight_space_experiment.py:L312`, `run_ufr_forgetting.py:L658`). On Colab `python` is the kernel's interpreter, so the bare-`python` item is hygiene.

Affected completed runs: **No.** All campaign steps ran through `scripts/run_all_reruns.py` on the local CPU (state files: device cpu, host DESKTOP-RT15E78); this notebook produced no reported result.

Fix assessment: `REPO_OUTPUTS = Path("outputs/paper1")` and `sys.executable` are right. "Stage both `gen_0199.pt` and `gen_0149.pt`" is wrong if done with the existing `_stage_run_checkpoint`, which always links the *latest* checkpoint under the given name: seed 42 would then be the 1000-generation GPU hero relabeled `gen_0149`, while seeds 137 and 256 are evolved for 150 generations, which breaks the matched-horizon design (`run_ufr_forgetting.py` docstring L5, "matched 150 gens"). The hero run checkpoints every 50 generations (`render_gallery.py:L110`), so the GPU run has its own `gen_0149.pt`; stage that file by name.

## [S2] Colab ablations cell crashes on the default Drive output root

**Verdict: CONFIRMED** for the path crash; the scipy half is **not a Colab crash**.

Evidence: `USE_GOOGLE_DRIVE = True` (notebook L49) makes `OUTPUT_ROOT = /content/drive/MyDrive/...` (L72), outside `REPO_DIR`; Cell 8 passes `--output-dir str(ABLATIONS_DIR)` (L218, L230). `scripts/run_ablations.py:L244-254` raises `ValueError` for any path outside `REPO_ROOT`; the first call is L1259 (`"run_dir": _to_repo_relative_posix(run_dir)`), reached right after the first run's evolution and before `eval_summary.json` (L1265) and `summary.json`. The run's fingerprint is written before that (L1107-1110), so a `--resume` retry reuses run 1 and then crashes at L1259 again: the cell can never complete under the default setting. Falsifies condition does not hold. On scipy: `run_ablations.py:L80` imports scipy, and Cell 4's `required_deps` (L122-130) omit it while the package is installed `--no-deps` (L136), but Colab images ship scipy, so this matters only off Colab.

Affected completed runs: **No.** The campaign ran `run_ablations.py` with repo-relative `--output-dir` (state commands), never through this notebook.

Fix assessment: either fix works. Writing in-repo and copying to Drive is the one consistent with the repository's design: `run_all_reruns.py` docstring L37-41 says the scripts deliberately refuse out-of-repo paths and uses mirroring (`--output-root`) instead. Relaxing `_to_repo_relative_posix` touches a privacy/path-hygiene guard shared in spirit by several scripts. Adding scipy to Cell 4 is harmless.

## [S3] `--resume-interrupted` and orchestrator provenance verification

**Verdict: PARTLY.** The mechanism is real; "always fails" is wrong, and in the completed campaigns the check flagged real cross-commit reuse in most cases.

Evidence: `run_all_reruns.py:L1443-1453` writes a fresh `started_at` for each attempt; `write_step_manifest` uses it (L993) and marks `written_by_step = mtime >= start - 2` (L1003); `provenance_check` reports any file with `written_by_step` false (L1036, L1052-1059). A resumed script that leaves an earlier attempt's file untouched is therefore always flagged. Falsifies condition (cutoff taken from `previous_attempts[0]`) does not hold. But it does not "always" fail: p3_suite_a_gemma3 was resumed (`script_resume_used: true`) and has 0 such files. The second half is also mechanically true: `p1c_exaptation_budget_matched` (L307-310) has no `--no-resume`, and `run_exaptation_bursts.py:L594` reuses a run whose provenance hash (commit included) matches. Its single campaign attempt reused nothing (attempts 1, `not_written 0`).

Did the provenance checks fail because of [S3]?
- `rerun_campaign` (failed): "files older than the step" appears only for p2_phase2 (13), p2_phase3 (41), p2_phase5b (9). Each of those steps also has "step ran at <other commit>" and "files changed after the step" issues, and nearly every other step fails on "files changed after the step" (tracked summaries rewritten when git restored them on 2026-12-11 06:06 local) or on commit mismatch. Removing [S3] would not flip the verdict. The flagged files were written by earlier attempts at other checkouts (p2_phase2: b5baa64d or a3093675, final 21b3200a; p2_phase3: 21b3200a, final 88f29cc0; p2_phase5b: 21b3200a, final 88f29cc0, per the session commit overrides). The check reported a real fact there. Whether that reuse changed Paper 2 numbers is outside these findings. A quick look shows the phase3 script differs between 21b3200a and 88f29cc0 only in the report win-count fix (4 lines), and phase3's run fingerprint hashes the YAML, which guarded the earlier target-index change.
- `supplementary_campaign` (failed): **no [S3] issue at all.** It failed only on "provenance records at another commit". Scripts wrote sidecars while the checkout moved under the 2.6-day run (sampled sidecars record 20afacb6, 741e1429, 63a8638c, all with `git_dirty: true`), while the orchestrator's `commit` stays fixed at session start. Code deltas 2e2b683 to 20afacb touch only `run_p3_suite_b_gemma2.py` and a launcher. 20afacb to 63a8638 adds a new function to `layerize.py` and changes selector-UFR files that these steps do not run. This is the reason recorded earlier, not [S3].
- `gemma2_retry` (failed): [S3] flags 10 reused B1 files in p3_suite_b_gemma2, but both steps also fail on "step ran at 2e2b683b" against the state commit 54718cc9 (the delta between them is one doc file). Here the reuse was legitimate: the Suite B fingerprint includes the commit (`run_p3_suite_b_gemma2.py:L405-430`). The uncommitted edit live during attempt 2 (later `8724d3b`) only adds a `diff_mean` alias in the paired-stats writer.
- `selector_retry`: passed.

Affected completed results: **none of the Paper 1 results.** [S3] fired only on Paper 2/3 steps and never decided a pass/fail outcome alone.

Fix assessment: **wrong as written.** `previous_attempts` stores only status, start, end, exit code and log path (L1450-1452), not `git_commit`, so "prior attempts share the same git_commit" cannot be evaluated. In three of the four real cases the commits differed, so the proposed exemption would not have applied anyway. A workable fix records `git_commit` (and code-dirty state) per attempt, labels reused files in the manifest with the attempt and commit that wrote them, and fails only when that commit differs from the campaign commit. `--no-resume` on `p1c_exaptation_budget_matched` matches the docstring contract (L31-36: unlisted scripts rerun from scratch). Since its reuse is checked against a commit-including hash, declaring it resumable is the cheaper alternative. A from-scratch retry costs about 2.6 days (12:43Z Dec 12 to 03:25Z Dec 15).

## [S4] Orchestrator persists `state.json` before pre-flight refusals

**Verdict: CONFIRMED, and it occurred once.** It did not change any result.

Evidence: `run_all_reruns.py:L1338-1350` appends the session and calls `save_state` before the five refusals at L1359, L1373, L1378, L1394 and L1414; `finally:` saves again and mirrors (L1562-1568). The dirty-tree guard runs only when `new_campaign` (L1287-1291). Falsifies condition does not hold. (The report's example `--threads 10 --jobs 2 --thread-budget 16` would not trip L1376, which compares one step's threads to the budget, but the mechanism stands.)

Occurrence: supplementary session 1 (2026-12-12T01:39:32Z) was refused by the stale-files check (`supplementary_campaign/console.log` L1253: `p1_sanity_checks` stale `sanity_report.json`) after `state.json` had been written. That fixed `git_commit` 2e2b683b, the settings and `campaign_started_at` at 01:39:32Z. Session 2 (04:20:10Z) was therefore not a new campaign and skipped the dirty-code guard while `llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py` was modified (console log at 22:20:06 local). Without [S4] that session would have been refused.

Affected completed runs: **No result change.** No supplementary step runs the dirty script (steps were P1 plus p2_phase1). Locked settings were identical across both sessions. No file under `outputs/paper1` or `phase1_track1_10seed` has an mtime in the widened stale-check window (19:39 to 22:22 local; `find` returned 0).

Fix assessment: right. Also defer the `--rerun` "pending" marks and the "running" to "interrupted" rewrite (L1342-1349), which persist on refusal too. Mirroring after a refusal only adds files to the output root: `restore()` leaves repo ⊇ root, so nothing is deleted.

## [S5] `p1_rff_vs_exact_gp` under ten-seed presets

**Verdict: CONFIRMED.**

Evidence: `run_r2_verify_p1.py:L938-940` hardcodes `full_rff_blr_seed42` and L952-956 hardcodes held-out seeds `[137, 256, 512, 1024]`. The CLI (L1399-1413) has no `--seeds` or `--seed-preset`. Under `fresh10` the orchestrator rewrites `--ablation-runs-dir` to `ablations_fresh10/runs` (`run_all_reruns.py:L298-300` with `_ten_seed_paths`), which has no seed 42, so the step fails loudly with FileNotFoundError at L940. Falsifies condition does not hold.

Affected completed runs: **Yes, one supplementary output.** The supplementary step (2e2b683b, `--ablation-runs-dir outputs/ablations_10seed/runs`) produced `outputs/paper1/rff_vs_exact_gp_10seed/block3_h1.json`. I compared it with `outputs/paper1/rff_vs_exact_gp/block3_h1.json`: all 157 leaves are identical except `source_archive` and `wall_s` (the dev5 seeds of the ten-seed ablation replicate the five-seed runs). The "10-seed" RFF-versus-exact-GP result therefore contains no information from the five fresh seeds. The N = 200 to 2,400 ratios are unaffected numerically. Any text or table, including the README row listing `rff_vs_exact_gp_10seed` as the ten-seed output, that presents it as a ten-seed result is mislabeled.

Fix assessment: adding seed flags alone is not enough, because the orchestrator would also need a seed mode, and passing `--seed-preset` to the current CLI is an argparse error. "Archive = seeds[0], held-out = seeds[1:]" changes the experiment: a 9×2,400 held-out pool shifts the 64-point "novel" set. Block 3 is a single-archive analysis, so setting `ten_seed_refusal` on the step (or documenting the output as a dev5 replicate) is the more honest minimal fix.

## [S6] `run_exaptation_bursts.py` KeyError on fingerprint invalidation

**Verdict: CONFIRMED** (with a nuance).

Evidence: `specs_to_run` checks only `.pt` existence (L768-776); critics are built only for those specs' target concepts (L779-794). In the loop, a spec whose `.pt` exists but whose `.fp.json` is missing or mismatched falls through (L829) to `critics[spec.target_concept]` (L886). That raises KeyError unless another to-run spec shares the target concept. A rerun with changed flags and all bursts on disk empties `specs_to_run` and crashes on the first spec. It is a loud failure. Falsifies condition does not hold.

Affected completed runs: **No.** `p1_exaptation_bursts` ran with `--no-resume` (every spec in `specs_to_run`). Its attempt 1 failed with a different KeyError ("Concept 'dragonfly' not found in archive", `logs/p1_exaptation_bursts.attempt1.log`), fixed before attempt 2. `p1c_exaptation_budget_matched` takes the `--budget-matched-controls` branch, which returns at L759-761 before this code.

Fix assessment: right; either variant works. Lazy critic construction is the simpler one.

## [S7] Ten-seed Phase 3 YAML writes `naive_zscore_moments.pt` into the five-seed folder

**Verdict: PARTLY.**

Evidence: `llm_efe_picbreeder/configs/phase3_sae_eot_ablation_10seed.yaml:L10` (`output_dir ... phase3_sae_eot_10seed`) and L121 (`moments_cache ... phase3_sae_eot/naive_zscore_moments.pt`); the script uses that path (`run_phase3_sae_eot_ablation.py:L3173`). `p2_phase3.outputs_10seed` declares only the 10-seed folder (`run_all_reruns.py:L339-344`). So `stale_files` and `write_step_manifest` miss the file. Wrong in the report: "OutputMirror skips mirroring it". `mirror()` syncs the entire `llm_efe_picbreeder/outputs` tree (L76, L912-918); only the per-step `mirror_paths` during parallel runs (L920-924) misses it. Reuse of the file is gated by `cache_config` equality, so the effect is unrecorded provenance, not wrong numbers. Falsifies condition does not hold.

Affected completed runs: **No.** No completed campaign ran p2_phase3 under a ten-seed preset (rerun_campaign used the registered preset; the supplementary campaign's only LLM step was p2_phase1). The orchestrator also cannot see the concurrency hazard of 5-seed and 10-seed runs sharing the file (overlap with [P2-7]).

Fix assessment: right. Pointing the 10-seed YAML at its own folder is the clean fix; it costs one moments refit.

## [S8] `p1_weight_space` ten-seed dependencies omit `p1_hero_run`

**Verdict: CONFIRMED.** The impact is overstated.

Evidence: `run_all_reruns.py:L273` `needs_10seed=("p1_ufr_forgetting", "p1_ablations")`, while `run_weight_space_experiment.py:L287-291` reads `outputs/paper1/hero_run` for seed 42. `step_needs` (L548-552) and the deps logic (L1363-1373) check direct needs only. Falsifies condition does not hold. The dependency is transitive, though: `p1_ufr_forgetting` needs `p1_hero_run` (L242) and reads the same `gen_0149.pt` for seed 42. The hole matters only if `p1_ufr_forgetting` is satisfied while the hero run is missing from the checkout, and the failure is a loud FileNotFoundError. LOW, not HIGH.

Affected completed runs: **No.** The supplementary `p1_weight_space` completed with exit 0. `p1_hero_run` came from rerun_campaign through `--deps-from-state` (recorded in `external_dependencies`).

Fix assessment: right and trivial.

## [E2] `BranchingEvolutionRunner` resume with `u_detail_eot` and no detail scorer

**Verdict: PARTLY.** The engine mechanism is real; the stated reachability is wrong.

Evidence: the rank-by default resolves to `"eot_margin"` when neither `archive_rank_by` nor `detail_scorer` is passed (`branching_archive.py:L834-838`), and the scorer is built only for `u_detail_eot` (L839-846). `_try_resume` restores `archive.rank_by` from the checkpoint (L1056 via L620-624) and never builds a scorer. `run()` then passes `u_detail_eot=None` (L1311, L1351), and `_rank_key` maps None to `-inf` under `u_detail_eot` (L253-262). Falsifies condition does not hold. But the report's "including `scripts/run_branching_efe.py --resume`" is wrong: that script never passes `archive_rank_by`, `detail_scorer` or a fingerprint (`run_branching_efe.py:L100-113`), so its archives are always `eot_margin` and a resume restores `eot_margin`. Every shipped caller passes consistent arguments on resume:
- `run_cascading_exaptation.py:L1943-1953` passes `detail_scorer` and `archive_rank_by`, and `archive_rank_by` is in its fingerprint (L1690).
- `run_phase10_ablation.py:L2129-2145` and `run_picbreeder_basis_branching.py:L1020-1033` never use `u_detail_eot`.

The trigger is direct API use only: `resume=True` without `archive_rank_by` on a `u_detail_eot` checkpoint.

Affected completed runs: **No.** No branching or scaling run was resumed (all attempts 1, no `--resume`). The scaling runs' `summary.json` record `rank_by: eot_margin`. The only `u_detail_eot` runs (p1_cascading, both campaigns) never resumed.

Fix assessment: right. Also warn or refuse when the checkpoint's `rank_by` differs from the constructor's resolved value.

## [E3] `config_fingerprint` missing from `summary.json`; metrics appended after a fresh start

**Verdict: PARTLY.**

Evidence: (1) `summary` (`branching_archive.py:L1537-1583`) has no `config_fingerprint`, though the checkpoint has it (L1489) and the guard reads it (L1219-1227). Every shipped caller that passes a fingerprint stamps it into `summary.json` after `run()` (`run_cascading_exaptation.py:L1705-1714, L1959`; `run_phase10_ablation.py:L203-224, L2150`). `run_branching_efe.py` passes none, so the guard's `config_fingerprint is None` branch returns the cached summary. "Always misses the summary cache guard" is false for every shipped caller. (2) Confirmed: on a fingerprint mismatch `ckpt_path = None` (L879-888) skips `_truncate_metrics_from` (L1079). `RunLogger` appends (`diagnostics/logger.py:L136-139`) and never truncates on construction (L117-134), so a fresh start in a directory holding `metrics.jsonl` concatenates rows. The same happens through the callers' own `fp_mismatch → resume=False` paths and any non-resume rerun into an old directory. Falsifies condition does not hold.

Affected completed runs: **No.** No branching run was resumed or rerun into an existing directory. Checked on disk: `phase10_branching_500/1000/2000` `metrics.jsonl` have exactly 500/1000/2000 rows with unique generations, and their mtimes match the campaign step end times. All 45 `phase10_ablation_*` and all 25 `phase12_cascading_*` flat-run `metrics.jsonl` files have no duplicate generations. `run_ablations.py` deletes `metrics.jsonl` before fresh runs itself (L1015).

Fix assessment: right. Do the truncation (and removal of stale `checkpoints/gen_*.pt`) on every fresh start, not only on fingerprint mismatch.

## [E4] Explorer Tab 2 `null.toFixed` crash

**Verdict: CONFIRMED.**

Evidence: `app/hybrid_efe.py:L598-649` maps non-finite per-candidate `bald`, `pragmatic` and `hybrid_score`, and all-non-finite stats, to `None`. `app/static/index.html:L874-875, L893-895` call `.toFixed` on them unguarded. Reachability is limited: with no preferences the pragmatic terms are zeros (`hybrid_efe.py:L103-105`), and the stats are `None` only when every value is non-finite. The crash needs at least one non-finite candidate score. Falsifies condition does not hold.

Affected completed runs: **No.** This is the interactive explorer; it feeds no reported result.

Fix assessment: right.

## [M2] Provenance hash ignores `git_dirty`

**Verdict: CONFIRMED.** The fix is wrong as proposed.

Evidence: `provenance.py:L146-151` hashes config, upstream and commit; `git_dirty` is stored outside the hash (L157); `provenance_status` returns current on hash equality (L180-181). An uncommitted code edit at the same HEAD therefore leaves earlier results reusable. On the falsifies condition: the docstring's hash definition (L5-6: config, upstream, "and (by default) the git commit") matches the code exactly, so the code does not contradict its stated spec. Only the phrase "produced by this code" (L1) is violated. It is a design gap rather than a contradiction.

Affected completed runs: **No.** P1 reuse across steps never happened (`not_written 0` for every P1 step). selector_retry's 52 stale files were at another commit, hence stale, and were recomputed (provenance passed). The LLM steps that reused files use their own fingerprints, not this module.

Fix assessment: **both proposed variants are wrong in this repository.** `git_is_dirty` (L115-118) is true whenever any tracked file differs, and the runs rewrite tracked outputs. All 153 provenance sidecars I sampled under `outputs/paper1` record `git_dirty: true`. "Refuse reuse when dirty" would disable all reuse during campaigns. Hashing `git diff HEAD` would change the hash every time a tracked summary is rewritten. Use what the orchestrator already does: `GitProbe.dirty_code_paths` excludes the output trees "because the scripts rewrite those" (`run_all_reruns.py:L763-775`). Hash the diff of tracked code paths only, or refuse reuse when code paths are dirty.

## Incidental observation (outside the assigned findings)

The orchestrator stamps every step with the commit read at session start (L1261, L1445), but steps launched later run whatever is checked out then. Supplementary `p1_kumar` started at 03:25Z Dec 15 with HEAD at 63a8638 but is recorded at 2e2b683b. The code it imports differs only by the new `float32_render_sensitivity` function in `layerize.py`, so its numbers are unaffected. A per-step `git rev-parse HEAD` in `start()` would make the record exact.

# Verification of audit-results_2026-12-15.md, Paper 2 findings L1, U1, P2-1, L2, L3, L4, L5, L8, U2, P2-5

Checkout 6442db2. Paths below are relative to `C:\Users\chris and christine\Desktop\EFE_Picbreeder\llm_efe_picbreeder\` unless stated. Numerical checks were single-threaded numpy/stdlib scripts in this scratchpad (`l2_check.py`, `l4_bf16.py`, `l8_insample.py`, `u1_views.py`), each a few seconds.

Provenance caveat that bears on every "affects reported results" answer. The stored outputs do not reproduce several manuscript numbers. Track 3: the manuscript (`main.tex` L528, L541-L544) reports N_train = 1,165, wall time 532.3 s, Q_func 0.744 vs 0.148 (5.01x), novel maps 0.088 vs 0.979. `outputs/paper2/phase7_shared_bridge` has N_train = 1,159, 536.4 s, Q_func 0.781 vs 0.170 (4.58x), novel maps 0.116 vs 0.992 (8.56x). The 3994fb0 committed report (1,165, 507.1 s, 0.688 vs 0.152) does not match either. Cross-family: the manuscript (L502, L522) gives Pythia AUROC 0.881, z = +1.788, Mad-Libs 0.749. `phase3b_deepity_cure/summary.json` gives 0.8982, z = 2.054, Mad-Libs 0.8175. I checked that each defective code path existed from the first commit of the relevant module (aa7c3ad or 3994fb0). So whichever run the manuscript used, it ran the same defective code. Exact deltas cannot be read off the stored outputs.

## [L1] NameError in `run_track2_concept_dag` shared-single-DAG branch

Verdict: CONFIRMED.

Evidence: `src/llm_efe_picbreeder/diagnostics/compositional_ufr.py:722` enters the non-dict branch and passes `probed_indices=ordered_concepts` at L746. `ordered_concepts` is defined only as a local of `run_continual_lora_sft` (L916) and is not a module global (grep shows L746, L916, L917, L960, L1047 only). The first step raises NameError. Falsifies condition: neither holds. The name is not defined in that method, and the branch is still present.

Affects reported results: no. The only production caller, `scripts/run_phase3b_deepity_cure.py:1503`, passes `archive_propositions`, which is typed `dict[int, PropositionGenome]` (L1458) and takes the modular-library branch. Both tests (`tests/test_track2_engine.py:1100`, `tests/test_audit_llm_core_regressions.py:184`) also pass dicts, so the branch is untested.

Fix: correct. `probed_indices=None` (all M concepts minus the target) matches `run_gcg_discrete_swap` (L1193-L1195) and `run_direct_objective_evolution` (L1294-L1296), the other shared-artifact arms. A regression test with a non-dict `archive_dags` should accompany it.

## [U1] Track 3 RFF-BLR views use a random `QR(randn)` projection on disjoint splits

Verdict: PARTLY. The mechanism is confirmed. The stated impact ("flattening BALD") is overstated.

Evidence:
- `func_proj = QR(randn(N_tr, d_epi))` is independent of the data (`substrates/track3_shared_bridge/shared_concept_router.py:535-537`, synthetic copy at L607-L610).
- `_score_population_views` projects split-0 residuals with rows `s0` and split-1 residuals with the disjoint rows `s1` (L1132-L1143). `run_shared_router_evolution` feeds the two views to `compute_rkhs_eot_variance` and `compute_aleatoric_variance` (L1297-L1306).
- Track 1, by contrast, uses data-tied SVD axes (`track1_circuit/concept_routing_dag.py:1260-1262`) and column-normalizes them per split (L1470-L1473), as the report says.

Numerical check (`u1_views.py`; N = 1159, d_epi = 32, multiscale lengthscales (0.5, 0.9, 1.4), sigma0^2 = 0.05, alpha_jit = 1.5 as in `configs/phase7_shared_bridge.yaml`):

| Projection and predictor | cos(z0, z1) | alea / sigma0^2 |
| --- | --- | --- |
| QR(randn), exact predictor | -0.001 ± 0.187 | mean 11.4 (range 6.1 to 13.0) |
| QR(randn), pure-noise predictor | +0.006 ± 0.172 | — |
| SVD basis with per-split column normalization, exact predictor | 0.925 ± 0.018 | 2.9 |

So the V_eot jitter term carries no information about cross-split stability. It is a per-genome random factor. Falsifies condition: not met; QR(randn) rows are not tied to the data.

Where the report overstates:
- BALD is z-scored across the population before use (L1318-L1323). A near-uniform inflation of alea mostly cancels. What remains is roughly a ±10-15% random per-genome multiplier on epi/alea, plus a change in log1p curvature.
- The epi term itself, psi_mean over two halves of a Johnson-Lindenstrauss sketch of the response, is still a legitimate functional-novelty signal. "Flattening BALD" and "destroying" are too strong; "the aleatoric/jitter channel is noise" is accurate.
- A secondary mismatch the report half-states: the posterior is updated at psi(normalize(mean(z0, z1))) (L1345-L1350), but candidates are scored with mean(psi(z0), psi(z1)) (L1300). These differ because z0 and z1 are nearly orthogonal.

Affects reported results: yes, but only through Arm 1 search dynamics. The code ran in every Phase 7 generation of `efe_modular_router` (run at d140f5e; the code is identical at 3994fb0), so the Track 3 EFE routers behind Table `tab:shared_bridge` were evolved under it.
- The measured properties of those routers (ports, Q_reach, Q_func, forgetting, XOR) are computed independently of BALD and are what they are.
- What the defect undermines is attributing Arm 1's behavior to a working V=2 RKHS-EoT BALD term. lambda_epi anneals from 0.25 to 0.02 against z-scored pragmatic utility, so the BALD weight was small.
- The direction of any change after a fix is unknown without a rerun.

Fix: right in direction. Data-tied axes with per-split column normalization make the views comparable (cos about 0.93 in the toy check). `x_tr`, the router's actual 8-d input, is an equally defensible basis source to `Z_white_train`. Scoring and update should also use the same feature point.

## [P2-1] `run_lc04` omits `tau` and reads the wrong YAML key

Verdict: CONFIRMED.

Evidence:
- `scripts/run_wave_c_p2_p3_reverify.py:602-604` passes 7 positional arguments and no `tau`.
- `scripts/run_phase3b_deepity_cure.py:1663-1664` declares `*, tau: float` with no default, so the call raises TypeError.
- `configs/phase3b_deepity_cure.yaml:160` names the section `phase5_validation`, so `cfg_3b.get("phase5_audits", {})` returns `{}`. Even with `tau` supplied, `p5_cfg.get("cross_family_models", [])` (L1743) would be empty and the audit silent.
- Falsifies condition: not met. There is no default `tau` and no key rename.

Affects reported results: no.
- The `tau` keyword was added at 009b37e (2026-12-09), after the only Wave C run (25fde04). That run did not crash, but its Phase 3B re-audit read `{}`.
- The Wave C outputs were removed from the index (8e06d4e), are not in `outputs/paper2/`, and `main.tex` never cites Wave C.
- The campaign's Phase 3B cross-family audit calls the function correctly with `tau=teacher_tau` (L3035-L3040).

Fix: correct. It matches the Phase 3B main call, `teacher_tau = float(cfg["teacher"]["tau"])`.

## [L2] `pareto_lower_frontier` drops the origin when a zero-interference point exists

Verdict: PARTLY. The `include_origin=True` defect is confirmed. The `include_origin=False` half is documented behavior, not a bug.

Evidence:
- `src/llm_efe_picbreeder/diagnostics/stage2_controls.py:249-255` keeps a point only if `i < best`.
- With points (a_max, 0) and the origin (0, 0), the origin is discarded and the frontier collapses to [(a_max, 0)]. Then `interference_at_adaptation` (L275) returns NaN for every level below a_max.
- This contradicts the function's own docstring (L240-L241): "kept when no other point has adaptation at least as high and interference strictly lower" means the origin should survive a tie.
- The claim that the same defect hits `include_origin=False` whenever `lv < fr[0][0]` is wrong as a bug claim. The docstring (L270-L271) explicitly specifies NaN below the smallest frontier adaptation ("no extrapolation").
- Falsifies condition: the code path holds, but on the only executed data no curve had a > 0 with interference ≤ 0 (below).

Affects reported results: no.
- Matched adaptation ran only in `phase1_track1_10seed` (`enabled: true`), which the manuscript does not report.
- I recomputed all 7,616 port-level evaluations in that summary with a tie-preserving frontier (`l2_check.py`). No curve had a point with a > 0 and interference ≤ 0, and no value changed.
- Phase 7, where exact zero Other-7 interference occurs (seeds 42, 137, 512), ran with `matched_adaptation.enabled: false`.
- The bug is latent. If matched adaptation is enabled for Track 3, it would NaN out exactly EFE's best seeds and drop them from the paired tests.

Fix: the report's fix works but is convoluted. The minimal fix consistent with the docstring is `if i <= best:` at L253 (ties at lower adaptation are kept; interference stays nondecreasing). The `include_origin=False` extension should not be applied, because it contradicts the documented no-extrapolation contract.

## [L3] Direction-blind two-sided p in `h4_gates._match_clause`

Verdict: CONFIRMED as a decision-rule gap, with the report's caveat. The R1 half of the impact is overstated.

Evidence:
- `src/llm_efe_picbreeder/diagnostics/h4_gates.py:155-159` sets `pca_part = p_two_sided > 0.25`, regardless of which arm has the lower PCA energy. A control that is significantly better on PCA therefore clears R1/R4.
- For R4 this can yield GO: Fixed-Goal appears in no confirmation clause.
- For R1 it cannot. R1 firing needs a novel-map ratio ≤ 1.3, which makes C2 (≥ 2.5) fail. An SGD twin significantly better on PCA makes C3 fail. The verdict is therefore at most PARTIAL.
- The plan row (`Research/docs/research/2026-12-06-llm-latent-picbreeder/00_MASTER_RESEARCH_PLAN.md:320`) says only "Fixed-Goal evolution matches UFR". The R1-based definition of "matches" is the module's own interpretive step (docstring L36-L39). The plan uses "matches/beats" elsewhere (H5), which supports reading the refutation as covering "beats".
- `_dissociation` adaptation means (L217-L219) are unpaired `_finite_mean`s. This is real but minor, since the inputs are equal-length per-seed lists.

Affects reported results: no.
- `h4_gates` ran only in `phase1_track1_10seed`, which the manuscript does not report. The 5-seed Phase 1 summary has no `registered_verdict`; its status comes from the legacy gate.
- Even there, no clause flips:
  - gemma3_1b: R4 already fires.
  - gemma2_2b: R4 is clear on `novel_part = False` (ratio 1.654), although Fixed-Goal has the lower PCA (0.226 vs 0.345, p = 0.066).
  - algo_mod_p17: `novel_part = False`.

Fix: correct in substance (`pca_part` true when the control is at least as good, or p > 0.25). It changes a registered decision rule, so it should be logged as a dated amendment, not a silent edit.

## [L4] In-place BF16 cast of the caller's SAE; "E3 cancellation" in the full-dictionary path

Verdict: PARTLY. The in-place mutation is real. The E3 characterization is wrong.

In-place mutation:
- `src/llm_efe_picbreeder/teacher/llm_sae_encoder.py:229` calls `sae.to(dtype=self.dtype)`. `PureTorchSAE` is an `nn.Module`, so the caller's object is converted in place.
- The four loaders default to FP32 (`teacher/pure_sae.py:335, 403, 468, 532`).

Why "E3" is wrong:
- In the BF16 full path, `h` (a BF16 model residual) minus `b_dec` (BF16) is a subtraction of two exactly representable numbers. It is correctly rounded, and Sterbenz-exact in the cancellation regime (operands within a factor of 2). So there is no catastrophic cancellation.
- E3 is a hazard of the folded form `x @ W + (b_enc - b_dec @ W)`, which the fused path avoids by staying in FP32 (L180-L183).
- Emulation (`l4_bf16.py`; |b_dec| about 20, |delta| about 0.5): max subtraction error 0.0039 (half an ulp of the result). Relative pre-activation error is 2.9e-3 for the BF16 full path, 4.9e-6 for the FP32 fused path, and 0.18 for a hypothetical BF16 fused path.
- The real residual difference is ordinary BF16 output rounding (about 0.3%) between `encode(concept_idx=None)` and the fused path. It can flip JumpReLU features within that margin of threshold.

Affects reported results: no via the mutation; unquantified and small via BF16 rounding.
- Phases 1, 2, 3, 3B and 5B load the SAE in BF16 on purpose when `cpu_bf16` (e.g. `run_phase1_track1_ufr.py:1762`, `run_phase5b_tier2_and_horizon.py:2999`, `run_phase3b_deepity_cure.py:2720`), so the cast is a no-op there.
- Track 3 extracts `W_enc_127` in FP32 before building the encoder (`shared_concept_router.py:343` vs L350).
- Phase 6 loads Gemma Scope 2 in FP32 and is cast, but that SAE has `apply_b_dec_to_input=False`.
- For the Matryoshka teachers (Phase 1 gemma2_2b; Phase 5B Exp B; `apply_b_dec_to_input=True`), curation Pass 1 uses the BF16 full path and Pass 2 the FP32 fused path. Bank membership could differ at near-threshold features. The direction is unknown, and no reported verdict plausibly hinges on it.
- ISTA runs with BF16-quantized weights, but ISTA results are at ceiling (100% verified, code cosine 0.9999).

Fix: the dtype-preserving constructor (clone before casting) is right as API hygiene. Upcasting `h - b_dec` to FP32 in the full path is harmless but does not address a real E3 problem. The consistency fix that matters is running the full-dictionary matmul in FP32 when Pass 1 and Pass 2 must agree.

## [L5] View-flipping EoT margin

Verdict: CONFIRMED (mechanism). The scope is wider than stated, the observed magnitude is small, and the `best_idx` sub-claim is a design choice rather than a defect.

Evidence:
- `teacher/concept_curator.py:240-242` computes `max_pos` and `max_neg` per view.
- `engine/cascading_exaptation.py:361` uses that margin as `margin_views`. Outer scoring aggregates it with EoT (L1060, L1144), while bursts use the concept-fixed margin (L1050-L1052).
- Paper 1 fixed the same pattern as VC-10/VE-05 (`src/efe_picbreeder/observer/semantic_efe.py:335-342`).
- Missed by the report: the Phase 3B and 5B caches use the same `cal["margin"]` (`run_phase3b_deepity_cure.py:472, 487, 549`; `run_phase5b_tier2_and_horizon.py:777, 790, 852`), so the defect is not confined to Phase 2's `FrozenTeacherEoTAdapter`.
- The flipped margin gates niche admission (`branching_archive.py:292`, threshold 0.0) and triggers bursts (`burst_trigger_metric: margin_eot` in Phase 3B/5B/6).
- The `best_idx = argmax mean_v s_pos` sub-claim is not a defect. Paper 1's canonical fix keeps exactly this rule (`best_obj_idx` from the view-mean).
- Falsifies condition: not met; Phase 2 does use the adapter (`run_phase2_observer_ablation.py:363`).

Observed magnitude: `detail_matrix` is never passed, so `u_detail_eot` equals the concept-consistent margin for `best_c`.
- Phase 2: margin_eot − u_detail_eot ≤ 0.0043 across all 250 stored top elites. None has margin > 0 ≥ u_detail.
- Phase 3B: 20/20 burst trigger values equal `before_u_detail_eot` exactly.
- Phase 5B: 4/70 differ, by at most 0.019, at trigger values about 0.95 against thresholds of 0.06-0.08. No burst was triggered by flipping.

Affects reported results: possibly, only Phase 2 "Valid Niches", in an unknown amount.
- Phase 2 "valid niches" is the raw archive count (`run_phase2_observer_ablation.py:842`, `arch.num_niches`), admitted on the flipped margin > 0. Low-margin admissions are not stored, so the overcount (if any) cannot be measured from outputs. The inflation applies to every arm, possibly unequally.
- Phase 3B/5B niche counts are re-audited with `u_detail_v5_tight > 0` (concept-consistent; `run_phase3b_deepity_cure.py:1005-1011`). They are affected only through search dynamics, which the stored data suggest is negligible.

Fix: the report's fix (choose the concept by EoT margin) changes niche assignment and goes beyond Paper 1. The minimal fix, consistent with Paper 1, is `margin_views = s_pos[:, :, best_c] - max_neg` (equal to `u_detail_views[:, :, best_c]` when `detail_matrix` is None). It must be applied in the Phase 3B/5B caches as well as the adapter.

## [L8] `CrossFamilyTransferAuditor`: NaN to p floor; in-sample null reuse

Verdict: PARTLY. Both mechanisms exist. The NaN path never fired, and the in-sample bias is real but small.

Evidence:
- (1) `diagnostics/compositional_ufr.py:1562-1569` has no finiteness guard. A NaN z makes every comparison False, giving p = 1/(10001) = 9.999e-5.
- (2) `fit_probes` (L1442-L1449) fits the null means and SDs on `null_reference_texts` and stores them as `_null_z`. `audit_elites` reuses them as the negative class for AUROC (L1498, L1508, L1536). Not mentioned in the report: the Phase 3B caller also fits the external whitener on the same null set (`run_phase3b_deepity_cure.py:1761-1763`).
- The per-elite sign-flip treats elites that share a concept probe as independent, which is anti-conservative.

Affects reported results:
- (1) No. Every arm-level `mean_target_zscore` in Phase 3B, 5B and 6 summaries is finite. The 9.999e-5 values reported (`main.tex` L502, L522, L653) are the legitimate Monte Carlo floor for mean z about 2 with n about 80.
- (2) Yes, upward bias of modest size. In an isotropic simulation matching the pipeline (d = 128 whitened, N_null = 512, k = 12 positives; whitener, direction and standardization all fit in-sample; `l8_insample.py`), fresh null texts sit +0.05 SD above the in-sample null mean. Elite AUROC is 0.874 against the in-sample null and 0.851 against a fresh null (+0.023). Real embedding geometry will differ. The order is a few hundredths of AUROC. The bias applies equally to the Mad-Libs control arm, so comparative claims are untouched, and the transfer verdict (z about +1.8 to +2.3, p at floor) would not change.

Fix: right. `exact_sign_flip_pvalue` (`diagnostics/diversity_metrics.py:459-488`) returns NaN on non-finite input and has its own Monte Carlo fallback for n > 16, so it is a drop-in replacement. Pass `max_exact_n=n_perm_max_exact`, `n_mc_perms` and `seed` to keep current outputs identical. The held-out null split should cover the whitener fit as well, not only the probe standardization.

## [U2] `compute_functional_jacobian_modularity` uses unshuffled `coords[:256]`

Verdict: CONFIRMED. "Mostly" is right; "exclusively" is not.

Evidence:
- `shared_concept_router.py:329-332` builds the training texts as evolved first, then WikiText.
- `run_phase7_shared_bridge.py:308-318` passes `ds.x_train` in that order.
- L1943 slices the first 256 rows, while novel maps use all rows (L2025-L2028).
- In all five stored Phase 7 seeds, n_train = 1159 and n_evo = 159. The Q_func sample is therefore 62% evolved (159) and 38% WikiText (97), against 13.7% evolved overall.
- Falsifies condition: not met (unshuffled, and 1159 > 256).
- The code is identical at 3994fb0.

Affects reported results: yes, for `Q_func`, `Q_func_norm` and specificity in Table `tab:shared_bridge` (manuscript L544, L572). All four models are evaluated on the same 256 inputs, so the comparison is paired. The skew is in which input distribution the "functional modularity" describes, and it differs from the sample used for novel maps in the same table. The direction and size of any change in 0.744 vs 0.148 (manuscript) or 0.781 vs 0.170 (stored) are unknown without recomputation, which needs the evolved routers and twins rebuilt.

Fix: correct. Use all 1159 rows; 8 backward passes is cheap. Otherwise use a stratified or evenly spaced subset.

## [P2-5] Hardcoded `>= 4` and `/5` in Phases 3, 3B and 5B; `n - 1` in Phases 1 and 7

Verdict: CONFIRMED.

Evidence:
- Phase 3: `run_phase3_sae_eot_ablation.py:2230-2232, 2251, 2282, 2294`.
- Phase 3B: `run_phase3b_deepity_cure.py:2541-2542, 2560-2563`.
- Phase 5B: `run_phase5b_tier2_and_horizon.py:2666-2675, 2695-2705`.
- The `n - 1` rules: `run_phase1_track1_ufr.py:815` and `run_phase7_shared_bridge.py:790`.
- Falsifies condition: not met.

Affects reported results: no. Every manuscript-reported run (Phases 1, 2, 3, 3B, 5B and 7 in `outputs/paper2`) used the five seeds [42, 137, 256, 512, 1024]. At n = 5, `>= 4`, `n - 1` and ceil(0.8n) all equal 4, so every gate and verdict string is correct for those runs. The only 10-seed output (Phase 1) is not in the manuscript, and its headline verdict comes from `h4_gates` (ceil(0.8n)). Its legacy gates would use 9/10.

Fix: correct for the `>= 4` gates (`required_wins(n)` from `h4_gates` already exists and should be reused). The "5/5" gates (e.g. Phase 3 gate 4 and the `a_wins == n` checks) should become n/n, not ceil(0.8n). Strings should interpolate n.

# Verification of audit findings, Sections H and I (Paper 3 and Paper 4)

Report checked: `docs/audit-results_2026-12-15.md` (written at `cfedb32`). Checkout: `6442db2`. Paths below are relative to `llm_efe_picbreeder/` unless they start with `outputs/` at the repository root or are absolute.

## Context that applies to every finding

Which code produced the registered outputs. The campaign logs give the commits and command lines. `runs/rerun_campaign/logs/` shows Suite A Gemma-3 at `21b3200` then resumed at `88f29cc`, Suite A Gemma-2, Suite B Gemma-3 and P4 Gemma-3 at `88f29cc`. `runs/gemma2_retry/logs/` shows Suite B Gemma-2 at `54718cc` then resumed at `2e2b683`, and P4 Gemma-2 at `2e2b683`. Every command line is `<script> --num-threads N [--resume]`. No `--pareto-sweep`, `--val-early-stop-all`, `--dataset-seed-follows-run-seed`, `--controls`, `--force-consensus-evals` or `--verify-consensus-seed` was passed, and the default YAMLs (five seeds) were used. Between `88f29cc` and `6442db2` the P3/P4 code differs only in output paths, the PR #23 `no_grad` removal and the PR #26 summary fix in `run_p3_suite_b_gemma2.py` (`git diff 88f29cc HEAD`). So the code read at HEAD is the code that ran, apart from those path strings.

Not run, ever. `scripts/run_r2_verify_p3_p4.py` is untracked (`git status`: `??`, mtime Dec 9) and no `r2_verify_p3_p4` output exists anywhere. No ten-seed P3 or P4 output exists, and `p3_suite_a_*/checkpoints/` hold only seeds 42, 137, 256, 512, 1024. `outputs/paper4/p4_plasticity_diag` does not exist at HEAD; archived diag outputs (worktree copies, `timestamp_utc 2026-12-08T17:09:02Z`) came from the script at `9e61eb5`.

Manuscript provenance. The Paper 3 manuscript quotes an earlier five-seed campaign, not the registered rerun. Examples: it reports `0/4,340` guard triggers on Gemma-3 (rerun summary has 5,635 eval calls), a Gemma-2 B1 CI `[-0.00301, -0.00130]` (rerun: `[-0.00136, -0.00005]`), P3-H3 `Partial` (rerun: `NO-GO` on both models), port `max|Δ| ≤ 1.79e-7` (rerun max 2.38e-7). Defects whose code dates from the original Paper 3 commit `fa6ee1d` (P3-10, P3-12, P3-15, confirmed with `git log -S`) affect both the manuscript's numbers and the rerun's.

---

## [P3-1] Gemma-2 Suite B ignores `experiment.seeds`; fingerprint hashes the raw YAML

Verdict: CONFIRMED.

Evidence. `scripts/run_p3_suite_b_gemma2.py:4642` sets `--seeds` default to `list(DEFAULT_SEEDS)` (`:173`, five seeds). `:4714` reads `experiment`, but the only key read from it is `num_threads` (`:4768-4769`), so the YAML seed list is never read. Gemma-3 does read it (`run_p3_suite_b_gemma3.py:4078, 4115-4116`). `compute_run_fingerprint` (`:407-431`) hashes `"config": cfg or {}` (the raw YAML), and `"git"` too. `p3_gemma2_2b_full.yaml` and `p3_gemma2_2b_full_10seed.yaml` differ only in `experiment.name` and `experiment.seeds` (`diff`), so their per-seed SHA-256 values differ. Falsifies check: `parse_args()` on the ten-seed YAML returns five seeds and the fingerprints differ, so the finding stands. Gemma-3 does not "strip" run metadata; it never hashes the YAML at all (`:260-271, 4203-4245`, hyperparameters only).

Affects reported results: no. The registered run used the default five-seed YAML. Logs print `Seeds=[42, 137, 256, 512, 1024]`, and `DEFAULT_SEEDS` equals the YAML list. The defect only matters for the ten-seed preset, which never ran.

Fix assessment: right. Default `--seeds` to `None` and fall back to `exp.get("seeds", DEFAULT_SEEDS)`. Hashing hyperparameters instead of the raw YAML (as Gemma-3 does) is cleaner than stripping keys. Resume would still reject seeds across commits, because `git.commit` is hashed.

## [P3-2] Gemma-3 Suite B compares FP32-head arm logits with BF16-head cached base logits

Verdict: PARTLY. The mismatch is real on all three paths. The integrity impact the report describes did not occur in the registered run, and the row-guard part has no effect on values.

Evidence. `cache_prompt_continuation_split` (`run_p3_suite_b_gemma3.py:652-662`) and `cache_integrity_probe` (`:722-724`) cache `base_logits` with `runner.forward_tail(...)`, which defaults to `fp32_head=False` (`tail_runner.py:805-879`). `cache_prefix` (`tail_runner.py:673`) has no `fp32_head` parameter. Under the default `eval_fp32_lm_head=True` (`:4099`), set for B1 and B2 (`:4373, 4417`), `forward_tail_safe` always returns the FP32-head output (`:563-572`). The three paths:

1. Integrity. `evaluate_integrity_probe_base` (`:747-763`) scores BF16 base logits. `eval_integrity_probe` (`:1300-1346`) scores FP32-head arm logits.
2. B1. `un_kl_vs_base` (`:1987-1993`) and `b1_no_adapter.untouched_kl_vs_base` (`:2076-2078`) use the BF16 `b1_untouched.cache.base_logits` against FP32 logits.
3. Row guards. `base_logits=sub.base_logits` / `c.base_logits` (BF16) go into `_check_anomaly`. Under the FP32 primary path an anomaly only increments counters and the value is accepted (`:563-572`). The continuation lift and KL metrics already use the FP32 base from `base_logits_for` (`:1191-1214`, `:1256-1265`).

Registered data (`outputs/paper3/p3_suite_b_gemma3_1b/runs/`):
- `no_adapter` `integrity_delta_vs_base` is 0.0 at every step on 5/5 seeds, so no Integrity-32 item flips between BF16 and FP32 base logits. All arm integrity deltas are unaffected, and P3-H5 `zero_integrity_drop_all_steps: true`.
- `suite_b1.no_adapter.untouched_kl_vs_base = 2.579e-4` on every seed. That is the precision floor the report predicts; it should be 0. Falsifies check: the KL half holds, the integrity half did not occur in this run.

Affects reported results: no reported number. `untouched_kl_vs_base` appears only in `summary.json` aggregates (`:3180`). It is not in `summary.csv`, the report, any hypothesis check or the manuscript. The B1 table uses `untouched_forget_kl`, which is FP32 pre against FP32 post and so consistent. The `summary.json` values of `untouched_kl_vs_base` carry an additive floor of about 2.6e-4 (for example, it is about 28% of 0.00092 for incompatible/Adam/sparse). The guard counters (`row_triggers: 1000`, `fp32_anomalies_accepted: 1664`) are telemetry and may be slightly inflated.

Fix assessment: right. Compute integrity and B1 base references with `safe_eval.base_logits_for(...)`. Caveat: `base_integrity` is computed at `:4321`, before `set_fp32_lm_head` (`:4373`), so the FP32 base must be computed after the flag is set or with an explicit FP32 pass.

## [P3-3] Stale hardcoded synthesis in the Gemma-3 report; hardcoded literals and a mislabeled CI in the Gemma-2 report

Verdict: CONFIRMED.

Evidence:
- Gemma-3 prose. `run_p3_suite_b_gemma3.py:3989-3994` writes static prose. The registered `P3_SUITE_B_GEMMA3_REPORT.md:157` contradicts its own line 17 and `summary.json`. The prose says port `max|Δ| <= 1.79e-07`; the run has max 2.38e-7. It says Adam Step-1 `97.1% ± 6.4%`; the run has 100% ± 0. It says Step-2 `95.2% ± 7.1%`; the run has 94.8% ± 1.6%. It says incompatible Adam forgetting `0.00804 vs 0.00230`; `suite_b1_aggregates.cells` give 0.00526 vs 0.00171.
- Gemma-3 seed counts. The `n=5`, `2^5` and `5-Seed` literals are present (`:3558, 3624, 3657, 3662, 3808, 3854, 3902`).
- Gemma-2. The report labels its CI column `95% Bootstrap CI` / `10k Bootstrap` (`run_p3_suite_b_gemma2.py:4552-4554`). The values are paired-t intervals: `summary.json` records `ci_method: paired_t` for `b1_compat_adam_fkl_sparse_vs_dense_ufr_x`, via `rich_paired_stats` → `efe_picbreeder.stats.paired_comparison` (`src/efe_picbreeder/stats.py:157`). The prose says `rho=0.10` (`:4476`); the run's `rho_cap` is 0.0975 (Suite A summary). The margin formula omits the upper clamp (`max=tau_gate - 0.01`, per `protocol_b.per_channel_margin`). `rho_cal=0.0650` and `mu_D=0.1595` are hardcoded but match this run (Suite A log).

Affects reported results: yes, for report text and manuscript labels; no computed value changes.
- The registered Gemma-3 report's synthesis section states numbers the run does not produce. The `NO-GO (REFUTED)` verdicts in the prose happen to match the computed verdicts.
- The manuscript quotes the same stale figures (`main.tex:99, 424`: 1.79e-7, 97.1%, 0.00804 vs 0.00230, 3.50×, 3.83×). These are earlier-campaign values that the registered rerun does not reproduce. Updating the manuscript from the report prose would carry them forward.
- The manuscript says its CIs are "10,000-resample 95% paired bootstrap" (`main.tex:309`). Any CI taken from the rerun's Gemma-2 report is a paired-t interval, so the label would be wrong (the interval values are unchanged).
- The Gemma-2 Suite A caption's `rho_cap=0.1000` (`main.tex:320`) disagrees with the rerun's 0.0975.

Fix assessment: right. Format the synthesis from `summary`, interpolate `n`, and relabel the CI as paired-t. Read `rho_cap`, `rho_cal` and `mu_D` from the checkpoint and summary, and state the clamped margin.

## [P3-4] Suite A aggregation crashes on `None` round-trips; non-finite plot limits; figure before summary

Verdict: CONFIRMED as latent code. It was not triggered by any registered run.

Evidence:
- `_json_safe` maps non-finite floats to `None` (`p3_suite_a_protocol.py:199-205`).
- `numeric_keys` uses seed 0's `ufr_efe_graft` only (`:4561-4565`), so a key whose seed-0 value is `None` is silently dropped.
- Unchecked `float(...)` calls on reloaded JSON appear at `:3465, 3508, 3543-3544, 3721-3722, 4226, 4569`. The figure is drawn (`:4573`) before `summary.csv` and `summary.json`.
- `set_ylim` gets raw lift min/max (`:3644-3647`). Small correction: a NaN KL is not passed to `set_xlim`, because `max(1e-6, nan)` returns `1e-6` in Python. A NaN lift does reach `set_ylim`.
- The same `float()` pattern is at `run_r2_verify_p3_p4.py:1834-1835`.

Registered data: both Suite A runs completed and wrote `summary.json`. The seed JSONs contain 14 nulls each, all in `static_strength_sweep/*/forget_kl`, a field no aggregator reads. There are no arm-level nulls.

Affects reported results: no. Aggregation completed. No metric was silently dropped from `numeric_keys` (50 keys, no seed-0 nulls).

Fix assessment: right. Map `None` to NaN on reload, use the union of keys, filter non-finite plot points, and write summaries before plotting.

## [P3-5] `run_r2_verify_p3_p4.py` indexes flat keys on nested `full_paired_comparison` output

Verdict: CONFIRMED.

Evidence. `:1836` stores `full_paired_comparison(...)`, which returns `summary_a`, `summary_b`, `sign_flip`, `wilcoxon`, `ci95_paired_t` and `bootstrap_95ci` (`plasticity/dark_matter_audit.py:1099-1113`). `:1995-2000` reads `pt['mean_diff']` and similar keys, giving `KeyError` whenever Block B results exist. The proposed key paths are correct: `sign_flip.diff_mean`, `diff_sd_ddof1` and `p_two_sided` (`dark_matter_audit.py:931-939`), `wilcoxon.p_two_sided`, and `ci95_paired_t.ci_low` / `ci_high`.

Affects reported results: no. The script is untracked and never produced output, and neither manuscript cites it.

Fix assessment: right. First decide whether this untracked script is to be kept and committed at all.

## [P3-6] `run_r2_verify_p3_p4.py` uses pre-reorganization paths

Verdict: CONFIRMED, with two small corrections.

Evidence. `:144` sets `OUT_DIR = outputs/r2_verify_p3_p4`. `:157-159` and `:174-176` use flat `outputs/p4_*`, `outputs/p3_phase0_sanity` and `outputs/p3_suite_a_*` paths, and the docstring at `:21` matches.

Corrections:
- The failure is not at startup. `torch.load(spec["p3_phase0"])` (`:316`, `:1308`) runs after the model is loaded.
- "PR #29 never updated it" is true only because the file is untracked. No PR could have touched it.
- Its `runs/` subfolder is ignored by `llm_efe_picbreeder/.gitignore:11`.

Affects reported results: no. Never run.

Fix assessment: right, if the script is kept. P3/P4 outputs fit `outputs/paper3` or `outputs/paper4` as well as `shared`.

## [P3-7] `pareto_frontier` collapses flat or zero-metric sweeps

Verdict: CONFIRMED by execution of the actual function source (AST-extracted, standard library only).
- `pareto_frontier([(0.1, 0), (0.3, 0)])` returns `[(0.3, 0.0)]`.
- `interpolate_at_lift(..., 0.2)` returns `nan`.
- `matched_lift_targets` over the two sweeps returns `[]`.

These match the report's Falsifies case, which therefore stands. Code: `grafting/stage2_controls.py:152-212`, strict `mf < best_metric` at `:164`.

Affects reported results: no.
- P3-H2 (Suite A, registered) uses `interpolate_at_lift` via `matched_lift_kl` (`p3_suite_a_protocol.py:3281-3284, 3505-3511`). In both registered Suite A runs every matched static KL is defined. UFR and static KLs are strictly positive, so there is no flat-zero plateau. The verdict `NO-GO` follows from ratio kills (Gemma-3 ratios 1.29-6.05; Gemma-2 0.76-2.09, all below 10).
- The Suite B matched-lift paths need `--pareto-sweep`, which was not used.

Fix assessment: the direction is right. Keep lower-lift points of equal metric, that is, use the monotone lower envelope `m*(t) = min_{l >= t} m(l)` over the swept range. That reading is "achievable at lift ≥ t" and favors the baseline, which is the conservative side for a UFR-advantage claim.

## [P3-8] `_matched_dominance` mixes two 1-D frontiers into a chimeric operating point; `loreft_r1` is not swept

Verdict: CONFIRMED by execution. The report's example returns `dominated_seeds: [True]`, so the Falsifies condition (expect False) fails and the finding stands. Code: `grafting/p3_suite_b_protocol.py:1117-1149`. `H5_KILL_DOMINATORS` includes `loreft_r1` (`:1099`), while `B2_SWEEP_BASELINES_DEFAULT` omits it (`run_p3_suite_b_gemma2.py:3508`, `run_p3_suite_b_gemma3.py:3117`).

Affects reported results: no. Both registered Suite B summaries record `dominance/*/mode: trained_point` and `n_dominated: 0` for all three dominators. P3-H5 `NO-GO` comes from `acc_below_80pct_of_loreft_or_olora`: accuracy ratios are 0.52-0.58 on Gemma-3 and 0.53-0.58 on Gemma-2. The chimeric reading would bias toward the kill (against UFR), so it cannot have produced a pro-UFR result.

Fix assessment: right. Test joint dominance per achievable point, sweep `loreft_r1` or drop it from the swept-dominator set, and label single-point arms as trained-point.

## [P3-10] `u_mod_eval` takes the last 4 padded positions, the 256-row cap drops all off-topic rows, and row counts differ between analyzers

Verdict: CONFIRMED in code; the "largely pad tokens" magnitude is unverified.

Evidence:
- Slice. `p3_suite_a_protocol.py:2421-2427` slices `u[:, -4:, :]`. Packs are right-padded (`tail_runner.py:462-472`; off-topic packs use `padding_side="right"`, `:772`).
- Row counts. `test_std` has 8 items × 8 skills = 64 prompts (`benchmark_suites.py:866`), so 256 rows, followed by 64 `off_test_wiki` rows, 320 in total; `[:384]` does nothing.
- Analyzers. `compute_functional_jacobian_modularity` takes `coords[:256]` (`shared_concept_router.py:1943-1944`), so Q_func sees no off-topic rows for either arm class. The DAG novel-map dedup uses all 320 rows (`:2023-2028`). `_analyze_dense_mlp_router` uses `coords[:256]` (`p3_suite_a_protocol.py:2665`), so novel maps are compared on 320 rows (DAG) against 256 (DenseMLP).
- Pad fraction. It depends on tokenized length spread, which I did not measure (no tokenizer load allowed).
- Age. The pattern dates from `fa6ee1d`.

Affects reported results: values yes, verdicts no.
- P3-H3 uses `q_func_norm` only inside the GO conjunction (`score_p3_h3`, `:3416-3438`). GO already fails on `lag10_revisit_lt_002_all_seeds: false` and on the paraphrase gap, and the registered verdict is a kill from the gap (4/5 seeds). Q_reach is structural (genome reachability) and unaffected.
- Affected reported numbers: the manuscript's Q_func_norm figures (`main.tex:375`: 0.420 vs 0.146, 0.684 vs 0.143, 0.526 vs 0.420) and novel-map counts (6.6 vs 48.0/174.0). The Q_func comparisons share rows (256 each), so the effect is a change of measurement set, with no derivable direction. Novel-map counts use unequal row sets, direction unknown; reversing the ordering would need a change larger than 7×.

Fix assessment: right. Gather the last valid tokens via `seq_lengths`, build a balanced on/off-topic set, and pass identical N to both analyzers.

## [P3-11] `score_p3_h2`: no `(0,0)` anchor, NaN above static max lift, no `ufr_lift > 0` guard

Verdict: CONFIRMED in code. `run_static_strength_sweep` has no m=0 point (`:2602-2626`). `interpolate_at_lift` returns NaN outside the swept range, and `go_ratio` needs all seeds defined (`:3328`). There is no positivity guard on `ufr_lift` (`kl_reduction_ratio`, `:3270-3279`, returns inf when only UFR's KL is 0).

Affects reported results: no. In both registered Suite A runs all ten matched-KL values are defined (no NaN), all UFR lifts are positive (0.006-0.054) and all UFR KLs are positive. The `NO-GO` is a ratio kill, unaffected.

Fix assessment: mostly right. Using static KL at the top swept lift as a lower bound when UFR exceeds it is conservative and correct. The proposed `(0,0,0)` anchor with linear interpolation is not conservative. Near zero, lift is O(m) and KL is O(m²), so the chord from `(0,0)` overestimates static KL at small lifts and inflates `r` in UFR's favor. Add small-strength sweep points, or treat the region below the lowest swept lift as undefined. The `ufr_lift > 0` guard is right.

## [P3-12] `no_eot_v1` changes data, not only the EoT operator

Verdict: CONFIRMED in code.
- Data. `p3_suite_a_protocol.py:1294-1297` gives `no_eot_v1` `[evo0]`, `[off_evo0]` and `extra_off_for_inner=None`. Off-topic is 16 prompts against 16+16+32=64 for UFR (`benchmark_suites.py:113-115`). Live prompts per generation are halved (`sub_prompts_per_skill=4` per split, `:1501`).
- Gap metric. `para_gap_evo0_vs_para` (`:2292-2307`) uses `evo0` for both arms. That is 100% of `no_eot_v1`'s training prompts and 50% of UFR's.
- What V=1 implies. Halving on-topic data is part of the registered "V=1" definition. Dropping `off_dorm` is not.
- Age. The pattern dates from `fa6ee1d`.

Affects reported results: verdict no, interpretation yes.
- The confounds bias the gap ratio `g_noeot / g_ufr` upward, in UFR's favor: the evo0 gap of an arm trained only on evo0 is inflated, and UFR has more data and templates. The registered verdict is nonetheless a kill (`noeot_within_1p5x_count: 4` on both models), which a correction would only strengthen.
- The manuscript's "evolution-split-0 to paraphrase gap shrinks 12.95×" (`main.tex:375`) is this confounded metric and is overstated in direction. The magnitude of the overstatement is unknown.

Fix assessment: right. Give `no_eot_v1` `off_dorm`, add a data-matched pooled `[evo0, evo1]` arm with the ambiguity penalty off, and compute each arm's gap over its own full training split.

## [P3-14] Gemma-2 Suite B validation and LR-grid scoring compares BF16 logits with an FP32 base

Verdict: CONFIRMED in code. The described consequence is overstated.

Evidence:
- Base side. Val packs build `base_logits` with `safe_forward_tail` (`run_p3_suite_b_gemma2.py:929-940, 5115`), which runs the FP32 head under the default `eval_fp32_lm_head=True` (`:759-777`).
- Candidate side. `_grid_stopper._fn` / `_s2_stopper._fn` (`:2676-2691`) and `ValEarlyStopper._val_logits` (`:1775-1778, 1886-1887`) use raw `runner.forward_tail` (BF16 head, no glitch guard).
- Off-topic training. The forward at `:1808-1809` and `:1916-1917` is not checked with `_bad_train_logits_reason`.

Executed: yes. `summary.json` shows `eval_fp32_lm_head: true` and the LR grid enabled for `loreft_r1/r4`, `continual_lora_qv`, `continual_olora_qv` and `dense_mlp_1216/9220`. Seed JSONs hold `lr_grid_selections` with candidate `val_score`s.

Impact:
- No bias. The FP32 base term is common to every candidate, and `ValidationEarlyStopper` / `run_lr_grid` take an argmax (`stage2_controls.py:303-319`). So the BF16/FP32 offset cannot bias selection; the report's "spurious lift bias" changes only the recorded absolute val scores.
- Precision. Selection is made at BF16 precision and without the glitch guard. Near-ties can resolve differently from an FP32 selection; for example, seed 42 `loreft_r4` task 1 has candidates at 1.5851 vs 1.5895.

Affects reported results: possibly, for baseline arms only, with no systematic direction. Selected LR and steps for the six tuned baselines, and therefore their B2 metrics, may differ from an FP32-scored selection. P3-H5 cannot flip: UFR/LoReFT/O-LoRA accuracy ratios are 0.53-0.58 against the 0.80 kill bar. The manuscript's Suite B numbers come from the earlier campaign, so whether the defect touched them depends on that campaign's code, which I did not check.

Fix assessment: right. Score validation through the same FP32-head guarded path as the base, and add the softcap check on `out_off.logits`.

## [P3-15] `RandomSparseMaskControl` T0 distillation data truncation

Verdict: CONFIRMED in code. The token counts are an estimate, since no tokenizer was loaded.
- Gemma-3. `run_p3_suite_b_gemma3.py:1823-1829, 2187-2193` concatenates `t0_evo` content tokens and then `off_dorm`, then takes `[:2048]`. `t0_evo` is skill-major (`:4294`), with continuations capped at 4 tokens (`:633`).
- Gemma-2. `run_p3_suite_b_gemma2.py:4943-4945, 5133-5135` keeps `u_tr_cm[:1024]` plus `u_off_cm[:512]`.
- Estimate. From the corpus via AST (standard library), mean prompt is 10.3 words. Estimated `t0_evo` content tokens are 2,060-3,200, with cumulative S1-S4 at 1,014-1,569.
- Gemma-3 consequence. All `off_dorm` tokens are dropped (the lower bound already exceeds 2,048), and part of S8 may be too.
- Gemma-2 consequence. The 1,024-token slice covers roughly S1-S3/S4, so S5-S8 get no supervision; `off_dorm` is included (512 tokens).
- Age. The pattern dates from `fa6ee1d`.

Affects reported results: the comparison yes, verdicts no. The random-sparse arm (B1 and B2) is the matched-sparsity control. Its T0 state is not behavior-matched off-topic (Gemma-3) or on S5-S8 (Gemma-2), and distill R² is 0.71-0.92. That bears on "sparse beats random sparse" and on the manuscript claim that "a matched-sparsity random mask matches sparse-DAG retention" (`main.tex:99, 544`). The direction cannot be derived from code. The P3-H4 verdicts do not depend on it: other kills fire independently (Gemma-3: all four; Gemma-2: `sparse_fails_2x_vs_dense_ufr_adam` and `sparse_stays_low_on_incompat`).

Fix assessment: right. Stratify per skill, add a per-seed `off_dorm` slice, apply the same rule in both scripts, and log the per-skill token counts.

## [P4-1] Ten-seed P4 configs fail the strict Suite A checkpoint gate; seed lists drift from P3

Verdict: CONFIRMED. The seed drift is real but not the cause of the failure.

Evidence:
- Gate. `p4_runner_core.py:5797-5805` loops over all `seeds` whenever `any_c1` or `--dry-run` holds and raises `FileNotFoundError` for any missing checkpoint.
- Seed lists. The ten-seed P4 YAMLs list `2048, 3001, 4093, 5003, 6007`; the P3 ten-seed YAMLs list `2048, 3141, 4096, 5555, 8192`.
- Checkpoints. Only five checkpoints exist per model, so seed 2048 (shared by both lists) is missing too. The crash would occur even with aligned lists until a ten-seed P3 Suite A run exists.
- Falsifies. Checkpoints for 3001-6007 do not exist, so the finding stands.
- Overstatement. "Even when resuming existing seeds" holds only if some seed still needs C1.

Affects reported results: no. The registered P4 runs are five-seed with all checkpoints present, and `seed_fingerprint_status` is `current` for every suite and seed.

Fix assessment: right in direction. Align the seed lists, scope the gate to `need_c1 ∪ ver_c1` (plus all seeds on `--dry-run`), and keep the random-genome fallback (`:2240-2249`) behind an explicit flag. There is no separate "ten-seed P3 checkpoint directory": the P3 ten-seed preset writes to the same hardcoded folders (YAML header), so the dependency is on running P3 ten-seed first.

## [P4-4] `run_p4_plasticity_diag.py` parity check passes `layer_grafts={}`

Verdict: CONFIRMED.
- Call. `scripts/run_p4_plasticity_diag.py:2706-2714` passes `{}`.
- Branch. `SafeTailEvaluator._run_tail_once` treats it as no grafts (`dark_matter_audit.py:663-675`) and runs layers 18-25 on the L13 state. With `hook_layer=17` and `resid_post`, `num_prefix_layers = 18` (`:2669`; `tail_runner.py:281`), so layers 14-17 are skipped and the `< 5e-2` assert is expected to fail.
- History. The original diag at `9e61eb5` checked `if layer_grafts is None` and hardcoded the L14→L25 piecewise path, so `{}` was correct then. The regression arrived with the shared evaluator in `03d568b` (`git log -S`).

Affects reported results: no. The three-lever Seed-42 diagnostic quoted in the P4 manuscript (`main.tex:89`: 26.3%-31.9%, 79.0%, 85.0%) came from the pre-regression script (archived summary timestamp 2026-12-08T17:09Z, parity check passed). The defect blocks reproducing it from current code.

Fix assessment: fix the call site, either with identity grafts (`{13: NoOp}` is enough) or with `runner._run_layers(h13, 14, num_layers)`. Do not change `if not layer_grafts` back to `is None` without guarding the empty-`sites` case: the generalized path indexes `sites[0]`, and other callers may rely on `{}` meaning "no graft".

## [P4-5] BF16 and FP32 `lm_head` mixing under `--force-consensus-evals` / `--verify-consensus-seed`

Verdict: CONFIRMED for the flag-enabled paths.
- Defaults. `forward_tail_safe` defaults `force_consensus=False` and `eval_fp32_lm_head=False` and ignores the instance flags (`dark_matter_audit.py:751-752`). Base caches use it with the default BF16 head (`p4_runner_core.py:684-691, 744-751`).
- Strict mode. With `continuation_fp32_lm_head=True`, `eval_continuation_split` computes FP32 arm logits (`:1055-1058`) but scores them against the BF16 `c.base_logits` (`:1132`). `base_step0_cache` is built before `--verify-consensus-seed` enters strict mode (`:5906-5911`).

Affects reported results: no. The registered P4 runs passed neither flag (logs), so `continuation_fp32_lm_head=False` (`:5834-5837`) and base and arm logits are both BF16. One exception: Gemma-3 recorded one `fp32_lm_head_fallback` (`bf16_sanity_guard`), a single chunk where an FP32 fallback was scored against a BF16 base. That is the fallback design (finding P4-10), not this flag path.

Fix assessment: right. Make the base references follow the active precision policy: recompute or re-cache base logits in FP32 when strict mode is entered, as Gemma-3's `base_logits_for` does.

## Corrections applied (2026-12-15)

Code: `LayerizedCPPN.reinitialize_lecun` now calls the new `mark_all_hidden_units_trained`, and the three scripts that reload cached twins (`run_kumar_alignment.py`, `run_object_ufr_showdown.py`, `run_r2_verify_p1.py`) call it after `load_state_dict`, because saved twins carry the oracle masks as buffers (D1). `LayerMapsAndPCAReport` gains `novel_map_fraction_active`, which the wide control also compares (D2). `koleo_entropy` and `IncrementalArchiveStats.koleo_entropy` compute direct distances in float64 (D6). Tests: `tests/test_audit_d1_d2_d6.py`.

Manuscript (vault, Paper 1): the Kumar table and its text use all-unit twin counts and live-unit fractions; the width paragraph, abstract, conclusion and discussion are revised accordingly, with the live-unit denominator disclosed as a post hoc choice. The exploration table's KoLeo column is float64 for the six regimes whose archives are stored (pixel surprisal marked as float32). The spacing paragraph reports the replay ensemble's significant lead and the ASAL duplicates. The mushroom twin was recounted (90 novel maps on 96 units, so 9.0x fewer, not 1.9x). The selector table's caption notes that its twin columns are uncorrected, since those twins were not saved. The "0.32 RMSE" sentence now describes a single-pixel change. D5's output-symmetry bias and the float32 KoLeo values in the semantic and scaling sections were not recomputed.

## Second round of corrections (2026-12-15)

D5 code: `_rgb_bilateral_symmetry_energy` and `ufr_tests.compute_bilateral_symmetry_energy` now pool the color channels, $\sum_c \mathrm{MSE}_c / (\sum_c \mathrm{Var}_c + \epsilon)$, so a constant channel no longer counts as perfectly symmetric. The selector audit also exports `raw_active_hidden_sym_energy`. The old channel-mean metric reproduced every stored value exactly before the pooled values replaced them.

| Output symmetry | Channel mean (old) | Pooled |
|---|---|---|
| Default basis, niche leaders / all elites | 1.035 / 1.037 | 1.047 / 1.025 |
| Picbreeder basis, niche leaders / all elites | 1.400 / 1.378 | 1.402 / 1.383 |
| Strongly symmetric leaders, default / Picbreeder | 22.9% / 5.4% | 25.7% / 5.4% |
| Mean change over the five bursts | -12% | +2% |
| Butterfly burst, before to after | 0.562 to 0.824 | 0.317 to 0.673 |

The Picbreeder-basis conclusion stands. In the default basis 5.5% of elites have a constant channel and the Picbreeder basis has almost none, but the pooled values barely move. The burst column changes through channel weighting, not constant channels (no burst image has one).

KoLeo in float64 from stored archive embeddings. Every float32 value first reproduced the stored one.

| Quantity | float32 (reported) | float64 |
|---|---|---|
| Phase 10, Control A / B / full | -2.845 / -0.576 / -0.622 | -3.051 / -0.593 / -0.639 |
| Phase 10, full vs B | 2/10, p = 0.010 | 2/10, p = 0.008 |
| Phase 10, spacing ratio without the score | 9.2x (CLIP 6.0x) | 11.2x (CLIP 8.9x) |
| Scaling 500 / 1,000 / 2,000, DINOv2 | -0.685 / -0.820 / -0.837 | -0.727 / -0.869 / -0.871 |
| Hero archive | -0.513 | -0.531 |
| Semantic, pure epistemic DINOv2 / fixed goal CLIP | -0.457 / -4.190 | -0.458 / -5.490 |
| Five-seed, RFF-BLR minus replay ensemble | +0.002, p = 0.94 | -0.007, 3/5, p = 0.75 |

Not recomputable from stored outputs:

- **Semantic table:** four KoLeo entries come from per-generation encodings that were not saved. They are marked in the paper.
- **Pixel surprisal:** the runs kept neither winner genomes nor DINOv2 embeddings (grids every 20 generations only), so its DINOv2 KoLeo needed a rerun. Done below.
- **Selector table:** its twin columns need the twins retrained. The 49 audits took about 36 hours on 8 threads, mostly dense and sparse twin training. Uniform-random genomes take about 2 hours each.

`tests/test_exaptation.py::test_load_niche_stepping_stone_from_phase10_checkpoint` fails independently of these changes: it looks for the *dragonfly* stone, which the recomputed 2,000-generation archive does not contain.

## TODO

- [ ] Retrain the selector-UFR dense twins so that the selector table's twin columns use all-unit counts and live-unit symmetry. Size: about 20 hours on 8 threads for dense twins only. Write to a new output folder, then update the Paper 1 selector table and remove its caption caveat. Not started: it needs a go-ahead when the machine can spare 20 hours.

## Pixel-surprisal rerun (2026-12-15)

The ten pixel-surprisal seeds were rerun with the campaign's command (`run_ablations.py --seed-preset dev5_plus_fresh5 --num-threads 8 --regimes baseline_a_pixel_surprisal`) into `outputs/paper1/ablations_10seed_pixel_rerun_f64`. Every value in `eval_summary.json`, `uniform_dinov2_archive.json` and `metrics.jsonl` matches the stored run, apart from KoLeo and three per-generation timing fields. Its DINOv2 KoLeo is -3.098 +- 0.276 in float64, against -2.841 +- 0.248 in float32; on the five registered seeds it is -3.184 +- 0.317, against -2.895. RFF-BLR's spacing lead over pixel surprisal is now 2.49 (12.0x, 10/10, p = 0.002), up from 2.24 (9.4x). The Paper 1 tables and text now use these values, and every KoLeo value in the paper is float64 except four entries of the semantic table.

The first attempt at this rerun showed that the exact-distance float64 KoLeo of #31 took about 10 s per call. KoLeo runs every generation, so one seed took 33 minutes. #34 replaced it with a float64 Gram computation that agrees with the exact distances to within 2e-13 on the stored archives, at about 20 ms per call.

## Remediation of the remaining verified findings (2026-12-15)

Every verified finding with a defect was fixed in code except the items listed at the end. The changes were tested with the Paper 1 suite (342 passed, `not slow`, the known *dragonfly* test deselected) and the LLM suite (358 passed). New regression tests are `tests/test_audit_round2_p1.py`, `llm_efe_picbreeder/tests/test_audit_round2_p2.py`, `test_p3_suite_b_audit_fixes.py` and `test_audit_p4_1_4_5.py`, plus additions to the Suite A and stage-2 test files.

**Paper 1 library.**
- **D3:** `UFR_METRIC_HIGHER_IS_BETTER` gives each selector metric its direction.
- **D4:** the float32 sensitivity is measured for every genome, perturbing biases as well as weights. Excluded genomes train no twins and are left out of the parity counts, and the docstring states that the test compares a maximum single-pixel change with an RMSE bar.
- **M1:** the sign-flip tie tolerance is `1e-12 * sum|d|`.
- **E1:** both runners forward `lambda_epi` and `use_eot`, sync all five scoring weights from the observer, and write them (and the fingerprint) to `summary.json`.
- **E2:** resuming with a checkpoint ranked differently from the runner's resolved `rank_by` raises.
- **E3:** a fresh start truncates `metrics.jsonl` and removes stale `gen_*.pt` checkpoints.
- **E6:** `insert(..., include_in_frontier=False)` keeps burst elites, which have only raw BALD, out of the z-scored frontier pool.
- **M4:** `EvolutionRunner` encodes several views when the shift penalty is on or when the observer consumes views (EoT, or the RND ensemble's view targets). The zero-penalty RFF-BLR lens arm stays single-view, so its reported result is reproducible.
- **E4:** the explorer formats null scores as a dash.
- **M2:** provenance hashes the uncommitted diff of tracked code, output trees excluded, and only when it is non-empty, so clean-checkout records keep their hashes.

**Paper 1 scripts and orchestrator.**
- **S1, S2:** the Colab notebook writes under `outputs/paper1` and stages the hero's own `gen_0149.pt` by name. It uses `sys.executable`, writes ablations inside the repository and copies them to Drive, and lists scipy among its dependencies.
- **S3:**
  - Each step records the commit it actually ran at, and each attempt records its commit.
  - The manifest names the earlier attempt that wrote any reused file, and the provenance check accepts such a file only when that attempt ran at the campaign commit.
  - The budget-matched exaptation step passes `--no-resume` on fresh attempts.
- **S4:** `state.json` is written only after every pre-flight refusal has passed.
- **S5:** `p1_rff_vs_exact_gp` refuses ten-seed presets.
- **S6:** burst critics are built lazily.
- **S7:** the ten-seed Phase 3 moments cache lives in its own folder.
- **S8:** the ten-seed weight-space step needs `p1_hero_run`.

**Paper 2.**
- **L1:** the shared-single-DAG branch passes `probed_indices=None`.
- **L2:** the frontier keeps ties (`<=`).
- **L3:** `pca_part` is true when the control's mean PCA energy is at most UFR's or p > 0.25, logged in the code as an amendment dated 2026-12-15 to a registered decision rule.
- **L4:** the SAE is copied before casting.
- **L5:** the new `concept_consistent_margin` gives one concept across views, applied in the Phase 2 adapter and the Phase 3B and 5B caches.
- **L8:** the cross-family p-value uses the NaN-safe shared helper. It gives identical values for finite input.
- **U1:** the Track 3 functional embedding uses input-tied random Fourier features averaged within each split, so the two views of an exact predictor agree (cosine 0.91 against 0.22 for noise on the synthetic set, where both were about 0). Candidates are now scored at the same feature point the posterior is updated at.
- **U2:** functional modularity uses all rows by default, or an evenly spaced subset.
- **P2-1:** the Wave C call passes `tau` and reads `phase5_validation`.
- **P2-5:** win thresholds are `required_wins(n)`, and verdict strings interpolate n.

**Paper 3 Suite A.**
- **P3-4:** reloaded `None` values become NaN, numeric keys are the union over seeds, non-finite points are dropped before plot limits are set, and summaries are written before the figure.
- **P3-7:** the frontier is the monotone lower envelope.
- **P3-10:** the last valid tokens are taken per row, and both analyzers see the same 64 on-topic and 64 off-topic rows.
- **P3-11:**
  - UFR lifts that are non-positive or below the sweep are undefined.
  - Above the sweep, the static KL at the top swept lift is a conservative bound, reported as such.
  - There is no (0,0) anchor.
- **P3-12:** `no_eot_v1` gets `off_dorm`, and each arm's paraphrase gap is measured over its own training split. The old evo0 gap is still reported.
- The protocol version is bumped, so old seed JSONs are not resumed.

**Paper 3 Suite B.**
- **P3-1:** Gemma-2 seeds come from the YAML, and the fingerprint hashes resolved hyperparameters.
- **P3-2:** Gemma-3 integrity and B1 base references use the FP32-head path. The Wave C caller still passes no `safe_eval` and keeps the old BF16 base.
- **P3-3:**
  - The Gemma-3 synthesis is built from `summary`; rendered against the registered summary, it gives max|Δ| 2.38e-07, 100% and 94.8%.
  - The Gemma-2 CI column reads "Paired-t 95% CI", and its run constants are read from the run.
- **P3-8:** dominance is joint per achieved point, unswept arms are trained-point comparisons, and `loreft_r1` is not a swept dominator.
- **P3-14:** validation and LR-grid scoring use the FP32-head guarded path, and the off-topic training forward is checked.
- **P3-15:** the T0 distillation data is 192 tokens per skill plus 512 seeded `off_dorm` tokens in both scripts.
- Script versions are bumped.

**Paper 4.**
- **P4-1:** the ten-seed seed lists match Paper 3's, and the checkpoint gate covers only seeds that need C1 (all seeds on `--dry-run`).
- **P4-4:** the diagnostic's parity check runs the full tail.
- **P4-5:** base continuation logits follow the active head precision when strict mode is entered or left.

**Not done:**
- **P3-5 and P3-6** are in the untracked `run_r2_verify_p3_p4.py`, which was left alone.
- **Manuscripts:** the Paper 3 manuscript still quotes the earlier campaign's figures that P3-3 identified.

## Protocol amendments adopted (2026-12-15)

Both were adopted at the user's request and are dated in the code.

**L8, held-out null split.**
- `split_null_reference_texts` splits the null reference texts with a fixed seed: half are held out, half are used for fitting.
- `CrossFamilyTransferAuditor.fit_probes` fits the DiffMean probes and their null mean and SD on the fit half. `audit_elites` scores elites (AUROC negatives and null z) against the held-out half. `null_split` records the counts.
- The Phase 3B, 5B and 6 callers, which fit an external whitener on the null texts, now fit it on the same fit half.
- `heldout_null_fraction=0` reproduces the earlier in-sample protocol.
- Effect, from the simulation in the L8 notes: AUROCs should fall by a few hundredths in every arm, and the Mad-Libs comparison is unaffected in expectation.

**P3-12, data-matched no-EoT arm.**
- Suite A gains the evolved arm `no_eot_pooled_v2`. It evolves on evo0 and evo1 with the same off-topic data as UFR, and scores candidates by the mean of the two split scores instead of the EoT aggregate, so it differs from UFR only in the operator.
- `no_eot_v1` remains the registered P3-H3 comparison. The pooled arm's paraphrase gap over its own training split, its standard-split gap and its test lift are reported beside it as `ufr_vs_noeot_pooled_*` diagnostics.
- The protocol version is now `2026-12-15-audit-v3`.
- Cost: one more evolved arm per seed.

Tests: LLM suite 360 passed.
