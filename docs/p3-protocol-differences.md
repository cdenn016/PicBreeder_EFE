# Paper 3 protocol differences between the Gemma-2 and Gemma-3 scripts, 2026-12-09

This table lists every behavioral difference found between the Gemma-2-2B and Gemma-3-1B variants of the Paper 3 Suite A and Suite B scripts. It answers audit G12 and peer-review M9: the two models do not run the same protocol, so the Gemma-2 results are not a replication of the Gemma-3 results as the scripts stand. Nothing here unifies the scripts or chooses between options; the rows marked (iii) are decisions for the author.

All line numbers refer to commit `ae5e9ab` (read them with `git show ae5e9ab:<path>`). The stage 2 control wiring added after that commit shifts lines in the working tree. Abbreviations: `A2` = `llm_efe_picbreeder/scripts/run_p3_suite_a_gemma2.py`, `A3` = `run_p3_suite_a_gemma3.py`, `B2` = `run_p3_suite_b_gemma2.py`, `B3` = `run_p3_suite_b_gemma3.py`, `Y2` and `Y3` the YAMLs `configs/p3_gemma2_2b_full.yaml` and `configs/p3_gemma3_1b_full.yaml`.

Classification: (i) model-specific and justified by the model or SAE; (ii) accidental divergence with an obvious shared choice; (iii) research choice that needs the author's decision.

## Suite A

### Configuration, step counts and learning rates actually used

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| A1 | Hook and tail geometry | L20, deeper L24, `final_logit_softcapping` 30, Matryoshka 32k SAE with `apply_b_dec=True` (A2:3741-3748, 3860-3866) | L17, deeper L22, Gemma Scope 2 16k, `apply_b_dec=False`, read from the Phase 0 artifact (A3:3422-3430) | (i) | A2 hardcodes the model geometry; A3 reads it from the artifact. The A2 literals agree with Y2 and the Phase 0 YAML. |
| A2 | Thread count | literal 6 for the model and the cross-family audit (A2:3748, 3838) | `--num-threads` or YAML `experiment.num_threads` (A3:3318-3319) | (ii) | Read YAML in both; no effect on results except nondeterminism. |
| A3 | Outer generations | `--outer-gens` > YAML `suite_a.outer_gens` or `num_generations` > 16 (A2:3629); Y2 has `num_generations: 50`, so a run with no flag now uses 50 | `--outer-gens` > YAML `suite_a.outer_gens` > 14 (A3:3323-3326, 201); Y3 `num_generations: 60` is never read | (iii) | Options: (a) both 16 or both 14 via explicit YAML `outer_gens` (matches the README runs); (b) both read `num_generations` (50 and 60, a 3-4x budget increase); (c) per-model budgets with a stated reason. With (b) Gemma-2 inherits a budget it was never run at. |
| A4 | Inner generations and inner population | `inner_gens` 12, `inner_pop` 44; YAML `pop_size` (20) deliberately not mapped (A2:3630-3631, 3625-3627) | `inner_gens` 16; `pop_size` mapped to YAML `suite_a.pop_size`, so Y3's `24` replaces the historical 44 (A3:3323-3326, 199-206) | (iii) | Gemma-3 runs from current HEAD use population 24, not the 44 of the reported runs. Options: (a) one inner population (44) and one inner generation count for both; (b) map `pop_size` to inner population in both and set it explicitly; (c) per-model values with a reason. |
| A5 | Live evaluations per outer generation | `m_live` 6 (A2:3632) | `m_live` 6 (A3:202) | none | Same. |
| A6 | Baseline training steps | one `--baseline-steps` for every trained baseline: YAML `suite_a.baseline_train_steps` (Y2 100) > 45 (A2:3633). Runs from HEAD with no flag use 100, the README used 45 | separate `dense_steps` 40, `loreft_steps` 32, `soft_prompt_steps` 30 (A3:203-205); Y3 `baseline_train_steps: 120` is never read | (iii) | Options: (a) one shared step count per arm family across models, written in the YAML; (b) step counts chosen by the validation early stopper (stage 2 flag `--val-early-stop-all`) with one shared budget; (c) per-model counts with a stated reason. Peer review M4 notes the Suite A steps and learning rates are not stated in the manuscript. |
| A7 | Radial cap rho | `--rho-cap` > YAML `graft.rho` > 0.10 (A2:3634); Y2 `graft.rho: 0.15`, so a run with no flag now uses 0.15 while the README runs passed `--rho-cap 0.10` | `clamp(1.5 rho_cal, 0.038, rho_cap_max)` with `rho_cap_max` taken from `graft.rho` 0.15 (A3:3363-3364, 231-247); about 0.0382 | (iii) | Options: (a) the A3 formula in both (scales with each SAE's calibrated norm, which is a model-specific justification); (b) one fixed rho; (c) the matched-lift sweep (stage 2 `--pareto-sweep`) and report curves, not one rho. |
| A8 | Steering gain `gamma_tilde` | literal 0.11 (A2:2322) | `rho_cal` of the atom bank (A3:3439, 3463) | (iii) | A2's comment calibrates 0.11 against rho 0.10. Options: (a) `gamma_tilde = rho_cal` in both; (b) fixed per-model literals with the calibration written down. |
| A9 | Observer and pragmatic weights | literals in `evolve_suite_a_neat_arm`: `lambda_kl` 60, `lambda_conn` 0.002, `s_lift` 0.06, `min_floor_weight` 0.20, `lambda_epi` 0.25 to 0.04 (A2:881-889) | YAML `observer` block over fallbacks (A3:212-247, 994, 1041-1060); Y3 gives `lambda_kl` 2.0, `lambda_conn` 0.0015, `s_lift` 2.0, `min_floor_weight` 0.18 where the fallbacks that the reported runs used are 20.0, 0.00028, 0.15, 0.12; `lambda_epi` 0.35 to 0.05 (A3:996-997) | (iii) | Gemma-3 runs from HEAD use the YAML values, which differ from the reported run by 10x in `lambda_kl` and 13x in `s_lift`. Options: (a) one observer block read by both scripts; (b) put the historical values into Y3 to reproduce the reported runs; (c) per-model blocks with a reason. |
| A10 | Suite A dataset seed | `build_suite_a_dataset(seed=42)` for every run seed (A2:3691) | same (A3:3372) | none | Same; stage 2 adds `--dataset-seed-follows-run-seed` to both (default off). See the note at the end. |

### Evolution

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| A11 | Inner search | first-order Taylor surrogate scored through a precomputed atom Jacobian on 64 evo prompts, then `m_live` live verifications (A2:747-858, 1015-1070) | live-tail causal sensitivities on full `evo0`/`evo1` (A3:484-519, 797-965) | (iii) | Two different search algorithms. Options: (a) adopt one (the A3 live-sensitivity path is closer to the stated method); (b) keep both and state that the evolution algorithm differs; (c) run both algorithms on both models as an ablation. |
| A12 | NEAT operators | elitism 2, weight rate/power 0.45/0.55, bias 0.35/0.35, add conn 0.35, add node 0.18, max nodes/conns 40/80 (A2:902-916) | elitism 3, 0.30/0.35, 0.25/0.25, add conn 0.26, add node 0.16, max 48/96, speciation, fine polish of 35% of offspring (A3:1008-1022, 1081-1094) | (iii) | Part of the same choice as A11. |
| A13 | Initial genomes | 4 hidden nodes, 2 edges each, weight std 0.80, bias std 0.20, hidden bias shifted by -0.20 (A2:925-940) | 6 hidden nodes, 4 edges each, weight std 0.70, bias std 0.12 (A3:1026-1037) | (iii) | Same choice as A11. |
| A14 | Skill recruitment | starts with the top-2 atoms by causal lift, adds one per outer generation in fixed index order up to generation 6 (A2:964-990) | starts with the top-1 skill by sensitivity, adds one per outer generation in seed-rotated order (A3:1064-1108) | (iii) | Stepping-stone schedule. Options: (a) one schedule; (b) state both. |
| A15 | Dormancy weighting during evolution | constant margin and tail weights 0.55 and 0.45, breach weight 0.65, hinge margin 0.08 (A2:882-884, 700-703) | annealed `0.15 + 0.85 progress^1.4`, hinge margin 0.09 (A3:1100-1101, 738) | (iii) | Same choice as A11. |
| A16 | No-EoT ablation arm | absent | `no_eot_v1` arm (A3:153, 3483) feeds the H3 `cuts_para_gap_2x_vs_noeot` check | (iii) | Options: (a) add `no_eot_v1` to Gemma-2; (b) drop the H3 check on Gemma-3. H3 is not comparable across models until resolved. |

### Baseline training recipes

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| A17 | Static CAA directions | mean-pooled content residuals per prompt, `rho = rho_cal` (A2:2420-2445) | last four content-token residuals, `rho = gamma_tilde = rho_cal` (A3:1418-1435) | (ii) | Same estimator family, different pooling. Shared choice: one pooling (A2 already switched CAST to last-4 tokens "matching Gemma-3 granularity", A2:2426). |
| A18 | CAST rho and gain | `rho_cap`, gain `2 gamma_tilde` with gamma 0.11 (A2:2449-2458) | `rho_cap`, gain `2 rho_cal` (A3:1449-1458) | follows A7, A8 | |
| A19 | Dense MLP recipe | Adam lr 0.025 with cosine decay to 0.1x, batch 16, cold-start STE 0.30, last layer x4, dormancy margin 0.10, tail threshold 0.11, `lambda_dorm` 0.25 with tail weight 0.35 (A2:1331-1400) | Adam lr 0.02 constant, batch 32, STE 0.25, last layer x3, margin 0.08, tail threshold 0.10, dormancy weight 1.0 with tail weight 0.5 (A3:1462-1503) | (iii) | Every hyperparameter differs. Options: (a) one recipe; (b) one recipe plus validation early stopping; (c) per-model recipes tuned on `val` with the tuning protocol stated. |
| A20 | LoReFT recipe | Adam lr 3e-3 for both ranks with cosine decay, batch 16, off-topic batch 8, steps `baseline_steps` (A2:1403-1469) | Adam lr 5e-4 (r1) and 3e-4 (r4), constant, batch 32, off-topic batch 16, 32 steps (A3:1506-1533) | (iii) | A 6-10x learning-rate difference. Options as A19. |
| A21 | Soft-prompt control (P3-H1 control) | lr 0.08, init scale 0.10, steps `baseline_steps`, clip 5.0, batch 16 (A2:1471-1547) | lr 0.15, init scale 0.5, 30 steps, clip 2.0, batch 32 (A3:1535-1556) | (iii) | A2 documents the difference as intentional (A2:1471-1475); peer review M7 traces the Gemma-2 "GO" to this control diverging. Options: (a) one recipe tuned on `val` for both; (b) per-model recipes chosen by the same validation procedure; (c) the current pair, disclosed in the manuscript. |
| A22 | Learning-rate schedule | cosine decay for dense and LoReFT, none for soft prompt | none for any arm | (ii) or (iii) | Goes with A19-A21. |
| A23 | Non-finite training steps | `_skip_nonfinite_step` on loss and gradient norm, counted per arm (A2:1311-1328, 2504-2513) | no check in `build_and_train_baselines` (A3:1480-1555) | (ii) | Shared choice: count and skip in both (the A2 behavior). |
| A24 | Spherical lock STE | library default `leaky_ste_eps` (A2:2489-2497) | explicit `leaky_ste_eps=0.0` (A3:1561-1570) | (ii) | Shared choice: explicit 0.0 at evaluation. |

### Evaluation and hypothesis scoring

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| A25 | Fluency-conditioned lift (the P3-H1 statistic) | raw lift if `p_nat <= 1e-9` and on-topic PPL ratio `<= 1.15`; otherwise `lift exp(-5 max(0, ppl-1.15) - 2 p_nat)` for positive lift and raw lift for non-positive lift (A2:1709-1722) | `lift / (1 + p_nat + 100 KL_wiki)` always; a separate gated lift is zero unless four fluency conditions hold (A3:1939-1947) | (iii) | The H1 statistic itself differs, so the H1 ratios are not comparable across models. Options: (a) the A2 multiplicative penalty; (b) the A3 divisive penalty with the off-topic KL term; (c) the gated lift in both. |
| A26 | Soft-prompt "diverged" flag | non-finite values or `p_nat > 1e-9` on any seed (A2:2992-2994) | non-finite values only (A3:2612) | (ii) | Shared choice: the A2 definition, which also catches a control that failed its own fluency check. |
| A27 | UFR fluency precondition | `max` over seeds of `p_nat <= 1e-9` and `max` PPL ratio `<= 1.15` (A2:2980) | seed-mean `p_nat <= 1e-6` and mean PPL ratio `<= 1.15` (A3:2621) | (ii) | Shared choice: the stricter all-seed (`max`) version. Control PPL also uses `max` in A2 and the mean in A3 (A2:2991, A3:2611). |
| A28 | H1 cross-family check | every auditor must have positive lift over base and one-sided p `<= 0.10` on the primary statistic `on_full` (A2:2752-2771, 2999-3022) | Pythia and GPT-2 one-sided p of `target_z > 0` `<= 0.10` (A3:2623) | (iii) | Different statistics. Options: (a) lift over base with p on one named statistic (A2); (b) the A3 z-test; (c) both reported, one named as the criterion. |
| A29 | H1 PARTIAL branch | `(not control_valid or near_wins) and (control_valid or cross_family_ok)` (A2:2815) | `(control_valid and near_wins) or (not control_valid and ufr_positive)` (A3:2552) | (ii) | The shared docstring says the rule is symmetric; the two bodies differ. Shared choice: one function in the library; which branch is a decision only insofar as A28 is. |
| A30 | H2 rules | GO also requires UFR lift `> 0`; kill if 2 or more seeds have KL ratio vs static SAE `< 5`, or `|dPPL| > 3%`, or lift `<= 0`; CAST Pareto rule with an A-Comp clause and tolerances 1e-6, 1e-4 (A2:3039-3071) | no lift requirement; PARTIAL if ratio of means `>= 5` with 4/5 wins and `|dPPL| <= 3%`; different Pareto rule; anti-steering check reported (A3:2632-2710) | (iii) | Options: (a) the A2 rule (requires a positive effect, which addresses peer-review M1); (b) the A3 rule; (c) a new rule at matched lift using the stage 2 Pareto helper. |
| A31 | H3 rules | GO needs Loewner, null separation `>= 10`, `q_reach >= 0.45` with 4/5 wins, `q_func` 4/5 wins, port `<= 1e-5`; kill on separation `< 5` or port failure (A2:3073-3087) | adds `cuts_para_gap_2x_vs_noeot`, separation `> 10`, lag-10 reported; PARTIAL on Loewner + separation + q_reach wins (A3:2712-2770) | (iii) | Depends on A16. |
| A32 | Paired statistics | `paired_seed_stats` from `diagnostics/ufr_suite.py` (sign-flip plus paired t interval), keys `a_wins` (A2:2935-2966) | local `paired_comparison` (sign-flip plus paired t), keys `wins`, `raw_float_ratio` (A3:2456-2503) | (ii) | Same tests, different code and schema. Shared choice: `efe_picbreeder.stats.paired_comparison` in both. |
| A33 | Evaluation sequence lengths | evo 36, test std+para in one pack at 48, integrity 48 with 6 target tokens (A2:3714-3726) | evo 40, test std and para separately at 44, comp 48, integrity 56 (A3:3448-3462) | (ii) | Shared choice: one set of lengths, checked against the longest prompt so nothing is truncated. |
| A34 | Off-topic PPL pad handling (audit G9) | fixed, `attention_mask` passed (A2:435-466, 1809, 1840) | fixed (A3:2004-2031, 1822, 1833) | none | Same after remediation. |
| A35 | Summary schema | `summary.json` has `meta`, `aggregate.arms`, `aggregate.verdicts[P3-Hk].status`; metric keys `a_off_wikitext_kl`, `a_test_fluency_cond_lift` (A2:3891-3896) | flat `arm_aggregates`, `hypotheses[P3-Hk].verdict`; keys `a_off_wiki_kl`, `fluency_conditioned_lift` (A3:3736-3768) | (ii) | Shared choice: one schema so tables and Paper 4 can read both. |
| A36 | Resume | fingerprint over config, commit, hparams, script version; no override flags (A2:3578-3589, 3694-3712) | fingerprint over hparams and runtime blocks, checked on the JSON and the checkpoint, with `--resume-force` and `--resume-allow-commit-mismatch` (A3:3381-3417) | (ii) | Shared choice: the A3 behavior (checks both files). |
| A37 | Generation-audit prompts | one fixed set of 8 on-topic (first test item per skill) and 8 off-topic prompts shared by all seeds (A2:1921-1939) | prompts rotated by seed slot through the test pools (A3:2153-2175) | (iii) | Options: (a) fixed prompts (paired across seeds, fewer distinct prompts); (b) seed-rotated prompts (more prompts, confounds seed with prompt). |
| A38 | Top-1 in Suite A | `a_test_top1_acc` recorded (A2:1882) | not recorded at `ae5e9ab` | (ii) | Stage 2 adds `a_test_top1_acc` to A3 for the above-base table. |

## Suite B

### Configuration, step counts and learning rates actually used

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| B1 | B1 steps | `--b1-steps` > Y2 `suite_b1.steps` 40 > 40 (B2:4557-4558) | `--b1-steps` > Y3 60 > 60 (B3:3796-3804, 199) | (iii) | Peer review M9. Options: (a) one step count; (b) validation-selected steps with one budget; (c) per-model counts justified by the different T0 starting point. |
| B2 | B2 steps per task | Y2 40 > 40 (B2:4559-4560) | Y3 50 > 50 (B3:3796-3804, 201) | (iii) | Same options as B1. |
| B3 | Batch sizes | function defaults 8, but `--batch-size` and `--b1-batch-size` resolve to YAML 16 (B2:1729, 1883, 1985, 2299, 2644, 4531-4532, 4563-4564); off-topic batch YAML `off_batch_size` > 4 (B2:4529-4530) | literal 16 and off-topic 4 in every call (B3:1839, 2061-2062, 2307, 2325-2326, 2346-2347) | (ii) | Equal in practice from HEAD (16 and 4). Audit G5 notes the reverify run used off-topic batch 8 on Gemma-2. Shared choice: YAML-driven in both. |
| B4 | LoReFT learning rates | one `lr_loreft` (Y2 0.002) (B2:2839) | `lr_loreft_r1` and `lr_loreft_r4` both set to `args.lr_loreft` 0.002 in `main` (B3:4071-4072); function defaults 5e-4 and 3e-4 are dead | (ii) | Equal in practice. The Suite A T0 checkpoints were trained at very different rates (A20). |
| B5 | LoRA rank and alpha | YAML or `--lora-rank`/`--lora-alpha` (B2:4545-4548) | literal rank 4, alpha 8 (B3:2235-2255) | (ii) | Equal in practice. Shared choice: YAML-driven. |
| B6 | Thread count, `n_whitening_ref` | `build_suite_a_dataset(seed=42, n_whitening_ref=256)` (B2:4666) | `build_suite_a_dataset(seed=42)` (B3:3840) | none | 256 is the library default. |

### Training loops

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| B7 | Dormancy margin | per channel `clamp(max_off_0 + 0.01, min=tau_margin)`, so the dormancy loss and its gradient are zero at initialization (B2:1759-1766, 1820-1824) | fixed `tau_margin` 0.10 through `compute_dormancy_hinge` (B3:1478-1479) | (iii) | Audit G12. The per-channel margin can exceed `tau_gate` 0.15. Options: (a) fixed margin in both; (b) per-channel zero-bias margin in both (the Theorem 4 construction in the B2 comment); (c) report both as an ablation. |
| B8 | Cold-start STE | selective: leaky STE with `eps` 0.05 only on primary-skill channels dormant on the training pack, detected once per task (B2:1069-1124, 1758, 1795-1803) | global leaky STE with `eps` 0.05 on every channel during training (B3:1452-1464) | (iii) | Options: (a) selective in both; (b) global in both; (c) ablation. Affects the Adam/SGD awakening measurements behind P3-H4. |
| B9 | Gradient clip schedule (span arms) | clip 2.0 passed, skipped on steps 0 and 1 only when awakening is tracked (B2:1834-1836, 2390, 2830) | clip 2.0 skipped on steps 0 and 1 always (B3:1488-1490) | (ii) | Shared choice: skip clipping on steps 0 and 1 only when measuring awakening (the stated purpose). |
| B10 | Optimizer state across tasks | new optimizer inside every `train_*_task` call (B2:1789-1794) | optimizer rebuilt at each task boundary (B3:2294-2299, 2316, 2334) | none | Same behavior. |
| B11 | Non-finite training steps | logits checked for non-finite values and for exceeding the softcap plus 0.5; loss checked; skips counted with reasons; gradient norm not checked (B2:1620-1641, 1806-1818) | loss and clipped gradient norm checked; skips counted (B3:1480-1494) | (ii) and (i) | The softcap check is model-specific (Gemma-2 has a logit softcap). Shared choice: loss, gradient norm and (where defined) softcap in both. |
| B12 | CE bookkeeping | CE on a fixed 16-prompt probe before and after training (B2:1768-1779, 1857-1863) | CE of the first and last training minibatch (B3:1496-1502) | (ii) | Diagnostic only. Shared choice: the fixed probe. |
| B13 | Validation early stopping (`--use-val-early-stop`, default off) | `ValEarlyStopper`: evaluate every 5 updates, stop after 3 non-improving evaluations, restore best; LoReFT, LoRA, O-LoRA only (B2:1643-1716, 215-216) | evaluate every `--val-every` (5), no patience, train the full budget, restore best; LoReFT, LoRA, O-LoRA only (B3:1577-1667, 2139-2151) | (ii) | Shared choice: one stopper. Stage 2 adds the library `ValidationEarlyStopper` for every trained arm under one flag; the old per-script flags are unchanged. |

### Evaluation, guard and audits

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| B14 | Eval guard thresholds | row max lift 1.5, row KL 0.35 (0.12 under forced consensus), outer re-measure if pair forget KL `> 0.05`, mean lift `> 1.0`, wiki KL `> 0.035`, wiki PPL outside 0.85-1.15, softcap slack 0.25 (B2:201-212, 678-723) | mean or max lift `> 1.5`, KL mean `> 0.5` or max `> 1.5` (B3:342-369) | (iii) | Audit G7. One threshold set per script, but the sets differ. Options: (a) one set for both; (b) forced two-pass consensus on every call (removes outcome-conditional measurement entirely, at about 2x eval cost). |
| B15 | Guard with the FP32 head | FP32 head runs as the first pass, then the same retry and FP32-consensus fallback (B2:726-828) | FP32 head is the only pass; anomalies are logged and accepted (B3:520-532) | (ii) | Shared choice: the B3 behavior, since the FP32 head removes the BF16 glitch the guard exists for. |
| B16 | B1 FP32 head | follows `--eval-fp32-lm-head` (default on) for B1 and B2 (B2:4499-4507) | B2 on by default, B1 only with `--b1-eval-fp32-lm-head` (B3:3770-3772) | (ii) | Shared choice: FP32 head in both suites (audit G10). |
| B17 | Orthogonal leak in tables | headline `sae_span_orth_leak` is the FP32 design recomputation, realized BF16 is a second column (B2:1346-1349, 3160-3161) | headline `subspace_orth_leak_rel` is the realized BF16 value, design FP32 is a second column (B3:1371-1378, 2567-2570) | (ii) | Audit G8. Shared choice: realized BF16 as the headline. |
| B18 | Intruder-dimension coverage | first and last adapted tail layers at intermediate steps, all layers at T0 and T6 (B2:1591-1613, 2985) | every adapted layer at every step (B3:1356-1376, 2419) | (ii) | Equal at T6, which feeds the tables. Shared choice: all layers. |
| B19 | Suite A checkpoint version check | hash of the checkpoint in the run fingerprint, no version gate (B2:390-410) | refuses checkpoints with `suite_a_ckpt_version < 2` unless `--allow-legacy-suite-a-ckpt` (B3:258-272) | (ii) | Shared choice: the B3 gate. A2 does not write `suite_a_ckpt_version`; check before adopting. |
| B20 | Resume and stages | `--stage {all,b1,b2,finalize,aggregate}`, `--finalize`, `--reaggregate-only`, `--repair-arms` (B2:4455-4476) | `--stage {all,b1,b2,aggregate}`, `--resume-force`, `--resume-allow-commit-mismatch` (B3:3749-3758) | (ii) | Tooling only. |

### Hypothesis scoring and summary schema

| # | Topic | Gemma-2 | Gemma-3 | Class | Notes |
|---|---|---|---|---|---|
| B21 | P3-H4 ratios | per-seed forget-KL ratios, counted against `win_bar = n-1` (B2:3648-3694) | ratio of seed means plus a wins count (B3:3041-3080) | (iii) | Options: (a) per-seed ratios; (b) ratio of means with wins; (c) paired test on log ratios. |
| B22 | P3-H4 kill and PARTIAL rules | kill on dense-UFR ratio `< 2` in too many seeds, random mask not beaten, Adam/SGD mean ratio `< 1.5`, incompatible/compatible mean ratio `< 2` (B2:3676-3694) | PARTIAL requires the 2x and 1.5x floors with wins and the random-mask win; no incompatible-regime floor (B3:3063-3080) | (iii) | |
| B23 | P3-H5 arm | Adam arm only (B2:3696-3768) | the better of Adam and SGD after scoring both (B3:3183-3186) | (iii) | Audit G13 and peer review M8 flag the post hoc choice. Options: (a) Adam only, pre-specified; (b) both reported, each with its own verdict, no maximum; (c) Holm-corrected joint test. |
| B24 | P3-H5 thresholds | top-1 ratio `>= 0.90` against LoReFT and O-LoRA; integrity drop `>= -0.02`; wiki PPL `max <= 1.05` for GO and mean `> 1.10` to kill; ME-PPL collapse on on-topic text only; must beat dense MLP 1216 on BWT and wiki KL; dominance kill (B2:3702-3768) | same top-1 ratios; integrity drop `>= -1e-6`; mean of max PPL `<= 1.05`, max `<= 1.10`; ME-PPL on and off topic and collapse rate 0; dense MLP on BWT only; LoRA wiki KL not required in PARTIAL (B3:3088-3176) | (iii) | Options: (a) the B2 rule; (b) the B3 rule; (c) a new rule at matched lift with the no-adapter row (peer review M1). |
| B25 | BWT and forgetting definitions | `final_bwt_top1_incl_t0`, `final_cum_forgetting_kl_incl_t0` from `compute_bwt_and_forgetting` (B2:3140-3150) | `final_bwt_top1_t0_t5`, `final_forget_kl_t0_t5` from the same function (B3:2543-2547) | (ii) | Same quantity, different key names. Shared choice: one name. |
| B26 | Paired statistics | `rich_paired_stats` wrapping `paired_seed_stats` (B2:499-520) | local `paired_comparison` with `efe_picbreeder.stats.paired_t_interval` (B3:2832-2878) | (ii) | Shared choice: `efe_picbreeder.stats.paired_comparison`. |
| B27 | Summary schema | `aggregate.b2.arms[arm][metric]`, `verdicts[...]["status"]`, `current_top1_above_base_floor` (B2:3866, 3168) | `b2_agg.arms[arm][metric]`, `hypotheses[...]["verdict"]`, `top1_above_base_floor_t1_t6` (B3:2528, 4199) | (ii) | Shared choice: one schema. |
| B28 | Base floor | top-1 floor computed, lift floor set to 0 by definition (B2:3128-3168) | top-1 and lift floor both evaluated on the base model (B3:2099-2136) | (ii) | Stage 2 adds a full no-adapter arm to both, which replaces these partial floors for reporting. |

## Decisions for the author (category iii)

Each item lists the options and what follows from each. The scripts run as they do now until a decision is made.

1. Suite A evolution budget (A3, A4): one outer-generation count and one inner population for both models, read from the YAML, or the YAML `num_generations` and `pop_size` values (50/60 and 20/24), or per-model budgets with a reason. As committed, a Gemma-2 run with no flags uses 50 outer generations and a Gemma-3 run uses inner population 24, neither of which matches the reported runs.
2. Suite A evolution algorithm (A11-A15): the Taylor-surrogate search of A2 or the live-sensitivity search of A3, with their NEAT operators, initial genomes, recruitment and dormancy schedules. Keeping both means the models are compared under different optimizers.
3. Observer weights (A9): one observer block, the historical fallbacks, or the current Y3 values; Y3 now differs from the reported Gemma-3 run by up to 13x.
4. Radial cap and steering gain (A7, A8): the calibrated A3 formula in both, one fixed rho, or the matched-lift sweep in place of a single rho.
5. Suite A baseline recipes (A6, A19-A22): one recipe per arm family, validation-selected step counts with one budget, or per-model recipes chosen by one stated tuning procedure. Learning rates currently differ by up to 10x.
6. Soft-prompt control recipe (A21): one recipe tuned on `val`, per-model recipes selected by the same procedure, or the current pair disclosed.
7. P3-H1 statistic and rule (A25, A28): the multiplicative or the divisive fluency penalty, or the gated lift; and the cross-family test statistic.
8. P3-H2 and P3-H3 rules (A30, A31, A16): whether H2 requires a positive lift, and whether H3 includes the no-EoT paraphrase-gap check (which needs a `no_eot_v1` arm on Gemma-2).
9. Suite B step counts (B1, B2): one B1 and one B2 budget, validation-selected steps, or per-model budgets with a reason.
10. Dormancy margin and cold-start STE in Suite B (B7, B8): per-channel or fixed margin; selective or global STE; or both as an ablation.
11. Eval guard (B14): one threshold set, or forced two-pass consensus on every call.
12. P3-H4 and P3-H5 scoring (B21-B24): per-seed ratios or ratios of means; Adam-only H5, both optimizers reported separately, or a corrected joint test; and the H5 thresholds.

## Note on the dataset seed

`build_suite_a_dataset(seed)` uses the seed only to draw and shuffle the WikiText-2 pools (`benchmark_suites.py:779-845`): whitening references, off-topic calibration, evolution, dormancy, validation and test texts. Skill prompts and continuations, and the Suite B1 and B2 task items, do not depend on it (checked in `tests/test_stage2_p3_controls.py`). With the stage 2 flag `--dataset-seed-follows-run-seed`, the four scripts therefore re-cache only the off-topic splits per seed. The Phase 0 artifact (whitening, atom bank, probes) stays the seed-42 one; it was fit on texts from the WikiText-2 train pool, while every WikiText off-topic test split is drawn from the validation and test pool (the unrelated-prompt split is a fixed list), so a test text cannot coincide with a Phase 0 fitting text under any seed. Off-topic training texts for seed `s` may coincide with Phase 0 fitting texts, as they already do at seed 42. In Suite B (Gemma-2), the random-mask distillation inputs still use the seed-42 dormancy texts.

## Stage 2 controls (wired identically into all four scripts, default off unless noted)

The no-adapter row (`no_adapter`, `grafting/stage2_controls.py:FrozenBaseAdapter`) is always evaluated and appears in every Suite A table, the Suite B2 tables, and as a `no_adapter` record in Suite B1; summaries add `top1_above_base` and `lift_above_base` blocks computed with `efe_picbreeder.stats.lift_over_base`. Flags: `--val-early-stop-all` with `--val-stop-every` (5) and `--val-stop-patience` (3; 0 trains the full budget and keeps the best step); `--pareto-sweep` with `--pareto-rho-mults`, `--pareto-step-mults`, `--pareto-lr-mults` (and `--pareto-baseline-arms` in Suite B); `--dataset-seed-follows-run-seed`. The near-duplicate leakage audit is written into the zero-leakage report under `beyond_hashes` on every run. None of these changes the protocol differences above.

## Settings that choose between the stored and a corrected behavior

For the keys of the first table, a config that does not name a key gets the behavior of the stored runs, whose run fingerprints do not change. The rerun configs `p3_gemma2_2b_suite_b_v6.yaml` and `p3_gemma3_1b_suite_b_v5.yaml` name the first three.

| Key | Script | Without the key | With the key |
|---|---|---|---|
| `suite_b2.val_fp32_head: true` | Gemma-3 Suite B | validation scores of the trained baselines from the BF16 output head | validation scores through the evaluation path of the test scores (float32 final norm and output head), against logits of the unedited model that are computed once per seed before any adapter is attached. The Gemma-2 script validates in this way without a key since version v4 |
| `suite_b2.static_applied_vector: true` | Gemma-2 Suite B | after T0, WikiText KL and perplexity ratio of `static_caa` are means over all 8 + t vectors, and Integrity-32 is measured with the vector of S1 | both are measured with the one vector that is applied, as in the Gemma-3 script. The key needs `static_caa` among the arms that are run: a stored arm keeps the scores it was given |
| `suite_b2.external_ppl_bos: true` | Gemma-2 Suite B | no start token before the text in the external perplexities | a start token before the text, as in the Gemma-3 script. The perplexities are computed from the stored generations when a run is summarized, so that every arm of a table is scored in the same way, also one taken over from another run |
| `suite_b2.cast_gain_from_checkpoint: true` | Gemma-2 Suite B | `conditional_cast` steers with the gain of the graft (0.065), half of the gain that Suite A calibrated and stored for this arm (0.13) and that the Gemma-3 script uses | the gain, cap and gate of the Suite A checkpoint, for the T0 bank and every added task. The key needs `conditional_cast` among the arms that are run |
| `suite_b2.static_t0_mean_vector: true` | Gemma-2 Suite B | at T0 `static_caa` gives each prompt the vector of its own skill, while from T1 on all prompts get the newest vector | at T0 all prompts get the mean of the eight skill vectors, as in the Gemma-3 script. The key needs `static_caa` among the arms that are run |
| `experiment.exact_model: true` | Suites A and B, both models | the language model runs with SDPA attention, which leaves out the soft cap of 50 that Gemma-2 places on its attention logits, and the frequencies of the rotary position encoding are rounded to BF16 with the weights of a BF16 model | eager attention on a model that has the cap, and float32 frequencies, i.e. the released model. Arms of a run without the key cannot be kept beside arms of a run with it, and Suite B stops if a Suite A checkpoint was made with the other setting, because grafts, gates and gains were fitted to the model that Suite A loaded. Phase 0 has no such key: whitening, atoms and `rho_cal` always come from the loader of the stored runs, and the reports of a run with the key say so |
| `suite_a.gen_max_prompt_length` (default 64) | Suite A, both models | the generation audit continues a prompt from its first 64 tokens, start token included, and scores the whole prompt with the completion. One of the 16 prompts is longer by three tokens; the run prints a line about it | a larger value leaves the prompt whole |
| `suite_a.count_output_nodes_as_hidden: false` | Suite A, both models | the functional modularity of the evolved graph counts output nodes in a hidden layer of the layered form as hidden units | only hidden nodes are counted |
| `suite_a.steering_fit_tokens: content` | Suite A, both models | the static CAA vectors and the CAST conditions are fitted to the last four tokens of the evolution prompts, i.e. to the reference continuation | they are fitted to every content token, on which the arms act, as the task vectors of Suite B2 are |

The four settings of the second table work the other way: a config that does not name them gets the corrected value. The registered configs `p3_gemma*_full.yaml` therefore name the values of the stored runs. The ten-seed configs, for which no run exists, name the corrected values: with `suite_b1.curve_every: 0` no curves are logged, and P3-H4 gets no verdict. The one exception among the registered configs is `suite_b1.eval_dtype` of the Gemma-2 config, which has named float32 since the rerun of Suite B1 in that dtype; its registered value was `bfloat16`. The stored Suite B files were made by script version v3 and match the fingerprint of no config of the present scripts, whatever these keys say. Both reports print the four values beside the registered ones. They read them from the seed files, not from the config of the call that writes the report; a file without a value was written before the setting existed and ran at the registered one.

| Key | Without the key (corrected) | Stored runs |
|---|---|---|
| `suite_b1.eval_dtype` | `float32` | `bfloat16` |
| `suite_b1.curve_every` | `1`: forgetting KL and target CE drop are logged at every step, and P3-H4 is scored at equal drops | `0`: end of training only |
| `suite_b1.random_sparse_match` | `trainable`: the rewired control has as many live parameters as the evolved graph | `edges`: as many edges |
| `suite_b2.t0_lora_selection` | `val`: step and learning rate of the LoRA start on T0 are selected on the validation split of Suite A | `fixed_budget`: 120 steps |

Three keys name folders and do not change what is computed: `experiment.suite_a_output_dir`, `experiment.suite_b_output_dir` and `experiment.suite_a_checkpoints_dir`, the folder from which Suite B starts. The ten-seed configs set all three, so that a ten-seed run writes to and reads from folders of its own.

Three changes have no key. The curves of Suite B1 (`suite_b1.curve_every`, absent from the stored runs) take the target CE drop from the held-out target prompts, in the same evaluation as the forgetting KL. The small initial scale of the rewired control (`suite_b1.random_sparse_match: trainable`, which the stored runs did not use either) applies to every evolved output. WikiText that cannot be read stops a run; synthetic passages are used only with `use_wikitext=False`.

The Suite B2 arms that the two rerun configs take over keep the selection of the stored runs. Those runs (script version v3 on both models) scored validation data with the BF16 output head, so in the new tables the LoReFT and dense MLP arms were selected on BF16 scores and LoRA and O-LoRA on float32 scores. Both reports name the head for every tuned arm.

The reports also contain readings that were added after the registered runs and that no verdict uses: P3-H2 with the KL of a static arm as a power of its lift between two swept strengths, beside the registered linear interpolation; the lift that each graft of Suite B1 keeps on the untouched skills, with a mark for ratios in which one of the two runs keeps less than half of it; the fit of the random sparse control, with a mark below an R2 of 0.8; and the accuracy of an answer that ignores the prompt. Forgetting KL divided by lift is no longer tabulated, because the KL grows with the square of the gain and the quotient therefore ranks arms by how much they learned.

One difference between the two scripts remains by choice and is printed in both reports: the threshold of a task gate of `conditional_cast` is at most the 92nd percentile of its scores on off-topic tokens on Gemma-2 and at most the 95th on Gemma-3.

## Corrections of the audit of 23 December that change a number or a verdict

A config that does not name a key gets the registered behavior. `p3_gemma2_2b_corrected.yaml` and `p3_gemma3_1b_corrected.yaml` name the corrected values with ten seeds and folders of their own, and have not been run. They also set the keys of the first table above and `suite_a.steering_fit_tokens: content`. The registered and ten-seed configs are unchanged.

| Key | Registered | Corrected |
|---|---|---|
| `suite_a.paraphrase_items` | `disjoint`: `test_para` has subjects and continuations of its own | `same_as_test_std`: the items of `test_std` in the `test_para` templates; both Suite B scripts read the key for their T0 test set |
| `suite_a.ppl_pooling` | `split_mean`: mean of the two perplexity ratios of the test halves | `pooled`: exponential of the token-weighted mean NLL difference |
| `suite_a.p_nat_unit` | `pack`: `P_nat` of the mean NLL and entropy of a test half | `prompt`: mean of the `P_nat` of each prompt |
| `suite_a.h1_fluency_source` | `target_tokens`: perplexity ratio and `P_nat` on the scored continuation | `off_topic`: WikiText perplexity ratio. Validation selection of the baselines keeps the registered gate |
| `suite_a.h1_collapse_rule` | `absolute`: at most 15% collapsed generations | `excess_over_base`: at most 15 points above the unedited model (the rate of the unedited model is printed in both cases) |
| `suite_a.collapse_nll_scope` | `prompt_and_completion` | `completion`: auditor NLL of the generated tokens given the prompt |
| `suite_a.h3_win_needs_positive_para_lift` | `false` | `true`: a zero paraphrase gap of a graft without a positive paraphrase lift is neither a win nor a kill |
| `suite_b2.h5_acc_basis` | `raw`: the 90% and 80% bars of P3-H5 divide raw top-1 | `gain_above_unedited`: they divide the gains above the unedited model |
| `suite_b2.shared_audit_rules` | `false` | `true`: Gemma-3 counts collapse as Suite A and Gemma-2 do; the Gemma-2 blind packet covers every seed and uses the perplexity of each completion. The choice of audit prompts still differs between the scripts |
| `suite_b1.reuse_unchanged_rows` (Gemma-3, a speed switch, `false` in every config) | every row runs through the tail | rows that the graft leaves unchanged take the logits of the unedited model; the other rows form a smaller batch, so their float32 sums can differ in the last bit |

