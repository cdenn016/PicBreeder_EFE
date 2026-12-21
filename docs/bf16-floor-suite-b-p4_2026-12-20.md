# The bf16 rounding floor in Suite B and Paper 4 (2026-12-20)

This note records a read-only check of whether the bf16 rounding floor affects the registered Suite B (Paper 3) and Paper 4 KL statistics. The floor was found in Suite A; see `p3-11-matched-lift-design_2026-12-20.md`, section "Rounding test".

## Where the floor enters

Both suites load the model with `cpu_bf16=True` (`scripts/run_p3_suite_b_gemma2.py`, the Gemma-3 twin, and the Paper 4 runners). The grafted residual is cast to `runner.dtype` before the tail runs: `tail_forward` in the Suite B script uses `h_in = h_grafted.to(..., dtype=runner.dtype)`, and `apply_graft` in `p3_suite_b_protocol.py` returns `h_at_hook + dh.to(orig_dtype)`. Only the final norm and `lm_head` run in float32. The same rounding mechanism is therefore present in both suites.

In Suite A on Gemma-2, any residual edit large enough to flip roundings adds about 4e-4 nats of off-topic KL, whatever its size. Suite B and Paper 4 have different splits and gating, so the floor's size there has not been measured. The per-token mean is diluted wherever the gate leaves `dh` exactly zero; on the Gemma-2 Sparse-DAG arm, `wikitext_exact_zero_frac` is 0.38. The Suite A value is an order-of-magnitude guide, not a calibrated subtraction.

## Which reported KLs sit at floor scale

Counted over the summary CSVs, taking mean KL below 1.2e-3 (three times the Suite A floor) as floor scale and 1.2e-3 to 4e-3 as near it:

| Summary | KL means | Floor scale | Near |
|---|---|---|---|
| Suite B, Gemma-2 | 140 | 98 | 13 |
| Suite B, Gemma-3 | 62 | 30 | 16 |
| Paper 4, Gemma-2 | 130 | 25 | 4 |
| Paper 4, Gemma-3 | 130 | 21 | 13 |

The floor-scale values are the SAE-span and UFR-family arms, the random sparse controls and the dense UFR twins, together with most WikiText KLs. The unrestricted baselines (LoReFT, LoRA, O-LoRA, soft prompt) report KLs of 0.1 to 4 nats; there the floor is a relative error below 1e-3.

## P3-H4 depends on floor-scale ratios

P3-H4 scores ratios of untouched-skill forgetting KL between architectures in the compatible Adam cell. It also scores the Adam/SGD ratio on Dense UFR+X and the Incompatible/Compatible jump on Sparse-DAG. On Gemma-2, all three architectures in the headline cell fall in the floor-scale range:

| Gemma-2, compatible Adam | Forgetting KL | Ratio to Sparse-DAG |
|---|---|---|
| Sparse-DAG UFR | 7.3e-4 | 1 |
| Dense UFR+X | 1.44e-3 | 1.96 (threshold 2) |
| Dense MLP 1216 | 2.49e-3 | 3.39 |
| Random sparse mask | 4.6e-4 | 0.63 |

A floor that adds a roughly constant amount to every arm pulls each ratio toward 1. The Dense UFR+X ratio of 1.96 sits just under its threshold of 2, so float32 evaluation could move it either way past the bar. The Incompatible/Compatible jump on Sparse-DAG compares 7.4e-4 with 7.3e-4 (1.01, threshold 3). Both of its terms are floor scale, though the Gemma-3 report gives an independent reason for that criterion to fail: Sparse-DAG lacked the capacity for the incompatible edit.

Two values in the table look floor-dominated:

- The random sparse mask's forgetting KL stays between 4.0e-4 and 4.6e-4 in all four optimizer and compatibility cells.
- Sparse-DAG stays between 5.6e-4 and 7.4e-4.

A measurement that barely changes with the optimizer or with the edit's compatibility is what a floor-dominated measurement would show. The Gemma-3 ratios (1.43, 2.22, 0.96) come from the same range, 1.6e-3 to 3.0e-3, near the floor.

The P3-H4 verdict, NO-GO on both models, therefore cannot be read as a measurement of the architectures until the forgetting KLs are recomputed in float32. Which way the verdict would move is unknown.

## P3-H5 and Paper 4 are not affected in direction

P3-H5 compares the UFR arm's WikiText KL (about 5e-5) with the unrestricted baselines (about 0.1). A floor on the UFR side can only shrink that gap, and the gap is about three orders of magnitude, so no win count can change. The P3-H5 verdict is decided by plasticity in any case.

The Paper 4 verdicts score forgetting KLs of at least 0.047 nats:

| Criterion | Values | Threshold |
|---|---|---|
| C1, `dyn_sae_m256` forgetting KL | 0.047 (Gemma-2), 0.124 (Gemma-3) | |
| C2, hybrid forgetting KL | 0.37, 1.11 | |
| C2, hybrid near-miss KL | about 0.075 | |
| C3, shared-architecture forgetting KLs | 0.40 to 5.7 | |
| C1, `dyn_sae_m256` WikiText KL | 0.0161 (Gemma-2), 0.0039 (Gemma-3) | GO ≤ 0.005, kill > 0.01 |
| C2, hybrid WikiText KL | 0.0059, 0.0023 | ≤ 0.008 |

A floor of a few 1e-4 inflates the WikiText KLs, so float32 could only make those criteria easier to pass. The Gemma-2 C1 value of 0.016 exceeds its kill threshold by 6e-3, far more than the floor. No Paper 4 verdict depends on the floor. Paper 4's descriptive tables still list floor-scale KLs for the UFR-family and SAE arms (for example `p3_ufr_adam` and `l1_radius_only`); comparisons among those small values carry the same caveat as in Suite A.

## Consequence

P3-H4 needs a float32 re-evaluation before its verdict is reported as a property of the architectures. The cheapest form follows Suite A protocol v5: keep training in bf16 and compute every reported KL with a frozen float32 copy of the model. This requires the trained Suite B1 adapters, or a rerun of the B1 cells with that evaluation path.

## Float32 evaluation pilot (Gemma-2 B1, seed 42, 2026-12-21)

Script version v5 of `run_p3_suite_b_gemma2.py` adds `suite_b1.eval_dtype` (default float32). A separate frozen float32 copy of the model computes every reported B1 metric, while training stays on the bf16 runner. One seed was rerun with all four dormancy cells, as registered. It took 54 min, against 57 min for the registered seed; the float32 copy and its evaluation packs took 48 s to set up.

The prediction of the section above does not hold for the forgetting KLs:

| Cell (headline dormancy cell) | Registered bf16 forgetting KL | Float32 forgetting KL |
|---|---|---|
| Compatible Adam, Sparse-DAG | 7.05e-4 | 6.30e-4 |
| Compatible Adam, Dense UFR+X | 7.15e-4 | 6.46e-4 |
| Compatible Adam, random sparse | 3.95e-4 | 3.68e-4 |
| Compatible Adam, Dense MLP 1216 | 1.26e-3 | 1.18e-3 |

Every forgetting KL in the 16-run matrix falls by about 3e-5 to 8e-5 nats. This is a tenth of the Suite A off-topic floor, and the P3-H4 ratios hardly move:

| Ratio (headline dormancy cell) | Registered | Float32 |
|---|---|---|
| Dense UFR+X / Sparse-DAG, compatible Adam | 1.015 | 1.025 |
| Dense MLP 1216 / Sparse-DAG | 1.781 | 1.875 |
| Random sparse / Sparse-DAG | 0.561 | 0.584 |
| Dense UFR+X Adam / SGD | 1.124 | 1.137 |
| Sparse-DAG incompatible / compatible (Adam) | 1.330 | 1.369 |

Forgetting KL compares two grafted models, the snapshot before training and the model after it, $\mathrm{KL}(p^{(0)} \| p^{(T)})$. The interpretation that follows was not tested separately. Both terms carry nearly the same rounding perturbation, since the hidden state is the same and the edits are close, so most of the floor appears to cancel in the difference. Suite A's off-topic KL compares a grafted model with the unedited base, so nothing cancels there.

The WikiText KLs behave as Suite A predicted. In compatible Adam, Sparse-DAG falls from 1.1e-5 to 3.0e-8, and the other sparse arms fall by two to three orders of magnitude. These values are not scored in P3-H4, though they are reported in the B1 tables and should be read from the float32 run.

On this seed, the bf16 floor therefore does not explain the P3-H4 verdict. That holds at least on the Dense UFR+X ratio near 1.0 (registered 5-seed mean 1.96, threshold 2) and on the random sparse ratio below 1. Only seed 42 was run, and the registered seed 42 already sits far below the 5-seed mean of the Dense UFR+X ratio. The registered ratios of the other seeds are expected to shift by a similar few percent, but that is an extrapolation.

Two further observations bear on reproducibility. First, training was deterministic across the two runs for most arms: the CE drops of Sparse-DAG, Dense UFR+X and Dense MLP 1216 are identical in all eight optimizer and regime cells. The random sparse control's CE drop differs in every cell (for example 0.0060 against 0.0009 in compatible Adam). The difference is not nondeterminism. The registered seed was run on 2026-12-11, before audit fix P3-15 (2026-12-15) replaced the control's T_0 distillation sample, which had been the first 1024 training tokens and 512 off-topic tokens, with a stratified sample of 192 tokens per skill and 512 off-topic tokens (2048 in all). The two runs therefore distilled the control on different data (distillation R2 0.7407 registered, 0.7376 pilot). The rest of the distillation is reproducible: every wiring and initialization is seeded, and retraining the router on the seed-42 layer shapes gives bitwise-identical weights at 6 and 8 threads (the registered run used 6, the pilot 8), although not at 1 thread. It follows that the pilot's random sparse ratio (0.561 to 0.584) mixes the float32 evaluation with the P3-15 change, whereas the other three architectures isolate the evaluation dtype. Second, the target-lift gains differ by up to 9e-4 between bf16 and float32 evaluation, so the float32 values replace the bf16 ones in the lift columns as well.

## Five-seed B1 rerun under the current code (Gemma-2, 2026-12-21)

Seeds 137, 256, 512 and 1024 were rerun through B1 with float32 evaluation and the P3-15 distillation sample (224 min at 8 threads), and seed 42 is taken from the pilot. All values below are from the headline dormancy cell, margin_per_channel__ste_selective, which is also the cell of the registered P3-H4 numbers, and the kill rules are those of the runner (a win bar of 4 of 5 seeds).

| Quantity | Registered (2026-12-11) | Rerun |
|---|---|---|
| Dense UFR+X / Sparse-DAG, mean ratio | 1.961 | 2.071 |
| Seeds with Dense UFR+X / Sparse-DAG at least 2 | 2 | 3 |
| Dense MLP 1216 / Sparse-DAG, mean ratio | 3.389 | 3.649 |
| Random sparse / Sparse-DAG, mean ratio | 0.627 | 0.585 |
| Seeds where Sparse-DAG beats random sparse | 0 | 1 |
| Adam / SGD on Dense UFR+X, mean ratio | 2.094 | 2.221 |
| Incompatible / compatible on Sparse-DAG, mean ratio | 1.009 | 1.010 |

The verdict is unchanged. Three kill criteria fire in both versions: Dense UFR+X exceeds Sparse-DAG by a factor of 2 on fewer than 4 seeds, Sparse-DAG beats the random sparse control on fewer than 4 seeds, and the incompatible regime raises Sparse-DAG forgetting by much less than a factor of 2. P3-H4 therefore remains NO-GO (REFUTED). The Adam/SGD kill does not fire in either version.

Per seed, the ratios of the three trained architectures move by a few percent, as the pilot predicted. The random sparse control moves more, since P3-15 changed its distillation data; the largest change is seed 1024, where its forgetting KL falls from 2.89e-4 to 8.5e-5 and its ratio to Sparse-DAG from 0.378 to 0.123, at an unchanged distillation R2 (0.45). Seed 137 is the one seed on which Sparse-DAG now beats the control, by a ratio of 1.030. The matched-edge random control thus still forgets less than Sparse-DAG on 4 of 5 seeds and on the mean, so the low forgetting of Sparse-DAG is not attributable to its UFR structure beyond what matched sparsity provides.
