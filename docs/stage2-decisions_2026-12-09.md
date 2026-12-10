# Author decisions on the Paper 3 protocol and the stage 2 controls, 2026-12-09

These decisions settle the category (iii) rows of `docs/p3-protocol-differences.md` and two cross-paper questions. They were made before any re-run, so none was chosen after seeing results. Where a decision departs from the registered Paper 3 plan (`Research/docs/research/2026-12-07-ufr-adapter-grafting/00_MASTER_PLAN.md`), the departure is stated so the manuscript can disclose it.

| # | Rows | Decision | Relation to the registered plan |
|---|---|---|---|
| 1 | A3, A4 | Suite A evolution budget P=24, G=60 on both models, written explicitly in both YAMLs. | Registered for Gemma-3; Gemma-2 was registered at P=20, G=50 and receives the larger budget so the protocols match. The previously reported runs (14 to 16 outer generations, population 44) deviated from the plan. |
| 2 | A11 to A15 | Gemma-3 live-sensitivity search on both models, with its NEAT operators, initial genomes, seed-rotated recruitment and annealed dormancy weighting. The Gemma-2 Taylor surrogate is retired. | Matches the described method. |
| 3 | A9 | One shared observer block with the values the reported Gemma-3 runs used: `lambda_kl` 20, `lambda_conn` 0.00028, `s_lift` 0.15, `min_floor_weight` 0.12, `lambda_epi` 0.35 to 0.05. The current Gemma-3 YAML values (2.0, 0.0015, 2.0, 0.18) are removed. | Not specified by the plan. |
| 4 | A7, A8 | Calibrated rho `clamp(1.5 rho_cal, 0.038, 0.15)` and `gamma = rho_cal` on both models as the headline, with the matched-lift sweep (`--pareto-sweep`) reported beside it. | Within the registered range rho in (0, 0.25]. |
| 5 | A6, A19, A20, A22 | Baselines use one recipe per arm family on both models (batch, schedule, STE, margins), a three-point learning-rate grid per arm selected on `val`, and steps chosen by the validation early stopper within one shared budget. The procedure is stated in the manuscript. | Tuned baselines, as the review asked. |
| 6 | A21 | Soft-prompt control uses the same procedure as decision 5 on both models (learning rate and init scale on a grid, selected on `val`). | |
| 7 | A25, A28 | P3-H1 statistic is the gated lift: lift counts only where the registered fluency conditions hold (P_nat = 0, on-topic PPL rise at most 15%), zero otherwise. The cross-family criterion is lift over base with one-sided p at most 0.10 on one named statistic; the Gemma-3 z-over-null test is reported but is not the criterion. | Closest reading of the registered "fluency-conditioned lift" and "positive lift". |
| 7b | A26 | A seed on which the soft-prompt control fails the fluency conditions is "control invalid": it counts neither as a UFR win nor as a soft-prompt match, and P3-H1 cannot reach GO unless every seed is valid. | Replaces the removed guard that a diverged control cannot grant GO. |
| 8a | A30 | P3-H2 is scored with the registered thresholds using per-seed off-topic KL ratios at matched lift against static CAA and SAE clamping (Pareto helper), plus the registered CAST and dPPL clauses. | As registered ("matched-lift"). |
| 8b | A16, A31 | Add the `no_eot_v1` arm to Gemma-2 Suite A and score the full registered P3-H3 on both models. | As registered. |
| 9 | B1, B2 | Suite B1 60 steps and Suite B2 50 steps per task on both models. | Registered for Gemma-3; Gemma-2 was registered at 40 and 40. |
| 10 | B7, B8 | A 2 x 2 ablation in Suite B1 on both models: dormancy margin (fixed 0.10, per-channel) x cold-start STE (global, selective). Headline, fixed from Theorem 4 before any result: per-channel margin `clamp(max_off_0 + 0.01, tau_margin, tau_gate - 0.01)` with selective leaky STE. Eq. (4.3) requires max over off-topic prompts of the initial channel magnitude < tau_margin < tau_gate, which the capped per-channel margin satisfies and the fixed margin need not; the proof of Part 1 needs exactly zero gradient on dormant channels other than the edited one, which global STE breaks, and Trap T3 prescribes leaky STE only for cold-starting the edited skill. Channels where no valid margin exists are counted. | Not specified by the plan; follows the theory document. |
| 11 | B14 | One shared guard threshold set (the Gemma-2 set) on both models, with trigger counts reported. | |
| 12a | B21, B22 | P3-H4 uses per-seed ratios counted against the registered 4/5 wins, including the incompatible-control floor, with a paired test on log ratios reported beside it. | As registered. |
| 12b | B23, B24 | P3-H5 is scored on the Adam Sparse-DAG arm only, pre-specified, with the registered thresholds taken literally: zero integrity drop, Dense MLP included on BWT and KL, comparisons at matched current-task accuracy. SGD is reported descriptively without a verdict. | As registered; removes the post hoc choice of optimizer. |
| 13 | A37 | Generation-audit prompts are fixed across seeds. | |

Cross-paper decisions:

- **Twin parity.** Papers 1 and 2 both exclude a port whose twin misses parity (R^2 at least 0.99 and PSNR at least 38 dB) from forgetting and novel-map comparisons, and report the excluded count. Paper 1 currently keeps and flags such twins and must be changed.
- **Phase 3 ten-seed targets.** The five new `fixed_single_concept_targets` are drawn uniformly from concept-bank entries not already used, with a fixed recorded seed.

Twin training targets were raised to 40 dB (from 30 and 35 dB) so that the 38 dB parity bar is reachable; historical exact-topology sparse twins reached about 31 to 34 dB, so many sparse-twin comparisons may still be excluded.
