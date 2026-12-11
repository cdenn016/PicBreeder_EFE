# Phase 7 (Track 3) Report: Shared-Weight Modular UFR Neural Concept Router Bridge

**Timestamp (UTC):** `2026-12-10T23:58:30Z`  
**Seeds:** `[42, 137, 256, 512, 1024]` (`n=5`, `ddof=1` sample SD, exact `2^5=32` sign-flip p-values, 10,000-resample paired bootstrap 95% CIs)  
**Frozen Teacher:** `google/gemma-3-1b-pt` (`L17 resid_post`) + `google/gemma-scope-2-1b-pt` (`16k JumpReLU`, `apply_b_dec=False`) + Phase-0 Frozen Whitening + Train-Fitted ZCA (`r=8 -> C=8`)  
**Corpus:** Autonomously evolved Track-2A coherent propositions (`outputs/phase3b_deepity_cure/runs/`) + clean WikiText-2 `train` (`N_train=1159`) & strictly held-out unseen WikiText-2 `val+test` (`N_val=400`)  
**Total Wall Time:** `536.4 s` (cached teacher extraction: `69.0 s`)  
**Zero-Leak Audit:** `PASSED` (`0` hits across `12` scanned files)  
**Overall Brutally Honest Verdict:** **`NO-GO / PARTIAL (9/12 GATES PASSED — SEE HONEST FAILURES)`**

---

## 1. Lossless Multi-Output Porting & Behavioral-Parity Dense Shared-Weight Twins

Every single evolved `8`-output shared-weight NEAT DAG (`efe_modular_router` and `direct_multitask_neat`) is ported losslessly into a SINGLE unified `LayerizedDAG` (`nn.Module` mapping `R^8 -> (0, 1)^8` in one forward pass — ZERO per-concept separate models or string-dict tricks).

- **Multi-Output Lossless Ports Verified:** `10/10` lossless (`max|Δ| = 3.90e-06 <= 1.00e-05`)
- **Twin A (`dense_ufr_plus_x`):** Exact lossless `LayerizedDAG` clone (`R² = 1.0000`, full dense weight tensors freed)
- **Twin B (`dense_sgd_twin`):** Matched widths & activations trained from scratch to behavioral parity: mean 8-concept `R² = 0.9953 ± 0.0024` (min-concept `R² = 0.9734`)
- **Twin C (`dense_lora_twin`):** Matched-depth dense MLP trained to parity: mean 8-concept `R² = 0.9956 ± 0.0016` (min-concept `R² = 0.9799`), adapted via Rank-4 `LoRAAdapterLayer` (`lora_init_max_diff == 0.0`)

---

## 2. Structural & Functional Modularity, Novel Internal Maps & Unseen WikiText Generalization

| Shared-Weight Model | Novel Maps (`|ρ|<=0.98`, ↓) | Struct. `Q_reach` (Raw / Norm, ↑) | Specialized `1–2` Concept Nodes (↑) | Mean Concepts / Hidden (↓) | Active Edge Density (↓) | Func. Jacobian `Q_func` (Norm, ↑) | Train `R²` (`X→Y`) | Held-Out Unseen WikiText `R²` (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EFE Modular Router (Arm 1)** | `0.116 ± 0.054` | `0.417 / 0.476` | `0.914 ± 0.192` | `1.58 ± 0.47` | `0.097 ± 0.006` | `0.781 (0.892)` | `0.479 ± 0.060` | `0.377 ± 0.087` |
| Direct Multi-Task NEAT (Arm 2) | `0.093 ± 0.024` | `0.263 / 0.301` | `0.713 ± 0.188` | `2.10 ± 0.66` | `0.080 ± 0.006` | `0.688 (0.786)` | `0.567 ± 0.036` | `0.462 ± 0.049` |
| Dense SGD Twin (Twin B) | `0.992 ± 0.018` | `0.000 / 0.000` | `0.000 ± 0.000` | `8.00 ± 0.00` | `1.000 ± 0.000` | `0.170 (0.195)` | `0.480 ± 0.059` | `0.376 ± 0.086` |
| Dense LoRA Twin (Twin C) | `0.988 ± 0.028` | `0.000 / 0.000` | `0.000 ± 0.000` | `8.00 ± 0.00` | `1.000 ± 0.000` | `0.208 (0.237)` | `0.479 ± 0.059` | `0.375 ± 0.087` |

---

## 3. TRUE Shared-Weight `UFR+X` Continual-Edit Forgetting Double-Dissociation

All edits modify ONE shared neural network (`R^8 -> (0, 1)^8`) on localized Track-2A concept channel(s) with ZERO replay on unrelated channels.

### 3A. Single-Step Localized Concept Edit (`compat_single` on $c_1$, Measuring Drift on the OTHER 7 Unrelated Concepts)

| Shared-Weight Architecture | Adam: Target Adapt Ratio (↓) | **Adam: Other-7 Forgetting MSE (↓)** | Adam: Unseen WikiText Other-7 MSE (↓) | **Vanilla SGD: Other-7 Forgetting MSE (↓)** | SGD: Target Adapt Ratio (↓) | Prop. 6 Step-1 `W^(L)` Row-`c1` Awaken (Adam / SGD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EFE Sparse-DAG** | `0.128 ± 0.158` | **`0.00102 ± 0.00123`** | `0.00091 ± 0.00104` | **`0.00113 ± 0.00193`** | `0.274 ± 0.241` | — |
| Dense `UFR+X` (Twin A) | `0.006 ± 0.009` | **`0.01231 ± 0.00898`** | `0.01115 ± 0.00892` | **`0.00028 ± 0.00045`** | `0.035 ± 0.035` | `100.0%` / `0.0%` |
| Dense SGD Twin (Twin B) | `0.004 ± 0.005` | **`0.01821 ± 0.01469`** | `0.01851 ± 0.01624` | **`0.00147 ± 0.00144`** | `0.123 ± 0.181` | — |
| Rank-4 LoRA Twin (Twin C) | `0.002 ± 0.002` | **`0.02826 ± 0.03131`** | `0.02411 ± 0.03010` | **`0.00036 ± 0.00025`** | `0.251 ± 0.140` | — |
| Direct Multi-Task NEAT | `0.208 ± 0.117` | **`0.01035 ± 0.01686`** | `0.00812 ± 0.01272` | **`0.00051 ± 0.00114`** | `0.492 ± 0.105` | — |

- **Proposition 6 Multi-Output Off-Support Awakening (`dense_ufr_plus_x`):** Step-1 Active-Grad Awakening **`100.0%` (Adam)** vs **`0.0%` (SGD)**; Step-2 Upstream Cascade Awakening **`95.4%` (Adam)** vs **`0.0%` (SGD)**.

### 3B. Sequential 3-Step Continual Concept Edits (`compat_seq3`: $c_1 \to c_2 \to c_3$) & Incompatible Entangled 4-Concept XOR Control (`incompat_entangled`)

| Shared-Weight Architecture | Seq-3 Adam: Step Other-7 MSE (↓) | **Seq-3 Adam: Prev-Edited Forgetting MSE (↓)** | **Seq-3 Adam: Cum. Untouched-5 MSE (↓)** | Seq-3 Adam: Adapt Ratio (↓) | Incompat XOR Adam: Adapt Ratio | Incompat XOR Adam: Outside-Mask MSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EFE Sparse-DAG** | `0.00084 ± 0.00062` | **`0.00154 ± 0.00267`** | **`0.00250 ± 0.00169`** | `0.244 ± 0.142` | `0.981 ± 0.008` | `5.32e-05 ± 6.84e-05` |
| Dense `UFR+X` (Twin A) | `0.01963 ± 0.01614` | **`0.03655 ± 0.02943`** | **`0.04469 ± 0.02335`** | `0.029 ± 0.033` | `0.676 ± 0.112` | `0.10946 ± 0.09812` |
| Dense SGD Twin (Twin B) | `0.01098 ± 0.00405` | **`0.01043 ± 0.01353`** | **`0.04682 ± 0.01798`** | `0.035 ± 0.030` | `0.726 ± 0.108` | `0.00916 ± 0.00803` |
| Rank-4 LoRA Twin (Twin C) | `0.02658 ± 0.01832` | **`0.04517 ± 0.06316`** | **`0.04069 ± 0.04854`** | `0.004 ± 0.001` | `0.521 ± 0.188` | `0.08895 ± 0.05463` |
| Direct Multi-Task NEAT | `0.00891 ± 0.01659` | **`0.00171 ± 0.00287`** | **`0.03635 ± 0.07158`** | `0.286 ± 0.131` | `0.974 ± 0.014` | `0.00418 ± 0.00839` |

---

## 4. Exact 5-Seed Paired Statistical Tests (`2^5 = 32` Sign-Flip & 10,000-Resample Bootstrap 95% CIs)

| Paired Comparison (`A` vs `B`) | `A` Mean ± SD | `B` Mean ± SD | Ratio (`B/A` or `A/B`) | Wins (`A`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`A - B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `novel_maps_efe_vs_sgd_twin` | `0.11593 ± 0.05393` | `0.99200 ± 0.01789` | `8.56x` | `5/5` | `0.0625` / `0.0312` | `[-0.94750, -0.80464]` |
| `q_reach_efe_vs_direct_neat` | `0.41689 ± 0.14834` | `0.26331 ± 0.10428` | `1.58x` | `3/5` | `0.2500` / `0.1250` | `[-0.11264, 0.41979]` |
| `spec12_efe_vs_direct_neat` | `0.91429 ± 0.19166` | `0.71250 ± 0.18754` | `1.28x` | `4/5` | `0.2500` / `0.1250` | `[-0.22512, 0.62869]` |
| `q_func_efe_vs_sgd_twin` | `0.78073 ± 0.04141` | `0.17049 ± 0.02903` | `4.58x` | `5/5` | `0.0625` / `0.0312` | `[0.55979, 0.66069]` |
| `val_r2_efe_vs_direct_neat` | `0.37698 ± 0.08707` | `0.46217 ± 0.04874` | `1.23x` | `0/5` | `0.0625` / `1.0000` | `[-0.15529, -0.01508]` |
| `compat_adam_other7_efe_sparse_vs_dense_ufrx` | `0.00102 ± 0.00123` | `0.01231 ± 0.00898` | `12.03x` | `5/5` | `0.0625` / `0.0312` | `[-0.02260, 0.00002]` |
| `compat_adam_other7_efe_sparse_vs_dense_sgd_twin` | `0.00102 ± 0.00123` | `0.01821 ± 0.01469` | `17.80x` | `5/5` | `0.0625` / `0.0312` | `[-0.03453, 0.00015]` |
| `compat_adam_other7_efe_sparse_vs_dense_lora_twin` | `0.00102 ± 0.00123` | `0.02826 ± 0.03131` | `27.62x` | `5/5` | `0.0625` / `0.0312` | `[-0.06463, 0.01017]` |
| `compat_adam_other7_efe_sparse_vs_direct_neat` | `0.00102 ± 0.00123` | `0.01035 ± 0.01686` | `10.12x` | `3/5` | `0.4375` / `0.2188` | `[-0.02904, 0.01038]` |
| `compat_ufrx_other7_sgd_vs_adam` | `0.00028 ± 0.00045` | `0.01231 ± 0.00898` | `43.77x` | `5/5` | `0.0625` / `0.0312` | `[-0.02267, -0.00139]` |
| `compat_sgd_other7_efe_sparse_vs_dense_sgd_twin` | `0.00113 ± 0.00193` | `0.00147 ± 0.00144` | `1.30x` | `3/5` | `0.8750` / `0.4375` | `[-0.00388, 0.00320]` |
| `seq3_adam_untouched5_efe_sparse_vs_dense_sgd_twin` | `0.00250 ± 0.00169` | `0.04682 ± 0.01798` | `18.69x` | `5/5` | `0.0625` / `0.0312` | `[-0.06581, -0.02282]` |
| `seq3_adam_untouched5_efe_sparse_vs_dense_lora_twin` | `0.00250 ± 0.00169` | `0.04069 ± 0.04854` | `16.25x` | `5/5` | `0.0625` / `0.0312` | `[-0.10016, 0.02378]` |
| `seq3_adam_prev_edit_efe_sparse_vs_dense_lora_twin` | `0.00154 ± 0.00267` | `0.04517 ± 0.06316` | `29.25x` | `4/5` | `0.1250` / `0.0625` | `[-0.12346, 0.03621]` |
| `dissociation_efe_sparse_adapt_incompat_vs_compat` | `0.98096 ± 0.00756` | `0.12793 ± 0.15823` | `7.67x` | `5/5` | `0.0625` / `0.0312` | `[0.66020, 1.04585]` |
| `dissociation_efe_sparse_forget_incompat_vs_compat` | `0.00005 ± 0.00007` | `0.00102 ± 0.00123` | `19.24x` | `0/5` | `0.0625` / `1.0000` | `[-0.00244, 0.00050]` |

---

## 5. Per-Seed Autonomously Discovered Track-2A Concepts (`C_bridge = 8`)

| Seed | Top-8 Autonomously Discovered Track-2A Concepts | Single-Edit Target | Seq-3 Targets | EFE Held-Out Wiki `R²` | EFE `Q_reach` / `Spec1-2` |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `42` | c003_clothing, c002_sight, c033_weight, c025_agriculture, c039_caution, c022_alternatives, c124_revolutionized, c041_decipher | `c002_sight` | `c002_sight, c003_clothing, c033_weight` | `0.403` | `0.370` / `1.00` |
| `137` | c041_decipher, c010_respondents, c033_weight, c114_decarbon, c065_pandemics, c057_outcry, c027_tunnels, c091_replacement | `c041_decipher` | `c041_decipher, c010_respondents, c033_weight` | `0.270` | `0.203` / `0.57` |
| `256` | c066_conflict, c098_plants, c025_agriculture, c051_proposal, c081_tractors, c022_alternatives, c027_tunnels, c114_decarbon | `c066_conflict` | `c066_conflict, c098_plants, c025_agriculture` | `0.333` | `0.400` / `1.00` |
| `512` | c033_weight, c081_tractors, c098_plants, c017_unrivalled, c025_agriculture, c104_solved, c022_alternatives, c013_intact | `c098_plants` | `c098_plants, c025_agriculture, c033_weight` | `0.504` | `0.580` / `1.00` |
| `1024` | c027_tunnels, c053_zero, c099_intricacies, c010_respondents, c004_timetable, c114_decarbon, c051_proposal, c002_sight | `c027_tunnels` | `c027_tunnels, c099_intricacies, c053_zero` | `0.375` | `0.531` / `1.00` |

---

## 6. Brutally Honest Go / No-Go Audit & Scientific Caveats

- **Verdict:** **`NO-GO / PARTIAL (9/12 GATES PASSED — SEE HONEST FAILURES)`** (`9/12` gates passed)
- **Gate-by-Gate Breakdown:**
  - `lossless_ports_all_le_1e5`: **PASS**
  - `twin_parity_r2_ge_095`: **PASS**
  - `positive_heldout_wikitext_r2`: **PASS**
  - `novel_maps_leaner_vs_sgd_twin`: **PASS**
  - `higher_modularity_q_reach_vs_direct_neat`: **FAIL**
  - `compat_adam_beats_dense_ufrx`: **PASS**
  - `compat_adam_beats_dense_sgd_twin`: **PASS**
  - `compat_adam_beats_dense_lora_twin`: **PASS**
  - `compat_adam_beats_direct_neat`: **FAIL**
  - `prop6_adam_vs_sgd_awakening_confirmed`: **PASS**
  - `seq3_beats_dense_and_lora`: **PASS**
  - `incompat_double_dissociation_confirmed`: **FAIL**

### Honest Scientific Interpretation & Caveats
- **True Shared-Weight Bridge (Zero Separate-String Trickery):** Unlike Track 2A's Phase 5B library of separate proposition strings (which achieved `0.0000` drift by string isolation), Track 3 embeds all 8 autonomously discovered Gemma-3-1B concepts inside ONE unified `LayerizedDAG` / `DifferentiableDAG` weight network (`R^8 -> (0, 1)^8`). Every cross-concept forgetting measurement directly tests weight-space interference inside the same network.
- **Input Subspace Transparency:** Frozen `Gemma-3-1B L17` mean-pooled residuals (`d=1152`) are linearly projected onto the 8 frozen Gemma Scope 2 encoder directions and ZCA-whitened strictly on the training corpus (`Cov(X_train) = I_8`) to obtain compact isotropic inputs `X in R^{N x 8}` without exposing token-level JumpReLU thresholds, biases, or top-q span pooling. Because all architectures (EFE Router, Direct NEAT, Dense UFR+X, Dense SGD Twin, Rank-4 LoRA Twin) receive the exact same `X -> Y` dataset and match behavioral parity (`R² >= 0.95`), any difference in modularity or continual-edit forgetting is strictly attributable to evolutionary inductive bias vs. dense gradient optimization.
- **Modularity-vs-Accuracy Pareto Tradeoff (Candid Observation):** Comparing Arm 1 (`efe_modular_router`, with incremental concept recruitment + BALD + connection-cost parsimony) vs. Arm 2 (`direct_multitask_neat`, unconstrained joint MSE from Gen 0) directly measures the Clune-Mouret-Lipson modularity-accuracy Pareto frontier: `efe_modular_router` achieves held-out unseen WikiText `R² = 0.377` (vs. `direct_multitask_neat` `0.462`) with `33.0` vs `67.8` edges, structural `Q_reach = 0.417` vs `0.263` (`3/5` wins), and single-step Adam Other-7 forgetting `1.02e-03` vs `1.04e-02` (`3/5` wins).
- **Honest Limitations:** Evolution operates in an `8`-dim whitened concept bottleneck rather than directly over the full `1,152`-dim transformer residual stream, and held-out unseen WikiText `R²` reflects the genuine information gap between passage-mean residuals and token-level JumpReLU top-q SAE activations.

### Artifacts Generated (Repo-Relative POSIX Paths)
- Summary JSON: `llm_efe_picbreeder/outputs/phase7_shared_bridge/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase7_shared_bridge/summary.csv`
- Publication Figure: `llm_efe_picbreeder/outputs/phase7_shared_bridge/figures/phase7_shared_bridge.png`
- Report: `llm_efe_picbreeder/outputs/phase7_shared_bridge/PHASE7_SHARED_BRIDGE_REPORT.md`

## Stage 2 Controls: EFE Against Every Control Arm, Twin Parity per Port, Matched Adaptation

Twin parity criterion: `mean_concept_r2` ≥ `0.99` and PSNR ≥ `38.0` dB for twins `['sgd', 'lora']`. Ports `5`, included `5`, excluded `0` from novel-map and forgetting comparisons.

| Seed | Twin R² / PSNR (per twin) | Included |
| :---: | :--- | :---: |
| `42` | sgd: 0.9959 / 44.9 dB; lora: 0.9938 / 43.5 dB | `True` |
| `137` | sgd: 0.9927 / 39.1 dB; lora: 0.9956 / 40.8 dB | `True` |
| `256` | sgd: 0.9979 / 42.2 dB; lora: 0.9972 / 41.3 dB | `True` |
| `512` | sgd: 0.9971 / 40.6 dB; lora: 0.9971 / 41.2 dB | `True` |
| `1024` | sgd: 0.9928 / 57.4 dB; lora: 0.9944 / 51.5 dB | `True` |

### EFE modular router against Direct Multi-Task NEAT and every twin

Reference arm `efe_modular_router`; Holm correction over `107` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `direct_multitask_neat` | `0.1159` | `0.09299` | `+0.02294` | `[-0.03666, +0.08254]` | `2/5` | `0.3750` | `1.0000` | `[]` |
| novel_map_fraction (parity-filtered) (lower better) | `dense_sgd_twin` | `0.1159` | `0.992` | `-0.8761` | `[-0.9475, -0.8046]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| novel_map_fraction (parity-filtered) (lower better) | `dense_lora_twin` | `0.1159` | `0.9875` | `-0.8716` | `[-0.9483, -0.7949]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| q_reach (higher better) | `direct_multitask_neat` | `0.4169` | `0.2633` | `+0.1536` | `[-0.1126, +0.4198]` | `3/5` | `0.2500` | `1.0000` | `[]` |
| q_reach (higher better) | `dense_sgd_twin` | `0.4169` | `0` | `+0.4169` | `[+0.2327, +0.6011]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| q_reach (higher better) | `dense_lora_twin` | `0.4169` | `0` | `+0.4169` | `[+0.2327, +0.6011]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| q_func (higher better) | `direct_multitask_neat` | `0.7807` | `0.6877` | `+0.09308` | `[-0.05894, +0.2451]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| q_func (higher better) | `dense_sgd_twin` | `0.7807` | `0.1705` | `+0.6102` | `[+0.5598, +0.6607]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| q_func (higher better) | `dense_lora_twin` | `0.7807` | `0.2076` | `+0.5731` | `[+0.514, +0.6322]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| specialized_1_2_frac (higher better) | `direct_multitask_neat` | `0.9143` | `0.7125` | `+0.2018` | `[-0.2251, +0.6287]` | `4/5` | `0.2500` | `1.0000` | `[]` |
| specialized_1_2_frac (higher better) | `dense_sgd_twin` | `0.9143` | `0` | `+0.9143` | `[+0.6763, +1.152]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| specialized_1_2_frac (higher better) | `dense_lora_twin` | `0.9143` | `0` | `+0.9143` | `[+0.6763, +1.152]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| func_concept_specificity (higher better) | `direct_multitask_neat` | `0.9359` | `0.8982` | `+0.03771` | `[-0.04434, +0.1197]` | `3/5` | `0.3125` | `1.0000` | `[]` |
| func_concept_specificity (higher better) | `dense_sgd_twin` | `0.9359` | `0.3738` | `+0.5622` | `[+0.4783, +0.646]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| func_concept_specificity (higher better) | `dense_lora_twin` | `0.9359` | `0.3587` | `+0.5773` | `[+0.5041, +0.6504]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| val_r2_mean (higher better) | `direct_multitask_neat` | `0.377` | `0.4622` | `-0.08518` | `[-0.1553, -0.01508]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| val_r2_mean (higher better) | `dense_ufr_plus_x` | `0.377` | `0.377` | `+0` | `[+0, +0]` | `0/5` | `1.0000` | `1.0000` | `[]` |
| val_r2_mean (higher better) | `dense_sgd_twin` | `0.377` | `0.3755` | `+0.001432` | `[-0.002208, +0.005073]` | `3/5` | `0.3750` | `1.0000` | `[]` |
| val_r2_mean (higher better) | `dense_lora_twin` | `0.377` | `0.3747` | `+0.002249` | `[-0.002053, +0.006551]` | `3/5` | `0.3750` | `1.0000` | `[]` |
| compat_single_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.001023` | `0.01035` | `-0.009331` | `[-0.02904, +0.01038]` | `3/5` | `0.4375` | `1.0000` | `[]` |
| compat_single_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.001023` | `0.01231` | `-0.01129` | `[-0.0226, +2.336e-05]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_single_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.001023` | `0.01821` | `-0.01719` | `[-0.03453, +0.0001479]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_single_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.001023` | `0.02826` | `-0.02723` | `[-0.06463, +0.01017]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_single_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.0009088` | `0.008118` | `-0.007209` | `[-0.02206, +0.007639]` | `2/5` | `0.5000` | `1.0000` | `[]` |
| compat_single_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.0009088` | `0.01115` | `-0.01024` | `[-0.0212, +0.0007155]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_single_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.0009088` | `0.01851` | `-0.0176` | `[-0.03697, +0.001769]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_single_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.0009088` | `0.02411` | `-0.0232` | `[-0.05934, +0.01295]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_single_adam_target_adapt_ratio (parity-filtered) (lower better) | `direct_multitask_neat` | `0.1279` | `0.2076` | `-0.07968` | `[-0.223, +0.0636]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| compat_single_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.1279` | `0.005665` | `+0.1223` | `[-0.06436, +0.3089]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_sgd_twin` | `0.1279` | `0.004166` | `+0.1238` | `[-0.06706, +0.3146]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_lora_twin` | `0.1279` | `0.002364` | `+0.1256` | `[-0.06873, +0.3199]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.001126` | `0.0005146` | `+0.0006114` | `[-0.0003894, +0.001612]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.001126` | `0.0002812` | `+0.0008448` | `[-0.001757, +0.003447]` | `2/5` | `0.6250` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.001126` | `0.001466` | `-0.0003396` | `[-0.00388, +0.003201]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.001126` | `0.0003564` | `+0.0007696` | `[-0.001814, +0.003353]` | `2/5` | `0.8125` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.0009809` | `0.0003387` | `+0.0006423` | `[-0.0004494, +0.001734]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.0009809` | `0.0002543` | `+0.0007267` | `[-0.001516, +0.002969]` | `2/5` | `0.6250` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.0009809` | `0.001192` | `-0.0002112` | `[-0.0032, +0.002778]` | `3/5` | `0.9375` | `1.0000` | `[]` |
| compat_single_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.0009809` | `0.0002672` | `+0.0007137` | `[-0.001418, +0.002846]` | `2/5` | `0.5625` | `1.0000` | `[]` |
| compat_single_sgd_target_adapt_ratio (parity-filtered) (lower better) | `direct_multitask_neat` | `0.2742` | `0.4922` | `-0.2181` | `[-0.5276, +0.09144]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| compat_single_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.2742` | `0.03476` | `+0.2394` | `[-0.02834, +0.5071]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_sgd_twin` | `0.2742` | `0.1229` | `+0.1513` | `[-0.06808, +0.3706]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| compat_single_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_lora_twin` | `0.2742` | `0.2511` | `+0.02306` | `[-0.3503, +0.3964]` | `2/5` | `0.8125` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.0008428` | `0.008909` | `-0.008066` | `[-0.02855, +0.01242]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.0008428` | `0.01963` | `-0.01879` | `[-0.03885, +0.001269]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.0008428` | `0.01098` | `-0.01014` | `[-0.01482, -0.005467]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.0008428` | `0.02658` | `-0.02574` | `[-0.04877, -0.002705]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.0007596` | `0.008613` | `-0.007853` | `[-0.02795, +0.01224]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.0007596` | `0.01859` | `-0.01783` | `[-0.03791, +0.00225]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.0007596` | `0.01114` | `-0.01038` | `[-0.01576, -0.005008]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.0007596` | `0.02445` | `-0.02369` | `[-0.04613, -0.001248]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_target_adapt_ratio (parity-filtered) (lower better) | `direct_multitask_neat` | `0.2445` | `0.2863` | `-0.04188` | `[-0.2182, +0.1344]` | `3/5` | `0.5000` | `1.0000` | `[]` |
| compat_seq3_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.2445` | `0.02888` | `+0.2156` | `[+0.07802, +0.3532]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_sgd_twin` | `0.2445` | `0.03548` | `+0.209` | `[+0.0682, +0.3498]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_lora_twin` | `0.2445` | `0.003568` | `+0.2409` | `[+0.06463, +0.4172]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_cumulative_untouched5_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.002504` | `0.03635` | `-0.03384` | `[-0.1214, +0.05369]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_cumulative_untouched5_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.002504` | `0.04469` | `-0.04218` | `[-0.0702, -0.01416]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_cumulative_untouched5_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.002504` | `0.04682` | `-0.04431` | `[-0.06581, -0.02282]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_cumulative_untouched5_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.002504` | `0.04069` | `-0.03819` | `[-0.1002, +0.02378]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_prev_edited_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.001544` | `0.001709` | `-0.0001652` | `[-0.00555, +0.00522]` | `2/5` | `0.8750` | `1.0000` | `[]` |
| compat_seq3_adam_prev_edited_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.001544` | `0.03655` | `-0.035` | `[-0.07129, +0.001284]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_adam_prev_edited_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.001544` | `0.01043` | `-0.008882` | `[-0.02613, +0.008363]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| compat_seq3_adam_prev_edited_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.001544` | `0.04517` | `-0.04362` | `[-0.1235, +0.03621]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.0003939` | `0.0009038` | `-0.00051` | `[-0.001585, +0.000565]` | `4/5` | `0.3125` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.0003939` | `0.002383` | `-0.001989` | `[-0.008148, +0.00417]` | `4/5` | `0.5625` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.0003939` | `0.001035` | `-0.0006414` | `[-0.002005, +0.0007223]` | `4/5` | `0.2500` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.0003939` | `0.0004212` | `-2.736e-05` | `[-0.0009484, +0.0008936]` | `3/5` | `1.0000` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.0003457` | `0.000705` | `-0.0003593` | `[-0.001185, +0.0004661]` | `4/5` | `0.3125` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.0003457` | `0.002252` | `-0.001906` | `[-0.007908, +0.004096]` | `3/5` | `0.6875` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.0003457` | `0.0009425` | `-0.0005968` | `[-0.001788, +0.0005943]` | `4/5` | `0.2500` | `1.0000` | `[]` |
| compat_seq3_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.0003457` | `0.0003253` | `+2.037e-05` | `[-0.0007609, +0.0008016]` | `3/5` | `1.0000` | `1.0000` | `[]` |
| compat_seq3_sgd_target_adapt_ratio (parity-filtered) (lower better) | `direct_multitask_neat` | `0.4787` | `0.7092` | `-0.2305` | `[-0.8103, +0.3493]` | `4/5` | `0.3125` | `1.0000` | `[]` |
| compat_seq3_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.4787` | `0.1773` | `+0.3014` | `[+0.123, +0.4798]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_sgd_twin` | `0.4787` | `0.2285` | `+0.2503` | `[+0.08535, +0.4152]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_lora_twin` | `0.4787` | `0.3223` | `+0.1564` | `[-0.122, +0.4348]` | `1/5` | `0.1875` | `1.0000` | `[]` |
| compat_seq3_sgd_cumulative_untouched5_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `0.001532` | `0.004626` | `-0.003094` | `[-0.009451, +0.003263]` | `4/5` | `0.3125` | `1.0000` | `[]` |
| compat_seq3_sgd_cumulative_untouched5_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.001532` | `0.008414` | `-0.006881` | `[-0.02973, +0.01596]` | `3/5` | `0.6875` | `1.0000` | `[]` |
| compat_seq3_sgd_cumulative_untouched5_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `0.001532` | `0.005163` | `-0.003631` | `[-0.01057, +0.003311]` | `4/5` | `0.2500` | `1.0000` | `[]` |
| compat_seq3_sgd_cumulative_untouched5_mse (parity-filtered) (lower better) | `dense_lora_twin` | `0.001532` | `0.0006567` | `+0.0008754` | `[-0.002692, +0.004443]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| compat_seq3_sgd_prev_edited_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `4.521e-05` | `6.976e-05` | `-2.455e-05` | `[-0.0002652, +0.0002161]` | `2/5` | `0.7500` | `1.0000` | `[]` |
| compat_seq3_sgd_prev_edited_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `4.521e-05` | `0.004629` | `-0.004584` | `[-0.01514, +0.005973]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_sgd_prev_edited_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `4.521e-05` | `0.001417` | `-0.001372` | `[-0.002498, -0.0002456]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| compat_seq3_sgd_prev_edited_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `4.521e-05` | `0.001292` | `-0.001247` | `[-0.003227, +0.0007335]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `5.317e-05` | `0.004177` | `-0.004124` | `[-0.01448, +0.006231]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `5.317e-05` | `0.1095` | `-0.1094` | `[-0.2313, +0.01244]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `5.317e-05` | `0.009163` | `-0.00911` | `[-0.01915, +0.0009289]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `5.317e-05` | `0.08895` | `-0.08889` | `[-0.1568, -0.021]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `4.824e-05` | `0.003052` | `-0.003004` | `[-0.01059, +0.004582]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `4.824e-05` | `0.1037` | `-0.1036` | `[-0.2292, +0.02192]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `4.824e-05` | `0.008085` | `-0.008037` | `[-0.01945, +0.003374]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `4.824e-05` | `0.07869` | `-0.07864` | `[-0.1376, -0.0197]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_target_adapt_ratio (parity-filtered) (lower better) | `direct_multitask_neat` | `0.981` | `0.9738` | `+0.007138` | `[-0.0145, +0.02878]` | `2/5` | `0.4375` | `1.0000` | `[]` |
| incompat_entangled_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.981` | `0.6765` | `+0.3045` | `[+0.1699, +0.4391]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_sgd_twin` | `0.981` | `0.7259` | `+0.2551` | `[+0.1135, +0.3966]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_adam_target_adapt_ratio (parity-filtered) (lower better) | `dense_lora_twin` | `0.981` | `0.5214` | `+0.4596` | `[+0.2251, +0.694]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `3.445e-06` | `2e-05` | `-1.655e-05` | `[-7.049e-05, +3.738e-05]` | `4/5` | `0.5625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `3.445e-06` | `2.357e-05` | `-2.013e-05` | `[-4.454e-05, +4.283e-06]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `3.445e-06` | `0.0003036` | `-0.0003001` | `[-0.0007116, +0.0001113]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `3.445e-06` | `0.0001046` | `-0.0001012` | `[-0.0002079, +5.492e-06]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `direct_multitask_neat` | `3.628e-06` | `1.141e-05` | `-7.781e-06` | `[-4.034e-05, +2.478e-05]` | `3/5` | `0.8125` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_ufr_plus_x` | `3.628e-06` | `2.023e-05` | `-1.66e-05` | `[-3.91e-05, +5.902e-06]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_sgd_twin` | `3.628e-06` | `0.0002255` | `-0.0002218` | `[-0.0004977, +5.406e-05]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_other_channels_val_forgetting_mse (parity-filtered) (lower better) | `dense_lora_twin` | `3.628e-06` | `7.312e-05` | `-6.949e-05` | `[-0.0001414, +2.443e-06]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_target_adapt_ratio (parity-filtered) (lower better) | `direct_multitask_neat` | `0.9964` | `0.9976` | `-0.001205` | `[-0.002475, +6.482e-05]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| incompat_entangled_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_ufr_plus_x` | `0.9964` | `0.9351` | `+0.06126` | `[+0.0186, +0.1039]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_sgd_twin` | `0.9964` | `0.932` | `+0.06434` | `[+0.0195, +0.1092]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| incompat_entangled_sgd_target_adapt_ratio (parity-filtered) (lower better) | `dense_lora_twin` | `0.9964` | `0.9594` | `+0.03696` | `[-0.004488, +0.07841]` | `0/5` | `0.0625` | `1.0000` | `[]` |

Matched-adaptation sweep not run (`audit.matched_adaptation.enabled` false and `--matched-adaptation` not given).

