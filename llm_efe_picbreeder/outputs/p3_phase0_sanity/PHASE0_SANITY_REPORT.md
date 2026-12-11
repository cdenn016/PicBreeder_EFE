# Paper 3 Phase 0 Pre-Flight Sanity & Causal Atom Curation Report (Table A1)

- **Timestamp (UTC):** `2026-12-10T03:19:39Z`
- **Hardware / Runtime:** CPU-only (`num_threads=6`, `USE_TF=0`, `local_files_only=True`)
- **WikiText-2 Source:** `Salesforce/wikitext:wikitext-2-raw-v1 (strict train vs val+test)`
- **Zero-Leakage SHA-256 Hash Audit (Suite A / B1 / B2):** `total_overlap = 0` (`PASS = True`)
- **Total Wall Time:** `270.5 s` (`4.51 min`)
- **Overall Phase 0 Go / No-Go Verdict:** **`GO`**

## Table A1 — Live Phase 0 Pre-Flight Gates (`Gemma-3-1B` & `Gemma-2-2B`)

| Gate / Metric | `google/gemma-3-1b-pt` (`L17`, `GS2 16k`, `apply_b_dec=False`) | `google/gemma-2-2b` (`L20`, `Matryoshka 32k`, `apply_b_dec=True`) | Required Go Threshold |
| :--- | :---: | :---: | :---: |
| Content `||h^(l)||_2` Mean (FP32) | `16040.0` | `359.9` | Scale-invariant |
| [A1] FP32 Unperturbed `max|Δ|` | `0.000e+00` | `0.000e+00` | `< 1e-4` (`0.000e+00`) |
| [A2] FP32 Grafted (10%) `max|Δ|` | `0.000e+00` | `0.000e+00` | `< 1e-4` (`0.000e+00`) |
| [B] FP32 Last-4 Slice `max|Δ|` | `0.000e+00` | `0.000e+00` | `< 1e-4` (`0.000e+00`) |
| [C] FP32 Autograd `max|Δg|` | `0.000e+00` | `0.000e+00` | `< 1e-4` (`0.000e+00`) |
| [D] KV-Cache 12-Tok Exact Match | `24/24` (`True`) | `24/24` (`True`) | `100%` exact |
| Whitening `cos` (`L_hook` raw → white) | `0.9896 → -0.0025` | `0.7966 → -0.0026` | `|white| < 0.05` |
| Curated `K=8` Mutual Coherence `μ(D)` | `0.2429` (Gersh. `1.643`) | `0.1595` (Gersh. `1.455`) | `< 0.25` (`<= 1.66`) |
| Curated `K=8` Causal Lift (`min` / `mean`) | `+0.0750` / `+0.1010` | `+0.0347` / `+0.1065` | All `8/8 > 0` |
| Curated Single-Atom Max WikiText-2 KL | `0.01430` (PPL `1.0388x`) | `0.00946` (PPL `1.0048x`) | Finite, bounded |
| Lossless `LayerizedDAG` Port `max|Δ|` | `1.07e-06` | `7.15e-07` | `<= 1e-5` |
| Bitwise Dormant Off-Topic KL (`WikiText-2`) | `0.0e+00` (Cond. `0.00046` vs Static `0.01298`) | `0.0e+00` (Cond. `0.00017` vs Static `0.00656`) | Bitwise `0.0` |
| Live 8-Skill Unseen On-Trigger Lift (`128` prompts) | `+0.0030` (`6/8` pos, win `47%`) | `+0.0046` (`6/8` pos, win `41%`) | `> 0.0` |
| Null-Anchor BALD Active / Noise Ratio | `63.1×` (`0.4890` vs `0.00775`) | `125.0×` (`0.9686` vs `0.00775`) | `> 10×` |
| Exact `float64` Loewner Min Eigenvalue | `-8.17e-16` (monotone `True`) | `-3.45e-16` (monotone `True`) | `>= -1e-12` |
| Live Step-1 Row-0 Awaken (Adam vs SGD) | `100.0%` vs `0.0%` | `100.0%` vs `0.0%` | Adam `>=90%`, SGD `<=10%` |
| Live Step-2 Upstream Cascade (Adam vs SGD) | `100.0%` vs `2.9%` (`135×`) | `100.0%` vs `2.9%` (`127×`) | Adam `>=50%`, SGD `<=10%` |
| Live `Sparse-DAG` Untouched-Channel Drift | `0.00e+00` | `0.00e+00` | Exact `0.0` |
| **Model Verdict** | **`GO`** (`94.9s`) | **`GO`** (`174.5s`) | **`GO`** |

## Curated `K = 8` Causal Output-Score SAE Atom Banks

### `google/gemma-3-1b-pt` (`google/gemma-scope-2-1b-pt`, `apply_b_dec=False`)

| Slot | Skill | SAE Feature ID | Causal Lift (`Δℓ`) | Off-Topic KL | Off-Topic PPL Ratio | Top Logit-Lens Tokens |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `0` | `S1_astrophysics` | `582` | `+0.1021` | `0.01362` | `1.0227×` | `experimentally, experimental, oyloxy, simulated, preliminary` |
| `1` | `S2_legal_statutory` | `1608` | `+0.1129` | `0.01034` | `0.9665×` | `Judge, Justices, justices, Judge, Court` |
| `2` | `S3_biomedical_clinical` | `341` | `+0.1272` | `0.00650` | `1.0220×` | `enables, facilitates, enhances, ensures, allows` |
| `3` | `S4_systems_algorithms` | `441` | `+0.0961` | `0.01357` | `1.0295×` | `voltage, electrical, circuitry, actuator, sensors` |
| `4` | `S5_ecological_botanical` | `603` | `+0.0831` | `0.01036` | `1.0371×` | `particles, particulates, impurities, contaminants, debris` |
| `5` | `S6_macroeconomic_finance` | `102` | `+0.0750` | `0.01430` | `1.0388×` | `payments, money, funds, monies, cash` |
| `6` | `S7_historiographic` | `4519` | `+0.1136` | `0.01343` | `1.0086×` | `neoliberal, discursive, discourses, narratives, tropes` |
| `7` | `S8_formal_logic_math` | `3011` | `+0.0978` | `0.00639` | `0.9894×` | `proof, Proof, evidence, proofs, Proof` |

### `google/gemma-2-2b` (`chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40`, `apply_b_dec=True`)

| Slot | Skill | SAE Feature ID | Causal Lift (`Δℓ`) | Off-Topic KL | Off-Topic PPL Ratio | Top Logit-Lens Tokens |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `0` | `S1_astrophysics` | `109` | `+0.1146` | `0.00766` | `0.9888×` | `signal, hardware, digital, optical, circuitry` |
| `1` | `S2_legal_statutory` | `3341` | `+0.0347` | `0.00783` | `0.9993×` | `courtroom, court, courts, legal, lawyers` |
| `2` | `S3_biomedical_clinical` | `25` | `+0.1515` | `0.00703` | `0.9892×` | `treatment, drugs, doses, therapy, drug` |
| `3` | `S4_systems_algorithms` | `174` | `+0.1595` | `0.00727` | `0.9994×` | `efficient, easier, easy, reliable, efficiently` |
| `4` | `S5_ecological_botanical` | `3875` | `+0.0628` | `0.00538` | `1.0048×` | `wood, timber, Wood, Wood, wood` |
| `5` | `S6_macroeconomic_finance` | `6904` | `+0.0932` | `0.00570` | `1.0001×` | `currency, Currency, currencies, Currency, currency` |
| `6` | `S7_historiographic` | `3240` | `+0.0967` | `0.00541` | `0.9777×` | `databases, database, registers, records, Database` |
| `7` | `S8_formal_logic_math` | `20` | `+0.1389` | `0.00946` | `0.9951×` | `conflits, default, vertes, instance, comportement` |

