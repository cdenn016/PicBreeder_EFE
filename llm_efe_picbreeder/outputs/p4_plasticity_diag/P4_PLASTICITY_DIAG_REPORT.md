## Pre-Audit Verbatim-Split Diagnostic (Superseded)

> **Do not use this report for claims.** This diagnostic ran on the pre-fix, leaky verbatim train/eval splits, where evaluation continuations repeated training continuations verbatim. That leak is why seed 42 below shows CurT1 of about 79% to 85% (SAE 0.793, KV 0.855) and a GO recommendation, while the clean disjoint-split 5-seed runs give 37% to 41% (CurT1 0.37 to 0.41). The numbers, the Paper 3 anchors it compares against (pre-fix, unverified) and the recommendation below are kept only as a historical record.
>
> For the current, audited results see PLASTICITY_README.md and the clean 5-seed runs (scripts/run_p4_all_gemma3.py, scripts/run_p4_all_gemma2.py).

---

# Paper 4 Plasticity Frontier and SAE Dark-Matter Diagnostic Report (Gemma-3-1B, Seed 42)

- **Timestamp (UTC):** `2026-12-08T17:09:02Z`
- **Model:** `google/gemma-3-1b-pt` (BF16 CPU, `num_threads=8`, `USE_TF=0`)
- **Benchmark:** Exact Paper 3 Suite B2 continual stream (`T0 -> T1..T6`, Seed 42) with SHA-256 zero-leakage verification (`total_overlap=0`, `PASS=True`)
- **Gemma Scope 2 SAEs:** `google/gemma-scope-2-1b-pt`, 16k `l0_medium`, `apply_b_dec=False`, layers `L13`, `L17`, `L22`
- **Windows BF16 Sanity-Retry Guard:** `calls=946`, `triggered=1`, `2-pass_consensus=1`, `fp32_fallbacks=0`
- **Total Wall Time:** `3250.4 s` (`54.17 min`)
- **Diagnostic Figure:** `llm_efe_picbreeder/outputs/p4_plasticity_diag/figures/p4_plasticity_frontier.png`

## Executive Diagnosis and Paper 4 Recommendation

- **Paper 4 Recommendation:** **`GO (Paper 4 Dual-Track: Both Task-Adaptive SAE Grafting and Trigger-Gated KV Exceed >=70% Plasticity with Near-Zero Forgetting and WikiPPL <= 1.02x)`**
- **Primary Root Cause of Paper 3's 25.5% Ceiling:** Expanding radius alone up to rho=2.0 on Paper 3's fixed K=8 atoms and 16D whitening raised CurT1 only to 0.263 (Sparse-DAG UFR) and 0.319 (Dense MLP 1216). Replacing the 16D read bottleneck with full-residual read at K=8 yielded 0.365, while recruiting task-adaptive Gemma Scope 2 SAE atoms scaled monotonically from m=16 (0.469) to m=64 (0.689) to m=256 (0.793) at L17 and reached 0.723 across L13+L17+L22 (m=64/layer). Lifting the SAE-span write constraint at matched trigger dormancy raised L17 CurT1 to 0.789 (rank-1) and 0.849 (rank-4), and L13+L17+L22 to 0.852 (rank-1) and 0.855 (rank-4), with 48.9% of the L17 rank-4 edit norm lying outside the top-256 task SAE atoms (72.1% outside active SAE support).
- **Best SAE-Span Continual Arm:** `l2a_dyn_sae_mod_m256_rho100` (`CurT1=0.793`, `FinalT1=0.790`, `BWT=-0.0020`, `FgtKL=0.04009`, `WikiKL=0.00018`, `maxPPL=1.0002x`)
- **Best Trigger-Gated Free-Residual Arm:** `l3b_multilayer_kv_r4` (`CurT1=0.855`, `FinalT1=0.857`, `BWT=+0.0007`, `FgtKL=0.15525`, `WikiKL=0.00132`, `maxPPL=1.0107x`)
- **High-Plasticity UFR Modularity Test (Lever 2b):** Inside the exact same 384-atom SAE bank with all weights unfrozen under continual Adam (m=64, rho=1.00), block-structured Shared UFR achieved CurT1=0.507, FinalT1=0.345, BWT=-0.1611, FgtKL=3.70258, versus matched-edge Random Sparse-Mask (CurT1=0.576, FinalT1=0.224, BWT=-0.3512, FgtKL=4.60831, 1.24x higher FgtKL) and Shared Dense MLP (CurT1=0.720, FinalT1=0.329, BWT=-0.3906, FgtKL=5.60277, 1.51x higher FgtKL).

## Table 1. Full 3-Lever Continual Diagnostic Results vs. Paper 3 Seed-42 Anchors (`T1..T6`)

| Block | Arm | Active Params | Cur Top-1 | Final Top-1 | Cur Lift | `BWT` Top-1 | Forget KL | `T6` `WikiKL` | Max `Wiki` PPL | `T6` Int-32 | Orth Leak | Rel `||dh||/||h||` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3_ref` | `p3_ufr_adam` | `43` | `0.255` | `0.258` | `+0.007` | `+0.0029` | `0.00099` | `0.00063` | `1.0011x` | `0.594` | `0.000` | `n/a` |
| `P3_ref` | `p3_random_sparse_mask` | `89` | `0.255` | `0.257` | `+0.009` | `+0.0016` | `0.00119` | `0.00063` | `1.0083x` | `0.594` | `0.000` | `n/a` |
| `P3_ref` | `p3_dense_mlp_1216` | `1208` | `0.260` | `0.260` | `+0.177` | `+0.0000` | `0.01559` | `0.00121` | `1.0032x` | `0.594` | `0.000` | `n/a` |
| `P3_ref` | `p3_dense_mlp_9220` | `9230` | `0.259` | `0.257` | `+0.220` | `-0.0020` | `0.01922` | `0.00108` | `1.0054x` | `0.594` | `0.000` | `n/a` |
| `P3_ref` | `p3_loreft_r1` | `2305` | `0.479` | `0.309` | `+2.442` | `-0.1732` | `1.05062` | `0.21851` | `1.1172x` | `0.562` | `0.999` | `n/a` |
| `P3_ref` | `p3_loreft_r4` | `9220` | `0.544` | `0.341` | `+2.953` | `-0.2028` | `1.22114` | `0.24578` | `1.3357x` | `0.594` | `0.998` | `n/a` |
| `P3_ref` | `p3_continual_olora_qv` | `114688` | `0.805` | `0.447` | `+4.374` | `-0.3577` | `1.80544` | `0.08780` | `1.1610x` | `0.469` | `1.000` | `n/a` |
| `P3_ref` | `p3_continual_lora_qv` | `114688` | `0.858` | `0.517` | `+4.601` | `-0.3480` | `2.57294` | `0.20465` | `1.4014x` | `0.531` | `1.000` | `n/a` |
| `Lever1` | `l1_ufr_rho015` | `43` | `0.257` | `0.258` | `+0.053` | `+0.0016` | `0.01530` | `0.00002` | `1.0001x` | `0.594` | `0.000` | `0.011` |
| `Lever1` | `l1_ufr_rho040` | `43` | `0.258` | `0.254` | `+0.209` | `-0.0036` | `0.06868` | `0.00003` | `1.0004x` | `0.594` | `0.000` | `0.041` |
| `Lever1` | `l1_ufr_rho100` | `43` | `0.263` | `0.253` | `+0.351` | `-0.0098` | `0.17254` | `0.00004` | `1.0013x` | `0.594` | `0.000` | `0.057` |
| `Lever1` | `l1_ufr_rho200` | `43` | `0.260` | `0.253` | `+0.425` | `-0.0075` | `0.25931` | `0.00006` | `1.0004x` | `0.594` | `0.000` | `0.069` |
| `Lever1` | `l1_mlp1216_rho015` | `1208` | `0.270` | `0.258` | `+0.376` | `-0.0114` | `0.16507` | `0.00002` | `1.0000x` | `0.594` | `0.000` | `0.004` |
| `Lever1` | `l1_mlp1216_rho040` | `1208` | `0.296` | `0.262` | `+0.651` | `-0.0335` | `0.41657` | `0.00003` | `1.0003x` | `0.594` | `0.000` | `0.005` |
| `Lever1` | `l1_mlp1216_rho100` | `1208` | `0.307` | `0.260` | `+0.781` | `-0.0465` | `0.55775` | `0.00006` | `1.0011x` | `0.594` | `0.000` | `0.056` |
| `Lever1` | `l1_mlp1216_rho200` | `1208` | `0.319` | `0.262` | `+0.839` | `-0.0570` | `0.74231` | `0.00006` | `1.0018x` | `0.594` | `0.000` | `0.140` |
| `Lever2a` | `l2a_dyn_sae_mod_m8_rho100` | `62652` | `0.365` | `0.365` | `+1.245` | `+0.0000` | `0.00433` | `0.00006` | `1.0012x` | `0.594` | `0.000` | `0.239` |
| `Lever2a` | `l2a_dyn_sae_mod_m16_rho040` | `63036` | `0.438` | `0.439` | `+1.696` | `+0.0016` | `0.00423` | `0.00010` | `1.0000x` | `0.594` | `0.000` | `0.256` |
| `Lever2a` | `l2a_dyn_sae_mod_m16_rho100` | `63036` | `0.469` | `0.469` | `+1.813` | `+0.0003` | `0.00388` | `0.00015` | `1.0002x` | `0.594` | `0.000` | `0.236` |
| `Lever2a` | `l2a_dyn_sae_mod_m64_rho040` | `65340` | `0.654` | `0.654` | `+3.347` | `+0.0010` | `0.01521` | `0.00018` | `1.0030x` | `0.562` | `0.000` | `0.272` |
| `Lever2a` | `l2a_dyn_sae_mod_m64_rho100` | `65340` | `0.689` | `0.688` | `+3.471` | `-0.0010` | `0.01172` | `0.00020` | `1.0022x` | `0.562` | `0.000` | `0.303` |
| `Lever2a` | `l2a_dyn_sae_mod_m256_rho040` | `74556` | `0.772` | `0.770` | `+3.995` | `-0.0023` | `0.04824` | `0.00045` | `1.0016x` | `0.594` | `0.000` | `0.289` |
| `Lever2a` | `l2a_dyn_sae_mod_m256_rho100` | `74556` | `0.793` | `0.790` | `+4.121` | `-0.0020` | `0.04009` | `0.00018` | `1.0002x` | `0.594` | `0.000` | `0.348` |
| `Lever2b` | `l2b_dyn_sae_shared_ufr` | `3840` | `0.507` | `0.345` | `+2.431` | `-0.1611` | `3.70258` | `0.00005` | `1.0001x` | `0.594` | `0.000` | `0.803` |
| `Lever2b` | `l2b_dyn_sae_shared_randsparse` | `3840` | `0.576` | `0.224` | `+2.986` | `-0.3512` | `4.60831` | `0.00006` | `1.0002x` | `0.594` | `0.000` | `0.794` |
| `Lever2b` | `l2b_dyn_sae_shared_dense` | `23040` | `0.720` | `0.329` | `+3.620` | `-0.3906` | `5.60277` | `0.00007` | `1.0015x` | `0.594` | `0.000` | `0.802` |
| `Lever3a` | `l3a_multilayer_sae_m64` | `196020` | `0.723` | `0.723` | `+3.536` | `+0.0000` | `0.15458` | `0.00107` | `1.0081x` | `0.625` | `0.000` | `0.232` |
| `Lever3b` | `l3b_kv_free_r1_l17` | `20754` | `0.789` | `0.788` | `+4.173` | `-0.0007` | `0.04052` | `0.00017` | `1.0021x` | `0.562` | `0.475` | `0.216` |
| `Lever3b` | `l3b_kv_free_r4_l17` | `62244` | `0.849` | `0.850` | `+4.375` | `+0.0023` | `0.04672` | `0.00027` | `1.0005x` | `0.594` | `0.489` | `0.228` |
| `Lever3b` | `l3b_multilayer_kv_r1` | `62262` | `0.852` | `0.850` | `+4.303` | `-0.0007` | `0.21038` | `0.00130` | `1.0104x` | `0.562` | `0.486` | `0.127` |
| `Lever3b` | `l3b_multilayer_kv_r4` | `186732` | `0.855` | `0.857` | `+4.423` | `+0.0007` | `0.15525` | `0.00132` | `1.0107x` | `0.562` | `0.493` | `0.120` |

## Table 2. SAE Dark-Matter Projection and Reconstruction Audit (Free-Residual Controls)

| Arm | Layer | Rel Edit Norm | Proj in `m=8` | Proj in `m=16` | Proj in `m=64` | Proj in `m=256` | Proj in Active SAE Support | Dark Matter Outside `m=256` | SAE Delta Recon Ratio | Base -> Grafted SAE Dark Matter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `l3b_kv_free_r1_l17` | `L17` | `0.274` | `0.082` | `0.136` | `0.272` | `0.525` | `0.273` | `0.475` | `1.170` | `0.099 -> 0.340` (`+0.240`) |
| `l3b_kv_free_r4_l17` | `L17` | `0.296` | `0.083` | `0.128` | `0.269` | `0.511` | `0.279` | `0.489` | `1.113` | `0.099 -> 0.320` (`+0.221`) |
| `l3b_multilayer_kv_r1` | `L13` | `0.101` | `0.099` | `0.144` | `0.272` | `0.506` | `0.285` | `0.494` | `1.571` | `0.067 -> 0.178` (`+0.112`) |
| `l3b_multilayer_kv_r1` | `L17` | `0.155` | `0.084` | `0.147` | `0.277` | `0.514` | `0.250` | `0.486` | `0.892` | `0.099 -> 0.193` (`+0.094`) |
| `l3b_multilayer_kv_r1` | `L22` | `0.214` | `0.085` | `0.121` | `0.234` | `0.477` | `0.255` | `0.523` | `1.162` | `0.139 -> 0.259` (`+0.120`) |
| `l3b_multilayer_kv_r4` | `L13` | `0.112` | `0.086` | `0.134` | `0.260` | `0.499` | `0.280` | `0.501` | `1.893` | `0.067 -> 0.258` (`+0.191`) |
| `l3b_multilayer_kv_r4` | `L17` | `0.205` | `0.102` | `0.135` | `0.271` | `0.507` | `0.255` | `0.493` | `1.178` | `0.099 -> 0.287` (`+0.188`) |
| `l3b_multilayer_kv_r4` | `L22` | `0.216` | `0.090` | `0.122` | `0.238` | `0.481` | `0.251` | `0.519` | `1.204` | `0.139 -> 0.291` (`+0.152`) |

## Table 3. Step-`T6` 48-Token KV-Cached Blind Generation Audit (`Pythia-160M` and `GPT-2`)

| Arm | `Pythia-160M` Z (`Delta Base`) | `Pythia` On/Off `ME-PPL` | `Pythia` Collapse | `GPT-2` Z (`Delta Base`) | `GPT-2` On/Off `ME-PPL` | On `rep3` | Off Exact Match | Blind Fluency Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `+4.334` (`+0.000`) | `27.3` / `29.5` | `0.0%` | `+3.060` (`+0.000`) | `18.8` / `18.4` | `0.227` | `100.0%` | `50.0%` |
| `p3_ufr_adam` | `+4.343` (`+0.009`) | `25.9` / `29.3` | `0.0%` | `+3.055` (`-0.005`) | `18.0` / `18.2` | `0.243` | `62.5%` | `37.5%` |
| `p3_loreft_r4` | `+4.730` (`+0.396`) | `29.6` / `36.3` | `0.0%` | `+3.301` (`+0.241`) | `16.3` / `23.4` | `0.306` | `0.0%` | `25.0%` |
| `p3_continual_olora_qv` | `+4.680` (`+0.346`) | `32.2` / `31.0` | `0.0%` | `+3.398` (`+0.338`) | `20.3` / `20.1` | `0.271` | `12.5%` | `37.5%` |
| `p3_continual_lora_qv` | `+4.804` (`+0.470`) | `28.7` / `29.5` | `0.0%` | `+3.077` (`+0.017`) | `16.3` / `19.5` | `0.575` | `12.5%` | `0.0%` |
| `l2a_dyn_sae_mod_m256_rho100` | `+4.667` (`+0.333`) | `33.4` / `29.5` | `0.0%` | `+3.374` (`+0.314`) | `23.2` / `18.4` | `0.262` | `100.0%` | `50.0%` |
| `l2b_dyn_sae_shared_ufr` | `+4.392` (`+0.058`) | `40.9` / `29.5` | `0.0%` | `+3.047` (`-0.013`) | `24.7` / `18.4` | `0.216` | `100.0%` | `37.5%` |
| `l3a_multilayer_sae_m64` | `+4.169` (`-0.165`) | `45.8` / `29.4` | `0.0%` | `+3.233` (`+0.173`) | `30.9` / `18.4` | `0.262` | `87.5%` | `37.5%` |
| `l3b_kv_free_r4_l17` | `+5.000` (`+0.666`) | `36.2` / `29.5` | `0.0%` | `+3.395` (`+0.335`) | `22.2` / `18.4` | `0.329` | `100.0%` | `37.5%` |
| `l3b_multilayer_kv_r4` | `+4.719` (`+0.385`) | `34.7` / `29.5` | `0.0%` | `+3.213` (`+0.153`) | `20.7` / `18.4` | `0.306` | `100.0%` | `37.5%` |

## Key Analytical Conclusions

1. **Lever 1 (Radius Headroom Alone at Fixed `K=8`):** Fixed K=8 atoms with 16D whitening saturate well below LoReFT-r4 (0.544) even at rho=2.0 (peak CurT1 = 0.263 for Sparse-DAG UFR, 0.319 for Dense MLP 1216). Thus Paper 3's 25.5% ceiling was not merely a tight 0.0382 radius cap; fixed K=8 atoms and 16D read bottleneck both bind tightly.
2. **Lever 2a (Dynamic Task-Adaptive SAE Recruitment at `L17`):** Task-adaptive differential SAE recruitment at L17 (rho=1.00) climbed cleanly with atom budget: m=8 (0.365) -> m=16 (0.469) -> m=64 (0.689) -> m=256 (0.793), keeping BWT near zero and WikiPPL <= 1.0002x.
3. **Lever 2b (Shared-Bank Unfrozen UFR Modularity vs. Random Sparse vs. Dense):** Inside the exact same 384-atom SAE bank with all weights unfrozen under continual Adam (m=64, rho=1.00), block-structured Shared UFR achieved CurT1=0.507, FinalT1=0.345, BWT=-0.1611, FgtKL=3.70258, versus matched-edge Random Sparse-Mask (CurT1=0.576, FinalT1=0.224, BWT=-0.3512, FgtKL=4.60831, 1.24x higher FgtKL) and Shared Dense MLP (CurT1=0.720, FinalT1=0.329, BWT=-0.3906, FgtKL=5.60277, 1.51x higher FgtKL).
4. **Lever 3 (Multi-Layer Grafting and SAE Dark-Matter Control):** Multi-layer SAE grafting (L13+L17+L22, m=64/layer, rho=0.50) reached CurT1=0.723 (FinalT1=0.723). At matched trigger dormancy, unconstrained residual writes reached CurT1=0.789 (L17 r1), 0.849 (L17 r4), 0.852 (L13+L17+L22 r1), and 0.855 (L13+L17+L22 r4), demonstrating both a quantifiable SAE dark-matter efficiency gap (26.9% of L17 r4 edit norm lies in top-64 SAE atoms, 51.1% in top-256) and a Pareto-dominant continual frontier over 8-layer LoRA (CurT1=0.858, FinalT1=0.517, FgtKL=2.573) and O-LoRA (CurT1=0.805, FinalT1=0.447, FgtKL=1.805).

