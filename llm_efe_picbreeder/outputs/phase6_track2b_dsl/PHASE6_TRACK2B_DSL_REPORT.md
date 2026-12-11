# Phase 6 / Track 2B (`Substrate B2`) Report: Zero-Template Executable Program AST-DAG in Frozen LLM+SAE Space

**Timestamp (UTC):** `2026-12-10T23:49:08Z`  
**Frozen Teacher:** `google/gemma-3-1b-pt` (`L17`, Trunc 18L, BF16, 6 physical CPU threads) + `google/gemma-scope-2-1b-pt` (`16k` JumpReLU, `apply_b_dec_to_input=False`)  
**Read-Only Phase-0 Artifact:** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/whitening_and_concepts.pt`  
**Concept Bank Filtering (in-script):** `256 -> 241` semantic concepts (`15` BPE suffix/fragment features filtered; `12` SAE negative controls retained)  
**Matched Seeds:** `[42, 137, 256, 512, 1024]` (`ddof=1` across seeds; `ddof=0` inside `u_EoT^sd`)  
**Total Wall-Clock Time:** `5926.5 s` (`98.78 min`)  
**Phase 6 Go / No-Go Verdict:** **`CONDITIONAL_GO`**

---

## 1. Phase 6 Go / No-Go Gate Evaluation

| Gate Criterion | Status | Observed Value |
| :--- | :---: | :--- |
| Zero natural-language string literals / English words / comments | **PASS** | `100%` of archive elites passed `check_zero_english_and_literals` |
| Exact Eval & `V=2` Forward-Pass Parity (`Cascading == Flat == Direct`) | **PASS** | `5/5` seeds exact match (`2176` evals / `4352` passes) |
| Positive Concept Emergence under `V_audit=5` AST $\alpha$-Renaming + Seed-Jitter EoT (`> Random Null`) | **PASS** | Cascading `9.20` vs. Null `4.80` valid niches (Trace-Only: `9.20`) |
| Degenerate / Constant-Loop Rate `< 10%` | **PASS** | Archive `0.00%`, Final Pop `5.62%` |
| Smooth Continuous $\theta_{\text{const}}$ $\mathrm{Fact}(r)$ > Random AST Null | **FAIL** | Cascading `0.1974` vs. Random Null `0.2894` |
| Smooth Continuous $\theta_{\text{const}}$ $\mathrm{Fact}(r)$ > Direct-Goal AST | **PASS** | Cascading `0.1974` vs. Direct-Goal `0.1821` |

![Phase 6 Track 2B Overview](figures/phase6_track2b_dsl.png)

---

## 2. Appendix Table A2: 5-Seed Track-2B Benchmark (`mean ± SD`, `ddof=1`)

| Metric | Cascading AST + Stitch | Flat Branching AST | Direct-Goal AST | Random AST Null |
| :--- | :---: | :---: | :---: | :---: |
| **Valid Occupied Niches (`V_audit=5`)** | **9.20 ± 1.30** | 8.80 ± 0.84 | 1.00 ± 0.00 | 4.80 ± 0.84 |
| **Execution-Trace-Only Valid Niches (`V_audit=5`)** | **9.20 ± 1.30** | 8.80 ± 0.84 | 1.00 ± 0.00 | 4.80 ± 0.84 |
| **Archive Max $u_{\text{detail,EoT}}$ (`V=2`)** | **0.939 ± 0.006** | 0.952 ± 0.008 | 0.942 ± 0.012 | 0.778 ± 0.063 |
| **Archive Top-8 $u_{\text{detail,EoT}}$ (`V=2`)** | **0.831 ± 0.026** | 0.829 ± 0.043 | 0.942 ± 0.012 | 0.566 ± 0.044 |
| **Verified Max $u_{\text{detail,EoT}}$ (`V_audit=5`)** | **0.873 ± 0.037** | 0.910 ± 0.017 | 0.839 ± 0.039 | 0.702 ± 0.085 |
| **Verified Top-8 $u_{\text{detail,EoT}}$ (`V_audit=5`)** | **0.765 ± 0.020** | 0.778 ± 0.044 | 0.839 ± 0.039 | 0.503 ± 0.061 |
| **Trace-Only Top-8 $u_{\text{detail}}$ (`V_audit=5`)** | **0.261 ± 0.049** | 0.250 ± 0.043 | 0.167 ± 0.100 | 0.299 ± 0.012 |
| **Multi-View `V_audit=5` FP Rate** | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| **Archive Degenerate/Constant-Loop Rate** | **0.000 ± 0.000** | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| **Final Pop Degenerate/Constant-Loop Rate** | **0.056 ± 0.078** | 0.163 ± 0.051 | 0.144 ± 0.090 | 0.069 ± 0.046 |
| **Whitened Covariance `eRank`** | 5.15 ± 0.85 | 4.48 ± 0.66 | 1.00 ± 0.00 | 3.35 ± 0.66 |
| **Vendi Score (`qVS`)** | 1.36 ± 0.06 | 1.36 ± 0.05 | 1.00 ± 0.00 | 1.24 ± 0.04 |
| **KoLeo Entropy** | -2.002 ± 1.159 | -1.580 ± 0.169 | 0.000 ± 0.000 | -1.322 ± 0.112 |
| **Lag-10 Revisit Rate** | 0.859 ± 0.040 | 0.897 ± 0.063 | 0.950 ± 0.025 | 0.000 ± 0.000 |
| **Continuous $\theta_{\text{const}}$ $\mathrm{Fact}(r)$ (Eq. M9)** | **0.1974 ± 0.0373** | 0.1898 ± 0.0230 | 0.1821 ± 0.0367 | 0.2894 ± 0.0795 |
| **$\theta_{\text{const}}$ Path Straightness** | 0.113 ± 0.007 | 0.118 ± 0.006 | 0.114 ± 0.004 | 0.130 ± 0.009 |
| **$\theta_{\text{const}}$ Valid Sweep Fraction** | 0.867 ± 0.139 | 0.800 ± 0.183 | 0.800 ± 0.274 | 0.860 ± 0.080 |
| **5-Step ISTA Verified Concept Rate** | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **5-Step ISTA Code Cosine Agreement** | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

### Paired 5-Seed Statistical Comparisons (Exact $2^5$ Sign-Flip & 10k Paired Bootstrap 95% CI)

| Comparison | Metric | Mean Diff (`A - B`) | Paired Wins | Exact $p_{\text{two}}$ | Exact $p_{\text{one}}$ | 95% Bootstrap CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `casc_vs_flat` | `valid_occupied_niches_v5` | `+0.4000` | `2/5` | `0.8750` | `0.4375` | `[-2.1748, +2.9748]` |
| `casc_vs_flat` | `v5_max_u_detail_eot` | `-0.0371` | `2/5` | `0.2500` | `0.9062` | `[-0.1025, +0.0283]` |
| `casc_vs_flat` | `v5_top8_u_detail_eot` | `-0.0130` | `3/5` | `0.5625` | `0.7500` | `[-0.0676, +0.0415]` |
| `casc_vs_flat` | `archive_max_u_detail_eot` | `-0.0136` | `0/5` | `0.0625` | `1.0000` | `[-0.0270, -0.0002]` |
| `casc_vs_flat` | `archive_top8_u_detail_eot` | `+0.0017` | `3/5` | `1.0000` | `0.5000` | `[-0.0750, +0.0784]` |
| `casc_vs_flat` | `theta_sweep_fact_r` | `+0.0076` | `4/5` | `0.6875` | `0.3438` | `[-0.0541, +0.0693]` |
| `casc_vs_flat` | `vendi_score` | `-0.0018` | `2/5` | `0.9375` | `0.5625` | `[-0.0752, +0.0715]` |
| `casc_vs_flat` | `koleo_entropy` | `-0.4227` | `3/5` | `0.9375` | `0.5625` | `[-1.9797, +1.1343]` |
| `casc_vs_direct` | `valid_occupied_niches_v5` | `+8.2000` | `5/5` | `0.0625` | `0.0312` | `[+6.5811, +9.8189]` |
| `casc_vs_direct` | `v5_top8_u_detail_eot` | `-0.0735` | `0/5` | `0.0625` | `1.0000` | `[-0.1135, -0.0335]` |
| `casc_vs_direct` | `theta_sweep_fact_r` | `+0.0153` | `3/5` | `0.6875` | `0.3438` | `[-0.0565, +0.0871]` |
| `casc_vs_direct` | `theta_sweep_straightness` | `-0.0008` | `2/5` | `0.8125` | `0.6250` | `[-0.0102, +0.0086]` |
| `casc_vs_direct` | `vendi_score` | `+0.3589` | `5/5` | `0.0625` | `0.0312` | `[+0.2804, +0.4373]` |
| `casc_vs_direct` | `lag10_revisit_rate` | `-0.0904` | `5/5` | `0.0625` | `0.0312` | `[-0.1597, -0.0210]` |
| `casc_vs_null` | `valid_occupied_niches_v5` | `+4.4000` | `5/5` | `0.0625` | `0.0312` | `[+2.9843, +5.8157]` |
| `casc_vs_null` | `v5_max_u_detail_eot` | `+0.1710` | `5/5` | `0.0625` | `0.0312` | `[+0.0412, +0.3008]` |
| `casc_vs_null` | `v5_top8_u_detail_eot` | `+0.2616` | `5/5` | `0.0625` | `0.0312` | `[+0.1814, +0.3417]` |
| `casc_vs_null` | `v5_trace_only_top8_u_detail` | `-0.0379` | `2/5` | `0.2500` | `0.9062` | `[-0.1045, +0.0287]` |
| `casc_vs_null` | `theta_sweep_fact_r` | `-0.0920` | `1/5` | `0.1250` | `0.9688` | `[-0.1983, +0.0143]` |
| `casc_vs_null` | `archive_degenerate_rate` | `+0.0000` | `0/5` | `1.0000` | `1.0000` | `[+0.0000, +0.0000]` |

---

## 3. Two-Timescale Cascading Exaptation & `Stitch` Sub-AST Macro Reuse

- **Bursts Executed / Seed:** `4.00 ± 0.00`
- **Burst `#1` Retention:** `55.0% ± 20.9%`
- **True Outer-Only Cross-Concept Cascades:** `3.40 ± 2.07` final `#1` niches (`6.00` all-time niches, `36.0` total events)
- **In-Burst Concept Shifts (Cleanly Separated):** `0.60 ± 0.55` events
- **Multi-Hop Burst-to-Burst Chains:** `1.40 ± 1.14`
- **`Stitch` Macro Library Size:** `11.60 ± 0.55` extracted sub-AST macros/seed
- **`Stitch` Live Macro Calls / Elite:** `1.629` (live compression `1.609×`); **Lossless Compressed:** `2.079` calls/elite (`2.155×` compression, `462.5` MDL bits saved/seed)

---

## 4. Cross-Family Held-Out Transfer Audit (`Pythia-160M` & `GPT-2` DiffMean Probes)

| External Model Family | Arm | Elites Audited | Concepts | Mean Target z-Score | Positive-z % | Mean AUROC | $p_{\text{one}} (z>0)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-160m` | `cascading_ast_stitch` | 46 | 12 | `+0.722 ± 0.890` | `73.9%` | `0.662` | `0.0001` |
| `EleutherAI/pythia-160m` | `flat_ast_branching` | 44 | 11 | `+0.952 ± 0.927` | `81.8%` | `0.694` | `0.0001` |
| `EleutherAI/pythia-160m` | `direct_goal_ast` | 5 | 2 | `+0.698 ± 0.966` | `80.0%` | `0.666` | `0.0938` |
| `EleutherAI/pythia-160m` | `random_ast_null` | 24 | 8 | `+0.990 ± 0.796` | `83.3%` | `0.806` | `0.0001` |
| `openai-community/gpt2` | `cascading_ast_stitch` | 46 | 12 | `+0.692 ± 1.015` | `73.9%` | `0.646` | `0.0002` |
| `openai-community/gpt2` | `flat_ast_branching` | 44 | 11 | `+0.650 ± 0.944` | `75.0%` | `0.687` | `0.0001` |
| `openai-community/gpt2` | `direct_goal_ast` | 5 | 2 | `+0.005 ± 1.273` | `40.0%` | `0.531` | `0.5000` |
| `openai-community/gpt2` | `random_ast_null` | 24 | 8 | `+0.501 ± 1.082` | `58.3%` | `0.675` | `0.0161` |

---

## 5. Concrete Seed-42 Evolved Zero-Template Executable Programs & $\theta_{\text{const}}$ Trajectory

### Top-5 Seed-42 `cascading_ast_stitch` Elites (Zero English Words / Zero Templates)

#### Elite #1 — Concept `c232_arithmetic` (`V_audit=5 u_detail=0.878`, `margin=0.893`, `Trace-Only u_detail=0.176`, `nodes=23`, `gen=13`)
```text
AST + Trace: v0=cos((0.82*((1.08*t)-(0.9*1.7)))); v1=abs(((0.99*y)%(1.05*2.81))); v2=y+(0.49*((1.26*t)-2.3)); v3=sym((1.04*v2)); v4=(1.3*v1)%(0.95*v3); v5=v3-2.53; v6=(1.1*(0.79*y)*(0.79*y))>0?v0:(1.07*v5); z=(0.8*v6) + v4 => [6,6,6,5,0,0,0,2,4,4,2,1,3,4,5,6] | ***@@@@@|@@@@@@@@|@@@@@@@*|****++++|++======|@@@@@@@@|%%%%%%%%|****@@@@
8x8 Executed Cellular Grid:
  ***@@@@@
  @@@@@@@@
  @@@@@@@*
  ****++++
  ++======
  @@@@@@@@
  %%%%%%%%
  ****@@@@
```

#### Elite #2 — Concept `c061_Dublin` (`V_audit=5 u_detail=0.851`, `margin=0.854`, `Trace-Only u_detail=0.483`, `nodes=24`, `gen=30`)
```text
AST + Trace: v0=sym((1.37*2.59)); v1=acc(v0); v2=-(0.93*v1); v3=v2-(0.5*(-2.34)); v4=m2((1.02*v3)); v5=m3(); v6=m4((1.08*v5)); v7=acc((1.46*v6)); z=(0.89*v4) + (1.44*v7) => [1,1,0,-2,-5,-7,-8,-8,3,5,5,3,-1,-3,-1,3] | +-::....|*++=--::|*+=-:...|+-......|=-:.....|:.......|::......|=++*@%%%
8x8 Executed Cellular Grid:
  +-::....
  *++=--::
  *+=-:...
  +-......
  =-:.....
  :.......
  ::......
  =++*@%%%
```

#### Elite #3 — Concept `c141_Holl` (`V_audit=5 u_detail=0.840`, `margin=0.877`, `Trace-Only u_detail=0.192`, `nodes=24`, `gen=36`)
```text
AST + Trace: v0=0; v1=y+(0.44*((0.69*t)-(1.03*1.48))); v2=acc((0.98*v1)); v3=(0.85*v2)*2.7; v4=(0.37*y)>0?(0.87*v3):(1.35*v0); z=(0.85*v4) + (0.5*y) => [-2,-2,-2,-2,-1,-1,-1,-1,-2,1,4,7,8,9,9,9] | ::::::::|::::::::|--------|========|*@%%%%%%|%%%%%%%%|%%%%%%%%|%%%%%%%%
8x8 Executed Cellular Grid:
  ::::::::
  ::::::::
  --------
  ========
  *@%%%%%%
  %%%%%%%%
  %%%%%%%%
  %%%%%%%%
```

#### Elite #4 — Concept `c094_zero` (`V_audit=5 u_detail=0.834`, `margin=0.858`, `Trace-Only u_detail=0.175`, `nodes=24`, `gen=36`)
```text
AST + Trace: v0=0; v1=x*(0.44*((0.69*t)-(1.03*1.8))); v2=acc((0.98*v1)); v3=(0.85*v2)*3.02; v4=(0.29*y)>0?(1.28*v0):(0.68*v3); z=(0.85*v4) + (0.5*y) => [-1,-1,-1,-1,0,0,0,2,1,1,1,1,2,2,2,2] | =*@@@*+-|=+***++=|=======+|=----==*|++++++++|********|@@@@@@@@|@@@@@@@@
8x8 Executed Cellular Grid:
  =*@@@*+-
  =+***++=
  =======+
  =----==*
  ++++++++
  ********
  @@@@@@@@
  @@@@@@@@
```

#### Elite #5 — Concept `c221_Sommers` (`V_audit=5 u_detail=0.811`, `margin=0.821`, `Trace-Only u_detail=0.158`, `nodes=24`, `gen=29`)
```text
AST + Trace: v0=m0(); v1=m2((0.81*3.64)); v2=(0.54*0.65)*(1.03*v1); v3=sym((-2.87)); v4=(1.37*v3)*(0.97*3.64); v5=(0.9*v2)-(0.92*v4); v6=(1.23*v5); v7=m2((1.24*v6)); v8=(0.97*0.65); v9=m2(v8); v10=(1.51*v0)+v9; z=(1.4*v10) + (1.44*v7) => [9,9,9,9,9,9,9,9,5,8,8,1,-8,-8,-6,6] | %%%%%%%%|%%%%%%%%|%%%%%%%%|%%%%%%%%|*=-::...|........|........|..:-=+*@
8x8 Executed Cellular Grid:
  %%%%%%%%
  %%%%%%%%
  %%%%%%%%
  %%%%%%%%
  *=-::...
  ........
  ........
  ..:-=+*@
```

### Seed-42 Continuous $\theta_{\text{const}}$ Sweep Trajectory (Genome `#1621`, `const_node #1637`, Dominant SAE Concept `c141_Holl`, `Fact(r) = 0.2959`, `Hoyer = 0.861`, `Mono = 0.344`, `Straightness = 0.123`)

| Step | $\Delta$ | $\theta_j$ | Calibrated SAE Score | $R_{\text{exec}}$ | Executed Sequence (`t=0,2..14`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | `-1.50` | `2.140` | `0.2848` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 1 | `-1.20` | `2.440` | `0.3332` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 2 | `-0.90` | `2.740` | `0.5463` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 3 | `-0.60` | `3.040` | `0.4341` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 4 | `-0.30` | `3.340` | `0.2879` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 5 | `+0.00` | `3.640` | `0.2935` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 6 | `+0.30` | `3.940` | `0.2166` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 7 | `+0.60` | `4.240` | `0.2859` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 8 | `+0.90` | `4.540` | `0.2185` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 9 | `+1.20` | `4.840` | `0.3611` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |
| 10 | `+1.50` | `5.140` | `0.7070` | `-0.00` | `[9, 9, 9, 9, 5, 8, -8, -6]` |

---

## 6. Scientific Diagnosis (Computed Dynamically)

- **Overall Phase 6 Verdict:** `UNKNOWN` (`0/0` gates passed).
- **Zero-Template Niche Discovery (`V_audit=5`):** `cascading_ast_stitch` = `N/A` vs. `flat_ast_branching` = `N/A`, `direct_goal_ast` = `N/A`, `random_ast_null` = `N/A`.
- **Continuous `theta_const` Sweep `Fact(r)`:** `cascading_ast_stitch` = `N/A`, `flat_ast_branching` = `N/A`, `direct_goal_ast` = `N/A`, `random_ast_null` = `N/A`.
- **Top-8 `u_detail_eot` (`V_audit=5`):** `cascading_ast_stitch` = `N/A` vs. `flat_ast_branching` = `N/A`.
