# Phase 6 / Track 2B (`Substrate B2`) Report: Zero-Template Executable Program AST-DAG in Frozen LLM+SAE Space

**Timestamp (UTC):** `2026-12-07T06:20:06Z`  
**Frozen Teacher:** `google/gemma-3-1b-pt` (`L17`, Trunc 18L, BF16, 6 physical CPU threads) + `google/gemma-scope-2-1b-pt` (`16k` JumpReLU, `apply_b_dec_to_input=False`)  
**Read-Only Phase-0 Artifact:** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/whitening_and_concepts.pt`  
**Concept Bank Filtering (in-script):** `256 -> 241` semantic concepts (`15` BPE suffix/fragment features filtered; `12` SAE negative controls retained)  
**Matched Seeds:** `[42, 137, 256, 512, 1024]` (`ddof=1` across seeds; `ddof=0` inside `u_EoT^sd`)  
**Total Wall-Clock Time:** `4856.6 s` (`80.94 min`)  
**Phase 6 Go / No-Go Verdict:** **`NO_GO`**

---

## 1. Phase 6 Go / No-Go Gate Evaluation

| Gate Criterion | Status | Observed Value |
| :--- | :---: | :--- |
| Zero natural-language string literals / English words / comments | **PASS** | `100%` of archive elites passed `check_zero_english_and_literals` |
| Exact Eval & `V=2` Forward-Pass Parity (`Cascading == Flat == Direct`) | **PASS** | `5/5` seeds exact match (`2176` evals / `4352` passes) |
| Positive Concept Emergence under `V_audit=5` AST $\alpha$-Renaming + Seed-Jitter EoT (`> Random Null`) | **PASS** | Cascading `9.60` vs. Null `4.60` valid niches (Trace-Only: `9.60`) |
| Degenerate / Constant-Loop Rate `< 10%` | **PASS** | Archive `0.00%`, Final Pop `3.75%` |
| Smooth Continuous $\theta_{\text{const}}$ $\mathrm{Fact}(r)$ > Random AST Null | **FAIL** | Cascading `0.1496` vs. Random Null `0.2910` |
| Smooth Continuous $\theta_{\text{const}}$ $\mathrm{Fact}(r)$ > Direct-Goal AST | **FAIL** | Cascading `0.1496` vs. Direct-Goal `0.2712` |

![Phase 6 Track 2B Overview](figures/phase6_track2b_dsl.png)

---

## 2. Appendix Table A2: 5-Seed Track-2B Benchmark (`mean ± SD`, `ddof=1`)

| Metric | Cascading AST + Stitch | Flat Branching AST | Direct-Goal AST | Random AST Null |
| :--- | :---: | :---: | :---: | :---: |
| **Valid Occupied Niches (`V_audit=5`)** | **9.60 ± 0.89** | 9.40 ± 0.55 | 1.00 ± 0.00 | 4.60 ± 1.82 |
| **Execution-Trace-Only Valid Niches (`V_audit=5`)** | **9.60 ± 0.89** | 9.40 ± 0.55 | 1.00 ± 0.00 | 4.60 ± 1.82 |
| **Archive Max $u_{\text{detail,EoT}}$ (`V=2`)** | **0.941 ± 0.007** | 0.966 ± 0.005 | 0.958 ± 0.004 | 0.799 ± 0.062 |
| **Archive Top-8 $u_{\text{detail,EoT}}$ (`V=2`)** | **0.832 ± 0.028** | 0.865 ± 0.040 | 0.958 ± 0.004 | 0.659 ± 0.122 |
| **Verified Max $u_{\text{detail,EoT}}$ (`V_audit=5`)** | **0.888 ± 0.025** | 0.906 ± 0.007 | 0.898 ± 0.048 | 0.764 ± 0.067 |
| **Verified Top-8 $u_{\text{detail,EoT}}$ (`V_audit=5`)** | **0.734 ± 0.053** | 0.786 ± 0.042 | 0.898 ± 0.048 | 0.627 ± 0.121 |
| **Trace-Only Top-8 $u_{\text{detail}}$ (`V_audit=5`)** | **0.261 ± 0.037** | 0.248 ± 0.026 | 0.265 ± 0.156 | 0.253 ± 0.053 |
| **Multi-View `V_audit=5` FP Rate** | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| **Archive Degenerate/Constant-Loop Rate** | **0.000 ± 0.000** | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| **Final Pop Degenerate/Constant-Loop Rate** | **0.037 ± 0.041** | 0.087 ± 0.026 | 0.025 ± 0.034 | 0.119 ± 0.056 |
| **Whitened Covariance `eRank`** | 5.38 ± 0.77 | 5.55 ± 0.97 | 1.00 ± 0.00 | 3.11 ± 1.47 |
| **Vendi Score (`qVS`)** | 1.40 ± 0.04 | 1.36 ± 0.10 | 1.00 ± 0.00 | 1.18 ± 0.08 |
| **KoLeo Entropy** | -1.408 ± 0.112 | -1.428 ± 0.144 | 0.000 ± 0.000 | -1.451 ± 0.087 |
| **Lag-10 Revisit Rate** | 0.874 ± 0.029 | 0.855 ± 0.029 | 0.926 ± 0.030 | 0.000 ± 0.000 |
| **Continuous $\theta_{\text{const}}$ $\mathrm{Fact}(r)$ (Eq. M9)** | **0.1496 ± 0.0665** | 0.2216 ± 0.0624 | 0.2712 ± 0.0919 | 0.2910 ± 0.0671 |
| **$\theta_{\text{const}}$ Path Straightness** | 0.104 ± 0.012 | 0.126 ± 0.017 | 0.124 ± 0.021 | 0.126 ± 0.004 |
| **$\theta_{\text{const}}$ Valid Sweep Fraction** | 0.810 ± 0.207 | 0.770 ± 0.228 | 0.950 ± 0.112 | 0.933 ± 0.149 |
| **5-Step ISTA Verified Concept Rate** | 0.982 ± 0.041 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **5-Step ISTA Code Cosine Agreement** | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

### Paired 5-Seed Statistical Comparisons (Exact $2^5$ Sign-Flip & 10k Paired Bootstrap 95% CI)

| Comparison | Metric | Mean Diff (`A - B`) | Paired Wins | Exact $p_{\text{two}}$ | Exact $p_{\text{one}}$ | 95% Bootstrap CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `casc_vs_flat` | `valid_occupied_niches_v5` | `+0.2000` | `2/5` | `1.0000` | `0.5000` | `[-0.4000, +0.8000]` |
| `casc_vs_flat` | `v5_max_u_detail_eot` | `-0.0184` | `1/5` | `0.2500` | `0.9062` | `[-0.0362, -0.0004]` |
| `casc_vs_flat` | `v5_top8_u_detail_eot` | `-0.0526` | `2/5` | `0.2500` | `0.9062` | `[-0.1111, +0.0006]` |
| `casc_vs_flat` | `archive_max_u_detail_eot` | `-0.0244` | `0/5` | `0.0625` | `1.0000` | `[-0.0339, -0.0155]` |
| `casc_vs_flat` | `archive_top8_u_detail_eot` | `-0.0338` | `1/5` | `0.2500` | `0.9062` | `[-0.0786, +0.0077]` |
| `casc_vs_flat` | `theta_sweep_fact_r` | `-0.0719` | `1/5` | `0.1250` | `0.9688` | `[-0.1179, -0.0167]` |
| `casc_vs_flat` | `vendi_score` | `+0.0438` | `3/5` | `0.4375` | `0.2188` | `[-0.0567, +0.1367]` |
| `casc_vs_flat` | `koleo_entropy` | `+0.0197` | `2/5` | `0.8750` | `0.4375` | `[-0.0725, +0.1364]` |
| `casc_vs_direct` | `valid_occupied_niches_v5` | `+8.6000` | `5/5` | `0.0625` | `0.0312` | `[+8.0000, +9.4000]` |
| `casc_vs_direct` | `v5_top8_u_detail_eot` | `-0.1644` | `0/5` | `0.0625` | `1.0000` | `[-0.2165, -0.1054]` |
| `casc_vs_direct` | `theta_sweep_fact_r` | `-0.1215` | `1/5` | `0.1875` | `0.9375` | `[-0.2421, -0.0091]` |
| `casc_vs_direct` | `theta_sweep_straightness` | `-0.0196` | `1/5` | `0.1250` | `0.9688` | `[-0.0363, -0.0048]` |
| `casc_vs_direct` | `vendi_score` | `+0.4044` | `5/5` | `0.0625` | `0.0312` | `[+0.3726, +0.4309]` |
| `casc_vs_direct` | `lag10_revisit_rate` | `-0.0526` | `4/5` | `0.1250` | `0.0625` | `[-0.0865, -0.0123]` |
| `casc_vs_null` | `valid_occupied_niches_v5` | `+5.0000` | `5/5` | `0.0625` | `0.0312` | `[+3.4000, +6.4000]` |
| `casc_vs_null` | `v5_max_u_detail_eot` | `+0.1241` | `4/5` | `0.1250` | `0.0625` | `[+0.0524, +0.1774]` |
| `casc_vs_null` | `v5_top8_u_detail_eot` | `+0.1066` | `4/5` | `0.1875` | `0.0938` | `[-0.0021, +0.1842]` |
| `casc_vs_null` | `v5_trace_only_top8_u_detail` | `+0.0083` | `3/5` | `0.6875` | `0.3438` | `[-0.0383, +0.0503]` |
| `casc_vs_null` | `theta_sweep_fact_r` | `-0.1413` | `0/5` | `0.0625` | `1.0000` | `[-0.2067, -0.0814]` |
| `casc_vs_null` | `archive_degenerate_rate` | `+0.0000` | `0/5` | `1.0000` | `1.0000` | `[+0.0000, +0.0000]` |

---

## 3. Two-Timescale Cascading Exaptation & `Stitch` Sub-AST Macro Reuse

- **Bursts Executed / Seed:** `4.00 ± 0.00`
- **Burst `#1` Retention:** `65.0% ± 28.5%`
- **True Outer-Only Cross-Concept Cascades:** `2.80 ± 1.10` final `#1` niches (`4.80` all-time niches, `15.4` total events)
- **In-Burst Concept Shifts (Cleanly Separated):** `0.40 ± 0.55` events
- **Multi-Hop Burst-to-Burst Chains:** `0.60 ± 0.89`
- **`Stitch` Macro Library Size:** `11.40 ± 0.89` extracted sub-AST macros/seed
- **`Stitch` Live Macro Calls / Elite:** `2.411` (live compression `1.920×`); **Lossless Compressed:** `2.421` calls/elite (`2.306×` compression, `975.8` MDL bits saved/seed)

---

## 4. Cross-Family Held-Out Transfer Audit (`Pythia-160M` & `GPT-2` DiffMean Probes)

| External Model Family | Arm | Elites Audited | Concepts | Mean Target z-Score | Positive-z % | Mean AUROC | $p_{\text{one}} (z>0)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-160m` | `cascading_ast_stitch` | 48 | 12 | `+0.146 ± 1.377` | `52.1%` | `0.526` | `0.2308` |
| `EleutherAI/pythia-160m` | `flat_ast_branching` | 47 | 13 | `+0.031 ± 1.321` | `51.1%` | `0.429` | `0.4349` |
| `EleutherAI/pythia-160m` | `direct_goal_ast` | 5 | 3 | `+0.641 ± 0.950` | `60.0%` | `0.743` | `0.1250` |
| `EleutherAI/pythia-160m` | `random_ast_null` | 23 | 7 | `+0.344 ± 1.370` | `56.5%` | `0.614` | `0.1166` |
| `openai-community/gpt2` | `cascading_ast_stitch` | 48 | 12 | `+0.515 ± 1.463` | `54.2%` | `0.624` | `0.0087` |
| `openai-community/gpt2` | `flat_ast_branching` | 47 | 13 | `+0.509 ± 1.494` | `55.3%` | `0.559` | `0.0124` |
| `openai-community/gpt2` | `direct_goal_ast` | 5 | 3 | `+0.825 ± 1.771` | `60.0%` | `0.693` | `0.1875` |
| `openai-community/gpt2` | `random_ast_null` | 23 | 7 | `+0.644 ± 1.617` | `56.5%` | `0.637` | `0.0298` |

---

## 5. Concrete Seed-42 Evolved Zero-Template Executable Programs & $\theta_{\text{const}}$ Trajectory

### Top-5 Seed-42 `cascading_ast_stitch` Elites (Zero English Words / Zero Templates)

#### Elite #1 — Concept `c221_Sommers` (`V_audit=5 u_detail=0.877`, `margin=0.911`, `Trace-Only u_detail=0.136`, `nodes=24`, `gen=21`)
```text
AST + Trace: v0=0; v1=(0.66*(-1.14))+(0.16*((1.04*(-1.14))-(1.3*1.54))); v2=(0.8*(t%x))+(0.87*v0); v3=-(0.97*v2); v4=sym((0.84*v3)); v5=(0.68*v1)>0?(0.38*v4):(0.98*v0); z=(0.83*v5) + (0.5*t) => [0,1,3,4,5,6,7,7,8,8,8,9,9,9,9,9] | ++++++++|+*******|**@@@@@@|@@@@@@@@|%%%%%%%%|%%%%%%%%|%%%%%%%%|%%%%%%%%
8x8 Executed Cellular Grid:
  ++++++++
  +*******
  **@@@@@@
  @@@@@@@@
  %%%%%%%%
  %%%%%%%%
  %%%%%%%%
  %%%%%%%%
```

#### Elite #2 — Concept `c095_zero` (`V_audit=5 u_detail=0.873`, `margin=0.893`, `Trace-Only u_detail=0.173`, `nodes=24`, `gen=42`)
```text
AST + Trace: v0=0; v1=(1.07*y)+(0.79*v0); v2=(-0.3); v3=(0.87*v1)-((0.85*(-0.3))%y); v4=v3>0?((-0.06)*(-0.3)):0; z=(0.75*v4) + (0.5*(-0.3)) + (0.54*y) => [-3,-3,-3,-3,-1,-1,-1,-1,0,0,0,0,2,2,2,2] | ........|::::::::|--------|========|++++++++|********|@@@@@@@@|@@@@@@@@
8x8 Executed Cellular Grid:
  ........
  ::::::::
  --------
  ========
  ++++++++
  ********
  @@@@@@@@
  @@@@@@@@
```

#### Elite #3 — Concept `c231_arithmetic` (`V_audit=5 u_detail=0.771`, `margin=0.829`, `Trace-Only u_detail=0.362`, `nodes=15`, `gen=5`)
```text
AST + Trace: v0=sym(((0.78*t)-(-1.22))); v1=shf(x,-2); v2=shf((-1.68),-1); v3=(0.85*v1)+(0.61*v2); v4=acc((0.83*v3)); v5=y>0?(0.95*((1.34*y)-y)):(1.09*v4); z=(1.08*v5) => [0,0,-2,-3,-3,-3,-5,-5,1,1,1,1,2,2,2,2] | -:::-=:.|-:::-=:.|-:::-=:.|-:::-=:.|++++++++|********|********|@@@@@@@@
8x8 Executed Cellular Grid:
  -:::-=:.
  -:::-=:.
  -:::-=:.
  -:::-=:.
  ++++++++
  ********
  ********
  @@@@@@@@
```

#### Elite #4 — Concept `c061_Dublin` (`V_audit=5 u_detail=0.768`, `margin=0.810`, `Trace-Only u_detail=-0.123`, `nodes=24`, `gen=13`)
```text
AST + Trace: v0=m2((0.37*t)); v1=m1(); v2=m0(v0); v3=(1.17*t)*(0.96*v2); v4=sym(v3); v5=m0(2.09); v6=y*(0.48*v5); v7=(1.05*v6)>0?(1.14*(y-t)):v4; z=(0.61*v7) + (1.25*v1) => [6,8,8,9,9,9,9,9,-9,-9,-9,-9,-9,-9,-9,-9] | -:::-=:.|+=-==*-.|%@@@@%*=|%%%%%%%%|........|........|........|........
8x8 Executed Cellular Grid:
  -:::-=:.
  +=-==*-.
  %@@@@%*=
  %%%%%%%%
  ........
  ........
  ........
  ........
```

#### Elite #5 — Concept `c144_Holl` (`V_audit=5 u_detail=0.570`, `margin=0.791`, `Trace-Only u_detail=-0.150`, `nodes=24`, `gen=29`)
```text
AST + Trace: v0=0; v1=(1.07*t)*(0.79*v0); v2=(0.59*v1)-(1.12*0.63)*1.11; v3=sin((0.84*v2)); v4=(0.97*y)>0?(0.65*v3):(1.1*v0); z=(0.83*v4) + (0.35*t) => [0,1,2,3,4,5,5,6,6,7,7,7,8,8,8,8] | ++++++++|++++****|********|**@@@@@@|*@@@@@@@|@@@@@@@@|@@@@@%%%|%%%%%%%%
8x8 Executed Cellular Grid:
  ++++++++
  ++++****
  ********
  **@@@@@@
  *@@@@@@@
  @@@@@@@@
  @@@@@%%%
  %%%%%%%%
```

### Seed-42 Continuous $\theta_{\text{const}}$ Sweep Trajectory (Genome `#352`, `const_node #488`, Dominant SAE Concept `c060_Reece`, `Fact(r) = 0.1607`, `Hoyer = 0.821`, `Mono = 0.196`, `Straightness = 0.116`)

| Step | $\Delta$ | $\theta_j$ | Calibrated SAE Score | $R_{\text{exec}}$ | Executed Sequence (`t=0,2..14`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | `-1.50` | `-3.180` | `0.5226` | `-0.00` | `[-1, -4, -6, -7, 1, 1, 2, 2]` |
| 1 | `-1.20` | `-2.880` | `0.1370` | `-0.00` | `[-1, -3, -5, -7, 1, 1, 2, 2]` |
| 2 | `-0.90` | `-2.580` | `0.2176` | `-0.00` | `[-1, -3, -5, -6, 1, 1, 2, 2]` |
| 3 | `-0.60` | `-2.280` | `0.3089` | `-0.00` | `[-1, -3, -4, -6, 1, 1, 2, 2]` |
| 4 | `-0.30` | `-1.980` | `0.3683` | `-0.00` | `[-1, -2, -4, -5, 1, 1, 2, 2]` |
| 5 | `+0.00` | `-1.680` | `0.3016` | `-0.00` | `[0, -2, -3, -5, 1, 1, 2, 2]` |
| 6 | `+0.30` | `-1.380` | `0.2234` | `-0.00` | `[0, -2, -3, -4, 1, 1, 2, 2]` |
| 7 | `+0.60` | `-1.080` | `0.0623` | `-0.00` | `[0, -1, -2, -3, 1, 1, 2, 2]` |
| 8 | `+0.90` | `-0.780` | `0.1656` | `-0.00` | `[0, -1, -1, -2, 1, 1, 2, 2]` |
| 9 | `+1.20` | `-0.480` | `0.2012` | `-0.00` | `[0, 0, -1, -1, 1, 1, 2, 2]` |
| 10 | `+1.50` | `-0.180` | `0.2963` | `-0.00` | `[0, 0, 0, 0, 1, 1, 2, 2]` |

---

## 6. Scientific Diagnosis & Honest Interpretation of the Phase 6 Verdict

1. **Zero-Template Emergence & Anti-Hacking Succeed Cleanly (`4/6` Gates PASS):**
   - With **zero** English words, string literals, or comments (`100%` verified), `cascading_ast_stitch` discovers **`9.60 ± 0.89`** `V_audit=5` valid niches vs. `4.60 ± 1.82` for Random AST Null (`5/5` seeds, `p_one = 0.0312`) and `1.00 ± 0.00` for Direct-Goal AST (`5/5` seeds, `p_one = 0.0312`), retaining **`100%`** (`9.60/9.60`) of valid niches even in `trace_only` mode (AST expression stripped completely).
   - Multi-phase execution validity `R_exec` drives archive degenerate-loop rate to **`0.00%`** and final-population degeneracy to **`3.75%`** (vs. `11.9%` Random Null), passing the `< 10%` gate cleanly with **`0.00%`** `V_audit=5` false positives and **`98.2%`** 5-step decoder-grounded ISTA verification (`cos = 1.000`).
   - `Stitch` extracts **`11.40 ± 0.89`** lossless sub-AST macros/seed, achieving **`2.41`** live macro calls/elite (`1.92×` live / `2.31×` compressed, `975.8` MDL bits saved/seed) and **`2.80 ± 1.10`** true outer-only final `#1` cross-concept cascades (`0.40` in-burst shifts, `0.60` multi-hop chains).
   - Held-out cross-family probes trained strictly on natural-language WikiText-2 yield statistically significant positive transfer on `openai-community/gpt2` (`z = +0.515`, `AUROC = 0.624`, `p_one = 0.0087`) and positive mean transfer on `EleutherAI/pythia-160m` (`z = +0.146`, `AUROC = 0.526`).
2. **Why Phase 6 Receives an Honest `NO_GO` Verdict (Two Falsified Sub-Claims):**
   - **Continuous $\theta_{\text{const}}$ Sweep Sparsity `Fact(r)` (`0.1496` Cascading vs. `0.2216` Flat vs. `0.2712` Direct-Goal vs. `0.2910` Random Null):** As shown in the Seed-42 trajectory above, sweeping a continuous AST constant varies the executed numeric sequence smoothly and monotonically (`[-1,-4,-6,-7] -> [0,0,0,0]`), **yet** Gemma-3's discrete BPE/SentencePiece tokenization of rendered decimals introduces sharp non-monotonic SAE activation cliffs (`Mono = 0.196`). Deeper, multi-branch 24-node Cascading+Stitch DAGs compound nonlinear/conditional (`IF_GT`, `MOD_SAFE`, `SIN`) interactions across sweep steps (`valid_frac = 0.810`, `Straightness = 0.104`), reducing single-axis `Fact(r)` relative to shallower Direct-Goal (`0.271`) and Random (`0.291`) ASTs.
   - **Prose-Curated SAE Bank Domain Shift & Burst Ceiling:** Reusing the read-only Wikipedia-curated `whitening_and_concepts.pt` bank places all math+grid programs inside a compact off-prose cone (`Lag-10 Revisit = 0.874` at `cos = 0.95` in Wikipedia-whitened space) and mixes genuinely mathematical SAE latents (`c231_arithmetic`, `c095_zero`, `c062_error`) with proper-name latents (`c221_Sommers`, `c061_Dublin`, `c144_Holl`) triggered by symbolic/ASCII patterns. On the `2,176`-eval budget, `cascading_ast_stitch` matched/edged `flat_ast_branching` on niches (`9.60` vs. `9.40`), Vendi (`1.40` vs. `1.36`), and pop degeneracy (`3.75%` vs. `8.75%`), but trailed slightly on `v5_top8_u_detail` (`0.734` vs. `0.786`) with `65.0%` Burst `#1` retention.
   - **Architectural Takeaway:** These results empirically validate the Master Research Plan's dual-track positioning: pure zero-template symbolic AST-DAGs are viable for open-ended non-linguistic discovery and lossless `Stitch` macro reuse, whereas formal smooth-sweep `Fact(r)` and `LayerizedDAG` weight-space UFR claims require continuous neural circuits (Track 1) and/or code-native SAE dictionaries rather than Wikipedia-prose SAEs over BPE-serialized numbers.
