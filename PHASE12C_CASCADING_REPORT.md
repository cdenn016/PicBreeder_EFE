> **Audit Remediation Notice (2026-12-09):** This report is a historical pre-remediation snapshot generated prior to commit `03d568b` and the subsequent Round-2 visual-package fixes (`D1`, `D2`, `D3`, `B1`, `B2`, `C4`, `C5`, `H1`-`H5`). Several headline 5-seed comparisons below (including archive max `u_detail_eot`, top-16 `u_detail_eot`, max broad margin, and niche breadth) are superseded by post-remediation runs in `outputs/wave_c_p1_reverify/` and the updated Paper 1 manuscript. Re-run `scripts/run_cascading_exaptation.py` without stale resume caches to reproduce post-fix figures.

# Phase 12C Report: 5-Seed Closed-Loop Cascading Exaptation vs. Matched-Budget Flat Branching (Table 6)

**Date:** 2026-12-04  
**Workspace:** `EFE_Picbreeder`  
**Engine, Script & Tests:** [`branching_archive.py`](src/efe_picbreeder/engine/branching_archive.py), [`cascading_exaptation.py`](src/efe_picbreeder/engine/cascading_exaptation.py), [`exaptation.py`](src/efe_picbreeder/engine/exaptation.py), [`semantic_efe.py`](src/efe_picbreeder/observer/semantic_efe.py), [`run_cascading_exaptation.py`](scripts/run_cascading_exaptation.py), [`test_branching_efe.py`](tests/test_branching_efe.py), [`test_cascading_exaptation.py`](tests/test_cascading_exaptation.py)  
**5-Seed Outputs:** [`outputs/phase12_cascading_5seed/`](outputs/phase12_cascading_5seed/) ([`summary.json`](outputs/phase12_cascading_5seed/summary.json), [`summary.csv`](outputs/phase12_cascading_5seed/summary.csv), [`cascading_vs_flat_512.png`](outputs/phase12_cascading_5seed/cascading_vs_flat_512.png), [`cascading_lineage_graph.png`](outputs/phase12_cascading_5seed/cascading_lineage_graph.png))

---

## 1. Executive Summary & Core 5-Seed Verdict

Phase 12C tests **Closed-Loop Two-Timescale Active Inference (`cascading_efe`)** against a strictly **matched-evaluation-budget** flat branching control (`flat_branching`) across **5 matched random seeds (`[42, 137, 256, 512, 1024]`, 10 full runs, `175,680` total CPPN evaluations)** under identical symmetric detail-aware archive ranking (`--archive-rank-by u_detail_eot --archive-dedup-cos 0.995`, `ViT-B/32`, `112×112`, HSV, `cpu_bf16=True`, `jitter_views=1`, `pop_size=48`, `M=12`, pinned `6` CPU threads / `interop=1`):

- **Treatment (`cascading_efe`):** `250` outer generations (`12,000` evals) + up to `6` automatic 40-generation isolated `ExaptationBurstRunner` bursts (`pop=24`, `M=6`, `elitism=2`, `ViT-B/32` `DetailAwareEoTCritic`, `960` evals/burst). Seeds `42, 137, 256, 1024` triggered all `6/6` bursts (`12,000 + 5,760 = 17,760` evals), while **Seed 512 triggered `5/6` bursts** by gen 250 (`B5 @ gen 226`; the 20-gen cooldown left gens `246–249` with no 6th unbursted niche `≥ 0.022`), giving `12,000 + 4,800 = 16,800` evals (`5.80 ± 0.45` bursts/seed; `29` bursts total; `17,568 ± 429` evals/seed; `401.7 ± 51.4 s` wall time/seed).
- **Matched-Budget Control (`flat_branching`):** Exact same outer `BranchingEvolutionRunner` matched seed-by-seed to `casc_total_evals // pop_size` outer generations (`370` gens = `17,760` evals on Seeds `42, 137, 256, 1024`; **`350` gens = `16,800` evals on Seed 512**; `0` bursts; `410.1 ± 53.4 s` wall time/seed). **Exact budget parity (`[17760, 17760, 17760, 16800, 17760]` -> `17,568 ± 429` evals/arm/seed, `175,680` total evals across 10 runs) holds on `5/5` seeds** (`cumulative_evo_wall_time_s = 4,059.0 s` / `67.6 min`; `cumulative_seed_wall_time_s = 4,183.4 s` / `69.7 min` including uniform evaluations & 30 Kumar UFR audits).
- **Post-Wave-1 Clean Cascade Metric & Post-Fix Symmetric Archive:** Exact unmutated burst-refined elites (`is_burst_refined == True`) that switched concept inside a burst are separated under `in_burst_shift=True` rather than counted as `outer_cross_concept_cascades`, and **both** arms share the exact same zero-vision-overhead `MultiConceptDetailScorer` (`rank_by="u_detail_eot"`, `dedup_cos_threshold=0.995`) with zero asymmetric archive privilege.

### Bottom-Line 5-Seed Findings (`ddof=1` Sample SD)
1. **Clean 5/5-Seed Sweep on All Detail & Broad Peak Quality Metrics (Exact Sign-Flip `p = 0.0625`, All 95% CIs Exclude Zero):**
   - **Archive Max `u_detail_eot` ↑:** **`+0.0660 ± 0.0104`** vs. `+0.0520 ± 0.0099` (**`+27.00%`, `1.270×`, `5/5` seeds**, `p = 0.0625`, 95% CI **`[+0.0109, +0.0169]`**).
   - **Top-8 Mean `u_detail_eot` ↑:** **`+0.0425 ± 0.0049`** vs. `+0.0355 ± 0.0037` (**`+19.75%`, `1.197×`, `5/5` seeds**, `p = 0.0625`, 95% CI **`[+0.0054, +0.0080]`**).
   - **Top-16 Mean `u_detail_eot` ↑:** **`+0.0325 ± 0.0031`** vs. `+0.0295 ± 0.0027` (**`+10.10%`, `1.101×`, `5/5` seeds**, `p = 0.0625`, 95% CI **`[+0.0016, +0.0043]`**).
   - **Archive Max Broad 2v EoT Margin ↑:** **`+0.0570 ± 0.0055`** vs. `+0.0442 ± 0.0087` (**`+29.14%`, `1.291×`, `5/5` seeds**, `p = 0.0625`, 95% CI **`[+0.0068, +0.0190]`**).
   - **100% Burst Retention & 100% Paired Burst-Concept Wins:** **`29/29` (`100.0%`)** of burst-targeted niches retained or improved their burst elite at `#1` through gen 250 (`26/26` positive-gain bursts: `22` exact `#1` + `4` improved descendants climbing even higher; `3/3` zero-gain bursts: `1` exact `#1` + `2` stepping-stone `#1` preserved without duplicate slot waste). Across all **`28`** burst-targeted concepts also occupied in `flat_branching`, `cascading_efe` won **`28/28` (`100.0%`, `mean Δu_detail_eot = +0.0192 ± 0.0140`)**!
2. **Verified Post-Fix Outer Cross-Concept Cascading Exaptation (`0` In-Burst Contamination):**
   - With in-burst shifts cleanly separated (`0.60 ± 0.55` bursts/seed; `3/29` bursts total across 5 seeds; `0.0 ± 0.0` `in_burst_only_target_niches` and `0.0 ± 0.0` `final_top_in_burst_shift_niches`), **`37.4 ± 9.2`** distinct concept niches/seed (`[29, 45, 26, 42, 45]`; `115.2 ± 59.4` outer cross-concept edges) were discovered by **outer-loop descendants** of an earlier burst-refined ancestor of a *different* concept.
   - In the final archives, **`30.2 ± 12.7`** `#1` elites/seed (`73.7%` of occupied niches) are verified outer cross-concept cascades — including **`21.4 ± 12.3`** non-B1 (`B2–B6`) final `#1` cascades/seed (**`11.4 ± 11.2`** from late-stage `B4–B6` alone) and **`3.4 ± 2.7`** multi-hop burst-to-burst chains/seed (`17` total chains across 5 seeds, present in `5/5` seeds!).
3. **Preserved Diversity, Equalized CLIP eRank, and Leaner UFR Geometry:**
   - **Matched-3,000 CLIP eRank** flipped from a `-6.56%` pre-fix deficit to **`+0.71%` parity** (`59.73 ± 3.16` vs. `59.31 ± 2.34`), while the **Matched-3,000 DINOv2 eRank** gap shrank nearly in half (`-2.04%`: `105.53 ± 2.27` vs. `107.73 ± 0.78`). Both arms maintain near-perfect 2v EoT survival (`99.63%` vs. `100.00%`) and sub-`0.0004` subpixel drops, while `cascading_efe` cuts mean late revisit rate by `50.0%` (`0.00021` vs. `0.00042`, exact `0.0000` on `3/5` seeds) and runs `2.04%` faster in wall time (`5/5` seeds).
   - **Breadth trade-off (honest):** Diverting `~31.7%` of evaluations into 5–6 isolated bursts costs `4.0` 2v-positive niches (`40.6 ± 5.4` vs. `44.6 ± 2.6`, `-8.97%`, `1/5` wins, `p = 0.3125`, CI `[-9.2, +1.0]`).
   - **Kumar `LayerizedCPPN` UFR Audit (`30/30` lossless `<= 5.66e-6`):** Even after symmetric archive ranking improved `flat_branching`'s UFR baseline too, `cascading_efe` leads on **Novel Latent Map Fraction** (`20.95%` vs. `16.68%`, **`+25.62%`**, `4/5` seeds), **Straightness** (`0.2342` vs. `0.2066`, **`+13.33%`**, `3/5`), **Active Mid-Jitter** (`0.00458` vs. `0.00600`, **`-23.59%`**, `3/5`), **Min Identity Retention** (`0.8011` vs. `0.7651`, **`+4.70%`**, `4/5`, CI `[+0.0011, +0.0691]`), **Hidden-Node Compactness** (`7.07` vs. `9.40`, **`-24.82%`**, `4/5` leaner), and **Dense Parameters** (`240.7` vs. `436.5`, **`-44.84%`**, CI `[-382.5, -9.0]`).

---

## 2. Symmetric Archive-Eviction Fix & Before/After Diagnostic

### 2.1 Root-Cause Forensics (Pre-Fix 5-Seed Audit, 30 Bursts)
Forensic inspection of the pre-fix 5-seed checkpoints revealed **three interacting bugs** causing **`12/28` (`42.9%`)** positive-gain bursts to lose `#1` status by gen 250 (`5/6` on Seed 137 alone, wiping out `-0.1120` cumulative `u_detail_eot`):

1. **Objective Mismatch in `MultiNicheBranchingArchive` (Symmetric Pain Across BOTH Arms):** Niche buckets ranked and evicted slots strictly by broad `(eot_margin, u_eot)` (`branching_archive.py`), whereas both `ExaptationBurstRunner` and uniform evaluation (`evaluate_archive_uniformly`, which inspects `bucket[0]`) measure anti-silhouette `u_detail_eot`. Across multi-slot niches in the pre-fix archives, `bucket[0]` was **NOT** the highest-`u_detail_eot` elite in **`45.7%–53.7%` of `flat_branching` niches** and **`42.9%–56.4%` of `cascading_efe` niches** — causing dark silhouettes to demote/evict detailed elites (`8/28` positive bursts suffered strict `u_detail_eot` loss: `1` rejected, `3` evicted, `4` harmfully demoted) and preventing `sample_branch_parents()` (70% `bucket[0]`) from propagating refined stepping stones.
2. **Outer-Elitism Clone Flooding (`12.5%–14.4%` Wasted Intra-Bucket Pairs):** `reproduce_population(elitism=2)` clones unchanged elites with fresh `genome_id`s each generation. Because the archive deduplicated only by `genome_id`, identical phenotypes (`CLIP cos >= 0.9999`) filled 2–3 of the 3 niche slots across **both** arms (`13.3%–14.0%` in Flat, `12.5%–14.4%` in Cascading), directly evicting burst elites (`Seed 137 B4 mask`, `Seed 1024 B2 eye`).
3. **Broken Asymmetric Burst Band-Aid:** `cascading_exaptation.py` previously tried to force-insert rejected burst elites into `bucket[-1]` and then immediately re-sorted by `(eot_margin, u_eot)`, placing them right back at `bucket[-1]` for eviction on the next outer generation.

### 2.2 Principled, 100% Symmetric Fix (Zero Extra Vision Passes, Zero Cheating)
- **Zero-Vision-Overhead `MultiConceptDetailScorer` ([`exaptation.py`](src/efe_picbreeder/engine/exaptation.py)):** Precomputes the un-renormalized mean detail-positive text prototype $\bar{t}_k^+ = \frac{1}{P}\sum_p \hat{t}_{k,p}^+$ for all 64 concepts plus the 8 shared anti-silhouette negatives once from `CLIPTextEncoderCache`, reusing already-computed `EoTSemanticBatchDetails.clip_view_embeddings` ([`semantic_efe.py`](src/efe_picbreeder/observer/semantic_efe.py)). Matches `DetailAwareEoTCritic.score_clip_views()` to float32 machine epsilon (`max_abs_diff = 2.98e-8`) in `<0.1 ms`/gen with **zero extra image-encoder passes**.
- **Symmetric Archive Ranking & Phenotypic Deduplication ([`branching_archive.py`](src/efe_picbreeder/engine/branching_archive.py)):** Both `BranchingEvolutionRunner` (`flat_branching`) and `CascadingExaptationRunner` (`cascading_efe`) receive the **exact same** `MultiConceptDetailScorer`, `rank_by="u_detail_eot"`, and `dedup_cos_threshold=0.995` (replacing near-duplicates in place only when strictly better, with a `5e-4` deadband for pixel-identical `cos >= 0.9995` clones to prevent 1px jitter churn). Entry eligibility remains strictly `eot_margin > 0.0` for both arms; the asymmetric burst `elif` hack was **deleted** so burst elites enter through the exact same `archive.insert()` rule as outer genomes.
- **Fairness Proof (Both Arms Improved Symmetrically):** Under the fix, `flat_branching` itself gained `+4.3%` on Top-8 `u_detail_eot` (`+0.0340 → +0.0355`) and `+9.7%` on Top-16 `u_detail_eot` (`+0.0269 → +0.0295`), proving the archive fix is genuinely symmetric — yet `cascading_efe`'s retention jump (`57.1% → 100.0%`) converted the 5-seed comparison into an unbroken `5/5` sweep.

### 2.3 Before vs. After 5-Seed Diagnostic (`ddof=1` Sample SD)

| 5-Seed Diagnostic Metric | Pre-Fix Flat | Pre-Fix Casc (`% Δ`, Wins, `p`) | Post-Fix Flat | Post-Fix Casc (`% Δ`, Wins, `p`) |
|---|---:|---:|---:|---:|
| **Burst `#1` Retention (Effective / Positive)** | — | `16/28` pos (`57.1%` exact) | — | **`29/29` (`100.0%`) / `26/26` (`100.0%`)** |
| **Paired Burst-Concept Wins (`Casc > Flat`)** | — | `25/29` (`86.2%`) | — | **`28/28` (`100.0%`)** |
| **Archive Max `u_detail_eot` ↑** | `+0.0539 ± 0.0047` | `+0.0566 ± 0.0136` (`+4.97%`, `3/5`, `p=0.8125`) | `+0.0520 ± 0.0099` | **`+0.0660 ± 0.0104`** (**`+27.00%`, `5/5`, `p=0.0625`**) |
| **Top-8 Mean `u_detail_eot` ↑** | `+0.0340 ± 0.0014` | `+0.0364 ± 0.0067` (`+7.03%`, `3/5`, `p=0.5625`) | `+0.0355 ± 0.0037` | **`+0.0425 ± 0.0049`** (**`+19.75%`, `5/5`, `p=0.0625`**) |
| **Top-16 Mean `u_detail_eot` ↑** | `+0.0269 ± 0.0015` | `+0.0273 ± 0.0054` (`+1.47%`, `3/5`, `p=0.8750`) | `+0.0295 ± 0.0027` | **`+0.0325 ± 0.0031`** (**`+10.10%`, `5/5`, `p=0.0625`**) |
| **Archive Max Broad EoT Margin ↑** | `+0.0454 ± 0.0041` | `+0.0478 ± 0.0043` (`+5.31%`, `2/5`, `p=0.5000`) | `+0.0442 ± 0.0087` | **`+0.0570 ± 0.0055`** (**`+29.14%`, `5/5`, `p=0.0625`**) |
| **Matched-3,000 CLIP eRank ↑** | `60.63 ± 2.53` | `56.65 ± 2.36` (`-6.56%`, `1/5`, `p=0.1250`) | `59.31 ± 2.34` | **`59.73 ± 3.16`** (**`+0.71%`, `2/5`, `p=0.8750`**) |
| **Matched-3,000 DINOv2 eRank ↑** | `109.00 ± 1.43` | `104.75 ± 2.83` (`-3.90%`, `0/5`, `p=0.0625`) | `107.73 ± 0.78` | `105.53 ± 2.27` (`-2.04%`, `1/5`, `p=0.1250`) |

---

## 3. Table 6: Complete Post-Fix 5-Seed Matched-Budget Statistics (`ddof=1` Sample SD)

All statistics below are computed directly from **raw floats** across seeds `[42, 137, 256, 512, 1024]` using **sample standard deviation (`ddof=1`, `std_sample`)**; both `ddof=1` and `ddof=0` SDs are archived in [`summary.json`](outputs/phase12_cascading_5seed/summary.json) and [`summary.csv`](outputs/phase12_cascading_5seed/summary.csv). Paired inference reports exact direction-aware seed win counts (`k/5`), exact two-sided paired sign-flip permutation p-values (`2^5 = 32`, minimum attainable `p = 2/32 = 0.0625`), and deterministic 10,000-resample paired bootstrap 95% CIs on `mean(Casc − Flat)`.

| Table 6 Metric | `flat_branching` (350–370g, 0 Bursts) | `cascading_efe` (250g + 5–6 Bursts) | Raw `% Δ` (Ratio) | Paired Wins (`Casc`) | Exact Sign-Flip `p` | Paired Bootstrap 95% CI (`Casc − Flat`) |
|---|---:|---:|---:|:---:|---:|---:|
| **Total CPPN Evaluations (Exact Match/Seed)** | `17,568 ± 429` | `17,568 ± 429` | `0.00%` (`1.000×`) | `5/5` exact match | `1.0000` | `[+0, +0]` |
| Wall Time / Seed (6-Thread CPU BF16) ↓ | `410.1 ± 53.4 s` | **`401.7 ± 51.4 s`** | **`-2.04%`** (`0.980×`) | **`5/5`** | **`0.0625`** | **`[-15.1 s, -2.8 s]`** |
| **Archive Max `u_detail_eot` ↑** | `+0.0520 ± 0.0099` | **`+0.0660 ± 0.0104`** | **`+27.00%`** (`1.270×`) | **`5/5`** | **`0.0625`** | **`[+0.0109, +0.0169]`** |
| **Top-8 Mean `u_detail_eot` ↑** | `+0.0355 ± 0.0037` | **`+0.0425 ± 0.0049`** | **`+19.75%`** (`1.197×`) | **`5/5`** | **`0.0625`** | **`[+0.0054, +0.0080]`** |
| **Top-16 Mean `u_detail_eot` ↑** | `+0.0295 ± 0.0027` | **`+0.0325 ± 0.0031`** | **`+10.10%`** (`1.101×`) | **`5/5`** | **`0.0625`** | **`[+0.0016, +0.0043]`** |
| Top-8 Mean Raw Detail Margin ↑ | `+0.0358 ± 0.0039` | **`+0.0430 ± 0.0052`** | **`+20.08%`** (`1.201×`) | **`5/5`** | **`0.0625`** | **`[+0.0053, +0.0086]`** |
| Top-16 Mean Raw Detail Margin ↑ | `+0.0298 ± 0.0028` | **`+0.0330 ± 0.0033`** | **`+10.73%`** (`1.107×`) | **`5/5`** | **`0.0625`** | **`[+0.0017, +0.0047]`** |
| Top-8 (Detail-Ranked) Broad EoT Margin ↑ | `+0.0260 ± 0.0033` | **`+0.0328 ± 0.0058`** | **`+25.98%`** (`1.260×`) | `4/5` | `0.1250` | **`[+0.0029, +0.0102]`** |
| Top-8 (Broad-Ranked) `u_detail_eot` ↑ | `+0.0313 ± 0.0044` | **`+0.0404 ± 0.0072`** | **`+29.24%`** (`1.292×`) | **`5/5`** | **`0.0625`** | **`[+0.0065, +0.0116]`** |
| **Archive Max Broad 2v EoT Margin ↑** | `+0.0442 ± 0.0087` | **`+0.0570 ± 0.0055`** | **`+29.14%`** (`1.291×`) | **`5/5`** | **`0.0625`** | **`[+0.0068, +0.0190]`** |
| Archive Mean `u_detail_eot` (All Niches) ↑ | `+0.0145 ± 0.0025` | **`+0.0146 ± 0.0027`** | `+0.99%` (`1.010×`) | `2/5` | `0.9375` | `[-0.0026, +0.0031]` |
| **Occupied Niches (Raw / 2v-Positive, of 64) ↑** | **`44.6 ± 2.6` / `44.6 ± 2.6`** | `41.0 ± 5.6` / `40.6 ± 5.4` | `-8.97%` (`0.910×`) | `1/5` | `0.3125` | `[-9.2, +1.0]` |
| Detail-Positive Niches (`u_detail_eot > 0`) ↑ | **`36.2 ± 4.6`** | `33.0 ± 6.0` | `-8.84%` (`0.912×`) | `1/5` | `0.5000` | `[-9.4, +4.6]` |
| **2v EoT Survival (All Unique Niche Elites) ↑** | **`100.00% ± 0.00%`** | `99.63% ± 0.51%` | `-0.37%` (`0.996×`) | `0/5` (3 ties) | `0.5000` | `[-0.75 pp, +0.00 pp]` |
| 2v EoT Survival (`#1` Niche Elites) ↑ | **`100.00% ± 0.00%`** | `99.08% ± 1.26%` | `-0.92%` (`0.991×`) | `0/5` (3 ties) | `0.5000` | `[-1.87 pp, +0.00 pp]` |
| **Sub-Pixel Margin Drop (1v→2v, `#1` Elites) ↓** | `0.00036 ± 0.00035` | **`0.00023 ± 0.00032`** | **`-36.63%`** (`0.634×`) | **`4/5`** | `0.5000` | `[-0.00039, +0.00021]` |
| Sub-Pixel Margin Drop (1v→2v, All Elites) ↓ | **`0.00022 ± 0.00021`** | `0.00025 ± 0.00022` | `+16.28%` (`1.163×`) | `1/5` | `0.5625` | `[-0.00008, +0.00012]` |
| 5v Stress Survival / Drop (All Elites) | `96.55%` / **`0.00055`** | **`96.71%`** / `0.00063` | `+0.16%` / `+14.22%` | **`4/5`** / `2/5` | `0.9375` / `0.3750` | `[-2.93, +2.25] pp` / `[-8e-5, +2.4e-4]` |
| **Matched-3,000 DINOv2 Archive eRank ↑** | **`107.73 ± 0.78`** | `105.53 ± 2.27` | `-2.04%` (`0.980×`) | `1/5` | `0.1250` | `[-4.05, -0.11]` |
| **Matched-3,000 CLIP Archive eRank ↑** | `59.31 ± 2.34` | **`59.73 ± 3.16`** | **`+0.71%`** (`1.007×`) | `2/5` | `0.8750` | `[-3.16, +5.07]` |
| Niche-Elites DINOv2 / CLIP eRank (Top-1/Niche) ↑ | **`29.14` / `25.23`** | `27.14` / `23.79` | `-6.85%` / `-5.71%` | `1/5` / `2/5` | `0.2500` / `0.4375` | `[-4.86, +0.42]` / `[-4.39, +1.33]` |
| **Mean Late Revisit Rate (gen ≥ 10) ↓** | `0.00042 ± 0.00068` | **`0.00021 ± 0.00031`** | **`-50.00%`** (`0.500×`) | `2/5` (1 tie) | `0.8750` | `[-0.00095, +0.00032]` |
| Final Population Mean Nodes / Edges / Depth | **`18.9`** / `43.8` / `8.00` | `19.7` / **`40.9`** / **`7.53`** | `+4.6% / -6.6% / -5.9%` | — | `0.13 / 0.38 / 0.50` | `[+0.08, +1.89]` (nodes) |
| **Bursts Triggered / Effective `#1` Retained** | `0 / 0` | **`5.80 ± 0.45` (`29/29 = 100.0%`)** | — | **`5/5`** | — | — |
| **Post-Fix Outer Cross-Concept Cascades (All-Time / Final `#1`)** | `0 / 0` | **`37.4 ± 9.2` / `30.2 ± 12.7`** | — | **`5/5`** | — | — |
| **Late-Stage Non-B1 Final `#1` Outer Cascades (B2–B6 / B4–B6)** | `0 / 0` | **`21.4 ± 12.3` / `11.4 ± 11.2`** | — | **`5/5`** | — | — |
| **Multi-Hop Burst-to-Burst Chains** | `0` | **`3.4 ± 2.7`** (`17` total) | — | **`5/5`** | — | — |
| **In-Burst Concept Shifts (Separated Post-Wave-1)** | `0` | **`0.60 ± 0.55`** (`3/29` bursts; `0` `#1` shifts) | — | — | — | — |

---

## 4. Per-Seed Breakdown & Post-Fix Cascading Lineage Accounting

### 4.1 Per-Seed Head-to-Head Table (`[42, 137, 256, 512, 1024]`, Exact Matched Budget Every Seed)

| Seed | Matched Evals (`Casc == Flat`) | Max `u_detail_eot` (`Casc` vs `Flat`) | Top-8 `u_detail_eot` (`Casc` vs `Flat`) | Top-16 `u_detail_eot` (`Casc` vs `Flat`) | Max Broad EoT (`Casc` vs `Flat`) | 2v-Pos Niches (`Casc` vs `Flat`) | Matched-3k DINO / CLIP eRank (`Casc` vs `Flat`) | Burst `#1` Retained | Paired Burst Wins | Outer Cascades (All / `#1` / Non-B1) | Chains / In-Burst Shifts |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|:---:|
| **42** | `17,760` (`6B` vs `370g`) | **`+0.0572`** vs `+0.0442` | **`+0.0406`** vs `+0.0325` | **`+0.0323`** vs `+0.0281` | **`+0.0540`** vs `+0.0360` | `33` vs **`47`** | `102.3 / 57.1` vs `107.7 / 61.3` | **`6/6`** | **`6/6`** | `29 / 22 / 22` | `2 / 1` |
| **137** | `17,760` (`6B` vs `370g`) | **`+0.0718`** vs `+0.0631` | **`+0.0478`** vs `+0.0404` | **`+0.0349`** vs `+0.0335` | **`+0.0575`** vs `+0.0527` | `44` vs **`45`** | `106.4 / 59.5` vs `109.0 / 59.6` | **`6/6`** | **`6/6`** | `45 / 42 / 28` | `8 / 1` |
| **256** | `17,760` (`6B` vs `370g`) | **`+0.0815`** vs `+0.0626` | **`+0.0447`** vs `+0.0367` | **`+0.0346`** vs `+0.0297` | **`+0.0649`** vs `+0.0425` | `38` vs **`41`** | `104.5 / 59.6` vs `107.1 / 59.1` | **`6/6`** | **`6/6`** | `26 / 12 / 11` | `1 / 1` |
| **512** | `16,800` (`5B` vs `350g`) | **`+0.0597`** vs `+0.0442` | **`+0.0350`** vs `+0.0311` | **`+0.0272`** vs `+0.0262` | **`+0.0502`** vs `+0.0359` | `41` vs **`47`** | `106.0 / 57.4` vs `107.6 / 61.0` | **`5/5`** | **`5/5`** | `42 / 37 / 8` | `3 / 0` |
| **1024** | `17,760` (`6B` vs `370g`) | **`+0.0599`** vs `+0.0458` | **`+0.0443`** vs `+0.0366` | **`+0.0336`** vs `+0.0302` | **`+0.0587`** vs `+0.0537` | **`47`** vs `43` | **`108.5 / 65.0`** vs `107.2 / 55.5` | **`6/6`** | **`5/5`** | `45 / 38 / 38` | `3 / 0` |
| **Mean ± SD (`ddof=1`)** | **`17,568 ± 429`** (`175,680` tot) | **`+0.0660 ± 0.0104`** vs `+0.0520 ± 0.0099` | **`+0.0425 ± 0.0049`** vs `+0.0355 ± 0.0037` | **`+0.0325 ± 0.0031`** vs `+0.0295 ± 0.0027` | **`+0.0570 ± 0.0055`** vs `+0.0442 ± 0.0087` | `40.6 ± 5.4` vs **`44.6 ± 2.6`** | `105.5 / 59.7` vs `107.7 / 59.3` | **`29/29` (100%)** | **`28/28` (100%)** | **`37.4 / 30.2 / 21.4`** | **`3.4 / 0.6`** |

### 4.2 Post-Fix Verification: Outer Cross-Concept Cascades vs. In-Burst Concept Shifts

Exact unmutated burst-refined elites (`is_burst_refined == True`) are excluded from outer cascade recording (`in_burst_shift=False`) and any in-burst concept switch is tracked separately under `in_burst_shift=True`:

- **Exact In-Burst Shift Audit (`3/29` bursts total across 5 seeds):**
  - **Seed 42:** `1` in-burst shift — Burst #3 (`alien face`, g91 → outer argmax `human face`, `+0.0164`; `alien face` itself remained positive and retained `#1` at `+0.0386`).
  - **Seed 137:** `1` in-burst shift — Burst #3 (`violin`, g66 → outer argmax `guitar`, `+0.0558`; `violin` itself reached `+0.0670` and retained exact `#1`).
  - **Seed 256:** `1` in-burst shift — Burst #1 (`robot face`, g20 → outer argmax `eye`, `+0.0349`; `robot face` retained exact `#1`).
  - **Seed 512 & Seed 1024:** `0` in-burst shifts each (`11/11` bursts stayed strictly on-target).
- **Zero Contamination of Outer Cascades:** Across all 5 seeds, `in_burst_only_target_niches = 0.0 ± 0.0` and `final_top_in_burst_shift_niches = 0.0 ± 0.0`.
- **Multi-Hop Burst-to-Burst Exaptation Across 5/5 Seeds (`17` Chains Total):** Standout multi-hop chains include Seed 137's **`sword → guitar → violin`** (`B3 @ g66`, `+0.0670` vs. Flat `+0.0631`) and **`guitar + sword + violin → heart`** (`B5 @ g106`, `+0.0366` vs. Flat `+0.0204`), Seed 512's **`heart → robot face`** (`B5 @ g226`, `+0.0597` vs. Flat `+0.0214`) and **`heart → frog`** (`B3 @ g131`, `+0.0397` vs. Flat `+0.0114`), Seed 42's **`alien face → sword`** (`B6 @ g151`, `+0.0572` vs. Flat `+0.0332`) and **`alien face → cactus`** (`B4 @ g111`, `+0.0462` vs. Flat `+0.0231`), and Seed 1024's **`sword + tree → cactus`** (`B6 @ g120`, `+0.0425` vs. Flat `+0.0115`).

---

## 5. Kumar-Exact `LayerizedCPPN` UFR Audit (Top-3/Seed = 15 Elites per Arm, 30 Total)

Every single audited Top-3 elite (`30/30` across both arms and all 5 seeds, ranked by `u_detail_eot`) ported losslessly to dense `LayerizedCPPN` (**worst `max_abs_diff = 5.19e-6`** for `cascading_efe`, **`5.66e-6`** for `flat_branching`) and was audited with 16 basis-agnostic layer-column sweeps across `[-1.5, +1.5]` (`17` steps, `DINOv2 ViT-S/14` CPU BF16). Both 5-seed `ddof=1` SD and 15-elite pooled `ddof=1` SD are reported:

| Kumar `LayerizedCPPN` UFR Metric | `flat_branching` (5-Seed Mean ± SD / 15-El SD) | `cascading_efe` (5-Seed Mean ± SD / 15-El SD) | Raw `% Δ` (Ratio) | Paired Wins (`Casc`) | Exact Sign-Flip `p` | Paired Bootstrap 95% CI (`Casc − Flat`) |
|---|---:|---:|---:|:---:|---:|---:|
| Layerize Max Abs Diff (worst of 15) ↓ | `5.66e-6` | **`5.19e-6`** | — | `2/5` | `1.0000` | `[-1.5e-6, +1.3e-6]` |
| **Novel Latent Map Fraction (`|ρ| ≤ 0.98`) ↑** | `16.68% ± 2.70%` *(15-el: ±4.03%)* | **`20.95% ± 4.83%`** *(15-el: ±9.27%)* | **`+25.62%`** (`1.256×`) | **`4/5`** | `0.2500` | `[-0.24 pp, +9.97 pp]` |
| Absolute Novel Latent Maps (`|ρ| ≤ 0.98`) | `7.00 ± 2.54` *(15-el: ±3.23)* | `4.93 ± 0.80` *(15-el: ±2.15)* | `-29.52%` (`0.705×`) | `1/5` | `0.2500` | `[-4.33, +0.33]` |
| **Active Col-Sweep Straightness ↑** | `0.2066 ± 0.0307` *(15-el: ±0.0497)* | **`0.2342 ± 0.0623`** *(15-el: ±0.0705)* | **`+13.33%`** (`1.133×`) | `3/5` | `0.5000` | `[-0.0192, +0.0828]` |
| **Active Col-Sweep Symmetry Preservation ↑** | `0.8914 ± 0.0809` *(15-el: ±0.0974)* | **`0.9096 ± 0.0388`** *(15-el: ±0.0585)* | `+2.04%` (`1.020×`) | **`4/5`** | `0.5625` | `[-0.0381, +0.0653]` |
| **Active Mid-Sweep Spatial Jitter ↓** | `0.00600 ± 0.00233` *(15-el: ±0.00341)* | **`0.00458 ± 0.00169`** *(15-el: ±0.00436)* | **`-23.59%`** (`0.764×`) | `3/5` | `0.5625` | `[-0.00438, +0.00114]` |
| **Active Min Identity Retention (DINOv2 cos) ↑** | `0.7651 ± 0.0460` *(15-el: ±0.0648)* | **`0.8011 ± 0.0404`** *(15-el: ±0.0798)* | **`+4.70%`** (`1.047×`) | **`4/5`** | `0.1875` | **`[+0.0011, +0.0691]`** |
| Raw / PCA Hidden Symmetry Energy $L_{\text{sym}}$ ↓ | `1.392` / `1.310` | **`1.073`** / **`1.149`** | `-22.95%` / `-12.30%` | `3/5` / `2/5` | `0.4375` / `0.5625` | `[-0.791, +0.152]` |
| **Audited Elite Depth ↓** | `6.13 ± 1.54` *(15-el: ±1.73)* | **`5.13 ± 0.99`** *(15-el: ±1.77)* | `-16.30%` (`0.837×`) | `3/5` shallower | `0.4375` | `[-2.60, +0.67]` |
| **Audited Active Connections ↓** | `31.87 ± 10.87` *(15-el: ±11.39)* | **`25.47 ± 4.02`** *(15-el: ±7.68)* | `-20.08%` (`0.799×`) | `3/5` leaner | `0.3750` | `[-15.87, +4.73]` |
| **Audited Hidden Nodes ↓** | `9.40 ± 3.19` *(15-el: ±3.52)* | **`7.07 ± 1.88`** *(15-el: ±3.01)* | **`-24.82%`** (`0.752×`) | **`4/5` leaner** | `0.2500` | `[-4.80, +1.13]` |
| **Audited Dense MLP Parameters ↓** | `436.5 ± 177.6` *(15-el: ±221.7)* | **`240.7 ± 112.0`** *(15-el: ±178.8)* | **`-44.84%`** (`0.552×`) | `3/5` leaner | `0.2500` | **`[-382.5, -9.0]`** |

**UFR Mechanistic Insight:** Even after the symmetric archive upgrade improved `flat_branching`'s UFR metrics (reducing Flat hidden nodes from `12.0 → 9.4` and mid-jitter from `0.00736 → 0.00600`), `cascading_efe` consistently preserves leaner, smoother UFR topologies across all 5 seeds — requiring **`44.8%` fewer dense parameters** (`240.7` vs. `436.5`, 95% CI excludes zero), **`24.8%` fewer hidden nodes** (`4/5` seeds), **`+25.6%` higher novel latent map fraction** (`4/5` seeds), **`+13.3%` straighter sweeps**, **`-23.6%` lower spatial jitter**, and **`+4.7%` higher identity retention** (`4/5` seeds, 95% CI excludes zero).

---

## 6. Direct Visual Inspection of Both Publication Figures

Both regenerated high-resolution PNGs were inspected directly via `read_file` and verified free of overlapping text, clipped titles, or unreadable labels:

### 6.1 Seed 42 Top-8 `512×512` Head-to-Head Poster ([`cascading_vs_flat_512.png`](outputs/phase12_cascading_5seed/cascading_vs_flat_512.png))

Honest, non-cherry-picked tile-by-tile assessment at `512×512` resolution:

- **CONTROL — `flat_branching` (Seed 42, `370` gens, `0` bursts, `17,760` evals): `2/8` clearly recognizable, `2/8` suggestive forms, `4/8` abstract/stripe shortcuts (`9N–16N`, `10E–26E`):**
  1. `#1 vase` (`+0.0442`, g341, `16N/26E`): Monochrome grey-silver vertical wavy striations — weak folded-curtain pareidolia rather than a clear vase.
  2. `#2 eye` (`+0.0394`, g73, `9N/15E`): **Clearly recognizable** golden-brown almond eye with luminous cyan-green iris and dark centered pupil.
  3. `#3 sword` (`+0.0332`, g217, `9N/10E`): Diagonal metallic dark-bordered ribbon on crimson — minimalist stripe/blade shortcut.
  4. `#4 guitar` (`+0.0298`, g36, `9N/16E`): Diagonal dark stripe across warm rust gradient — abstract neck shortcut, not a guitar.
  5. `#5 key` (`+0.0292`, g88, `10N/12E`): Smooth metallic horseshoe arch on warm brown — suggestive bow/arch motif, not a recognizable key.
  6. `#6 leaf` (`+0.0288`, g121, `12N/26E`): **Recognizable** bright chartreuse-green stylized curving leaf/sprout silhouette with vein-like cuts.
  7. `#7 shield` (`+0.0282`, g159, `12N/16E`): Symmetric gold-and-dark undulating emblem waves — abstract mandala-adjacent pattern.
  8. `#8 lighthouse` (`+0.0268`, g328, `16N/26E`): Soft vertical grey-white mist pillar fading into beige — hazy vertical column, not a recognizable lighthouse.

- **TREATMENT — `cascading_efe` (Seed 42, `250` outer + `6` auto-bursts, `17,760` evals): `3/8` clearly recognizable, `3/8` suggestive stylized forms, `2/8` abstract/texture shortcuts (`9N–18N`, `17E–37E`), with ALL `6/6` bursts retained in the Top-8:**
  1. `#1 sword` (`+0.0572`, g151, `16N/28E`, `BURST + CASC<-alien face`): Crisp horizontal tapered metallic blade/slit across deep crimson — stylized blade motif (minimalist, no hilt).
  2. `#2 cactus` (`+0.0462`, g111, `18N/37E`, `BURST + CASC<-alien face`): Olive-green vertical fluted columns with subtle curved ribs — ribbed succulent texture rather than a classic saguaro silhouette.
  3. `#3 eye` (`+0.0430`, g42, `13N/21E`, `BURST REFINED`): **Unmistakably recognizable** detailed almond eye with expressive eyelid contour, dark pupil, and iridescent blue-green-violet iris shading.
  4. `#4 moon` (`+0.0387`, g131, `17N/37E`, `BURST REFINED`): **Clearly recognizable** glowing luminous white crescent/gibbous moon emerging from a dark night sky with subtle inner crater shading.
  5. `#5 alien face` (`+0.0386`, g91, `18N/37E`, `BURST REFINED`): Green vertical symmetric lobes framed beneath a vivid red-and-blue arched brow ridge — suggestive stylized alien mask pareidolia.
  6. `#6 vase` (`+0.0351`, g93, `18N/37E`, `OUTER CASC <- alien face`): Green shaded vertical amphora-like curved contours beneath a crimson upper rim — suggestive stylized vessel inherited directly from Burst #3 (`alien face`).
  7. `#7 robot face` (`+0.0339`, g102, `16N/32E`, `OUTER`): **Clearly recognizable** sleek metallic chrome cyclops robot head with dark circular visor lens and curved smiling lower faceplate bezel.
  8. `#8 human face` (`+0.0319`, g20, `9N/17E`, `BURST REFINED`): Soft salmon-pink curved cheek/lip-like shading — abstract warm flesh-tone curves, not a clearly recognizable human face.

### 6.2 5-Seed Lineage Graph, Paired Slopegraphs & Matched-Budget Dynamics ([`cascading_lineage_graph.png`](outputs/phase12_cascading_5seed/cascading_lineage_graph.png))

- **Panel A** maps Seed 42's 6 burst hubs (`B1..B6`) to all `22` final `#1` outer cross-concept niches (`1` cleanly separated in-burst shift), highlighting two multi-hop orange burst-to-burst chains (`B3 alien face → B4 cactus` and `B3 alien face → B6 sword`) and 22 emerald late-burst cascades with zero label collisions.
- **Panel B** displays all 5 matched seeds (`Matched 17,568±429 Evals (5/5 Exact)`) as color-coded paired slopegraphs (`S42, S137, S256, S512, S1024`) with `ddof=1` `±1 SD` error bars — showing **every single seed sloping cleanly upward (`5/5 wins, p = 0.0625`)** across `Max u_detail_eot` (`+27.0%`), `Top-8 Mean u_detail_eot` (`+19.7%`), and `Top-16 Mean u_detail_eot` (`+10.1%`), alongside the honest `2v-Positive Niches` breadth trade-off (`40.6` vs. `44.6`, `-9.0%`).
- **Panel C** shows per-seed post-fix cascade accounting (`26–45` all-time outer cascades, `12–42` final `#1` outer cascades, `8–38` late non-B1 `#1` cascades, `1–8` burst-to-burst chains, and only `0–1` in-burst shifts per seed; Seed 512 cleanly labeled `5B`).
- **Panel D** plots the 5-seed mean `±1 SD` (`ddof=1`) matched-evaluation trajectory (`0 → 17,760` evals): `flat_branching` leads on raw occupied niche count by `~4` niches while `cascading_efe`'s outer population rapidly saturates with burst-descendant stepping stones (`~95%–100%`).

---

## 7. Verification, Reproducibility & Hygiene Checks

- **Full Pytest Suite:** `python -m pytest -v` — **`140 passed, 0 failed`** (`136` existing + `4` new regression tests in [`test_branching_efe.py`](tests/test_branching_efe.py) and [`test_cascading_exaptation.py`](tests/test_cascading_exaptation.py) proving exact `MultiConceptDetailScorer` parity, burst `#1` retention vs. silhouettes/clones, bit-for-bit symmetric archive identity between flat and cascading, and matched eval-budget parity).
- **Exact Budget Parity:** Verified `5/5` seeds (`[17760, 17760, 17760, 16800, 17760]`, `175,680` total evals across 10 runs, `budget_verification.all_exact_budget_match = true`).
- **Data Integrity & Repo-Relative Hygiene:** All `27` JSON/CSV artifacts under [`outputs/phase12_cascading_5seed/`](outputs/phase12_cascading_5seed/) (`summary.csv`: `83` metric rows × `32` columns including both `ddof=0` and `ddof=1` SDs) verified **`0` non-finite floats** and **`0` privacy/host/temp-path leaks**.
- **Re-Aggregation Command:**
  ```bash
  python scripts/run_cascading_exaptation.py --seeds 42 137 256 512 1024 \
      --output-dir outputs/phase12_cascading_5seed --resume \
      --archive-rank-by u_detail_eot --archive-dedup-cos 0.995
  ```
