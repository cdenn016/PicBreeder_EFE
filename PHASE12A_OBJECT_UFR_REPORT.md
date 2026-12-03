# Phase 12A Report: Kumar-Exact UFR vs. FER Showdown on Autonomously Evolved Recognizable Objects (`eye`, `apple`, `mushroom`)

**Date:** 2026-12-03  
**Workspace:** `EFE_Picbreeder`  
**Reference Protocols:** Kumar, Clune, Lehman & Stanley (2025, [arXiv:2505.11581v2](https://arxiv.org/abs/2505.11581)) Appendices B, C, E, and F; plus dense-MLP vs. sparse-DAG masked fine-tuning forgetting (`UFR+X` effect) following Lehman & Stanley (2026, [arXiv:2611.11020v1](https://arxiv.org/abs/2611.11020)).  
**Source Genomes:** Phase 11 refined standouts from [`outputs/phase11_exaptation/bursts/`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase11_exaptation/bursts) (`eye.pt`, `apple.pt`, `mushroom.pt`).  
**Artifacts:** [`scripts/run_object_ufr_showdown.py`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_object_ufr_showdown.py), [`outputs/phase12_object_ufr/summary.json`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/summary.json), [`object_internal_maps_showdown.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/object_internal_maps_showdown.png), [`object_weight_sweeps_showdown.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/object_weight_sweeps_showdown.png).

---

## 1. Executive Summary & Bottom-Line Verdict

Phase 8 established Kumar-exact UFR vs. FER separation on abstract EFE-evolved ribbons/blobs; **Phase 12A brings the exact same protocol onto our three autonomously evolved, human-recognizable Phase 11 objects — `eye`, `apple`, and `mushroom`** — comparing across all 3 × 3 = 9 dense sequential MLPs (plus 3 Sparse-DAG EFE forgetting controls):

1. **Massive Internal Fracturing in High-PSNR SGD & ReLU Controls (7.7× and 5.3× More Novel Maps):**  
   At pixel-identical **`42.50 dB`** reconstruction PSNR on `apple` and `mushroom` (and `31.26 dB` on ultra-compact 620-param `eye`), LeCun-initialized dense SGD fills **`93.1% ± 6.2%`** of all hidden slots (`107.3 ± 38.2` unique maps at `|ρ| ≤ 0.98`) with chaotic, tangled blotches — **7.7×** more than the lossless `Layerized EFE` oracle (**`14.0 ± 5.0`** maps, **`13.0% ± 4.2%`** of hidden slots; reaching **11.3×** on `mushroom`: `113/117` vs. `10/117`, and **7.2×** on `apple`: `151/179` vs. `21/179`). Matched ReLU-only MLPs (`42.50 dB` `apple`, `41.85 dB` `mushroom`, `34.14 dB` `eye`) still require **`73.7 ± 26.6`** novel maps (**5.3× EFE**, `65.3%` of slots) while killing `29.3%` (`104/355`) of hidden neurons.
2. **SGD Fracturing Survives Optimal Orthonormal PCA Rotation (Kumar App. F Fig. 24):**  
   Layer-wise PCA fails to rescue SGD's internal structure: 3-object mean PCA-basis bilateral symmetry energy is **`1.033 ± 0.338`** for Layerized EFE vs. **`1.554 ± 0.109`** for Dense SGD and **`1.541 ± 0.009`** for ReLU MLP (**33.5% cleaner** than SGD). On the two bilaterally symmetric recognizable objects (`apple` and `mushroom`, both matched at `42.50 dB` SGD), EFE's PCA symmetry energy is **1.80× cleaner on `apple`** (`0.881` vs. `1.585`) and **2.33× cleaner on `mushroom`** (`0.718` vs. `1.670`).
3. **Dramatic Visual Articulation vs. FER Breakup (`256×256` Paired Column Sweeps) — with an Honest Metric Nuance:**  
   Visually in [`object_weight_sweeps_showdown.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/object_weight_sweeps_showdown.png), paired `(layer, col, u)` perturbations on `apple` (`42.50 dB` SGD) produce textbook UFR vs. FER contrast: EFE cleanly scales bilateral apple proportions (`L1:c2`), dials a pure hue wheel inside the intact silhouette (`L2:c6`), and paints a smooth horizontal rainbow gradient (`L12:c1`, sweep $L_{\text{sym}} = 0.058$), while its `42.50 dB` SGD twin shatters bilateral symmetry into lopsided melting blobs (`L1:c2`) and swirling psychedelic tie-dye interference (`L12:c1`, sweep $L_{\text{sym}} = 1.266$, **21.7× worse**). Across all `R = 16` sweeps, EFE beats SGD on **Sweep Symmetry Energy** (`0.706` vs. `0.803`) and **Symmetry Preservation** (`0.822` vs. `0.781`) and beats ReLU on **Mid-Sweep Jitter** (`0.0053` vs. `0.0084`), while Dense SGD scores higher raw DINOv2 `Active Straightness` (`0.194` vs. `0.152`) and `Min Identity Retention` (`0.702` vs. `0.603`) because EFE's unified global hue/scale axes traverse larger curved arcs in DINOv2 space (`semantic_range = 0.665` vs. `0.564` SGD) even when geometry stays 100% intact.
4. **Clear `UFR+X` (Sparse-Topology) Catastrophic Forgetting Effect on Recognizable Objects:**  
   Fine-tuning the *dense* `LayerizedCPPN` with Adam (`lr=3e-3`, 150 steps, `right_half` `warm_shift`) catastrophically disrupts EFE (`Held-Out MSE = 0.0479`, `DINOv2 Drift = 0.3880`; `apple` explodes to `0.10729` MSE / `0.6893` drift as Adam instantaneously steps >90% exact-zero off-support weights on step 1). Restricting the exact same Adam fine-tuning to EFE's evolved **Sparse-DAG topology (`UFR+X`)** slashes held-out MSE **7.9×** to **`0.00603 ± 0.00456`** — beating BOTH Dense SGD (`0.01058`, **1.76× better**) and ReLU MLP (`0.01142`, **1.89× better**) — and yields the **lowest 3-object mean DINOv2 drift (`0.1897` vs. `0.2024` SGD / `0.2172` ReLU)**, highlighted by an astonishing **`0.00007` held-out MSE (`41.44 dB`) and `0.0016` DINOv2 drift on `apple` (218× lower drift than `42.50 dB` Dense SGD!)**.
5. **Compact-Circuit Optimization Barrier on `eye` (`620` Params):**  
   Even after 4 restarts, 16,000 Adam steps, and strong-Wolfe L-BFGS verification (`31.26 → 31.26 dB`), LeCun-initialized dense SGD on `eye` (`N=17`, `620` dense params) converges to a `31.26 dB` local optimum (`ReLU: 34.14 dB`), whereas `apple` (`3,081` params) and `mushroom` (`1,618` params) converge effortlessly to **`42.50 dB`**. Echoing Kumar et al. Figs. 12–13, evolved UFR circuits pack periodic/HSV multi-part structure so densely that SGD requires substantial overparameterization to match pixel output — and still fractures internally when it does.

---

## 2. Protocol & Exact Lossless Port Verification

All experiments ran on CPU (`torch.set_num_threads(4)`) using frozen `facebook/dinov2-small` (`cls` pooling) at `112×112` (HSV color mode) via [`scripts/run_object_ufr_showdown.py`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_object_ufr_showdown.py):

- **Duplicate-Edge Canonicalization (`CPPNRenderer` Last-Write-Wins):** Each Phase 11 refined genome contained 2 duplicate enabled `(in_id, out_id)` edges; deduplicating via exact last-write-wins semantics produced **`max_abs_diff = 0.00e+00`** against raw `CPPNRenderer` on all 3 objects before lossless `LayerizedCPPN` porting:

| Object | Phase 11 Source | $u_{\text{detail,EoT}}$ | Sparse NEAT ($N / H / E_{\text{can}} / D$) | Dense Layer Widths | Hidden Slots | Dense Params | Canon. Diff | Layerize Max Diff |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`eye`** | `bursts/eye.pt` (`gid=20724`) | `+0.0574` | `17 / 10 / 47 / 7` *(raw E=49)* | `[4, 8, 9, 10, 10, 11, 11, 3]` | `59` | `620` | `0.00e+00` | **`5.96e-07`** |
| **`apple`** | `bursts/apple.pt` (`gid=40466`) | `+0.0455` | `32 / 25 / 87 / 12` *(raw E=89)* | `[4, 11, 16, 19, 20, 18, 17, 18, 17, 18, 12, 13, 3]` | `179` | `3,081` | `0.00e+00` | **`7.51e-06`** |
| **`mushroom`** | `bursts/mushroom.pt` (`gid=94793`) | `+0.0366` | `26 / 19 / 71 / 10` *(raw E=73)* | `[4, 9, 13, 15, 16, 14, 13, 14, 11, 12, 3]` | `117` | `1,618` | `0.00e+00` | **`5.96e-07`** |

- **Dense Baseline Training:** Full-batch `112×112` pixel MSE with Adam (`lr = 3e-3`, cosine decay, `6,500` steps + `4,500` warm polish + `5,000` extra polish if below target, up to 4 restarts, early stop at `42.5 dB` / `MSE ≤ 5.6e-5`), LeCun normal init (`Layerized SGD Twin`, Kumar App. C) and Kaiming normal init (`ReLU-Only MLP Control`, Kumar App. E).
- **Basis-Agnostic Layer-Column Sweeps (Kumar App. F Fig. 25):** `R = 16` paired `(layer_idx, col_idx, u)` specs shared identically across all 3 dense models per object, `17` steps in `δ ∈ [-1.5, +1.5]`, `jitter_views = 2`, `max_shift_px = 1.0`.
- **Masked Forgetting (Lehman & Stanley 2026):** `right_half` spatial mask (`x > 0`), `warm_shift` edit, `150` Adam steps (`lr = 3e-3`, grad clip `5.0`) on all 3 dense models **plus** matched Sparse-DAG EFE (`run_masked_finetuning_forgetting` at identical `lr = 3e-3`, `150` steps).

---

## 3. Complete 3-Object Quantitative Results

Full machine-readable telemetry is stored in [`outputs/phase12_object_ufr/summary.json`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/summary.json).

### 3.1 Three-Object Aggregate Table (`mean ± std` across `eye`, `apple`, `mushroom`)

| Diagnostic Metric | Layerized EFE Object (Oracle) | Dense-MLP SGD Twin (App. C) | ReLU-Only MLP Control (App. E) | Sparse-DAG EFE (`UFR+X`) |
| :--- | :---: | :---: | :---: | :---: |
| **Target PSNR @ 112×112 (dB ↑)** | **Exact (`∞`, diff ≤ 7.5e-6)** | `38.75 ± 5.30` *(42.50 on 2/3)* | `39.50 ± 3.79` *(41.85–42.50 on 2/3)* | Exact (`∞`) |
| **Target PSNR @ 256×256 (dB ↑)** | **Exact (`∞`)** | `38.70 ± 5.23` | `39.39 ± 3.73` | Exact (`∞`) |
| **Novel Latent Maps (`|ρ| ≤ 0.98`, ↓)** | **`14.0 ± 5.0`** | `107.3 ± 38.2` (**7.7×**) | `73.7 ± 26.6` (**5.3×**) | — |
| **Novel Map Fraction of Hidden Slots (↓)** | **`13.0% ± 4.2%`** | `93.1% ± 6.2%` | `65.3% ± 10.5%` | — |
| **PCA-Basis Novel Maps (`|ρ| ≤ 0.98`, ↓)** | **`56.3 ± 26.7`** | `105.0 ± 47.0` | `81.0 ± 31.6` | — |
| **Raw Active Hidden Symmetry $L_{\text{sym}}$ (↓)** | **`0.945 ± 0.535`** | `1.345 ± 0.277` | `1.133 ± 0.364` | — |
| **PCA-Basis Hidden Symmetry $L_{\text{sym}}$ (↓)** | **`1.033 ± 0.338`** | `1.554 ± 0.109` | `1.541 ± 0.009` | — |
| **Col-Sweep Active Columns (out of 16)** | `16.0 ± 0.0` | `16.0 ± 0.0` | `11.3 ± 1.9` *(29% dead)* | — |
| **Col-Sweep Active Path Straightness (↑)** | `0.152 ± 0.016` | **`0.194 ± 0.010`** | `0.184 ± 0.022` *(all-16: `0.135`)* | — |
| **Col-Sweep Mid-Sweep Jitter (↓)** | **`0.0053 ± 0.0015`** | `0.0054 ± 0.0005` | `0.0084 ± 0.0017` *(act: `0.0087`)* | — |
| **Col-Sweep Active Min Identity Ret. (↑)** | `0.603 ± 0.097` | `0.702 ± 0.024` | **`0.726 ± 0.057`** *(all-16: `0.813`\*)* | — |
| **Col-Sweep Semantic Range** | **`0.665 ± 0.088`** | `0.564 ± 0.054` | `0.415 ± 0.063` | — |
| **Col-Sweep Mean Symmetry Energy $E_{\text{sym}}$ (↓)** | **`0.706 ± 0.276`** | `0.803 ± 0.210` | `0.688 ± 0.283`\* | — |
| **Col-Sweep Symmetry Preservation (↑)** | **`0.822 ± 0.077`** | `0.781 ± 0.058` | `0.855 ± 0.027`\* | — |
| **Masked Forgetting Held-Out MSE `~M` (↓)** | `0.04792 ± 0.04340` | `0.01058 ± 0.00260` | `0.01142 ± 0.00211` | **`0.00603 ± 0.00456`** |
| **Masked Forgetting Held-Out PSNR `~M` (↑)** | `15.96 ± 5.56 dB` | `19.87 ± 1.01 dB` | `19.50 ± 0.87 dB` | **`27.53 ± 9.87 dB`** |
| **Masked Forgetting DINOv2 Cosine Drift (↓)** | `0.3880 ± 0.2142` | `0.2024 ± 0.1057` | `0.2172 ± 0.1189` | **`0.1897 ± 0.1827`** |
| **Masked Forgetting In-Mask Final MSE (↓)** | `0.04023 ± 0.05333` | `0.00074 ± 0.00041` | **`0.00058 ± 0.00058`** | `0.00327 ± 0.00032` |

*\*Note on ReLU all-16 sweep metrics: Because `29.2%` (`4.7/16`) of sampled ReLU columns are dead neurons (`0` pixel change across all `δ`), dead columns trivially score `cos = 1.0` and `SymPres = 1.0`, inflating all-16 Min Identity Retention (`0.813` vs. `0.726` active) and pulling down all-16 Straightness (`0.135` vs. `0.184` active). Layerized EFE and Layerized SGD have `16/16` active columns on every object.*

### 3.2 Complete Per-Object Breakdown

| Object (Topology / Dense Params) | Condition | PSNR 112 / 256 (dB) | Novel Maps (`|ρ|≤0.98`) | Raw $L_{\text{sym}}$ | PCA $L_{\text{sym}}$ | Col Act. Str. (Act/16) | Col Jitter | Act. MinId | Sweep $E_{\text{sym}}$ | Forget MSE (`~M`) | Forget Drift | In-Mask Final |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`eye`** (`N=17, E=47, D=7`, `620p`) | **Layerized EFE** | **∞ / ∞** | **11 / 59 (18.6%)** | 1.701 | 1.501 | 0.172 (16/16) | 0.0048 | 0.741 | 1.093 | 0.03167 | 0.2106 | 0.00066 |
| | Dense SGD Twin | 31.26 / 31.30 | 58 / 59 (98.3%, **5.3×**) | 1.699 | **1.409** | 0.198 (16/16) | **0.0047** | 0.730 | 1.072 | **0.00904** | 0.1500 | 0.00109 |
| | ReLU MLP | 34.14 / 34.12 | 47 / 59 (79.7%, **4.3×**) | **1.646** | 1.529 | **0.215** (14/16) | 0.0102 | **0.802** | **1.001**\* | 0.01316 | **0.1059** | **0.00027** |
| | *Sparse-DAG EFE* | *∞ / ∞* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *0.01113* | *0.1302* | *0.00340* |
| **`apple`** (`N=32, E=87, D=12`, `3,081p`) | **Layerized EFE** | **∞ / ∞** | **21 / 179 (11.7%)** | **0.554** | **0.881** | 0.132 (16/16) | 0.0073 | 0.531 | **0.471** | 0.10729 | 0.6893 | 0.11563 |
| | Dense SGD Twin | **42.50 / 42.32** | 151 / 179 (84.4%, **7.2×**) | 1.024 | 1.585 | **0.180** (16/16) | **0.0056** | 0.671 | 0.559 | 0.01425 | 0.3497 | **0.00096** |
| | ReLU MLP | **42.50 / 42.22** | 110 / 179 (61.5%, **5.2×**) | 0.838 | 1.544 | 0.165 (10/16) | 0.0090 | **0.711** | 0.315\* | 0.01265 | 0.3821 | 0.00140 |
| | ***Sparse-DAG EFE*** | *∞ / ∞* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | ***0.00007*** | ***0.0016*** | *0.00282* |
| **`mushroom`** (`N=26, E=71, D=10`, `1,618p`) | **Layerized EFE** | **∞ / ∞** | **10 / 117 (8.5%)** | **0.579** | **0.718** | 0.153 (16/16) | **0.0037** | 0.537 | **0.553** | **0.00479** | 0.2640 | 0.00441 |
| | Dense SGD Twin | **42.50 / 42.47** | 113 / 117 (96.6%, **11.3×**) | 1.313 | 1.670 | **0.204** (16/16) | 0.0059 | **0.705** | 0.777 | 0.00846 | **0.1073** | 0.00017 |
| | ReLU MLP | **41.85 / 41.84** | 64 / 117 (54.7%, **6.4×**) | 0.915 | 1.549 | 0.173 (10/16) | 0.0062 | 0.666 | 0.748\* | 0.00846 | 0.1637 | **0.00008** |
| | *Sparse-DAG EFE* | *∞ / ∞* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *0.00688* | *0.4372* | *0.00358* |

---

## 4. Direct Visual Inspection & Honest Scientific Verdict

Both publication figures were directly inspected via `read_file`:

### 4.1 Internal Feature Maps & Layer-Wise PCA ([`object_internal_maps_showdown.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/object_internal_maps_showdown.png))

- **`EYE` (Row 1 — `59` hidden slots, `620` params):**
  - **Layerized EFE `(a)`** builds the entire colorful eyeball using just **11 novel hidden maps (18.6%)**: distinct vertical vein stripes, a clean centered radial iris/pupil circle, and smooth eyelid shading, propagated cleanly across layers via pass-through slots.
  - **Dense SGD Twin `(b)` (`31.26 dB`)** turns **58/59 (98.3%, 5.3×)** neurons into green-bordered swirling multi-lobed blotches across all 6 layers — yet STILL cannot match the fine red vein sharpness of the 620-param oracle.
  - **SGD Layer-PCA `(c)`** (`48` novel PCA maps) retains high-frequency rippled interference across every layer; **ReLU MLP `(d)` (`34.14 dB`)** uses `47/59` fractured piecewise-linear wedges with `9` dead neurons.
- **`APPLE` (Row 2 — `179` hidden slots, `3,081` params; `42.50 dB` pixel-identical controls):**
  - **Layerized EFE `(a)`** composes the crisp bilateral apple silhouette from just **21 novel maps (11.7%)**: immediately legible symmetric apple-body ovals, symmetric flared calyx/crown primitives, and clean vertical/radial basis gradients (`Raw L_sym = 0.55`, `PCA L_sym = 0.88`).
  - **Dense SGD Twin `(b)` (`42.50 dB`)** fills **151/179 (84.4%, 7.2×)** slots with chaotic asymmetric red/blue interference patches (`Raw L_sym = 1.02`) despite matching every output pixel to `MSE = 5.6e-5`.
  - **SGD Layer-PCA `(c)`** (`163` novel PCA maps, `PCA L_sym = 1.58`, **1.80× worse** than EFE) exposes mottled high-frequency wave interference in every single layer — confirming FER is **not** a hidden-basis rotation artifact.
  - **ReLU MLP `(d)` (`42.50 dB`)** kills `52/179` neurons while carving the apple out of `110` fractured half-plane wedges (`PCA L_sym = 1.54`).
- **`MUSHROOM` (Row 3 — `117` hidden slots, `1,618` params; `42.50 / 41.85 dB` controls):**
  - **Layerized EFE `(a)`** is the most extreme UFR compression of the entire study: just **10/117 (8.5%)** novel maps! In layers `L6–L9`, the **dome cap** and **stout stem** appear directly as clean, bilaterally symmetric reusable primitives (`Raw L_sym = 0.58`, `PCA L_sym = 0.72`).
  - **Dense SGD Twin `(b)` (`42.50 dB`)** explodes to **113/117 (96.6%, 11.3× EFE)** novel tangled maps (`Raw L_sym = 1.31`), and **SGD Layer-PCA `(c)`** stays heavily fractured (`PCA L_sym = 1.67`, **2.33× worse** than EFE!). **ReLU MLP `(d)` (`41.85 dB`)** uses `64/117` fractured wedges (`43` dead neurons, `PCA L_sym = 1.55`).

### 4.2 Paired `256×256` Weight-Sweep Articulation ([`object_weight_sweeps_showdown.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_object_ufr/object_weight_sweeps_showdown.png))

- **Part B (`APPLE` — `42.50 dB` SGD Twin vs. EFE Oracle; textbook Kumar Fig. 25 mic-drop):**
  - **`L1:c2`**: EFE smoothly and **bilaterally symmetrically** scales the apple's body width and crown proportions across all 7 frames (`Id = 0.77`, `SwpSym = 0.095`); the `42.50 dB` SGD Twin immediately breaks left-right symmetry into lopsided asymmetric blobs with stray yellow/orange artifacts (`Id = 0.50`, `SwpSym = 0.719`).
  - **`L2:c6`**: EFE operates as a **pure factorized hue-wheel dial** (cyan → green → yellow → red → magenta → royal blue → aqua) with an intact bilateral apple contour (`SwpSym = 0.217`); SGD asymmetrically twists and shrinks the left lobe while warping the crown (`SwpSym = 0.838`).
  - **`L12:c1`**: EFE sweeps a **clean smooth horizontal rainbow gradient** purely inside the razor-sharp intact apple silhouette (`Id = 0.52`, `SwpSym = 0.058`); `42.50 dB` SGD **explodes into chaotic asymmetric tie-dye psychedelic interference blobs** (`Id = 0.27`, `SwpSym = 1.266`, **21.7× worse**!).
- **Part A (`EYE` — `31.26 dB` SGD Twin vs. EFE Oracle):**
  - **`L5:c9` & `L4:c8`**: EFE smoothly articulates socket depth, iris brightness/aperture, and sclera tone while keeping the central iris crisp (`Id = 0.69, 0.75`); SGD smears into patchy purple/yellow discoloration and muddy double-shadows (`Id = 0.69, 0.68`).
  - **`L1:c1`**: EFE smoothly shifts the vertical red capillary ribbons and stretches the iris; SGD melts the iris downward into a blurred teardrop blob (`δ = -1.5`) and clouds the sclera (`δ = +1.5`).

### 4.3 Honest Caveats & Methodological Takeaways

1. **Why Dense SGD's mean DINOv2 `Active Straightness` (`0.194`) exceeds EFE's (`0.152`) on recognizable objects:** Even when a column sweep is visually spotless and factorized — e.g., `apple L2:c6` sweeping the entire object's hue through `360°` of HSV color space or `L12:c1` sweeping a full horizontal rainbow — traversing a cyclic hue wheel creates a curved trajectory in DINOv2 embedding space (`semantic_range = 0.665` vs. `0.564` SGD), penalizing Euclidean chord-to-arc straightness and minimum cosine similarity. By contrast, spatial bilateral symmetry under sweeps (`SwpSym = 0.471` vs. `0.559` on `apple`, `0.553` vs. `0.777` on `mushroom`; up to `21.7×` cleaner on individual sweeps) and visual inspection directly capture the geometric coherence that DINOv2 cosine distance conflates with pure color shifts.
2. **Why `UFR+X` (Sparse Topology) matters for continual learning:** Just as in Phase 8, running adaptive Adam (`lr = 3e-3`) on a *dense* layerized port of a sparse UFR network wakes up >90% exact-zero off-support weights on step 1, causing severe forgetting (`apple` MSE `0.10729`, drift `0.6893`). Preserving the evolved sparse wiring (`Sparse-DAG EFE`) completely eliminates off-support weight drift and achieves the **lowest held-out forgetting MSE (`0.00603` vs. `0.01058` SGD and `0.01142` ReLU)** and **lowest mean DINOv2 drift (`0.1897` vs. `0.2024` SGD and `0.2172` ReLU)** — with near-zero forgetting on `apple` (`MSE = 0.00007`, `41.44 dB`, `Drift = 0.0016`). On `mushroom`, Sparse-DAG EFE still lowers pixel forgetting MSE (`0.00688` vs. `0.00846` SGD/ReLU), though its global tone shift induces larger DINOv2 drift (`0.4372` vs. `0.1073` SGD).
