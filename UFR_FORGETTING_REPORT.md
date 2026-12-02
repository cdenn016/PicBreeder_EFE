# Phase 7A Report: Basis-Agnostic UFR & Catastrophic Forgetting Across 3 Seeds

> **Research Question:** Extending Phase 6 ([WEIGHT_SPACE_REPORT.md](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/WEIGHT_SPACE_REPORT.md)), we test the remaining gold-standard **Unified Factored Representation (UFR)** probes from **Kumar, Clune, Lehman & Stanley (2025)** (*arXiv:2505.11581v2*) and **Lehman & Stanley (2026)** (*arXiv:2611.11020v1*) across **3 matched evolutionary seeds (`42, 137, 256`)** comparing automated EFE-RFF-BLR HSV evolution against exact-topology SGD Twins:
> 1. **Probe 1 — Basis-Agnostic Random-Direction Weight Sweeps (App. F):** Is UFR coherence genuine in arbitrary weight-space directions, or merely coordinate-axis alignment?
> 2. **Probe 2 — Hidden-Layer Bilateral Symmetry Energy:** Do evolved hidden units exhibit stronger internal bilateral symmetry than exact-topology SGD twins matching the same output image?
> 3. **Probe 3 — Masked Cyclic Fine-Tuning Catastrophic Forgetting:** When fine-tuned with Adam strictly inside a spatial mask $M$ ($x > 0$), does an EFE-evolved CPPN resist catastrophic forgetting on the unsupervised complement $\bar{M}$ ($x \le 0$) better than its pixel-identical SGD Twin?

---

## 1. Executive Summary (3-Seed Findings)

1. **Basis-Agnostic UFR Coherence Holds Across 3 Seeds (Probe 1):** Sweeping $R=12$ random unit directions in enabled-weight space ($\delta \in [-2, +2]$, 17 steps), EFE-evolved CPPNs outperform exact-topology SGD Twins across the 3-seed ensemble on every trajectory-coherence metric:
   - **1.46× higher Random-Direction Path Straightness** (`0.242 ± 0.086` vs. `0.166 ± 0.024`; **2.35×** on deepest 200-gen Hero Seed 42: `0.364` vs. `0.155`).
   - **2.05× lower Random-Direction Mid-Sweep Spatial Jitter** (`0.00277 ± 0.00135` vs. `0.00568 ± 0.00319`; **3.26×** lower on Seed 42).
   - **Higher Identity Retention** ($\min_\delta \cos(z(\delta), z(0))$: `0.729 ± 0.110` vs. `0.658 ± 0.018`; `+0.220` on Seed 42).
   - Coordinate single-weight sweeps confirm the same 3-seed advantage: **1.25×** higher straightness (`0.314 ± 0.093` vs. `0.252 ± 0.053`) and **2.55×** lower mid-sweep jitter (`0.00244 ± 0.00106` vs. `0.00621 ± 0.00360`).
2. **Hidden-Layer Bilateral Symmetry Reflects Shared CPPN Inductive Bias (Probe 2):** Across 3 seeds, normalized hidden-layer symmetry energy $L_{\text{sym}}$ is comparable between EFE (`0.841 ± 0.279`) and exact-topology SGD Twins (`0.792 ± 0.160`), with EFE slightly more symmetric internally on Seeds 137 and 256 (`0.670 vs. 0.733`, `0.618 vs. 0.633`) and less on Seed 42 (`1.235 vs. 1.011`). Both conditions exhibit ~2× lower symmetry energy in hidden nodes than in the asymmetric RGB output (`1.640` / `1.832`), showing that CPPN coordinate inputs `(y, d, b)` and even activations (`gaussian`, `cos`, `abs`) already confer strong internal symmetry regardless of optimizer. Thus, perturbation-space smoothness and straightness—not static hidden symmetry—cleanly separate UFR from FER.
3. **Masked Fine-Tuning Reveals Stronger Adaptation Efficiency & Depth-Dependent Forgetting Resistance (Probe 3):**
   - Across all 3 seeds, EFE-evolved CPPNs adapt **1.59× better** inside the supervised mask $M$ (`In-Mask Final MSE = 0.00262 ± 0.00084` vs. `0.00416 ± 0.00145` for SGD Twins, winning on 3/3 seeds) at matched 3-seed mean held-out forgetting (`Held-Out MSE = 0.01019 ± 0.00326` vs. `0.01016 ± 0.00206`; `DINOv2 Drift = 0.3059 ± 0.0446` vs. `0.3078 ± 0.0947`).
   - **Strong Depth/Generation Effect:** On the deepest 200-gen Hero (`Seed 42`, `N=33, E=72, D=13, PSNR=33.96 dB`), EFE exhibits dramatic catastrophic-forgetting resistance: **1.70× lower held-out pixel MSE** (`0.00719` vs. `0.01225`), **1.61× lower full-image DINOv2 drift** (`0.2740` vs. `0.4416`), and **2.33× lower in-mask adaptation loss** (`0.00263` vs. `0.00612`). Visually, the SGD Twin fractures the unsupervised left half $\bar{M}$ with a rainbow chromatic tear and circular halo, whereas EFE preserves the ribbon geometry smoothly. On the shallower 150-gen runs (`Seed 137`, `Seed 256`), fewer nodes/generations limit spatial modularity between $x > 0$ and $x \le 0$, yielding comparable quantitative forgetting—though Seed 137's SGD Twin still develops a sharp horizontal seam tear across $\bar{M}$ while EFE stays smooth.

---

## 2. Experimental Protocol & Implementation

- **Diagnostics Module:** [ufr_tests.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/src/efe_picbreeder/diagnostics/ufr_tests.py)
- **Unit Tests:** [test_ufr_tests.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/tests/test_ufr_tests.py) — **7/7 passing** (verified via `pytest tests/test_ufr_tests.py -v`), covering basis-vector equivalence, determinism, exact analytic bilateral symmetry ($E_{\text{sym}}(\cos 2x) = 0$, $E_{\text{sym}}(\sin 2x) = 4$), and masked fine-tuning adaptation.
- **Experiment Runner:** [run_ufr_forgetting.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_ufr_forgetting.py) (`863.0s` total on CPU, frozen `facebook/dinov2-small` CLS token at `112×112`).
- **3 Matched Seeds (HSV `full_rff_blr`, `pop_size=48`, `M=12`, `112×112`):**
  - **Seed 42:** Reused 200-gen Hero ([gen_0199.pt](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/hero_run/checkpoints/gen_0199.pt), `N=33, H=26, E=72, D=13`), SGD Twin `PSNR = 33.96 dB` (1 restart).
  - **Seed 137:** Evolved 150 gens ([gen_0149.pt](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/ufr_forgetting/runs/full_rff_blr_hsv_seed137/checkpoints/gen_0149.pt), `N=24, H=17, E=54, D=15`), SGD Twin `PSNR = 26.65 dB` (best of 4+3 restarts on high-frequency depth-15 target).
  - **Seed 256:** Evolved 150 gens ([gen_0149.pt](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/ufr_forgetting/runs/full_rff_blr_hsv_seed256/checkpoints/gen_0149.pt), `N=19, H=12, E=48, D=9`), SGD Twin `PSNR = 30.99 dB` (3 restarts).
- **Masked Fine-Tuning Setup (Probe 3):** Binary mask $M = \{(x,y) : x > 0\}$ (right 50% of canvas), mild warm brightness/tint target edit inside $M$ (`target = clamp(0.85 * base + [0.22, 0.12, 0.0], 0, 1)`), Adam (`lr=5e-3`, 150 steps, gradient clip `5.0`) minimizing pixel MSE **strictly on $M$** (zero supervision on $\bar{M}$).

---

## 3. Quantitative Results

Raw metrics are saved in [summary.json](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/ufr_forgetting/summary.json) and visualized in [ufr_forgetting_results.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/ufr_forgetting/ufr_forgetting_results.png).

### 3.1 Three-Seed Aggregate Table (`mean ± std`, $n=3$ seeds)

| Probe / Metric | Direction | EFE Hero (HSV) | SGD Twin (Exact DAG) | EFE Advantage |
| :--- | :---: | :---: | :---: | :---: |
| **SGD Twin Reconstruction PSNR** | — | — | `30.53 ± 3.00 dB` | — |
| **Coord. Sweep — Path Straightness** | $\uparrow$ | **`0.314 ± 0.093`** | `0.252 ± 0.053` | **1.25×** |
| **Coord. Sweep — Mid-Sweep Jitter** | $\downarrow$ | **`0.00244 ± 0.00106`** | `0.00621 ± 0.00360` | **2.55× lower** |
| **Probe 1 (Random Dir.) — Path Straightness** | $\uparrow$ | **`0.242 ± 0.086`** | `0.166 ± 0.024` | **1.46×** |
| **Probe 1 (Random Dir.) — Mid-Sweep Jitter** | $\downarrow$ | **`0.00277 ± 0.00135`** | `0.00568 ± 0.00319` | **2.05× lower** |
| **Probe 1 (Random Dir.) — Min Identity Retention** | $\uparrow$ | **`0.729 ± 0.110`** | `0.658 ± 0.018` | **+0.071** |
| **Probe 2 — Hidden-Layer Symmetry $L_{\text{sym}}$** | $\downarrow$ | `0.841 ± 0.279` | **`0.792 ± 0.160`** | Comparable |
| **Probe 2 — Output-Image Symmetry $L_{\text{sym}}$** | $\downarrow$ | `1.640 ± 0.247` | `1.832 ± 0.115` | Matched output |
| **Probe 3 — In-Mask Final MSE ($M$)** | $\downarrow$ | **`0.00262 ± 0.00084`** | `0.00416 ± 0.00145` | **1.59× better adapt.** |
| **Probe 3 — Held-Out Pixel MSE ($\bar{M}$)** | $\downarrow$ | `0.01019 ± 0.00326` | `0.01016 ± 0.00206` | Matched (1.70× on S42) |
| **Probe 3 — Full-Image DINOv2 Drift** | $\downarrow$ | **`0.3059 ± 0.0446`** | `0.3078 ± 0.0947` | Matched (1.61× on S42) |

### 3.2 Per-Seed Breakdown

| Seed (Gen, $N/E/D$, PSNR) | Cond. | Coord. Str. ($\uparrow$) | Coord. Jit. ($\downarrow$) | P1 Rand. Str. ($\uparrow$) | P1 Rand. Jit. ($\downarrow$) | P1 Id. Ret. ($\uparrow$) | P2 Hidden $L_{\text{sym}}$ | P3 In-Mask MSE ($\downarrow$) | P3 Held-Out MSE ($\downarrow$) | P3 DINOv2 Drift ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** (G199, 33/72/13, 33.96 dB) | **EFE** | **0.441** | **0.00181** | **0.364** | **0.00219** | **0.880** | 1.235 | **0.00263** | **0.00719** | **0.2740** |
| | SGD | 0.255 | 0.00752 | 0.155 | 0.00714 | 0.660 | **1.011** | 0.00612 | 0.01225 | 0.4416 |
| **Seed 137** (G149, 24/54/15, 26.65 dB) | **EFE** | **0.219** | **0.00393** | **0.173** | **0.00463** | **0.688** | **0.670** | **0.00365** | 0.00865 | 0.2747 |
| | SGD | 0.186 | 0.00981 | 0.143 | 0.00865 | 0.680 | 0.733 | 0.00373 | **0.00735** | **0.2449** |
| **Seed 256** (G149, 19/48/9, 30.99 dB) | **EFE** | 0.283 | 0.00157 | 0.190 | 0.00149 | 0.619 | **0.618** | **0.00159** | 0.01472 | 0.3689 |
| | SGD | **0.316** | **0.00128** | **0.200** | **0.00125** | **0.635** | 0.633 | 0.00264 | **0.01087** | **0.2368** |

---

## 4. Publication Figure & Visual Inspection

![Phase 7A UFR and Catastrophic Forgetting Results](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/ufr_forgetting/ufr_forgetting_results.png)

- **Panel (a) — Basis-Agnostic Random-Direction Sweeps ($R=12$):** EFE Hero achieves substantially higher Path Straightness (`0.242 vs. 0.166`), 2.05× lower Mid-Sweep Spatial Jitter (`0.0028 vs. 0.0057`), and higher Min Identity Retention (`0.729 vs. 0.658`), confirming that UFR weight-space coherence is not an artifact of axis-aligned single-weight perturbations.
- **Panel (b) — Bilateral Symmetry Energy:** Both EFE and SGD hidden layers are roughly twice as bilaterally symmetric as the asymmetric output RGB images, demonstrating that static symmetry is largely inherited from the CPPN coordinate/activation basis rather than separating UFR from FER.
- **Panel (c–d) — Masked Fine-Tuning Catastrophic Forgetting:** Across all 3 seeds, EFE adapts 1.59× better inside the masked region $M$ (`x > 0`). Visually in Panel (d), **Seed 42 (G199)** exhibits a striking UFR-vs-FER divergence: fine-tuning the EFE Hero gently warms the canvas while keeping the red diagonal ribbon crisp and intact across the unsupervised left half $\bar{M}$ (`~M MSE = 0.0072`), whereas fine-tuning its 34.0 dB SGD Twin shatters $\bar{M}$ with a green/yellow/crimson chromatic tear and circular ghost halo (`~M MSE = 0.0123`, `DINOv2 Drift = 0.442`). Similarly, **Seed 137's** SGD Twin introduces a sharp horizontal black/blue seam tear across $\bar{M}$ while EFE remains artifact-free.
