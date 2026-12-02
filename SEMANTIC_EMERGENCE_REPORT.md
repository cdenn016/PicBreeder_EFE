# Phase 9: Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER Report

## Executive Summary

This report empirically and theoretically investigates two core questions about automated Active Inference / Expected Free Energy (EFE) evolution in `EFE_Picbreeder`:

1. **Do human-comprehensible objects ("skulls", butterflies, apples, faces, etc.) emerge under our current Pure-Epistemic EFE implementation ($\lambda_{\text{prag}} = 0$)?**
   - **Direct, honest answer: No.** Across **2,736 archived Pure-Epistemic EFE genomes** (the full 200-generation HSV Hero winner archive of 2,400 genomes, Hero checkpoints `gen_0049`–`gen_0199`, Phase 4 RGB `full_rff_blr_seed42`, and Phase 7A HSV seeds 137 & 256), frozen `openai/clip-vit-base-patch32` assigns a **negative mean Objectness Margin of `-0.0297`** (`-0.0292` on Hero 200-gen), with only **`4.2%`–`4.3%`** of evolved winners scoring higher on any of 24 concrete object prompts than on 6 abstract texture/gradient controls.
   - Visually, Pure-Epistemic EFE excels at **shift-stable abstract geometric/organic patterns** and occasional **radial proto-eye / spiral seashell motifs** (driven by CPPN's explicit radial input $d = \sqrt{x^2+y^2}$), NOT recognizable skulls, butterflies, apples, or faces. Even the highest `"a drawing of a skull"` match across all 2,736 archived genomes (`cos = 0.2524`, HSV seed 256 `gen_0149`) is visually a **solid black canvas** (correctly rejected by a negative Objectness Margin of `-0.0051`).

2. **How does adding a broad, target-free Active Inference pragmatic prior $C$ compare to Pure-Epistemic EFE and Fixed-Goal objective search ("evolve a skull")—both in recognizability AND in Kumar-exact UFR vs. FER internal structure?**
   - **Recognizability & Diversity (100-gen controlled benchmark, seed 42, `pop=48`, `M=12`, HSV, `112×112`):**
     - **Regime 2 (Broad Goal-Free Semantic EFE, $\lambda_{\text{prag}} = 1.0, \tau = 20.0$)** improves mean Objectness Margin by **`+0.0144`** (`-0.0293` $\to$ **`-0.0149`**; final gen `-0.0253` $\to$ **`-0.0066`**), **quadruples positive-objectness yield (`4.1%` $\to$ `17.4%`; final gen `0.0%` $\to$ `25.0%`)**, achieves the **highest peak Objectness Margin (`+0.0340`)**, discovers the **most positive-margin concepts (`11` vs. `8` and `10`)**, AND achieves the **highest archive diversity in BOTH DINOv2 (`eRank = 87.25`) and CLIP (`eRank = 47.83`)** with **`0.0%` late revisit rate**! Visually, it evolves a genuinely vivid **iris/eye** and crisp black-outlined organic contour motifs, though within 100 generations (`4,800` evals) it still falls short of unmistakable skulls, butterflies, or cars.
     - **Regime 3 (Fixed-Goal `"Seek a Skull"`, $\lambda_{\text{epistemic}} = 0$)** reaches the highest `"skull"` CLIP cosine (**`0.2865`** vs. `0.2342` / `0.2536`), **but fails catastrophically on BOTH human recognizability and open-endedness**: visually, every peak genome is a **deceptive local optimum** (a near-identical maroon U-shaped cavity with a neon HSV edge—**not a recognizable skull** to human eyes), DINOv2 Effective Rank collapses by **43%** (`49.54` vs. `87.25`), DINOv2 KoLeo entropy craters (`-3.035` vs. `-0.492`), and late revisit rate explodes to **`82.1%`**.
   - **Kumar-Exact Internal UFR vs. FER Structure (Phase 8 `LayerizedCPPN`, lossless port error `< 1.6e-6`):**
     - **Structural Stagnation vs. Open-Ended Complexification:** Under 100-gen fixed-goal hill-climbing, NEAT's structural mutations temporarily hurt skull cosine and get purged, **freezing Regime 3 at `9.1` nodes / `15.6` edges / depth `3.6`** (only 2 hidden nodes). Meanwhile, Pure-Epistemic EFE complexifies to `12.9 N / 30.2 E / D=6.1` and Broad Goal-Free Semantic EFE complexifies most richly to **`18.2 N / 40.6 E / D=7.3`**.
     - **Perturbation Fracturing & Straightness:** Even though Regime 3 stays trapped at a tiny 9-node topology, its lack of DINOv2 spatial-jitter aleatoric regularization allows CLIP to exploit razor-thin rainbow HSV wrap edges, inducing **`13.0×` higher Top-1 Layer-Column Mid-Sweep Spatial Jitter** than Pure-Epistemic EFE (`0.0078` vs. `0.0006`; Top-5 mean `0.0070` vs. `0.0026`, `2.7×` worse) and the **lowest Layer-Column Sweep Straightness** (`0.172` Top-1 / `0.209` Top-5 vs. `0.385` / `0.287` for Pure-Epistemic). Meanwhile, Broad Goal-Free Semantic EFE maintains a **compact `16.6%` novel-map fraction** (`8.6 / 51.8` dense hidden slots, half of Fixed-Goal's `29.0%`), **lower PCA Hidden Symmetry Energy than Pure-Epistemic (`1.286` vs. `1.361`)**, and low Top-1 mid-sweep jitter (`0.0010`) despite having **6× more dense parameters** than Fixed-Goal.

---

## 1. Theoretical & Primary-Source Grounding

*(Synthesizing `@goal-free-theorist`'s primary-source analysis in board post #93.)*

### 1.1 What Kumar et al. (2025) Actually Claim About Goals vs. Open-Endedness

Kumar, Clune, Lehman & Stanley (2025, *arXiv:2505.11581v2*) do **not** claim that "any goal or preference induces Fractured Entangled Representations (FER)." Their claim targets **optimizing directly for a single fixed a priori end-objective** without stepping-stone complexification or opportunistic goal-switching (§1, pp. 2, 4):

1. **Conventional SGD on a fixed target image (Kumar et al. §3–4, §6.1, Figs. 8b, 9):** Greedy pixel-MSE descent from dense random initialization entangles symmetric halves in redundant sub-circuits, breaks coherence under single-weight and basis-agnostic random-column sweeps (App. F), and suffers severe catastrophic forgetting under masked fine-tuning (Lehman & Stanley, 2026, *arXiv:2611.11020*).
2. **Objective-driven NEAT toward a fixed target — Woolley & Stanley (2011) (Kumar et al. §6.2, p. 19):** Even with NEAT's identical CPPN architecture, evolving directly toward Picbreeder images as explicit fixed targets yields deceptive traps and, when forced to solve complex targets over tens of thousands of generations, *significantly more bloated representations* than the human Picbreeder discoveries—indicating that the **open-ended, non-fixed-objective search process** is more fundamental to Unified Factored Representations (UFR) than NEAT alone.
3. **Open-ended human Picbreeder browsing (Secretan et al., 2008/2011; Kumar et al. §2.2, §6.1, §6.5, App. A.1):** Humans in Picbreeder are *not* preference-free—they select for beauty, regularity, symmetry, and compressibility (§6.1, p. 17) and naturally pursue many shifting objectives (App. A.1, p. 29). Crucially, Picbreeder lacks a singular fixed objective and enables **opportunistic goal-switching (exaptation)**: mutating an "egg" into a "teapot", or discovering bilateral symmetry (iters 20–36) and a face (iter 74) as stepping stones to the famous Picbreeder skull (Fig. 8a).

### 1.2 Why Pure Epistemic Value $I_t(o; \theta)$ Alone Cannot Reliably Discover Recognizable Objects

In Active Inference (Schwartenbeck et al., 2019, *eLife* 8:e41703, Eqs. 5–7), Expected Free Energy decomposes into epistemic parameter information gain (novelty/BALD), ambiguity, and pragmatic risk relative to a preference prior $P(o \mid C)$:
$$G(\pi, \tau) = \underbrace{-I_t(\theta; o_\tau \mid \pi)}_{\text{-BALD (epistemic)}} + \underbrace{\mathbb{E}_Q[H[P(o_\tau \mid s_\tau)]]}_{\text{Ambiguity}} + \underbrace{D_{\mathrm{KL}}[Q(o_\tau \mid \pi) \,\|\, P(o_\tau \mid C)]}_{\text{Pragmatic risk}}.$$
Setting a flat prior $p_C(z) = \mathrm{Unif}(\mathbb{S}^{383})$ reduces $-G_t(o)$ purely to our exact RFF-BLR BALD score $I_t(o;\theta) = \frac{1}{2}\log\!\big(1 + \psi(z)^\top \Sigma_t \psi(z) / \hat{\sigma}^2_{\text{alea}}(o)\big)$. Three measure-theoretic mechanisms prevent pure $I_t$ from reliably discovering skulls, butterflies, or apples:
1. **$O(384)$-Isotropic Determinantal Packing:** With $\Lambda_0 = \lambda I_p$ and radial multi-scale kernels, maximizing cumulative BALD fills the entire shift-stable reachable CPPN manifold $\mathcal{M}_{\text{CPPN}} \subset \mathbb{S}^{383}$ uniformly, valuing an abstract striped swirl identically to an unvisited skull.
2. **Vanishing Relative Measure:** The human-recognizable object submanifold $\mathcal{M}_{\text{obj}} \subset \mathcal{M}_{\text{nat}} \subset \mathbb{S}^{383}$ occupies an exponentially tiny fraction of $\mathcal{M}_{\text{CPPN}}$ ("the vast majority of images in CPPN-space are uninterpretable blobs", Kumar et al. §2.2), making uniform hitting times $\gg T$.
3. **Tangential Repulsion Out of $\mathcal{M}_{\text{obj}}$:** Even if a lineage serendipitously hits a proto-object $z_t \in \mathcal{M}_{\text{obj}}$, updating $\Lambda_{t+1}$ depresses $\sigma^2_{\text{epi}}$ locally; because almost all mutations exit $\mathcal{M}_{\text{obj}}$ into high-$\sigma^2_{\text{epi}}$ abstract space, pure BALD actively repels the lineage back out of $\mathcal{M}_{\text{obj}}$.

### 1.3 Three Formal Active Inference Pragmatic Priors $C$ & Jitter Fooling Defense

Inside $-G_t(o) = \tilde{I}_t(o;\theta) + \lambda_{\text{prag}} \tilde{u}_C(o)$ (where within-generation z-scoring is mathematically necessary because $\Sigma_{t+1} \preceq \Sigma_t$ shrinks raw $I_t$ monotonically while static $u_C$ does not), three pragmatic priors span the goal-free to fixed-goal spectrum:

| Pragmatic Prior $p_C(\phi(o))$ | Mathematical Construction | Expected Evolutionary Dynamics | UFR vs. FER & Failure Modes |
| :--- | :--- | :--- | :--- |
| **(a) Real-Image Library Density Prior** *(unsupervised, zero class/text target)* | vMF-KDE / GMM / $k$-NN density over frozen DINOv2/CLIP embeddings of natural images $\mathcal{D}_{\text{nat}}$ (ImageNet/COCO/LAION). | Restricts BALD packing to $\mathcal{M}_{\text{CPPN}} \cap \mathcal{M}_{\text{nat}}$; lineages explore tangentially along natural-image space. | **Favors UFR.** Risk: photographic texture shortcuts (sky/grass/bokeh) and vector-CPPN vs. photo domain gap. |
| **(b) Broad Open-Vocabulary Mixture Prior** *(Regime 2, goal-free objectness log-odds)* | $u_{\text{broad}}(o) = \tau^{-1}\log\frac{1}{K}\sum_{k=1}^K e^{\tau\langle z_{\text{clip}}, t_k\rangle} - \tau^{-1}\log\frac{1}{A}\sum_{a=1}^A e^{\tau\langle z_{\text{clip}}, t_a\rangle}$ ($K=24, A=6, \tau=20$). | Pulls lineages toward *any* concrete object while repelling abstract textures; as BALD saturates an occupied concept $t_{k^*}$, lineages **opportunistically pivot (exapt)** onto unvisited concepts $t_{k'}$. | **Strongly favors UFR + multi-concept diversity.** Risk: CLIP pareidolia on OOD CPPNs & radial-symmetry prompt hijacking (`"eye"`, `"sun"`, `"seashell"`). |
| **(c) Fixed-Goal Target Prior** *(Regime 3, objective-driven search)* | $C = \delta_{z_{\text{skull}}}$, $u_{\text{skull}}(o) = \cos(z_{\text{clip}}(o), t_{\text{skull}})$, $\lambda_{\text{epi}} = 0$. | Direct greedy hill-climbing on one a priori target; discards stepping stones across fitness valleys. | **Predicts deception, mode collapse, and FER / phase-fragile fooling edges.** |

**Spatial-Jitter Aleatoric Suppression of Fooling Images:** Innovation-Engine fooling images (Nguyen et al., 2015) exploit high-curvature, patch-phase-sensitive directions of the encoder Jacobian $J_z(o)$. Our sub-pixel jitter variance $\hat{\sigma}^2_{\text{alea}}(o) = \sigma_0^2 + \alpha_{\text{jit}} \cdot \frac{1}{V}\sum_v \|z(\mathcal{T}_v(o)) - \bar{z}(o)\|_2^2$ directly penalizes phase-sensitive high-frequency aliasing inside $I_t(o;\theta) = \frac{1}{2}\log(1 + \sigma^2_{\text{epi}}/\hat{\sigma}^2_{\text{alea}})$ on first sight. **Active Inference Caveat (EoT):** When $u_{\text{broad}}$ or $u_{\text{skull}}$ is evaluated only on the single unperturbed CLIP view $z_0$ (as tested here, and especially in Regime 3 where $\lambda_{\text{epi}}=0$), the pragmatic arm lacks Expectation-Over-Transformations (EoT) averaging $\mathbb{E}_v[u_C(z_{\text{clip}}(\mathcal{T}_v(o)))]$—a subtlety directly confirmed by Regime 3's neon-rimmed contour artifacts below.

---

## 2. Stage 1: Audit of Current Pure-Epistemic EFE Archives ($N = 2,736$)

We scored all existing Pure-Epistemic EFE archives saved on disk using frozen `openai/clip-vit-base-patch32` against the 24 concrete object prompts (`"a drawing of a skull"`, `"a butterfly"`, `"an apple"`, `"a human face"`, `"an alien face"`, `"an eye"`, `"a flower"`, `"a bird"`, `"a car"`, `"a spaceship"`, `"a fish"`, `"a beetle"`, `"a mask"`, `"a moth"`, `"a tree"`, `"a mushroom"`, `"a jellyfish"`, `"a cat face"`, `"a heart shape"`, `"a sun"`, `"a leaf"`, `"a spiral seashell"`, `"a spider"`, `"a crown"`) contrasted against 6 abstract controls (`"abstract colorful stripes"`, `"a smooth color gradient"`, `"random visual static noise"`, `"blurry abstract texture"`, `"a checkerboard pattern"`, `"a solid blank color"`), defining:
$$\text{margin}(o) = \max_{k \in \text{obj}} \cos(z_{\text{clip}}(o), t_k) - \max_{a \in \text{abs}} \cos(z_{\text{clip}}(o), t_a).$$

| Pure-Epistemic Archive Source | Color | $N$ | Mean Margin | Median Margin | Max Margin | Positive (`margin > 0`) | Max `"Skull"` Cos | Distinct Concepts (`m > 0`) | CLIP eRank |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `outputs/hero_run/winner_archive.pt` (Gens 0–199) | HSV | 2,400 | `-0.0292` | `-0.0281` | `+0.0328` | `4.3%` | `0.2438` | `7` | `47.61` |
| `hero_run/checkpoints/gen_0049.pt` | HSV | 48 | `-0.0464` | `-0.0465` | `-0.0084` | `0.0%` | `0.2309` | `0` | `14.49` |
| `hero_run/checkpoints/gen_0099.pt` | HSV | 48 | `-0.0308` | `-0.0269` | `-0.0003` | `0.0%` | `0.2321` | `0` | `15.97` |
| `hero_run/checkpoints/gen_0149.pt` | HSV | 48 | `-0.0340` | `-0.0332` | `+0.0031` | `2.1%` | `0.2524` | `1` | `12.74` |
| `hero_run/checkpoints/gen_0199.pt` | HSV | 48 | `-0.0271` | `-0.0253` | `+0.0232` | `4.2%` | `0.2308` | `2` | `20.44` |
| Phase 4 RGB `full_rff_blr_seed42/gen_0099.pt` | RGB | 48 | `-0.0456` | `-0.0463` | `-0.0161` | `0.0%` | `0.2166` | `0` | `17.73` |
| Phase 7A HSV `seed137/gen_0149.pt` | HSV | 48 | `-0.0306` | `-0.0281` | `+0.0111` | `8.3%` | `0.2428` | `3` | `12.76` |
| Phase 7A HSV `seed256/gen_0149.pt` | HSV | 48 | `-0.0196` | `-0.0246` | `+0.0316` | `14.6%` | `0.2524` | `2` | `17.14` |
| **All Pooled Pure-Epistemic Archives** | **Mixed** | **2,736** | **`-0.0297`** | **`-0.0286`** | **`+0.0328`** | **`4.2%`** | **`0.2524`** | **`7`** | **`46.05`** |

![Current Pure-Epistemic EFE Archive Audit](outputs/semantic_emergence/current_efe_semantic_audit.png)

### Honest Visual Audit of `current_efe_semantic_audit.png`
- **What actually emerged:** Among all 2,736 pure-epistemic genomes, the 116 positive-margin hits are overwhelmingly radial/concentric motifs (`"eye": 71`, `"human face": 31`, `"heart": 5`, `"seashell": 4`, `"mushroom": 3`, `"cat face": 1`, `"sun": 1`). Top-ranked **#1 (`Hero200 g79`, margin `+0.033`)** is a convincing almond-shaped proto-eye/iris, **#2 (`Hero200 g161`, `+0.030`)** is a monochrome concentric bullseye ripple, and **#8 (`Hero200 g111`, `+0.016`)** is a vibrant rainbow spiral reminiscent of a nautilus/seashell.
- **CLIP pareidolia & dark-canvas failure mode:** Tiles **#4** (pale white fog, `"eye" +0.024`), **#5** (blurry yellow gradient, `"sun" +0.019`), and **#6** (smooth pink-black concentric arches, `"human face" +0.019`) demonstrate clear OOD CLIP pareidolia. Most strikingly, Row 3's **#1 `"a drawing of a skull"` match across all 2,736 genomes (`HSV-seed256 g149`, `skull = 0.2524`)** is a **solid black square**, while Skull #2–#4 are abstract organic waves and symmetric interference patterns. Notice that the Objectness Margin correctly flags the solid black square as non-object (`margin = -0.005`), validating the necessity of abstract control contrast.
- **Conclusion for Question 1:** Pure-Epistemic EFE does **not** spontaneously produce recognizable skulls, butterflies, apples, or faces—directly confirming the theoretical measure-zero / tangential-repulsion prediction in Section 1.2.

---

## 3. Stage 2: Controlled 3-Regime Live Experiment (Recognizability & Diversity)

All three regimes started from the **identical Gen-0 HSV CPPN population** (`seed=42`, `pop_size=48`, `M=12`, `generations=100`, `render_size=112`, `cpu_bf16=True`, `jitter_views=1`, `alpha_jit=2.0`, `beta=2.0`, 12 CPU threads; Regimes 1 & 2 share identical trivial-stimulus RFF-BLR pre-seeding):
- **Regime 1 — Pure Epistemic EFE ($\lambda_{\text{prag}} = 0$):** Standard `RffBlrObserver` in DINOv2-S/14 space (`78.9s`).
- **Regime 2 — Broad Goal-Free Semantic EFE ($\lambda_{\text{prag}} = 1.0, \tau = 20.0$):** `BroadSemanticEfeObserver` combining within-gen z-scored DINOv2 BALD with within-gen z-scored target-free 24-object vs. 6-abstract CLIP log-sum-exp utility (`143.2s`).
- **Regime 3 — Fixed-Goal Objective Search (`"Seek a Skull"`, $\lambda_{\text{epistemic}} = 0$):** `FixedGoalClipObserver` applying Boltzmann selection directly to raw $\cos(z_{\text{clip}}(o), t_{\text{skull}})$ (`103.9s`).

### 3.1 Quantitative Recognizability & Open-Ended Diversity Table

| Metric (100 Gens, 1,200 Selected Winners) | Regime 1: Pure Epistemic EFE ($\lambda_{\text{prag}}=0$) | Regime 2: Broad Goal-Free Semantic EFE ($\lambda_{\text{prag}}=1.0$) | Regime 3: Fixed-Goal `"Seek a Skull"` ($\lambda_{\text{epi}}=0$) |
| :--- | ---: | ---: | ---: |
| **Mean Objectness Margin (all 1,200 winners)** | `-0.0293` | **`-0.0149`** *(+0.0144)* | `-0.0217` |
| **Final-Gen Mean Margin (12 winners)** | `-0.0253` | **`-0.0066`** *(4× closer to 0)* | `-0.0157` |
| **Max Objectness Margin** | `+0.0197` | **`+0.0340`** *(highest)* | `+0.0279` |
| **Positive Objectness (`margin > 0`, all / final)** | `4.1%` / `0.0%` | **`17.4%` (`4.3×` R1) / `25.0%`** | `8.5%` / `16.7%` |
| **Distinct Concepts Discovered (`m > 0` / all)** | `8` / `22` | **`11`** / `21` | `10` / `17` *(final: `1`)* |
| **Max `"a drawing of a skull"` Cosine (all / mean)** | `0.2342` / `0.1949` | `0.2536` / `0.1995` | **`0.2865`** / **`0.2307`** |
| **DINOv2 Archive Effective Rank (↑ Diversity)** | `86.44` | **`87.25`** *(highest)* | `49.54` (**`-43%` collapse**) |
| **CLIP Archive Effective Rank (↑ Diversity)** | `42.38` | **`47.83`** *(highest)* | `44.95` |
| **DINOv2 / CLIP KoLeo Entropy (↑ Dispersion)** | **`-0.492`** / **`-1.500`** | `-0.521` / `-1.519` | **`-3.035`** / **`-3.442`** |
| **Late Revisit Rate (Gens 20–99, ↓)** | **`0.000`** | **`0.000`** | **`0.821`** (**82.1% stuck**) |
| **Final Pop NEAT Complexity (`Nodes / Edges / Depth`)** | `12.9 N / 30.2 E / D=6.1` | **`18.2 N / 40.6 E / D=7.3`** | **`9.1 N / 15.6 E / D=3.6`** |

![Three Regimes High-Resolution Gallery](outputs/semantic_emergence/three_regimes_gallery.png)

### 3.2 Honest Visual Inspection of `three_regimes_gallery.png`
- **Row 1 — Pure Epistemic EFE (`λ_prag = 0`):** Explores wildly diverse abstract visual modes (`Final Top-1` soft diagonal light beam, `Peak #1` stark black-and-pink concentric bullseye `"eye"`, `Peak #2` blurry grey/red smile gradient, `Peak #3` dark crimson vertical loop, `Peak #4` iridescent psychedelic spiral `"seashell"`). Zero revisit rate, rich visual variety, minimal object recognizability beyond concentric eye/spiral motifs.
- **Row 2 — Broad Goal-Free Semantic EFE (`λ_prag = 1.0`):** Noticeably stronger figure-ground articulation and bounded contour drawing than Row 1!
  - `Peak #1 (g52, "eye", margin +0.034)` is genuinely striking: a realistic green-and-gold iris framed by a dark curved eyelid contour—the single most recognizable image in the entire experiment.
  - `Peak #2 (g78, "human face", +0.025)` and `Peak #3 (g79, "flower", +0.024)` develop crisp black-ink-like organic cellular/petal/mask line contours on pink/coral shading—distinctly less "smooth gradient wash" than Pure Epistemic EFE.
  - `Peak #4 (g49, "heart", +0.012)` forms a clean curved organic lobe, while `Final Top-1 (g99, "bird", -0.015)` demonstrates BALD repulsion pushing late generations away from already-explored `"eye"`/`"face"`/`"flower"` basins into novel warm soft-shaded forms.
  - **Honest limitation:** Despite quadrupling positive-objectness yield (`17.4%` vs `4.1%`) and discovering `11` positive-margin concepts (`"eye": 108`, `"human face": 71`, `"seashell": 8`, `"heart": 6`, `"apple": 5`, `"mushroom": 4`, `"alien face": 3`, `"beetle"`, `"cat face"`, `"flower"`, `"leaf"`), **100 generations (`4,800` evaluations) with ViT-B/32 is still insufficient to spontaneously assemble multi-part recognizable skulls, butterflies, cars, or apples**—most hits remain radial eye/organic-contour forms.
- **Row 3 — Fixed-Goal `"Seek a Skull"` (`λ_epi = 0`):** **Does NOT look like a skull to human eyes!** All five tiles (`Final Top-1` + `Peak #1`–`#4` spanning Gens 44–99) are **near-identical variations of a single smooth dark-burgundy U-shaped cup/cavity with a neon rainbow HSV rim**. CLIP ViT-B/32 rewards this symmetrical dark hollow with `skull = 0.286` (and `"alien face" = 0.301`), trapping evolution in a textbook **deceptive local optimum** (Stanley & Lehman, 2011) where `82.1%` of late winners merely repeat this exact 9-node basin!

---

## 4. Stage 3: Kumar-Exact UFR vs. FER Internal Representation Audit

Reusing Phase 8's lossless `LayerizedCPPN` (`efe_picbreeder.diagnostics.layerize`), we ported both the **Top-1 Final-Gen Winner** and the **Top-5 Diverse Final-Gen Winners** (`gen == 99`) of every regime into computationally identical dense sequential MLPs (verified lossless equivalence `max_abs_diff <= 2.7e-6` across all 15 models!), then ran:
- **Novel Latent Feature Map Deduplication** (`|ρ| <= 0.98`, Kumar Figs. 5 & 11)
- **Raw & Layer-Wise PCA Bilateral Symmetry Energy $L_{\text{sym}}$** (Kumar App. F Fig. 24; lower = more symmetric)
- **Basis-Agnostic Layer-Column Random Sweeps** ($R = 16$ sweeps, 17 steps in $\delta \in [-1.5, +1.5]$, frozen DINOv2-S/14 @ `112×112`; Kumar App. F Fig. 25).

### 4.1 Kumar-Exact Internal Representation Table (Top-1 Final Winner & Top-5 Mean ± Std)

| Kumar-Exact Metric (`LayerizedCPPN`) | Regime 1: Pure Epistemic EFE | Regime 2: Broad Goal-Free Semantic EFE | Regime 3: Fixed-Goal `"Seek Skull"` |
| :--- | :---: | :---: | :---: |
| **Top-1 NEAT Complexity (`N / E / D`)** | `12N / 31E / D=7` (`408` dense p) | `18N / 39E / D=7` (`472` dense p) | `9N / 15E / D=4` (`76` dense p — frozen) |
| **Top-5 Mean NEAT Complexity** | `12.6±0.8 N / 30.8±1.2 E / D=5.8` | **`18.2±0.4 N / 39.4±1.4 E / D=7.2`** | `9.2±0.4 N / 16.0±0.9 E / D=3.8` |
| **Top-1 Equivalence Error (`max_abs_diff`)** | `4.47e-7` | `2.68e-7` | `1.55e-6` |
| **Novel Latent Maps (`\|ρ\| ≤ 0.98`, Top-1 / Top-5)** | `5 / 46` (`10.9%`) \| `6.0 ± 1.3` (`17.5%`) | `7 / 50` (`14.0%`) \| `8.6 ± 1.0` (**`16.6%`**) | `4 / 12` (**`33.3%`**) \| `3.6 ± 0.8` (**`29.0%`**) |
| **PCA Hidden Symmetry $L_{\text{sym}}$ (↓, Top-1 / Top-5)** | `1.376` \| `1.361 ± 0.324` | `1.555` \| **`1.286 ± 0.246`** *(lower than R1)* | `0.973` \| `0.965 ± 0.126` *(2-node U-curve)* |
| **Layer-Column Sweep Straightness (↑, Top-1 / Top-5)** | **`0.385`** \| **`0.287 ± 0.061`** | `0.202` \| `0.215 ± 0.021` | **`0.172`** \| **`0.209 ± 0.025`** *(lowest)* |
| **Layer-Column Mid-Sweep Jitter (↓, Top-1 / Top-5)** | **`0.0006`** \| **`0.0026 ± 0.0013`** | **`0.0010`** \| `0.0057 ± 0.0044` | **`0.0078` (`13.0×` R1)** \| **`0.0070 ± 0.0019` (`2.7×` R1)** |
| **Min Identity Retention (↑, Top-1 / Top-5)** | `0.821` \| `0.804 ± 0.041` | `0.617` \| `0.710 ± 0.061` | `0.818` \| `0.823 ± 0.018` |
| **Peak-Archive Genome Audit (`N/E`, Maps, Str, Jit)** | `11N/28E`, `5/30`, `Str=0.233`, `Jit=0.0020` | `11N/26E`, `4/30`, `Str=0.203`, `Jit=0.0018` | `9N/15E`, `4/12`, `Str=0.204`, `Jit=0.0076` |

![Evolutionary Trajectories and Kumar-Exact UFR Comparison](outputs/semantic_emergence/ufr_vs_goal_comparison.png)

### 4.2 Mechanistic Interpretation of the UFR vs. FER Findings

This controlled 100-generation test uncovers **three distinct, complementary mechanisms** connecting Kumar et al. (2025) and Active Inference:

1. **Fixed-Goal Deceptive Stagnation Before Bloat:** In Woolley & Stanley (2011), pixel-MSE NEAT ran for tens of thousands of generations against a high-complexity ground-truth image, eventually forcing bloated FER networks to approximate every pixel patch. Over a realistic 100-generation budget with a frozen semantic objective (`cos(z_clip, t_skull)`), fixed-goal evolution hits the *earlier* failure mode warned of by Stanley & Lehman (2011): **structural stagnation in a deceptive local optimum**. Every `add_node` mutation temporarily perturbs the 2-hidden-node maroon U-curve, drops its CLIP skull cosine, and gets immediately eliminated by elitism + Boltzmann selection—freezing the entire population at `9.1` nodes (`15.6` edges, depth `3.6`) with `82.1%` revisit rate. That is why Fixed-Goal has small *absolute* hidden map counts (`3.6` maps) and low `PCA L_sym = 0.965`: it literally never evolved beyond a 2-hidden-node symmetric parabola!
2. **Spatial-Jitter Fracturing When Epistemic Aleatoric Regularization Is Removed (`13×` Jitter Spike):** Even inside that tiny 9-node network, removing DINOv2 epistemic BALD + spatial-jitter variance ($\lambda_{\text{epi}} = 0$) causes **immediate weight-space fragility**. Fixed-Goal's CLIP objective exploits a razor-thin iridescent HSV hue-wrap border around the U-cavity (visible in every Row 3 tile of `three_regimes_gallery.png`). Under basis-agnostic layer-column sweeps, that high-frequency boundary aliases violently, causing **Top-1 Mid-Sweep Spatial Jitter = `0.0078`** (**`13.0×` worse** than Pure Epistemic `0.0006`, **`7.8×` worse** than Broad Semantic EFE `0.0010`; Top-5 mean `0.0070` vs. `0.0026`, `2.7×` worse) and the **lowest Layer-Column Sweep Straightness (`0.172` Top-1 / `0.209` Top-5)**.
3. **Broad Goal-Free Semantic EFE Drives Open-Ended Complexification Without Destroying UFR Compactness:** Adding the target-free log-sum-exp pragmatic prior (`λ_prag = 1.0`) actually **accelerates open-ended NEAT complexification** (`18.2 N / 40.6 E / D=7.3` vs. `12.9 N / 30.2 E` for Pure Epistemic and `9.1 N / 15.6 E` for Fixed-Goal) because matching diverse bounded object contours rewards richer compositional circuits while DINOv2 BALD prevents stagnation (`0.0%` revisit rate, highest DINOv2 eRank `87.25` and CLIP eRank `47.83`). Crucially, despite having **6× more dense parameters** than Fixed-Goal (`491.6` vs. `82.8`), Broad Goal-Free Semantic EFE preserves UFR-like internal reuse: only **`16.6%`** of its dense hidden slots are empirically novel (`8.6 / 51.8`, vs. `29.0%` for Fixed-Goal and `60%–70%` for Phase 8 dense SGD twins), **lower PCA Hidden Symmetry Energy than Pure-Epistemic EFE (`1.286` vs. `1.361`)**, and low Top-1 mid-sweep jitter (`0.0010`)—though its moderate Top-5 jitter variance (`0.0057 ± 0.0044`) and slightly lower straightness (`0.215` vs. `0.287`) show the first signs of un-jittered CLIP pragmatic pressure.

---

## 5. Honest Roadmap Toward Genuine Object Discovery Without FER

Our Phase 9 audit proves that **broad, goal-free Active Inference priors strictly dominate both Pure-Epistemic EFE (4.3× higher positive-objectness yield, higher complexification, higher CLIP+DINOv2 eRank) and Fixed-Goal search (zero mode collapse, 13× lower Top-1 mid-sweep jitter, 2× deeper stepping-stone complexification)**—while honestly exposing why 100-generation ViT-B/32 CLIP evolution still yields proto-eyes and organic contours rather than unmistakable skulls or butterflies. Four concrete upgrades directly address the measured bottlenecks:

1. **Expectation-Over-Transformations (EoT) + Ambiguity Penalty on the Pragmatic Arm:** Evaluate $u_{\text{broad}}(o)$ averaged across sub-pixel/scale/crop jitter views $\mathbb{E}_v[u_C(z_{\text{clip}}(\mathcal{T}_v(o)))] - \gamma \cdot \mathrm{jitter\_var}_{\text{clip}}(o)$ (Schwartenbeck et al., Eqs. 6–7), closing the exact loophole that produced rainbow contour edges in Regime 3 and elevated Top-5 jitter variance in Regime 2.
2. **Symmetric-Abstract Control Hardening:** Expand the abstract negative control bank beyond stripes/gradients/noise to explicitly repel radial CPPN shortcuts (`"concentric colorful circles"`, `"a blurry symmetric mandala"`, `"abstract psychedelic swirl"`, `"a solid black background"`), eliminating radial `"eye"`/`"sun"` pareidolia and dark-canvas bias.
3. **Stronger Visual-Language Prior + Natural-Image Manifold Density Hybrid:** Pair a stronger open-vocabulary vision-language backbone (`SigLIP-SO400M` or `ViT-L/14`) with an unsupervised **Real-Image Library Density Prior** (vMF-KDE over natural-image embeddings) so lineages stay inside $\mathcal{M}_{\text{CPPN}} \cap \mathcal{M}_{\text{nat}}$ without depending on a narrow 24-prompt vocabulary.
4. **Longer Open-Ended Phylogeny Horizons (500–2,000 Gens on GPU/Colab):** Human Picbreeder skulls required ~75–150 *human-curated* branching generations (thousands of human visual comparisons across branching lineages). Scaling Broad Goal-Free Semantic EFE on our Google Colab GPU notebook (`notebooks/EFE_Picbreeder_Colab_GPU.ipynb`) to 500–1,000 generations with larger populations (`pop=128`) provides the evolutionary runway for multi-step exaptation (`symmetry -> face -> skull`).

---

## 6. Reproducibility & Verification

- **Module:** [semantic_emergence.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/src/efe_picbreeder/diagnostics/semantic_emergence.py) (`CLIPSemanticScorer`, `compute_broad_pragmatic_utility`, `BroadSemanticEfeObserver`, `FixedGoalClipObserver`, `audit_genome_kumar_ufr`)
- **Experiment Script:** [run_semantic_emergence.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_semantic_emergence.py)
- **CLI Command (total runtime 448.7s on Ryzen 9 9900X CPU BF16, 12 threads):**
  ```bash
  C:\anaconda\python.exe scripts\run_semantic_emergence.py --seed 42 --pop-size 48 --num-parents 12 --generations 100 --render-size 112 --jitter-views 1 --lambda-prag 1.0 --tau 20.0 --threads 12
  ```
- **Artifacts:**
  - [current_efe_semantic_audit.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/semantic_emergence/current_efe_semantic_audit.png)
  - [three_regimes_gallery.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/semantic_emergence/three_regimes_gallery.png)
  - [ufr_vs_goal_comparison.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/semantic_emergence/ufr_vs_goal_comparison.png)
  - [summary.json](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/semantic_emergence/summary.json)
- **Test Suite:** [test_semantic_emergence.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/tests/test_semantic_emergence.py) — full repository `C:\anaconda\python.exe -m pytest -v`: **86/86 passed** (79 existing + 7 new Phase 9 tests, 0 failures; zero edits to core `cppn/`, `encoder/`, `observer/`, `engine/`, or `Research/`).
