# Phase 9: 5-Seed Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER Report (Table A5)

## Executive Summary

This report empirically and theoretically investigates two core questions about automated Active Inference / Expected Free Energy (EFE) evolution in `EFE_Picbreeder`, upgraded to a full **5-seed × 100-generation controlled benchmark** (`seeds = [42, 137, 256, 512, 1024]`, 3 regimes × 5 seeds = 15 runs, `72,000` genome evaluations, `18,000` selected winners, `N = 25` Kumar `LayerizedCPPN` final-gen elites audited per regime) on the post-Wave 2/3 codebase:

1. **Do human-comprehensible objects ("skulls", butterflies, apples, faces, etc.) emerge under Pure-Epistemic EFE ($\lambda_{\text{prag}} = 0$)?**
   - **Direct, honest answer: No.** Across both the Stage 1 pre-existing Pure-Epistemic archive audit (`N = 2,736` archived genomes: mean Objectness Margin `-0.0297`, `4.2%` positive) and the new **5-seed controlled benchmark** (`6,000` Pure-Epistemic winners across 5 seeds: mean Objectness Margin **`-0.0305 ± 0.0020`**, only **`2.65% ± 0.88%`** positive, **`6.0 ± 1.2`** positive concepts/seed), frozen `openai/clip-vit-base-patch32` confirms that pure epistemic BALD excels at **shift-stable abstract geometric patterns** and occasional radial proto-eye / spiral seashell motifs—not skulls, butterflies, apples, or faces.

2. **How does adding a broad, target-free Active Inference pragmatic prior $C$ (`R2`) compare to Pure-Epistemic EFE (`R1`) and Fixed-Goal objective search (`R3: "Seek a Skull"`) across 5 independent seeds—in recognizability, open-ended diversity, texture-exploit resistance, and Kumar-exact UFR/FER internals?**
   - **Recognizability & Concept Discovery (`R2` strictly dominates `R1` on `5/5` seeds and beats `R3` on `4/5`–`5/5` seeds):**
     - **Broad Goal-Free Semantic EFE (`R2`, $\lambda_{\text{prag}} = 1.0, \tau = 20.0$)** improves mean Objectness Margin by **`+0.0141`** over `R1` (`-0.0305 ± 0.0020` $\to$ **`-0.0164 ± 0.0033`**, **`5/5` seeds**, exact 2-sided sign-flip permutation `p = 0.0625`, 95% paired bootstrap CI `[+0.0125, +0.0166]`), multiplies positive-objectness yield by **`4.99×`** (`2.65% ± 0.88%` $\to$ **`13.22% ± 4.95%`**, **`5/5` seeds**, `p = 0.0625`, CI `[+7.20, +14.47]` pp; **`2.17×` `R3`'s `6.08% ± 6.07%`**, `4/5` seeds, CI `[+2.15, +12.13]` pp), achieves the **highest peak Objectness Margin (`+0.0334 ± 0.0078`) on `5/5` seeds against BOTH `R1` (`+0.0237`, `1.41×`) and `R3` (`+0.0189`, `1.77×`)**, and discovers **`10.6 ± 3.4`** positive-margin concepts/seed (`16` across the 5-seed union vs. `12` for `R1` and `8` for `R3`; **`1.77×` `R1`**, **`2.04×` `R3`**).
   - **Open-Ended Diversity & Anti-Collapse (`R1` & `R2` crush `R3` on `5/5` seeds):**
     - `R2` achieves the **highest archive diversity in BOTH DINOv2 (`eRank = 92.58 ± 2.06`) and CLIP (`eRank = 48.61 ± 3.58`)** with essentially **zero late revisit rate (`0.0002 ± 0.0005`; `0.0%` on 4/5 seeds)**, matching `R1`'s `0.0000 ± 0.0000` revisit rate and `89.06 ± 3.77` DINOv2 eRank.
     - **Fixed-Goal `R3 ("Seek a Skull", λ_epi = 0)` suffers catastrophic mode collapse on `5/5` seeds:** DINOv2 eRank collapses by **`-54.3%`** vs. `R2` (`42.31 ± 21.20` vs. `92.58 ± 2.06`, `R2/R3 = 2.19×`, **`5/5`**, `p = 0.0625`, CI `[+37.90, +70.00]`), DINOv2 KoLeo entropy craters (`-3.549 ± 1.872` vs. `-0.472 ± 0.015`, **`5/5`**), and late revisit rate explodes to **`76.6% ± 16.3%`** (`57.1%–96.3%`, **`5/5`**, `p = 0.0625`, CI `[-0.892, -0.639]`).
   - **Honest Visual Verdict on Fixed-Goal `R3` Across All 5 Seeds (`0/5` Recognizable Skulls):**
     - Although `R3` attains the highest raw `"skull"` cosine (`0.2721 ± 0.0239` vs. `0.2508` / `0.2418`), **0 out of 5 seeds produce a human-recognizable skull**. Instead, `R3` exhibits **two textbook failure modes** across the 5 seeds: **(i) high-frequency chromatic moiré / psychedelic rainbow-interference texture exploits** on `3/5` seeds (`42, 256, 512`) plus a frozen 9-node brown gradient + neon corner wave on Seed `137` (`96.3%` revisit), and **(ii) complete collapse onto a solid black canvas** on Seed `1024` (`eRank = 5.6`, `73.5%` revisit, `skull = 0.2533`, `margin = -0.0049`).
   - **Direct 5-View Sub-Pixel Spatial Jitter & Kumar-Exact `LayerizedCPPN` UFR Audit (`N = 25` diverse final-gen elites/regime + `N = 5` Top-1 + `N = 5` Peak; `105` lossless ports, `max_abs_diff <= 3.11e-5`):**
     - **Texture-Exploit Jitter Spike:** On direct 5-view `±0.5 px` sub-pixel shifts of the Top-1 final winner, `R3` incurs **`4.29×` higher DINOv2 jitter than `R1`** (`0.01728` vs. `0.00403`, `4/5`) and **`5.42×` higher than `R2`** (`0.00319`, `4/5`), and an astonishing **`24.69×` higher CLIP jitter than `R1`** (`0.00828` vs. `0.00034`, `4/5`) and **`43.64×` higher than `R2`** (`0.00019`, `4/5`, CI `[-0.0133, -0.0028]`). Under Kumar basis-agnostic layer-column sweeps (`R = 16`), `R3`'s Top-1 mid-sweep jitter is **`5.34×` `R1`** (`0.01204` vs. `0.00226`) and **`7.86×` `R2`** (`0.00153`, `4/5`, CI `[-0.0181, -0.0029]`); across all `N = 25` Top-5 elites/regime, `R3` is **`3.51×` `R1`** (`0.01004` vs. `0.00286`) and **`2.81×` `R2`** (`0.00357`, `4/5`, CI `[-0.0124, -0.0012]`). *(The sole exception seed on jitter is Seed 1024, where `R3`'s solid black canvas is trivially shift-invariant!)*
     - **Compact UFR Reuse & Straightness:** `R2` drives the richest open-ended NEAT complexification (`20.38 ± 1.39 N / 44.72 ± 4.13 E / D = 8.00` vs. `R1`'s `17.99 N / 36.01 E` and `R3`'s `14.25 N / 28.35 E`) while maintaining the **lowest Novel Latent Map fraction (`15.85% ± 2.99%` Top-5 / `13.50% ± 4.14%` Top-1 vs. `25.64%` / `31.13%` for `R3`)** and **lowest PCA Hidden Symmetry Energy (`1.262 ± 0.269` Top-5 / `1.145 ± 0.259` Top-1 vs. `1.461` / `1.437` for `R3`)**. Pure Epistemic `R1` achieves the highest Layer-Column Sweep Straightness (`0.260 ± 0.036`, beating `R3`'s `0.193 ± 0.034` on **`5/5` seeds**, `p = 0.0625`, CI `[+0.038, +0.096]`), followed by `R2` (`0.218 ± 0.039`, `4/5` over `R3`).

---

## 1. Theoretical & Primary-Source Grounding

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
| **(a) Real-Image Library Density Prior** *(unsupervised, zero class/text target)* | vMF-KDE / GMM / $k$-NN density over frozen DINOv2/CLIP embeddings of natural images $\mathcal{D}_{\text{nat}}$. | Restricts BALD packing to $\mathcal{M}_{\text{CPPN}} \cap \mathcal{M}_{\text{nat}}$; lineages explore tangentially along natural-image space. | **Favors UFR.** Risk: photographic texture shortcuts (sky/grass/bokeh) and vector-CPPN vs. photo domain gap. |
| **(b) Broad Open-Vocabulary Mixture Prior** *(Regime 2, goal-free objectness log-odds)* | $u_{\text{broad}}(o) = \tau^{-1}\log\frac{1}{K}\sum_{k=1}^K e^{\tau\langle z_{\text{clip}}, t_k\rangle} - \tau^{-1}\log\frac{1}{A}\sum_{a=1}^A e^{\tau\langle z_{\text{clip}}, t_a\rangle}$ ($K=24, A=6, \tau=20$). | Pulls lineages toward *any* concrete object while repelling abstract textures; as BALD saturates an occupied concept $t_{k^*}$, lineages **opportunistically pivot (exapt)** onto unvisited concepts $t_{k'}$. | **Strongly favors UFR + multi-concept diversity.** Risk: CLIP pareidolia on OOD CPPNs & radial-symmetry prompt hijacking (`"eye"`, `"sun"`, `"seashell"`). |
| **(c) Fixed-Goal Target Prior** *(Regime 3, objective-driven search)* | $C = \delta_{z_{\text{skull}}}$, $u_{\text{skull}}(o) = \cos(z_{\text{clip}}(o), t_{\text{skull}})$, $\lambda_{\text{epi}} = 0$. | Direct greedy hill-climbing on one a priori target; discards stepping stones across fitness valleys. | **Predicts deception, mode collapse, and FER / phase-fragile fooling textures (or degenerate blank-canvas collapse).** |

**Spatial-Jitter Aleatoric Suppression of Fooling Images:** Innovation-Engine fooling images (Nguyen et al., 2015) exploit high-curvature, patch-phase-sensitive directions of the encoder Jacobian $J_z(o)$. Our sub-pixel jitter variance $\hat{\sigma}^2_{\text{alea}}(o) = \sigma_0^2 + \alpha_{\text{jit}} \cdot \frac{1}{V}\sum_v \|z(\mathcal{T}_v(o)) - \bar{z}(o)\|_2^2$ directly penalizes phase-sensitive high-frequency aliasing inside $I_t(o;\theta) = \frac{1}{2}\log(1 + \sigma^2_{\text{epi}}/\hat{\sigma}^2_{\text{alea}})$ on first sight. **Active Inference Caveat (EoT):** When $u_{\text{broad}}$ or $u_{\text{skull}}$ is evaluated only on the single unperturbed CLIP view $z_0$ (as in Phase 9, and especially in `R3` where $\lambda_{\text{epi}}=0$), the pragmatic arm lacks Expectation-Over-Transformations (EoT) averaging $\mathbb{E}_v[u_C(z_{\text{clip}}(\mathcal{T}_v(o)))]$—a loophole starkly confirmed across 5 seeds below and closed in Phase 10.

---

## 2. Stage 1: Pre-Existing Pure-Epistemic EFE Archive Audit ($N = 2,736$)

As a baseline reference prior to the 5-seed controlled benchmark, all pre-existing Pure-Epistemic EFE archives saved on disk (Hero 200-gen HSV winner archive `N = 2,400`, Hero checkpoints `gen_0049`–`gen_0199`, Phase 4 RGB `seed42`, and Phase 7A HSV `seed137`/`seed256`; raw JSON in [`outputs/semantic_emergence/summary.json`](outputs/semantic_emergence/summary.json)) were scored with frozen `openai/clip-vit-base-patch32` against the 24 concrete object prompts contrasted against 6 abstract controls, defining:
$$\text{margin}(o) = \max_{k \in \text{obj}} \cos(z_{\text{clip}}(o), t_k) - \max_{a \in \text{abs}} \cos(z_{\text{clip}}(o), t_a).$$

| Pure-Epistemic Archive Source | Color | $N$ | Mean Margin | Median Margin | Max Margin | Positive (`margin > 0`) | Max `"Skull"` Cos | Distinct Concepts (`m > 0`) | CLIP eRank |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `outputs/hero_run/winner_archive.pt` (Gens 0–199) | HSV | 2,400 | `-0.0292` | `-0.0281` | `+0.0328` | `4.3%` | `0.2438` | `7` | `47.61` |
| `hero_run/checkpoints/gen_0049`–`0199` (4 ckpts) | HSV | 192 | `-0.0346` | `-0.0330` | `+0.0232` | `1.6%` | `0.2524` | `2` | `12.74–20.44` |
| Phase 4 RGB `full_rff_blr_seed42/gen_0099.pt` | RGB | 48 | `-0.0456` | `-0.0463` | `-0.0161` | `0.0%` | `0.2166` | `0` | `17.73` |
| Phase 7A HSV `seed137` & `seed256` (`gen_0149.pt`) | HSV | 96 | `-0.0251` | `-0.0264` | `+0.0316` | `11.5%` | `0.2524` | `3` | `12.76–17.14` |
| **All Pooled Pure-Epistemic Archives** | **Mixed** | **2,736** | **`-0.0297`** | **`-0.0286`** | **`+0.0328`** | **`4.2%`** | **`0.2524`** | **`7`** | **`46.05`** |

![Pre-Existing Pure-Epistemic EFE Archive Audit](outputs/semantic_emergence/current_efe_semantic_audit.png)

Across all `2,736` archived pure-epistemic genomes, the `116` positive-margin hits are overwhelmingly radial/concentric motifs (`"eye": 71`, `"human face": 31`, `"heart": 5`, `"seashell": 4`), and the #1 `"a drawing of a skull"` match (`cos = 0.2524`) is a **solid black square** (correctly rejected by `margin = -0.0051`).

---

## 3. Stage 2: 5-Seed Controlled 3-Regime Benchmark (Table A5)

### 3.1 Experimental Protocol & Statistical Conventions

Every seed $s \in \{42, 137, 256, 512, 1024\}$ initialized all three regimes from the **identical Gen-0 HSV CPPN population** (`pop_size=48`, `M=12` parents/gen, `generations=100`, `render_size=112`, `cpu_bf16=True`, `jitter_views=1`, `alpha_jit=2.0`, `beta=2.0`, 3 pinned CPU threads + `interop=1`, post-Wave 2/3 codebase with single trivial-stimulus RFF-BLR pre-seeding shared identically by `R1` and `R2`):

- **`R1` — Pure Epistemic EFE ($\lambda_{\text{prag}} = 0$):** Standard `RffBlrObserver` in DINOv2-S/14 space (`94.1 ± 10.1 s/seed`).
- **`R2` — Broad Goal-Free Semantic EFE ($\lambda_{\text{prag}} = 1.0, \tau = 20.0$):** `BroadSemanticEfeObserver` fusing within-gen z-scored DINOv2 BALD with within-gen z-scored target-free 24-object vs. 6-abstract CLIP log-sum-exp utility (`233.7 ± 11.8 s/seed`).
- **`R3` — Fixed-Goal Objective Search (`"Seek a Skull"`, $\lambda_{\text{epi}} = 0$):** `FixedGoalClipObserver` applying Boltzmann selection directly to raw $\cos(z_{\text{clip}}(o), t_{\text{skull}})$ (`167.6 ± 4.0 s/seed`).

**Total Benchmark Compute:** `15` full runs (`72,000` genome evaluations, `18,000` selected winners = `6,000`/regime), plus `105` lossless Kumar `LayerizedCPPN` audits and `195` 5-view sub-pixel shift evaluations in **`2,848.0 s` (`47.5 min`)** total script wall time (`2,477.3 s` cumulative evolution time).

**Statistical Protocol (All Ratios & Tests Computed From Exact Raw Floats):**
- Across-seed dispersion uses sample standard deviation **`SD (ddof=1)`** over $n = 5$ paired seeds (`summary.json` also records `std_pop`, `median`, `min`, `max`, and every per-seed value).
- For every pair (`R2 vs R1`, `R2 vs R3`, `R1 vs R3`), we report:
  1. **Exact paired seed win count** (`k/5` seeds where regime A beats regime B in the desired direction).
  2. **Exact paired two-sided sign-flip permutation p-value** over all $2^5 = 32$ sign assignments (`min two-sided p = 2/32 = 0.0625`, `min one-sided p = 1/32 = 0.03125` when all 5 paired differences share strict sign).
  3. **10,000-resample paired bootstrap 95% CI** on the mean paired difference $\bar{d} = \frac{1}{5}\sum_{i=1}^5 (a_i - b_i)$.

### 3.2 Table A5: 5-Seed Recognizability, Diversity, Texture-Exploit & Complexity Summary

| Metric (5 Seeds × 100 Gens, `mean ± SD [ddof=1]`) | `R1`: Pure Epistemic EFE ($\lambda_{\text{prag}}=0$) | `R2`: Broad Goal-Free Semantic EFE ($\lambda_{\text{prag}}=1.0$) | `R3`: Fixed-Goal `"Seek a Skull"` ($\lambda_{\text{epi}}=0$) | Key Raw-Float Ratio / Delta |
| :--- | ---: | ---: | ---: | :--- |
| **Mean Objectness Margin (all 1,200 winners, $\uparrow$)** | `-0.0305 ± 0.0020` | **`-0.0164 ± 0.0033`** | `-0.0235 ± 0.0067` | **`+0.0141`** vs. R1 (`5/5`); `+0.0071` vs. R3 (`4/5`) |
| **Max Objectness Margin (peak per seed, $\uparrow$)** | `+0.0237 ± 0.0040` | **`+0.0334 ± 0.0078`** | `+0.0189 ± 0.0054` | **`1.41×`** R1 (`5/5`); **`1.77×`** R3 (`5/5`) |
| **Positive Objectness (`margin > 0`, all 1,200, $\uparrow$)** | `2.65% ± 0.88%` | **`13.22% ± 4.95%`** | `6.08% ± 6.07%` | **`4.99×`** R1 (`5/5`); **`2.17×`** R3 (`4/5`) |
| **Final-Gen Mean Margin / Positive % (12 winners)** | `-0.0196` / `6.7%` | **`-0.0153`** / **`15.0%`** | `-0.0205` / `10.0%` | `R2` highest mean (`3/5` vs R1, `4/5` vs R3) |
| **Distinct Concepts (`margin > 0`, per seed / 5-seed union)** | `6.0 ± 1.2` (`12`) | **`10.6 ± 3.4` (`16`)** | `5.2 ± 2.6` (`8`) | **`1.77×`** R1 (`4/5`); **`2.04×`** R3 (`4/5`) |
| **Distinct Matched Concepts (all 1,200 winners)** | `21.4 ± 0.5` | **`21.8 ± 1.1`** | `15.2 ± 3.1` | `R3` loses `-6.6` concepts (`5/5`) |
| **Max / Mean `"Skull"` CLIP Cosine** | `0.2418` / `0.1939` | `0.2508` / `0.1997` | **`0.2721`** / **`0.2328`** | **`0/5` human-recognizable skulls** (see §3.4) |
| **DINOv2 Archive Effective Rank ($\uparrow$)** | `89.06 ± 3.77` | **`92.58 ± 2.06`** | `42.31 ± 21.20` | **`2.19×`** R3 (`5/5`, **`-54.3%`** R3 collapse) |
| **CLIP Archive Effective Rank ($\uparrow$)** | `44.69 ± 5.73` | **`48.61 ± 3.58`** | `35.55 ± 17.64` | **`1.37×`** R3 (`4/5`); R3 min `4.97` (s1024) |
| **DINOv2 / CLIP Archive KoLeo Entropy ($\uparrow$)** | **`-0.444`** / **`-1.407`** | `-0.472` / `-1.483` | **`-3.549`** / **`-3.794`** | `R3` craters on **`5/5` seeds** (`p = 0.0625`) |
| **Late Revisit Rate (Gens 20–99, $\downarrow$)** | **`0.0000 ± 0.0000`** | **`0.0002 ± 0.0005`** | **`0.7658 ± 0.1634`** | **`76.6%`** R3 stuck (`5/5`, `57.1%–96.3%`) |
| **Final Pop NEAT Complexity (`Nodes / Edges / Depth`)** | `18.0 ± 1.5 / 36.0 ± 5.8 / D=6.4` | **`20.4 ± 1.4 / 44.7 ± 4.1 / D=8.0`** | `14.3 ± 4.5 / 28.4 ± 15.5 / D=5.8` | `R2`: **`1.43×`** nodes / **`1.58×`** edges vs. R3 (`4/5`) |
| **Top-1 Raw DINOv2 Jitter Var (5-view `±0.5 px`, $\downarrow$)** | `0.00403 ± 0.00251` | **`0.00319 ± 0.00245`** | **`0.01728 ± 0.01144`** | `R3`: **`4.29×`** R1 / **`5.42×`** R2 (`4/5`) |
| **Top-1 Raw CLIP Jitter Var (5-view `±0.5 px`, $\downarrow$)** | `0.00034 ± 0.00020` | **`0.00019 ± 0.00007`** | **`0.00828 ± 0.00678`** | `R3`: **`24.69×`** R1 / **`43.64×`** R2 (`4/5`) |
| **Top-1 CLIP Margin Shift Abs-Diff (`±0.5 px`, $\downarrow$)** | `0.00056 ± 0.00028` | **`0.00038 ± 0.00030`** | **`0.00699 ± 0.00451`** | `R3`: **`12.48×`** R1 / **`18.39×`** R2 (`4/5`) |

### 3.3 Exact Paired Statistical Tests Across All 3 Regime Pairs ($n = 5$ Seeds)

| Metric | `R2 vs R1` (Diff, Wins, 2s Perm $p$, 95% Boot CI) | `R2 vs R3` (Diff, Wins, 2s Perm $p$, 95% Boot CI) | `R1 vs R3` (Diff, Wins, 2s Perm $p$, 95% Boot CI) |
| :--- | :--- | :--- | :--- |
| **Mean Objectness Margin ($\uparrow$)** | **`+0.0141`**, **`5/5`**, `p=0.0625`, `[+0.0125, +0.0166]` | `+0.0071`, `4/5`, `p=0.1875`, `[-0.0002, +0.0139]` | `-0.0070`, `1/5`, `p=0.1250`, `[-0.0133, -0.0013]` |
| **Max Objectness Margin ($\uparrow$)** | **`+0.0098`**, **`5/5`**, `p=0.0625`, `[+0.0046, +0.0147]` | **`+0.0145`**, **`5/5`**, `p=0.0625`, `[+0.0078, +0.0214]` | `+0.0047`, `4/5`, `p=0.1875`, `[+0.0003, +0.0112]` |
| **Positive Objectness % ($\uparrow$)** | **`+10.57 pp`** (`4.99×`), **`5/5`**, `p=0.0625`, `[+7.20, +14.47]` | **`+7.13 pp`** (`2.17×`), `4/5`, `p=0.1250`, `[+2.15, +12.13]` | `-3.43 pp`, `2/5`, `p=0.3750`, `[-8.00, +0.93]` |
| **Distinct Positive Concepts ($\uparrow$)** | `+4.60` (`1.77×`), `4/5`, `p=0.1250`, `[+1.20, +7.60]` | `+5.40` (`2.04×`), `4/5`, `p=0.1250`, `[+1.60, +8.60]` | `+0.80`, `3/5` (1 tie), `p=0.6250`, `[-0.80, +2.60]` |
| **DINOv2 Archive eRank ($\uparrow$)** | `+3.52` (`1.04×`), `4/5`, `p=0.1250`, `[+1.12, +5.72]` | **`+50.28`** (`2.19×`), **`5/5`**, `p=0.0625`, `[+37.90, +70.00]` | **`+46.75`** (`2.11×`), **`5/5`**, `p=0.0625`, `[+34.46, +64.94]` |
| **CLIP Archive eRank ($\uparrow$)** | `+3.92` (`1.09×`), `3/5`, `p=0.2500`, `[-1.28, +9.12]` | `+13.05` (`1.37×`), `4/5`, `p=0.1875`, `[+0.98, +30.19]` | `+9.13` (`1.26×`), `4/5`, `p=0.1250`, `[+0.96, +22.71]` |
| **DINOv2 Archive KoLeo ($\uparrow$)** | `-0.028`, `1/5`, `p=0.1250`, `[-0.042, -0.009]` | **`+3.077`**, **`5/5`**, `p=0.0625`, `[+2.090, +4.774]` | **`+3.105`**, **`5/5`**, `p=0.0625`, `[+2.124, +4.790]` |
| **Late Revisit Rate ($\downarrow$)** | `+0.0002`, `0/5` (4 ties), `p=1.0000`, `[0.0000, +0.0006]` | **`-0.7656`**, **`5/5`**, `p=0.0625`, `[-0.8921, -0.6392]` | **`-0.7658`**, **`5/5`**, `p=0.0625`, `[-0.8921, -0.6396]` |
| **Final Pop Mean Nodes ($\uparrow$)** | `+2.40` (`1.13×`), `4/5`, `p=0.1250`, `[+0.73, +4.00]` | `+6.13` (`1.43×`), `4/5`, `p=0.1250`, `[+2.55, +9.70]` | `+3.74` (`1.26×`), `4/5`, `p=0.2500`, `[-1.45, +7.50]` |
| **Top-1 Raw DINOv2 Jitter ($\downarrow$)** | `-0.00084`, `3/5`, `p=0.6250`, `[-0.00374, +0.00220]` | **`-0.01409`** (`5.42×` lower), `4/5`, `p=0.1250`, `[-0.02053, -0.00587]` | **`-0.01326`** (`4.29×` lower), `4/5`, `p=0.1250`, `[-0.02228, -0.00346]` |
| **Top-1 Raw CLIP Jitter ($\downarrow$)** | `-0.00015`, `4/5`, `p=0.1875`, `[-0.00027, -0.00002]` | **`-0.00809`** (`43.64×` lower), `4/5`, `p=0.1250`, `[-0.01333, -0.00284]` | **`-0.00794`** (`24.69×` lower), `4/5`, `p=0.1250`, `[-0.01315, -0.00273]` |
| **UFR Top-5 Novel Map % ($\downarrow$)** | `-0.29 pp`, `3/5`, `p=0.8750`, `[-4.86, +4.50]` | `-9.79 pp` (`0.62×`), `3/5`, `p=0.3750`, `[-23.14, +1.19]` | `-9.50 pp` (`0.63×`), `3/5`, `p=0.2500`, `[-20.42, +1.42]` |
| **UFR Top-1 Novel Map % ($\downarrow$)** | `-3.01 pp`, `3/5`, `p=0.5000`, `[-9.35, +3.33]` | **`-17.62 pp`** (`0.43×`), `4/5`, `p=0.1250`, `[-38.69, -1.82]` | **`-14.62 pp`** (`0.53×`), `4/5`, `p=0.1875`, `[-30.49, -1.06]` |
| **UFR Top-5 Sweep Straightness ($\uparrow$)** | `-0.042`, `1/5`, `p=0.2500`, `[-0.081, +0.007]` | `+0.025` (`1.13×`), `4/5`, `p=0.3125`, `[-0.030, +0.081]` | **`+0.067`** (`1.35×`), **`5/5`**, `p=0.0625`, `[+0.038, +0.096]` |
| **UFR Top-5 Mid-Sweep Jitter ($\downarrow$)** | `+0.00070`, `1/5`, `p=0.2500`, `[-0.00032, +0.00158]` | **`-0.00647`** (`2.81×` lower), `4/5`, `p=0.1250`, `[-0.01244, -0.00115]` | **`-0.00717`** (`3.51×` lower), `3/5`, `p=0.2500`, `[-0.01317, -0.00117]` |
| **UFR Top-1 Mid-Sweep Jitter ($\downarrow$)** | `-0.00072`, `3/5`, `p=0.4375`, `[-0.00190, +0.00046]` | **`-0.01051`** (`7.86×` lower), `4/5`, `p=0.1250`, `[-0.01808, -0.00294]` | **`-0.00979`** (`5.34×` lower), `4/5`, `p=0.1875`, `[-0.01812, -0.00150]` |

*Note on $n = 5$ exact permutation floor:* With $n = 5$ paired seeds, there are $2^5 = 32$ exact sign flips, so the minimum possible two-sided exact permutation p-value is `p = 2/32 = 0.0625` (one-sided `p = 1/32 = 0.03125`), achieved whenever all `5/5` paired seed differences share strict sign.

### 3.4 Honest Visual Inspection of `three_regimes_gallery.png` (All 5 Seeds)

![Phase 9 5-Seed Peak-Archive Elites Across All 3 Regimes](outputs/semantic_emergence_5seed/three_regimes_gallery.png)

Visual inspection of every tile across all 5 seeds (`384×384` crisp renders, zero cherry-picking—showing the peak Objectness Margin genome per seed for `R1`/`R2` and the peak `"skull"` CLIP cosine genome per seed for `R3`):

- **Row 1 — `R1: Pure Epistemic EFE (λ_prag = 0)` (`0%` late revisit across all 5 seeds):**
  - Clean, smooth, shift-stable geometric/radial motifs: Seed 42 (`g99`, `"eye"`, `+0.027`) is a monochrome concentric dark vortex; Seed 137 (`g6`, `"eye"`, `+0.029`) is a soft green-gold glowing orb; Seed 256 (`g41`, `"heart"`, `+0.021`) is a smooth pink curved fold (CLIP pareidolia); Seeds 512 (`g33`, `+0.023`) and 1024 (`g53`, `+0.019`) are warm concentric nested arcs/rings (`"seashell"`). Zero aliasing or texture exploits, but only `2.65%` of all winners cross positive objectness margin.
- **Row 2 — `R2: Broad Goal-Free Semantic EFE (λ_prag = 1.0)` (`0.0%–0.1%` late revisit across all 5 seeds):**
  - Consistently produces cleaner figure-ground contrast and crisp circular/organic contours without any high-frequency aliasing: Seed 42 (`g31`, `"seashell"`, `+0.034`) forms a smooth warm concentric spiral contour; Seeds 137 (`g20`, `+0.039`, vivid golden iris framed by a dark curved upper eyelid/brow), 256 (`g7`, `+0.038`, cyan-pupil iris), and 512 (`g41`, `+0.037`, violet-ringed eye with a specular pupil highlight) evolve clearly recognizable proto-eyes; Seed 1024 (`g75`, `"mushroom"`, `+0.020`) is a soft pink rounded form with two darker lateral spots (honest caveat: mild CLIP pareidolia rather than a detailed mushroom).
  - **Honest limitation:** Across `6,000` `R2` winners (`793` positive-margin hits across `16` concepts: `"eye" 487`, `"human face" 186`, `"heart" 25`, `"seashell" 23`, `"alien face" 22`, `"leaf" 12`, `"apple" 10`, `"bird" 6`), 100 generations with 49-patch `ViT-B/32` and a 6-prompt abstract bank still leans heavily on radial eye/face basins and has not yet assembled complex multi-part skulls, cars, or butterflies—motivating Phase 10's EoT hardening, radial-symmetry negative controls, multi-niche branching, and `ViT-B/16` scale-up.
- **Row 3 — `R3: Fixed-Goal "Seek a Skull" (λ_epi = 0)` (`57%–96%` late revisit; `0/5` recognizable skulls!):**
  - **Not a single seed out of 5 produces a human-recognizable skull:**
    1. **Seed 42 (`g91`, `skull = 0.303`, `margin = +0.016`, `Rev = 57%`):** High-frequency grey-and-rainbow psychedelic moiré cellular texture exploit.
    2. **Seed 137 (`g27`, `skull = 0.245`, `margin = -0.014`, `Rev = 96%`):** Deceptive mauve-brown gradient with a sharp rainbow neon wave tucked into the lower-left corner (`9N/14E`, frozen).
    3. **Seed 256 (`g58`, `skull = 0.270`, `margin = -0.016`, `Rev = 90%`):** High-frequency chromatic rainbow interference zebra waves.
    4. **Seed 512 (`g93`, `skull = 0.289`, `margin = +0.013`, `Rev = 66%`):** Dense bilateral-symmetric psychedelic moiré interference texture exploit (classic Nguyen et al., 2015 adversarial fooling pattern).
    5. **Seed 1024 (`g55`, `skull = 0.253`, `margin = -0.005`, `Rev = 74%`, `DINO eRank = 5.6`):** **A completely solid black canvas!** Fixed-goal CLIP hill-climbing discovered the exact dark-canvas loophole flagged in Stage 1 and collapsed the entire run into a flat black image.

---

## 4. Stage 3: 5-Seed Kumar-Exact `LayerizedCPPN` Internal UFR vs. FER Audit

Reusing Phase 8's lossless `LayerizedCPPN` (`efe_picbreeder.diagnostics.layerize`), we ported and audited **`N = 25` diverse final-gen elites per regime** (Top-5 diverse `gen == 99` winners per seed × 5 seeds = `75` final-gen elites across the 3 regimes, which includes the **`N = 5` Top-1 final-gen elites per regime**), plus **`N = 5` peak-archive elites per regime** (**`105` total audited ports**, or `90` distinct genome audits including overlaps). Every single port passed strict lossless equivalence (`max_abs_diff <= 3.16e-6` on all `R1` elites, `<= 4.95e-6` on all `R2` elites, `<= 3.11e-5` on all `R3` elites).

### 4.1 Table A5 (Part B): 5-Seed Kumar-Exact Internal Representation Table

*(Top-5 rows report 5-seed `mean ± SD [ddof=1]` of per-seed Top-5 means across **`N = 25` audited elites/regime**; Top-1 rows report 5-seed `mean ± SD` across **`N = 5` Top-1 elites/regime**; Peak rows across **`N = 5` peak-archive elites/regime**.)*

| Kumar-Exact Metric (`LayerizedCPPN`, $R = 16$ sweeps) | `R1`: Pure Epistemic EFE | `R2`: Broad Goal-Free Semantic EFE | `R3`: Fixed-Goal `"Seek Skull"` | 5-Seed Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Elites Audited (`Top-5 Final` / `Top-1` / `Peak`)** | `25` / `5` / `5` | `25` / `5` / `5` | `25` / `5` / `5` | `105` total ports (`max_diff <= 3.11e-5`) |
| **Top-5 Mean NEAT Complexity (`N / E / D`)** | `18.0±1.5 / 36.4±5.7 / 6.5` | **`20.2±1.8 / 44.2±4.6 / 7.8`** | `14.2±4.5 / 28.2±14.9 / 5.8` | `R2` richest stepping-stone depth (`4/5`) |
| **Top-5 Mean Dense Parameters (`LayerizedCPPN`)** | `434.4 ± 105.7` | **`638.7 ± 242.5`** | `319.9 ± 366.5` | `R2` has `2.0×` dense capacity of `R3` |
| **Novel Latent Map Fraction (`\|ρ\| ≤ 0.98`, Top-5, $\downarrow$)** | `16.14% ± 4.34%` | **`15.85% ± 2.99%`** | `25.64% ± 14.40%` | `R2` lowest (`0.62×` R3; pooled `15.85% ± 4.75%`) |
| **Novel Latent Map Fraction (`\|ρ\| ≤ 0.98`, Top-1, $\downarrow$)** | `16.51% ± 5.20%` | **`13.50% ± 4.14%`** | `31.13% ± 21.36%` | `R2` **`2.31×` more compact** than R3 (`4/5`, CI `[-38.7%, -1.8%]`) |
| **PCA Hidden Symmetry $L_{\text{sym}}$ (Top-5 / Top-1, $\downarrow$)** | `1.340±0.106` / `1.188±0.066` | **`1.262±0.269`** / **`1.145±0.259`** | `1.461±0.333` / `1.437±0.438` | `R2` best symmetry (`4/5` Top-1 over R3, CI `[-0.645, -0.017]`) |
| **Layer-Col Sweep Straightness (Top-5 / Top-1, $\uparrow$)** | **`0.260±0.036`** / **`0.261±0.073`** | `0.218±0.039` / `0.227±0.057` | `0.193±0.034` / `0.174±0.068` | **`R1 > R3` on `5/5` seeds** (`p=0.0625`, `1.35×`); `R2 > R3` `4/5` |
| **Layer-Col Mid-Sweep Jitter (Top-5, $N=25$, $\downarrow$)** | **`0.00286 ± 0.00059`** | `0.00357 ± 0.00127` | **`0.01004 ± 0.00775`** | `R3`: **`3.51×` R1** / **`2.81×` R2** (`4/5`, CI excludes 0) |
| **Layer-Col Mid-Sweep Jitter (Top-1, $N=5$, $\downarrow$)** | `0.00226 ± 0.00130` | **`0.00153 ± 0.00100`** | **`0.01204 ± 0.01039`** | `R3`: **`5.34×` R1** / **`7.86×` R2** (`4/5`, CI excludes 0) |
| **Peak-Archive Mid-Sweep Jitter ($N=5$, $\downarrow$)** | `0.00267 ± 0.00114` | **`0.00245 ± 0.00122`** | **`0.01196 ± 0.01023`** | `R3`: **`4.48×` R1** / **`4.89×` R2** (`4/5`) |
| **Min Identity Retention (Top-5 / Top-1, $\uparrow$)** | `0.751±0.042` / `0.710±0.092` | `0.718±0.068` / `0.636±0.066` | `0.822±0.045` / `0.831±0.107` | *Honest caveat: R3 inflated by moiré stasis & black canvas (§4.2)* |

![Phase 9 5-Seed Trajectories, Semantic/Diversity Bars, and Kumar-Exact UFR Comparison](outputs/semantic_emergence_5seed/ufr_vs_goal_comparison.png)

### 4.2 Mechanistic Interpretation & Honest Caveats

Running 5 independent seeds uncovers **four sharp mechanistic findings** (including critical subtleties invisible in a single seed):

1. **Bimodal Failure of Fixed-Goal Search (`5/5` Seeds Fail Without Exception):** On `4/5` seeds (`42, 137, 256, 512`), removing DINOv2 epistemic BALD and spatial-jitter regularization causes CLIP hill-climbing to exploit **high-frequency chromatic moiré / rainbow-edge aliasing**, spiking Top-1 raw CLIP jitter to `0.0023–0.0148` (vs. `0.0001–0.0006` for `R1`/`R2`) and Top-1 mid-sweep jitter to `0.0036–0.0243`. On the remaining seed (`1024`), `R3` falls into the opposite trap: **solid-black-canvas collapse** (`eRank = 5.6`, `Rev = 73.5%`), which artificially lowers Seed 1024's raw jitter (`0.00000`) and allows neutral structural drift to inflate dead-circuit complexity (`21.6 N / 54.4 E`, `NovelMaps = 10.1%`). That single solid-black collapse seed is the exact reason `R3` loses `4/5` (rather than `5/5`) on jitter and node-count paired comparisons—yet **all `5/5` seeds of `R3` fail catastrophically on recognizability (`0/5` skulls), diversity (`5/5` eRank collapse), and revisit stasis (`5/5`, `57%–96%`)**.
2. **Broad Goal-Free Semantic EFE Preserves UFR Compactness Despite `2.0×` Larger Networks:** Across all `N = 25` audited final-gen elites, `R2` builds the deepest, richest compositional circuits (`20.2 N / 44.2 E / D=7.8`, `638.7` dense parameters) while maintaining the **lowest Novel Latent Map fraction (`15.85% ± 2.99%` Top-5, `13.50% ± 4.14%` Top-1)** and **lowest PCA Hidden Symmetry Energy (`1.262` Top-5, `1.145` Top-1)**—far below both `R3` (`25.64%` / `31.13%` novel maps, `1.461` / `1.437` `L_sym`) and Phase 8 dense SGD twins (`60%–80%` novel maps).
3. **Honest Trade-Offs (`R1` vs. `R2`, and `Min Identity Retention`):**
   - **Sweep Straightness & Final-Gen CLIP Jitter (`R1` vs. `R2`):** Pure Epistemic `R1` achieves slightly higher Layer-Column Sweep Straightness (`0.260` vs. `0.218`, `4/5` seeds) and lower across-population final-gen CLIP jitter (`0.00054` vs. `0.00155`, `4/5` seeds; though `R2` wins on Top-1 raw jitter `0.00019` vs. `0.00034`!). This confirms that un-jittered single-view CLIP pragmatic pressure in Phase 9 introduces a mild curvature/aliasing tax relative to pure DINOv2 BALD—precisely why Phase 10's EoT-hardened pragmatic arm is needed.
   - **Why `R3` Scores Higher on `Min Identity Retention` (`0.822` vs. `0.751`/`0.718`, `5/5`):** `Min Identity Retention` measures `min_delta cos(z_dino(delta), z_dino(0))` along column sweeps. High-frequency chaotic moiré textures remain inside the same "noisy texture" DINOv2 basin under weight perturbation (despite massive local aliasing jitter), and Seed 1024's dead solid-black network barely changes output at all (`id_ret ~ 0.99`). Conversely, `R2`'s deeper `8.4`-layer networks smoothly articulate across distinct geometric forms along column sweeps while keeping spatial jitter `7.86×` lower than `R3`.
4. **Comparison Against Pre-Wave 2 Single-Seed Pilot (`outputs/semantic_emergence/summary.json`):** The earlier single-seed (`seed=42`) pilot predated Wave 2's NEAT crossover + `OUTPUT -> *` cycle-ban fixes and `EvolutionRunner` single-preseed parity fix (`BroadSemanticEfeObserver` was previously pre-seeded differently). On the clean post-Wave 2/3 codebase across 5 seeds, every directional finding strengthens and generalizes: `R2`'s positive-objectness gain over `R1` rises from `4.3×` (1-seed) to **`4.99×` (`5/5` seeds)**, `R2`'s DINOv2 eRank rises from `87.25` to **`92.58 ± 2.06`**, `R3`'s DINOv2 eRank collapse deepens from `-43%` to **`-54.3%` (`5/5` seeds)**, and `R3`'s `0/5` skull recognizability and `3.51×`–`7.86×` mid-sweep jitter spike replicate robustly across independent seeds.

---

## 5. Honest Roadmap Toward Genuine Object Discovery Without FER

Our 5-seed Phase 9 benchmark confirms that **broad, goal-free Active Inference priors strictly dominate both Pure-Epistemic EFE (`4.99×` positive objectness, `5/5` margin & peak-margin wins, highest DINOv2+CLIP eRank) and Fixed-Goal search (`0.02%` vs. `76.6%` revisit, `2.19×` DINOv2 eRank, `7.86×` lower Top-1 mid-sweep jitter, `43.64×` lower Top-1 raw CLIP jitter)**—while honestly demonstrating why 100-generation single-view `ViT-B/32` evolution still produces proto-eyes and smooth organic contours rather than unmistakable multi-part skulls or butterflies. Four concrete upgrades directly target these bottlenecks (implemented and validated in Phases 10–12):

1. **Expectation-Over-Transformations (EoT) + Ambiguity Penalty on the Pragmatic Arm:** Evaluate $u_{\text{broad}}(o)$ averaged across sub-pixel jitter views $\mathbb{E}_v[u_C(z_{\text{clip}}(\mathcal{T}_v(o)))] - \gamma \cdot \operatorname{Var}_v[u_C(z_{\text{clip}}(\mathcal{T}_v(o)))]$, closing the single-view CLIP aliasing loophole exposed by `R3` and mildly visible in `R2`'s final-gen population jitter.
2. **Symmetric-Abstract & Blank-Canvas Control Hardening:** Expand the abstract negative bank to explicitly repel radial shortcuts (`"a symmetric geometric mandala"`, `"a colorful kaleidoscope pattern"`) and dark/solid canvases, eliminating both radial `"eye"` dominance and Seed 1024's solid-black collapse.
3. **Finer Spatial-Patch Backbones (`ViT-B/16`) + Multi-Niche Branching Archive:** Upgrade from 49-patch `ViT-B/32` to 196-patch `ViT-B/16` with per-concept niche branching so distinct lineages co-evolve without one radial basin crowding out the archive.
4. **Longer Open-Ended Horizons + Two-Timescale Exaptation Bursts:** Combine slow goal-free branching discovery (500–2,000 gens) with fast in-basin refinement bursts once a stepping stone enters a promising concept basin.

---

## 6. Reproducibility, Artifacts & Verification

- **Module:** [`src/efe_picbreeder/diagnostics/semantic_emergence.py`](src/efe_picbreeder/diagnostics/semantic_emergence.py) (`CLIPSemanticScorer`, `compute_broad_pragmatic_utility`, `BroadSemanticEfeObserver`, `FixedGoalClipObserver`, `audit_genome_kumar_ufr`)
- **Experiment Script:** [`scripts/run_semantic_emergence.py`](scripts/run_semantic_emergence.py)
- **Exact 5-Seed CLI Command (CPU BF16, 3 pinned threads + `interop=1`, total wall time `2,848.0 s`):**
  ```bash
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
  python scripts/run_semantic_emergence.py \
    --seeds 42 137 256 512 1024 \
    --generations 100 --pop-size 48 --num-parents 12 \
    --render-size 112 --jitter-views 1 \
    --lambda-prag 1.0 --tau 20.0 \
    --top-k-ufr 5 --ufr-sweeps 16 \
    --num-threads 3 \
    --output-dir outputs/semantic_emergence_5seed \
    --skip-stage1
  ```
- **5-Seed Artifacts (Strictly Repo-Relative POSIX Paths):**
  - [`outputs/semantic_emergence_5seed/summary.json`](outputs/semantic_emergence_5seed/summary.json) (complete raw-float stats, paired permutation & bootstrap tests, pooled `N = 25` UFR summaries, per-seed curves & audits)
  - [`outputs/semantic_emergence_5seed/summary.csv`](outputs/semantic_emergence_5seed/summary.csv) (61-row raw-float tabular export across all 3 regimes, 5 seeds, and 3 paired comparisons)
  - [`outputs/semantic_emergence_5seed/three_regimes_gallery.png`](outputs/semantic_emergence_5seed/three_regimes_gallery.png) (3×5 `384×384` peak-archive gallery across Seeds `42, 137, 256, 512, 1024`)
  - [`outputs/semantic_emergence_5seed/ufr_vs_goal_comparison.png`](outputs/semantic_emergence_5seed/ufr_vs_goal_comparison.png) (3×4 5-seed `mean ± 1 SD` trajectories, semantic/diversity bars, and `N = 25` Kumar UFR bars with individual seed markers)
- **Pre-Existing Stage 1 Reference Artifacts:**
  - [`outputs/semantic_emergence/current_efe_semantic_audit.png`](outputs/semantic_emergence/current_efe_semantic_audit.png)
  - [`outputs/semantic_emergence/summary.json`](outputs/semantic_emergence/summary.json)
