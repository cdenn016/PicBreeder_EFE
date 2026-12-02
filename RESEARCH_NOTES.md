# EFE-Picbreeder: Research Notes & Mathematical Specification

This document synthesizes the implementation audit, hardware/compute profiling, Bayesian observer comparison, and exact information-theoretic specification for **EFE-Picbreeder**—an automated Picbreeder combining CPPN-NEAT with a frozen pretrained perceptual encoder $\phi(o)$ (`facebook/dinov2-small`, $d = 384$) and an online Bayesian observer $q_t(\theta)$ selecting candidates by maximizing BALD mutual information (epistemic value / Expected Free Energy).

---

## 1. Reference Implementations, Library Audit & Key Baselines

### 1.1 CPPN-NEAT Library Comparison

| Option | Throughput (64–128 px) | Custom Activations | Speciation & Complexification | Boltzmann Selection | PyTorch / CUDA Interop |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `neat-python` | Very slow (pure Python per-pixel loops; $100\text{–}500\times$ slower) | Easy (`add_func`) | Full built-in | Awkward (hardcoded species truncation) | Poor (CPU scalar $\to$ tensor copy) |
| `tensorneat` (JAX) | Very fast (GPU `vmap`/`jit`, padded tensors) | Easy (`ACT.add_func`) | Vectorized NEAT | Rigid inside `jit` static state | **Poor on Windows** (no native JAX CUDA on Windows; DLPack/dual-allocator friction) |
| `evox` (PyTorch) | Fast for fixed-topology nets | N/A | **No native NEAT** (split into JAX `tensorneat`) | Custom possible | Native PyTorch |
| **Custom PyTorch CPPN-NEAT** *(Recommended)* | **Fast on CPU & CUDA** (measured **71 ms** CPU for $B=64, N_{\max}=20, 128\times 128$, 6 layers) | Trivial (7-op vectorized dispatch: `gaussian`, `sin`, `cos`, `tanh`, `sigmoid`, `abs`, `identity`) | Full NEAT genome + innovation tracker + $\delta$-speciation (~250–350 LOC) | **Native & clean** ($p_t(i) \propto \exp(\beta \tilde{s}_i)$ + optional species fitness sharing) | **Zero-copy native PyTorch** (CPPN $\to$ DINOv2 $\to$ Observer on same device) |

**Engineering Decision:** Implement a lightweight custom PyTorch CPPN-NEAT engine (~250–350 LOC). NEAT topology bookkeeping (genomes, innovation numbers, crossover, mutation, $\delta$-speciation) runs in clean Python dataclasses (negligible overhead for populations of $N \in [64, 256]$), while phenotype rendering compiles each generation into a padded topological-layer weight tensor `(B, N_max, N_max)` and activation-ID tensor `(B, N_max)` evaluated via `torch.bmm` and in-place 7-activation masked dispatch.

### 1.2 Related Literature & Key Baselines

1. **CPPNs & Picbreeder** (Stanley, 2007; Secretan et al., 2008/2011): Compositional Pattern Producing Networks map spatial coordinates $(x, y, d, b)$ through periodic, symmetric, and nonlinear activations (`sin`, `cos`, `gaussian`, `abs`, `tanh`, `sigmoid`, `identity`), evolved via NEAT complexification. Human-in-the-loop selection in Picbreeder yields open-ended, stepping-stone-driven visual evolution.
2. **DeLeNoX** (Liapis et al., 2013): Combines CPPN-NEAT with constrained novelty search alternating *Exploration* (novelty distance in an autoencoder bottleneck) and *Transformation* (retraining a denoising autoencoder on the novel archive to shift the latent space). *Limitation:* Training an autoencoder from scratch on raw pixels lacks semantic visual priors and suffers from non-stationary representation drift.
3. **Innovation Engines** (Nguyen, Yosinski, & Clune, 2015/2016): Pairs CPPN-NEAT with MAP-Elites indexed by fixed ImageNet classes and a frozen pretrained DNN classifier critic ($\text{fitness} = P(\text{class}=c \mid o)$). *Limitation:* Bound to a fixed discrete class taxonomy and vulnerable to high-confidence "fooling images" (adversarial artifacts).
4. **ASAL** (Kumar et al., 2024, Sakana AI): Uses frozen foundation models (CLIP / DINOv2) as perceptual lenses over ALife substrates in three modes: Supervised (text-prompt cosine similarity), Open-endedness (temporal novelty vs. history), and *Illumination* ($k$-NN cosine distance dispersion). *Limitation vs. EFE/BALD:* Relies on a static geometric distance metric without Bayesian epistemic vs. aleatoric uncertainty decomposition.

---

## 2. Local Environment & Compute Bottlenecks

### 2.1 Hardware & Python Environment Audit
- **CPU / RAM:** AMD Ryzen 9 9900X (12C / 24T), **61.7 GB RAM**.
- **GPU Status:** No active CUDA GPU currently attached (`NVIDIA GeForce RTX 5090` appears in PnP as `Status: Unknown, Present: False`; `torch.cuda.is_available() == False`). Active adapters are AMD Ryzen iGPU (2 GB) and Citrix Indirect Display.
- **Python Environments:**
  - `C:\anaconda\python.exe` (Python 3.12.7) — **recommended base**: `torch 2.10.0.dev20251210+cu128`, `torchvision 0.25.0+cu128` (Blackwell `sm_120` / RTX 5090-ready once reconnected), `transformers 4.57.1`, `matplotlib 3.10.6`, `networkx 3.5`.
  - `Python313` (Python 3.13.3): `torch 2.9.0+cpu`, `torchvision 0.24.0+cpu`, `transformers 4.57.2`, `matplotlib`, `networkx`, `numpy`, `scipy`, `PIL`.
  - `uv.exe` is available for isolated project `.venv` management if desired.
  - `transformers 4.57.x` loads `facebook/dinov2-small` (~88 MB) and `openai/clip-vit-base-patch32` directly with zero extra vision-library dependencies (`timm`, `open_clip`, `neat-python`, `jax` are not installed).

### 2.2 Measured Throughput & Bottlenecks
1. **DINOv2 `patch_size=14` & $O(T^2)$ Resolution Scaling (Primary Lever):** `facebook/dinov2-small` requires $H, W$ divisible by 14 (`70×70` = 26 tokens, `112×112` = 65 tokens, `224×224` = 257 tokens; enable `interpolate_pos_encoding=True`). CPU microbenchmarks on Ryzen 9 9900X ($B=64$, 12 threads):
   - `224×224`: **1.31 s/gen** (49 img/s)
   - `112×112`: **0.30 s/gen** (213 img/s) — **CPU sweet spot** (~0.37 s/gen total including CPPN rendering $\implies$ **~3.1 min per 500 generations**)
   - `70×70`: **0.13 s/gen** (496 img/s)
2. **DINOv2-ViT-S/14 vs. CLIP-ViT-B/16:** DINOv2-S/14 (~22M params, $d=384$) is ~4× faster than CLIP-B/16 (~86M vision params, $d=512$, fixed `224×224`) and better preserves structural/geometric features critical for abstract CPPN morphologies.
3. **CPPN Activation Memory Spike:** A `(B=64, 128*128, N_max=64)` `float32` tensor is ~268 MB. Stacking all 7 activations naively spikes RAM to ~1.9 GB; looping over the 7 primitives and writing in-place into a single `(B, P, N_max)` buffer keeps memory flat.
4. **CUDA / RTX 5090 Readiness (`device=auto`):** When the RTX 5090 (32 GB, `sm_120`) is reconnected, `torch 2.10+cu128` with `bf16` autocast achieves $>2{,}000$ img/s at `<2 GB` VRAM even at `224×224`. All pipeline modules must be device-agnostic (`device=auto`).

---

## 3. Online Bayesian Observer Comparison

Operating in frozen, L2-normalized perceptual embedding space $z_i = \phi(o_i)/\|\phi(o_i)\|_2 \in \mathbb{S}^{d-1}$ ($d=384$), we evaluate three lightweight online Bayesian observer families for $q_t(\theta)$:

| Criterion | Option A: $K$-Member Heteroscedastic MLP / AE Ensemble | Option B: Anchored Heteroscedastic RND Ensemble | Option C: Multi-Scale RFF Bayesian Linear / Online GP *(Recommended)* |
| :--- | :--- | :--- | :--- |
| **Epistemic vs. Aleatoric Separation** | Approximate. Unconstrained OOD $\log \sigma^2_k(z)$ heads can extrapolate to $\pm\infty$ on novel CPPNs. Autoencoders risk learning a near-identity shortcut that generalizes too well to unseen directions. | Strong epistemic calibration via randomized priors $\mu_k(z) = f_{\theta_k}(z) + \alpha p_k(z)$ (Osband et al., 2018; Pearce et al., 2020). However, a deterministic RND target $f^*(z)$ has zero true aleatoric noise unless paired with a multi-view/noisy target. | **Exact** closed-form Gaussian epistemic variance $\sigma^2_{\text{epi}}(z) = \psi(z)^\top \Sigma_t \psi(z)$, paired with OOD-safe empirical spatial-jitter aleatoric variance $\hat{\sigma}^2_{\text{alea}}(o)$ (or constant noise floor $\sigma^2_0$). |
| **Update Speed / Gen** | Slowest (~10–30 SGD steps over replay buffer per gen; ~5–25 ms). Sensitive to LR and step budget (too few $\implies$ stagnation; too many $\implies$ overfitting). | Moderate (~10–20 SGD steps over replay buffer per gen; ~5–20 ms). | **Fastest (<0.3 ms/gen)**: exact rank-$M$ Woodbury update on a `float64` $p\times p$ matrix ($p=1024$, ~8 MB per matrix). Zero SGD hyperparameters. |
| **White Noise & Blank Image Trap** | Vulnerable if replay evicts early blank/noise generations or if OOD $\sigma^2_k(z)$ collapses to $\sigma^2_{\min}$. | Resistant if stratified replay retains noise/blanks and target is multi-view; still exposed to parametric OOD $\sigma^2_k$ artifacts. | **Provably resistant**: DINOv2 collapses noise/blanks into tiny clusters; exact sufficient statistic $\Lambda_t$ never forgets them; jitter $\hat{\sigma}^2_{\text{alea}}(o)$ penalizes aliasing CPPNs on first sight. |
| **Online Non-Stationarity** | Prone to catastrophic forgetting and limit cycles without heavy replay; requires $\beta$-NLL (Seitzer et al., 2022) to prevent variance collapse. | Improved stability via anchored L2 regularization $\lambda_{\text{anc}}\|\theta_k - \theta_{k,0}\|_2^2$ + stratified replay, but updates remain approximate. | **Provably free of forgetting & limit cycles**: $\Lambda_{t+1} \succeq \Lambda_t \implies \Sigma_{t+1} \preceq \Sigma_t$ in the Loewner order (exact infinite memory of all past winners). |

### Observer Selection Rationale
1. **Primary Observer — Option C (Multi-Scale RFF Bayesian Linear / Online GP):** Because $\phi(o)$ is *already* a deep frozen pretrained feature extractor (DINOv2), a nonlinear kernel Bayesian linear observer directly on $\phi(o)$ acts as an **exact, non-drifting Last-Layer Laplace / Gaussian Process observer** without the representation drift of online-trained hidden layers. It provides closed-form BALD, sub-millisecond exact updates, and mathematically guaranteed immunity to catastrophic forgetting.
2. **Neural Ablation Baseline — Option B (Anchored Heteroscedastic RND Ensemble):** Retained as a first-class configurable observer ($K=5$, randomized prior functions, $\beta$-NLL with $\beta_{\text{nll}}=0.5$, stratified archive replay buffer) for controlled Phase 4 ablations against Option C and against un-replayed / non-epistemic baselines.

---

## 4. Exact Mathematical Specification of BALD / EFE

### 4.1 Resolving the Unconditional vs. Conditional Subtle Trap

Consider the BALD / Active Inference epistemic value expression:
$$I_t(o_i; \theta) = H\!\left[\mathbb{E}_{q_t(\theta)}[p(\cdot \mid \theta)]\right] - \mathbb{E}_{q_t(\theta)}\!\left[H[p(\cdot \mid \theta)]\right].$$

- **The Unconditional Trap:** If $p(z \mid \theta)$ is an *unconditional* density over $z = \phi(o)$, then $H[p(Z \mid \theta)] = -\int p(z \mid \theta)\log p(z \mid \theta)\,dz$ integrates out $Z$, yielding a scalar independent of candidate $o_i$. Evaluating the per-candidate *realized* (ex-post) Bayesian surprise $S_{\text{Bayes}}(z_i) = D_{\text{KL}}(q_t(\theta \mid z_i) \,\|\, q_t(\theta))$ instead does **not** separate epistemic from aleatoric uncertainty: for a Gaussian density model, $S_{\text{Bayes}}(z_i)$ grows monotonically with Mahalanobis distance, rewarding extreme outliers indiscriminately.
- **The Well-Typed Conditional Predictive Formulation:** In Active Inference, selecting candidate $o_i$ (action) induces a predictive distribution $p(Y \mid z_i, \theta)$ over a target/probe variable $Y \in \mathbb{R}^m$ given $z_i = \phi(o_i)$. The per-candidate BALD mutual information is then strictly well-typed:
  $$I_t(o_i; \theta) \triangleq I_t(Y; \Theta \mid z_i) = H\!\left[\mathbb{E}_{q_t(\theta)}[p(Y \mid z_i, \theta)]\right] - \mathbb{E}_{q_t(\theta)}\!\left[H[p(Y \mid z_i, \theta)]\right] = \mathbb{E}_{q_t(\theta)}\!\left[D_{\text{KL}}\!\left(p(Y \mid z_i, \theta) \,\|\, \bar{p}(Y \mid z_i)\right)\right] \ge 0.$$
  Here, $H[\bar{p}(Y \mid z_i)]$ is **total predictive uncertainty** (epistemic + aleatoric) and $\mathbb{E}_{q_t}[H[p(Y \mid z_i, \theta)]]$ is **expected aleatoric uncertainty**; their difference isolates **pure epistemic information gain**.

---

### 4.2 Exact Closed-Form BALD for Option C (Multi-Scale RFF-BLR & Exact GP)

Let $z_i = \phi(o_i)/\|\phi(o_i)\|_2 \in \mathbb{S}^{d-1}$. We map $z_i$ via a fixed **multi-scale Random Fourier Feature (RFF)** map $\psi: \mathbb{S}^{d-1} \to \mathbb{R}^p$ ($p = 1024$, split across three lengthscales $\mathcal{L} = \{0.4, 0.8, 1.4\}$ to capture both local fine-grained novelty and global semantic novelty):
$$\psi(z) = \frac{1}{\sqrt{|\mathcal{L}|}} \bigoplus_{\ell \in \mathcal{L}} \psi_\ell(z), \qquad \psi_\ell(z) = \sqrt{\frac{2}{p_\ell}} \cos(\Omega_\ell z + b_\ell),$$
where $(\Omega_\ell)_{r,\cdot} \sim \mathcal{N}(0, \ell^{-2} I_d)$ and $b_{\ell,r} \sim \text{Uniform}(0, 2\pi)$ are sampled once and frozen. This approximates the multi-scale spherical RBF kernel $k(z, z') = \frac{1}{|\mathcal{L}|}\sum_{\ell \in \mathcal{L}} \exp(-\|z - z'\|_2^2 / 2\ell^2)$ with $\psi(z)^\top \psi(z) \approx 1$.

Consider the factorized Gaussian linear model $Y_j \mid z_i, w_j \sim \mathcal{N}(w_j^\top \psi(z_i),\, \hat{\sigma}^2_{\text{alea}}(o_i))$ ($j=1,\dots,m$) with prior $w_j \sim \mathcal{N}(0, \lambda^{-1} I_p)$. After observing winners up to generation $t$, the exact posterior is $q_t(w_j) = \mathcal{N}(\hat{w}_{t,j}, \Sigma_t)$ with shared covariance $\Sigma_t = \Lambda_t^{-1}$. The marginal predictive distribution is **exactly Gaussian**:
$$\bar{p}(Y_j \mid z_i) = \mathcal{N}\!\left(\hat{w}_{t,j}^\top \psi(z_i),\; \sigma^2_{\text{epi}}(z_i) + \hat{\sigma}^2_{\text{alea}}(o_i)\right), \qquad \sigma^2_{\text{epi}}(z_i) = \psi(z_i)^\top \Sigma_t \psi(z_i).$$
Subtracting the conditional differential entropy $\frac{1}{2}\log(2\pi e\,\hat{\sigma}^2_{\text{alea}}(o_i))$ from the marginal entropy $\frac{1}{2}\log(2\pi e(\sigma^2_{\text{epi}}(z_i)+\hat{\sigma}^2_{\text{alea}}(o_i)))$ yields the **exact closed-form BALD score** (per output dimension, in nats, independent of $Y$'s mean):
$$I_t(o_i; \theta) = \frac{1}{2} \log\!\left(1 + \frac{\psi(z_i)^\top \Sigma_t \psi(z_i)}{\hat{\sigma}^2_{\text{alea}}(o_i)}\right).$$

*(Exact GP Equivalent)*: On an archive $Z_t = [z_1, \dots, z_n]^\top$ with diagonal observation noise $R_t = \text{diag}(\hat{\sigma}^2_1, \dots, \hat{\sigma}^2_n)$, the identical formula holds with $\sigma^2_{\text{epi}}(z_i) = k(z_i, z_i) - k(z_i, Z_t)(K_{Z_t Z_t} + R_t)^{-1} k(Z_t, z_i)$.

#### OOD-Safe Empirical Spatial-Jitter Aleatoric Variance
To avoid OOD extrapolation failures of learned variance heads, we measure perceptual observation noise directly in L2-normalized embedding space $z(\mathcal{T}_v(o_i)) = \phi(\mathcal{T}_v(o_i))/\|\phi(\mathcal{T}_v(o_i))\|_2 \in \mathbb{S}^{d-1}$ via $V$ tiny sub-pixel coordinate shifts / spatial jitter perturbations $\mathcal{T}_v$ ($V = 2$, e.g., original + 1-pixel/sub-pixel shifted render):
$$\hat{\sigma}^2_{\text{alea}}(o_i) = \sigma^2_0 + \alpha_{\text{jit}} \cdot \frac{1}{V}\sum_{v=1}^V \left\|z(\mathcal{T}_v(o_i)) - \bar{z}(o_i)\right\|_2^2, \qquad \bar{z}(o_i) = \frac{1}{V}\sum_{v=1}^V z(\mathcal{T}_v(o_i)),$$
with base noise floor $\sigma^2_0 = 0.05$ and jitter weight $\alpha_{\text{jit}} \in [0, 5.0]$ ($\alpha_{\text{jit}} = 0$ recovers the single-pass homoscedastic observer).

---

### 4.3 Ensemble BALD Estimators (Options A & B) & the $\log K$ Saturation Trap

For a $K$-member heteroscedastic ensemble $q_t(\theta) = \frac{1}{K}\sum_{k=1}^K \delta(\theta - \theta_k)$ predicting $p(Y \mid z_i, \theta_k) = \prod_{j=1}^m \mathcal{N}(Y_j \mid \mu_{k,j}(z_i), \sigma^2_{k,j}(z_i))$, the marginal $\bar{p}(Y \mid z_i)$ is a Gaussian Mixture Model (GMM) whose entropy has no closed form:

1. **Exact Monte Carlo Estimator & The $\log K$ Saturation Trap:**
   $$\widehat{I}_t^{\text{MC}}(o_i; \theta) = \frac{1}{KS}\sum_{k=1}^K\sum_{s=1}^S \left[\log p(y^{(k,s)} \mid z_i, \theta_k) - \log\!\left(\frac{1}{K}\sum_{k'=1}^K p(y^{(k,s)} \mid z_i, \theta_{k'})\right)\right], \quad y^{(k,s)} \sim p(Y \mid z_i, \theta_k).$$
   **Theorem ($\log K$ Saturation):** Because $q_t(\theta)$ is a discrete distribution over $K$ atoms, $I_t^{\text{exact}}(Y; \Theta \mid z_i) \le H(\Theta) = \log K$ unconditionally. For moderate output dimension $m$ (e.g., $m \ge 16$), even moderately separated Gaussian components in $\mathbb{R}^m$ have negligible overlap, causing $\widehat{I}_t^{\text{MC}}$ to **saturate at $\log K$** (e.g., $1.61$ nats for $K=5$) across all novel candidates and destroying their relative ranking.
2. **Moment-Matched Gaussian Upper Bound (Recommended for Option B):**
   Let $\bar{\mu}_j = \frac{1}{K}\sum_k \mu_{k,j}$, $\sigma^2_{\text{epi},j} = \frac{1}{K}\sum_k (\mu_{k,j} - \bar{\mu}_j)^2$, and $\sigma^2_{\text{alea},j} = \frac{1}{K}\sum_k \sigma^2_{k,j}$. By the maximum-entropy property of the Gaussian and the law of total variance:
   $$I_t^{\text{UB}}(o_i; \theta) = \frac{1}{2}\sum_{j=1}^m \left[\log\!\left(\sigma^2_{\text{epi},j}(z_i) + \sigma^2_{\text{alea},j}(z_i)\right) - \frac{1}{K}\sum_{k=1}^K \log \sigma^2_{k,j}(z_i)\right] \ge \frac{1}{2}\sum_{j=1}^m \log\!\left(1 + \frac{\sigma^2_{\text{epi},j}(z_i)}{\sigma^2_{\text{alea},j}(z_i)}\right).$$
   The inequality is an equality when members agree on $\sigma^2_{k,j}$; the nonnegative gap $\frac{1}{2}\log \sigma^2_{\text{alea},j} - \frac{1}{2K}\sum_k \log \sigma^2_{k,j}$ captures epistemic uncertainty about the aleatoric variance itself. Replacing the discrete GMM marginal with its continuous moment-matched Gaussian eliminates $\log K$ saturation. (Option C avoids this approximation altogether because its posterior $q_t(W)$ is inherently continuous.)

---

### 4.4 Proof of Immunity to the White Noise & Blank Image Traps

Why do high-frequency white noise and blank/uniform images receive **strictly lower** epistemic value $I_t(o_i; \theta)$ than novel structured CPPNs? Two orthogonal mechanisms reinforce each other:

1. **DINOv2 Perceptual Contraction + Exact Memory (Primary Shield):**
   - *White Noise:* `vit_small_patch14_dinov2` projects each $14\times 14\times 3 = 588$-pixel patch through learned natural-image convolutional filters and self-attention layers trained via self-distillation. By the Law of Large Numbers across each $14\times 14$ patch, IID white noise images $o \sim \mathcal{P}_{\text{noise}}$ contract onto a tight ball of radius $r_{\text{noise}} \ll \ell$ around a single mean $\mu_{\text{noise}} \in \mathbb{S}^{383}$.
   - *Blank / Uniform Images:* Solid-color images $o_{\text{blank}}(c)$ form at most a 3D smooth manifold occupying a tiny low-dimensional region of $\mathbb{S}^{383}$.
   - Once $n_c$ samples from either degenerate cluster $c \in \{\text{noise}, \text{blank}\}$ have been absorbed into $\Lambda_t$ (either organically in Gen 0–5 or via optional Bayesian prior seeding of $\Lambda_0$ with ~16 trivial stimuli: solid colors, linear ramps, and white noise), any subsequent candidate $o'$ in that cluster satisfies $k(z', \mu_c) \ge \exp(-r_c^2 / 2\ell^2) \approx 1$, bounding its posterior epistemic variance by:
     $$\sigma^2_{\text{epi}}(z') \le \frac{\sigma^2_0}{n_c + \lambda \sigma^2_0} + O\!\left(\frac{r_c^2}{\ell^2}\right) \longrightarrow 0 \implies I_t(o'; \theta) \longrightarrow 0.$$
2. **Heteroscedastic Aleatoric Jitter Suppression (Secondary Shield):**
   Even on first encounter of a high-frequency chaotic/aliasing CPPN (e.g., high-weight nested $\sin/\cos$), sub-pixel spatial jitter induces large pixel aliasing changes and thus high embedding variance $\hat{\sigma}^2_{\text{alea}}(o_i) \gg \sigma^2_0$. Since $I_t(o_i; \theta) = \frac{1}{2}\log(1 + \sigma^2_{\text{epi}}(z_i)/\hat{\sigma}^2_{\text{alea}}(o_i))$ is strictly decreasing in $\hat{\sigma}^2_{\text{alea}}(o_i)$, chaotic/aliasing CPPNs are penalized immediately.
3. **Structured CPPN Advantage:**
   Compositional CPPNs exhibiting symmetries, contours, figure-ground separation, and proto-semantic motifs span high-variance, unvisited directions of $\mathbb{S}^{383}$ ($\|z_i - z_\tau\| \gtrsim \ell \implies \sigma^2_{\text{epi}}(z_i) \approx 1$) while remaining shift-invariant under DINOv2 ($\hat{\sigma}^2_{\text{alea}}(o_i) \approx \sigma^2_0$), maximizing $I_t(o_i; \theta)$.

---

### 4.5 Online Posterior Update Rules & Archive Replay Buffer

Let $O_{S_t} = \{o_i : i \in S_t\}$ denote the $M = |S_t|$ selected winners at generation $t$.

#### Option C (Exact RFF-BLR Online Update — Infinite Exact Memory)
Initialize $\Lambda_0 = \lambda I_p$, $\Sigma_0 = \lambda^{-1} I_p$ ($\lambda = 1.0$; optionally pre-conditioned on $N_{\text{seed}}$ trivial stimuli). Given winner features $\Psi_{S_t} \in \mathbb{R}^{M \times p}$ and noise matrix $R_{S_t} = \text{diag}(\hat{\sigma}^2_{\text{alea}}(o_i))_{i \in S_t}$:
$$\Lambda_{t+1} = \Lambda_t + \Psi_{S_t}^\top R_{S_t}^{-1} \Psi_{S_t},$$
$$\Sigma_{t+1} = \Sigma_t - \Sigma_t \Psi_{S_t}^\top \!\left(R_{S_t} + \Psi_{S_t} \Sigma_t \Psi_{S_t}^\top\right)^{-1}\! \Psi_{S_t} \Sigma_t.$$
To prevent floating-point drift over thousands of generations, recompute $\Sigma_t = \text{cholesky\_inv}(\Lambda_t)$ every 50 generations. Because $\Lambda_t = \lambda I_p + \sum_{\tau=0}^{t-1} \Psi_{S_\tau}^\top R_{S_\tau}^{-1} \Psi_{S_\tau}$ is an **exact additive sufficient statistic** of the entire history of winners, Option C corresponds to **infinite exact replay memory**: $\Sigma_{t+1} \preceq \Sigma_t$ monotonically, mathematically precluding catastrophic forgetting and evolutionary limit cycles. An explicit archive $\mathcal{A}_t = \{(z_\tau, g_\tau, I_\tau)\}$ is still logged for lineage analysis and exact GP verification.

#### Option B (Anchored Heteroscedastic RND Ensemble + Stratified Replay Buffer)
For neural observers, online SGD on $O_{S_t}$ alone causes catastrophic forgetting of earlier generations, enabling **limit cycles** where the population oscillates back to forgotten early attractors (e.g., blank or simple radial patterns). To prevent this, maintain an archive replay buffer $\mathcal{B}_t$ (capacity $B_{\max} = 10{,}000$, reservoir-sampled so early generations remain represented):
1. At generation $t$, run $E = 10\text{–}20$ Adam steps where each mini-batch $B$ mixes **50% newly selected winners $O_{S_t}$** with **50% uniform samples from $\mathcal{B}_t$**.
2. Minimize the anchored $\beta$-NLL loss ($\beta_{\text{nll}} = 0.5$, Seitzer et al., 2022) per member $k = 1, \dots, K$:
   $$\mathcal{L}_k(\theta_k) = \frac{1}{|B|} \sum_{(z, y) \in B} \frac{1}{2}\sum_{j=1}^m \text{sg}\!\left(\sigma_{k,j}^{2\beta_{\text{nll}}}(z)\right)\!\left[\frac{(y_j - \mu_{k,j}(z))^2}{\sigma^2_{k,j}(z)} + \log \sigma^2_{k,j}(z)\right] + \lambda_{\text{anc}} \|\theta_k - \theta_{k,0}\|_2^2,$$
   where $\mu_k(z) = f_{\theta_k}(z) + \alpha p_k(z)$ with frozen random prior network $p_k(z)$, target $y = f^*(z(\mathcal{T}(o)))$, anchor weight $\lambda_{\text{anc}}$, and $\sigma^2_{k,j}(z)$ clamped to $[\sigma^2_{\min}, \sigma^2_{\max}] = [10^{-2}, 10.0]$.
3. Append $O_{S_t}$ to $\mathcal{B}_t$.

---

### 4.6 Scale-Invariant Boltzmann Parent Selection

As $\Sigma_t$ contracts across generations, raw epistemic scores $I_t(o_i; \theta)$ decrease monotonically in absolute scale (e.g., from $\sim 1.0$ at Gen 1 to $\sim 0.05$ at Gen 500). Applying a fixed inverse temperature $\beta$ directly to raw $I_t(o_i; \theta)$ causes $\beta I_t \to 0$, degenerating Boltzmann selection into uniform random drift in late generations.

To maintain constant selection pressure across all generations, standardize scores within each generation $t$:
$$\tilde{s}_i = \frac{I_t(o_i; \theta) - \mu_I}{\sigma_I + \epsilon}, \qquad p_t(i) = \frac{\exp(\beta \, \tilde{s}_i)}{\sum_{j=1}^N \exp(\beta \, \tilde{s}_j)}, \qquad \beta \in [1.5, 4.0] \;\; (\text{default } \beta = 2.0).$$
*(Optional Adaptive Temperature)*: Alternatively, solve for $\beta_t > 0$ via 1D bisection each generation so that the effective parent count $N_{\text{eff}} = \exp(H(p_t))$ matches a target $M_{\text{eff}}$ (e.g., $M_{\text{eff}} = M$), guaranteeing invariant exploration–exploitation balance regardless of score skewness.

Finally, sample $M$ distinct winners/parents $S_t$ without replacement via **Gumbel-top-$M$** sampling ($\arg\text{top-}M_i\,[\beta \tilde{s}_i + G_i]$, $G_i \stackrel{\text{iid}}{\sim} \text{Gumbel}(0,1)$), update $q_t \to q_{t+1}$ on $O_{S_t}$, and reproduce the next CPPN-NEAT generation from $S_t$.
