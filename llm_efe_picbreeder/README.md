# LLM Latent-Space EFE-Picbreeder (`llm_efe_picbreeder`)

Active inference and expected free energy in frozen LLM and sparse autoencoder (SAE) concept space, organized as `FER-Teacher → UFR-Student` distillation. This is the language-model companion to the visual [`EFE-Picbreeder`](../README.md) (Paper 1) and holds the code for Papers 2 to 4.

The package evolves compact Unified Factored Representation (UFR) artifacts, both weight-space neural routing DAGs and natural-language or executable AST concept artifacts, inside the whitened residual stream and calibrated SAE concept geometry of frozen pretrained language models (`Gemma-3-1B`, `Gemma-2-2B`, `GPT-2 Small`). Parent selection uses a frozen-whitened greedy submodular BatchBALD observer. The SAE forward pass is implemented in plain PyTorch, without `triton`, `sae_lens` or `transformer_lens`.

Paper 3 (evolutionary UFR adapter grafting into frozen LLMs) is documented in [`GRAFTING_README.md`](GRAFTING_README.md), and Paper 4 (plasticity frontier and SAE dark matter) in [`PLASTICITY_README.md`](PLASTICITY_README.md).

## Status of the results (December 2026)

Every number computed before 2026-12-10 ran on a workstation whose memory was at an unstable overclock profile ([`../docs/cpu-nondeterminism_2026-12-09.md`](../docs/cpu-nondeterminism_2026-12-09.md)), and most of it predates the stage 1 and stage 2 code corrections. The scorecard, benchmark tables, figures and narrative findings that this README used to carry were computed before the December 2026 re-run and are superseded; they have been removed. The current numbers are produced by the re-run steps listed in section 6 into the output folders named there, and those folders are the source of truth. The re-run plan is [`../docs/rerun-manifest_2026-12-09.md`](../docs/rerun-manifest_2026-12-09.md), the decisions behind it are [`../docs/stage2-decisions_2026-12-09.md`](../docs/stage2-decisions_2026-12-09.md), and the round-2 review of the Paper 2 claims is section 2 of [`../docs/peer-review_2026-12-10.md`](../docs/peer-review_2026-12-10.md).

## 1. Overview and motivation

Language models trained by gradient descent are, on the hypothesis of Kumar et al. (2025) and Lehman and Stanley (2026), fractured entangled representations (FER): they encode human-meaningful concepts inside an anisotropic residual cone and entangle unrelated factors across dense weights, so localized continual edits can cause off-target drift. LLM-driven open-ended evolution systems that use an in-context LLM-as-judge selector (VLM-Picbreeder, QDAIF) are prone to limit cycles and template exploits.

The approach here uses a frozen pretrained LLM and SAE only as a fixed perceptual geometry and concept bank, and evolves compact factored UFR students by maximizing expected free energy with two terms. The epistemic value is the BALD score of a frozen-whitened multi-scale RFF Bayesian linear observer in whitened residual space $\mathbb{S}^{127}$, selected greedily as a submodular batch, whose covariance is Loewner-monotone ($\Sigma_{t+1} \preceq \Sigma_t$). The pragmatic value is a scrubbed, negative-control-calibrated SAE concept prior, hardened by discrete expectation over transformations (EoT) and gated by a WikiText-calibrated naturalness bandpass $R_{\text{nat}}$. Whether this produces factored students with less forgetting than parity-matched dense twins is the hypothesis that Tracks 1 and 3 test (registered as H4, scored by `llm_efe_picbreeder.diagnostics.h4_gates`).

Multi-seed runs use the registered seeds `[42, 137, 256, 512, 1024]` (`*_10seed.yaml` configs add five more), report sample SDs (`ddof = 1`), exact sign-flip permutation p-values and paired bootstrap intervals, and score registered go and no-go criteria. With five seeds the smallest two-sided exact sign-flip p-value is 0.0625.

## 2. Mathematical formulation and architecture

### 2.1 Frozen residual whitening on $\mathbb{S}^{d_w - 1}$

Mid-layer transformer residuals occupy a narrow cone. The whitening projection removes the top $r = 3$ principal directions estimated on a fixed reference corpus ($N_{\text{ref}} = 1{,}024$ WikiText-2 passages), applies shrunk ZCA whitening ($\eta = 0.1$, $d_w = 128$), and projects onto $\mathbb{S}^{127}$ ([`src/llm_efe_picbreeder/teacher/whitening.py`](src/llm_efe_picbreeder/teacher/whitening.py)). The projection is frozen before evolution starts: refitting it online changes the input of the fixed RFF feature map between generations, after which $\Sigma_{t+1} \preceq \Sigma_t$ no longer holds for the scores of previously visited points.

### 2.2 Frozen-whitened greedy submodular BatchBALD and discrete EoT

Whitened embeddings $z_i \in \mathbb{S}^{127}$ pass through multi-scale random Fourier features $\psi(z_i) \in \mathbb{R}^{1024}$, with lengthscales matched to quantiles of reference chordal distances. The online `float64` Bayesian linear observer keeps $\Sigma_t = \Lambda_t^{-1}$ with closed-form BALD and rank-$M$ Woodbury updates ([`src/llm_efe_picbreeder/observer/rff_blr_batch.py`](src/llm_efe_picbreeder/observer/rff_blr_batch.py)):

$$I_t(x_i; \theta) = \frac{1}{2}\log\left(1 + \frac{\psi(z_i)^\top \Sigma_t \psi(z_i)}{\hat{\sigma}^2_{\text{alea}}(x_i)}\right), \qquad \hat{\sigma}^2_{\text{alea}}(x_i) = \sigma_0^2 + \alpha_{\text{jit}} V_{\text{EoT}}(x_i) + \alpha_{\text{nat}} \left|R_{\text{nat}}(x_i)\right|,$$

where $V_{\text{EoT}}(x_i)$ is the representation variance across $V$ discrete meaning-preserving framing templates and $R_{\text{nat}}(x_i) \le 0$ enforces a WikiText-calibrated NLL bandpass $[\nu_{\text{lo}}, \nu_{\text{hi}}]$, an $n$-gram repetition floor $r_0$ and an SAE dark-matter cap $\tau_{\text{dm}}$. Greedy submodular BatchBALD selects $M$ parents in sequence with tentative rank-1 covariance downdates, so that a parent's score is conditioned on the parents already chosen.

### 2.3 Scrubbed calibrated SAE concept prior and `UFR+X` distillation

An uncurated LogSumExp over all SAE latents can be dominated by structural hub features, and unconditional z-scoring can amplify rare-feature misfires; the Phase 3 ablation compares both naive priors with the curated one. The curated prior applies a multi-stage curation and semantic scrub of the concept pool (removing subword-continuation, formatting, proper-noun and single-token-collapse features) and a quantile-calibrated log-odds contrast against negative controls $\mathcal{D}_-$. Each candidate receives a discrete-EoT pragmatic detail margin $u_{\text{detail,EoT}}(x_i)$ that combines peak concept contrast with the within-artifact EoT population SD (`ddof = 0`).

For weight-space UFR verification (Tracks 1 and 3), evolved sparse NEAT routing DAGs are ported into dense `LayerizedDAG` networks ([`src/llm_efe_picbreeder/diagnostics/layerize_dag.py`](src/llm_efe_picbreeder/diagnostics/layerize_dag.py)), with the port error checked against a tolerance, and compared with behavioral-parity dense SGD, dense ReLU and rank-4 LoRA twins under Adam and vanilla SGD continual edits, which tests the off-support weight-awakening mechanism of Proposition 6 (`UFR+X`).

### 2.4 Experiment tracks

| Track | Script | What it tests |
| :--- | :--- | :--- |
| Phase 0 pre-flight | `run_phase0_sanity.py` | Whitening, SAE parity, concept-bank curation and throughput gates on GPT-2 Small (ungated) and Gemma-3-1B; writes the `whitening_and_concepts.pt` artifact the later phases load. |
| Track 1 | `run_phase1_track1_ufr.py` | Weight-space `FER-Teacher → UFR-Student` comparison on Gemma-3-1B, Gemma-2-2B (Matryoshka 32k) and the algorithmic $\mathbb{Z}_{17} \times \mathbb{Z}_{17}$ companion; H4 gates. |
| Track 2 observer ablation | `run_phase2_observer_ablation.py` | Epistemic selectors, including whitened, unwhitened and online-whitened RFF and an LLM-as-judge selector. |
| Track 2 SAE and EoT ablation | `run_phase3_sae_eot_ablation.py` | Naive and curated SAE priors and discrete EoT on the `ConceptDAG` realizer. |
| Track 2A | `run_phase3b_deepity_cure.py` | SAE scrubber, tightened naturalness bandpass and a base-LLM semantic mutator (`google/gemma-3-270m`), with ISTA, compositional UFR and cross-family transfer audits. |
| Horizon and Tier 2 | `run_phase5b_tier2_and_horizon.py` | Longer-horizon Track 2A runs on Gemma-3-1B and Gemma-2-2B with Matryoshka 32k versus JumpReLU 16k SAEs. |
| Track 2B | `run_phase6_track2b_dsl.py` | Zero-template executable program AST-DAG substrate with `Stitch` macros. |
| Track 3 | `run_phase7_shared_bridge.py` | One shared-weight multi-output concept router trained on Track 2A propositions; continual edits in a single network. |

## 3. Installation

`llm_efe_picbreeder` builds on the root `efe-picbreeder` package:

```bash
# From the repository root (EFE_Picbreeder/):
pip install -e ".[dev]"
pip install -e "llm_efe_picbreeder[dev]"
```

Set `USE_TF=0` to skip TensorFlow imports. Without editable installs, set `PYTHONPATH=src:llm_efe_picbreeder/src` on POSIX or `$env:PYTHONPATH='src;llm_efe_picbreeder/src'` in PowerShell.

Model access. Ungated: `openai-community/gpt2`, `EleutherAI/pythia-160m`, `jbloom/GPT2-Small-SAEs-Reformatted`, `google/gemma-scope-2-1b-pt`, `google/gemma-scope-2-270m-pt`, `google/gemma-scope-2b-pt-res` and `chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40`. Gated (license acceptance on Hugging Face and a token, for example through `huggingface-cli login` or `HF_TOKEN`): `google/gemma-3-270m`, `google/gemma-3-1b-pt` and `google/gemma-2-2b`. `python scripts/prefetch_assets.py --list` (from the repository root) prints every model, SAE file and dataset the re-run steps load, and `python scripts/prefetch_assets.py` downloads them into `$HF_HOME`. The orchestrator runs the steps with `HF_HUB_OFFLINE=1` unless `--online` is passed, and the Paper 3 and Paper 4 scripts load with `local_files_only=True`, so the cache must be filled first.

## 4. Hardware, precision and threads

The scripts of Papers 2 to 4 are CPU-only: none has a device option, and they construct models, SAEs, random generators and intermediate tensors on the CPU. The language models are loaded in BF16, their documented CPU precision. The development machine is a 12-core AMD Ryzen 9 9900X without an NVIDIA GPU. Thread counts come from `experiment.num_threads` in each YAML config (6 in the registered configs; a later config whose run is compared with a stored one uses the count of that run, which is 8 for Track 3 and for Paper 4 on Gemma-3-1B), or from `--threads` (`run_phase0_sanity.py`) and `--num-threads` (Paper 3 and Paper 4 scripts) where offered; `run_p4_phase0_preflight.py` pins 8 threads in code. The orchestrator's `--threads K` overrides these for every step that takes a thread flag. When the orchestrator runs with `--device cuda`, only the Paper 1 steps move to the GPU; the steps of this package still run on the CPU.

## 5. Running individual scripts

The commands below are the registered invocations, run from the repository root. The corrected runs that Paper 2 prints use the same scripts with other configs, which are listed in section 6. Each script's `--help` lists its full options. The re-run passes no `--resume`; where a script offers `--resume`, it reuses saved per-seed results.

```bash
export USE_TF=0

# Phase 0 pre-flight (GPT-2 tier, then Gemma-3-1B with the whitening and concept artifact)
python llm_efe_picbreeder/scripts/run_phase0_sanity.py --tier gpt2 --threads 6
python llm_efe_picbreeder/scripts/run_phase0_sanity.py --tier gemma3_1b --save-artifacts --threads 6

# Track 1: weight-space FER -> UFR comparison
python llm_efe_picbreeder/scripts/run_phase1_track1_ufr.py --config llm_efe_picbreeder/configs/tier1_gemma3_1b_track1.yaml --force-extract

# Track 2: epistemic observer ablation, then SAE calibration and discrete EoT
python llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py --config llm_efe_picbreeder/configs/phase2_observer_ablation.yaml
python llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py --config llm_efe_picbreeder/configs/phase3_sae_eot_ablation.yaml

# Track 2A: scrubber, bandpass and base-LLM mutator, with ISTA, compositional UFR and cross-family audits
python llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py --config llm_efe_picbreeder/configs/phase3b_deepity_cure.yaml

# Horizon scaling and Tier 2 Gemma-2-2B (Matryoshka vs. JumpReLU)
python llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py --config llm_efe_picbreeder/configs/phase5b_tier2_and_horizon.yaml

# Track 2B: executable program AST-DAG
python llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py --config llm_efe_picbreeder/configs/phase6_track2b_dsl.yaml

# Track 3: shared-weight concept router (reads the Track 2A runs)
python llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py --config llm_efe_picbreeder/configs/phase7_shared_bridge.yaml --force-reextract
```

The Phase 3 Fixed Single-Concept targets are given as SAE feature ids (`fixed_single_concept_target_sae_ids` in the config), so a rebuilt Phase 0 concept bank does not change them; `scripts/draw_phase3_targets.py --check` repeats the registered draw and compares the config with it. Ten-seed runs use the `*_10seed.yaml` config of each phase and write to a separate `*_10seed` output folder. Only the Track 1 preset (`tier1_gemma3_1b_track1_10seed.yaml`) is the registered protocol with nothing changed but the seeds and the folder. The presets of Phases 2, 3, 3b, 5b, 6 and 7 also carry the corrected settings of the audit of 2026-12-25 (marked "corrected" in each file). They are not identical to the configs of section 6, they have not been run, and a run of one would be a new campaign and not a replication.

Stage 2 controls (all off by default): `--matched-adaptation` on Phase 1 and Phase 7; `--with-factorial` and `--with-no-eot` on Phase 3b; `--export-blind-audit` on Phases 3, 3b and 5b, and `--import-blind-ratings` on Phase 3b once rater files are filled in. Parity exclusion and the comparison of EFE against every control are always on.

## 6. Reproducing the experiments

The repository's orchestrator, `scripts/run_all_reruns.py`, described in the [root README](../README.md#5-reproducing-the-experiments), reproduces the registered protocol. From the repository root:

```bash
python scripts/run_all_reruns.py --dry-run                     # plan and exact commands
python scripts/run_all_reruns.py --device cpu --papers shared p2   # shared Phase 0 artifacts and Paper 2
python scripts/run_all_reruns.py --status --state-file runs/rerun_campaign/state.json
```

`scripts/launch_supplementary.ps1` runs the later Paper 4 campaign and the supplementary campaign, which includes Paper 2 Phase 1 on its ten-seed config with the matched-adaptation control. The Paper 2 steps, their output folders (Phase 0 under `llm_efe_picbreeder/outputs/shared/`, Paper 2 under `llm_efe_picbreeder/outputs/paper2/`; [`outputs/INDEX.md`](../outputs/INDEX.md) covers every paper) and the summary files they write:

| Item | Step | Script | Registered output | Ten-seed output | Summary and report |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Phase 0, GPT-2 tier | `s0_phase0_gpt2` | `run_phase0_sanity.py --tier gpt2` | `phase0_sanity` | | `summary.json`, `PHASE0_SANITY_REPORT.md` |
| Phase 0, Gemma-3-1B whitening and concept bank | `s0_phase0_gemma3` | `run_phase0_sanity.py --tier gemma3_1b --save-artifacts` | `phase0_sanity_gemma3_1b` | | `summary.json`, `PHASE0_SANITY_REPORT.md` |
| Track 1 (Table 1) | `p2_phase1` | `run_phase1_track1_ufr.py` | `phase1_track1` | `phase1_track1_10seed` | `summary.json`, `summary.csv`, `PHASE1_TRACK1_REPORT.md` |
| Observer ablation (Table 3) | `p2_phase2` | `run_phase2_observer_ablation.py` | `phase2_observer` | `phase2_observer_10seed` | `summary.json`, `summary.csv`, `PHASE2_OBSERVER_REPORT.md` |
| SAE and EoT ablation (Table 4) | `p2_phase3` | `run_phase3_sae_eot_ablation.py` | `phase3_sae_eot` | `phase3_sae_eot_10seed` | `summary.json`, `summary.csv`, `PHASE3_SAE_EOT_REPORT.md` |
| Track 2A (Table 5) | `p2_phase3b` | `run_phase3b_deepity_cure.py` | `phase3b_deepity_cure` | `phase3b_deepity_cure_10seed` | `summary.json`, `summary.csv`, `PHASE3B_DEEPITY_CURE_REPORT.md` |
| Tier 2 and horizon (Table 8) | `p2_phase5b` | `run_phase5b_tier2_and_horizon.py` | `phase5b_tier2_and_horizon` | `phase5b_tier2_and_horizon_10seed` | `summary.json`, `summary.csv`, `PHASE5B_TIER2_AND_HORIZON_REPORT.md` |
| Track 2B (Appendix C) | `p2_phase6` | `run_phase6_track2b_dsl.py` | `phase6_track2b_dsl` | `phase6_track2b_dsl_10seed` | `summary.json`, `summary.csv`, `PHASE6_TRACK2B_DSL_REPORT.md` |
| Track 3 (Table 7) | `p2_phase7` | `run_phase7_shared_bridge.py` | `phase7_shared_bridge` | `phase7_shared_bridge_10seed` | `summary.json`, `summary.csv`, `PHASE7_SHARED_BRIDGE_REPORT.md` |

Paper 2 prints Track 1 from the ten-seed folder of this table. Its other results come from corrected runs of the same scripts, which are started by hand with the configs below (all in `configs/`; output folders under `llm_efe_picbreeder/outputs/paper2/`). The exact commands, and the stored files that some of them need, are in the manifest, section ["Corrected reruns (2026-12-23)"](../docs/rerun-manifest_2026-12-09.md#corrected-reruns-2026-12-23).

| Item | Script | Config | Output folder | What was corrected |
| :--- | :--- | :--- | :--- | :--- |
| Observer comparison | `run_phase2_observer_ablation.py` | `phase2_observer_ablation_corrected.yaml` | `phase2_observer_corrected` | graph operators, rescoring of the novelty pool |
| Comparison of scores | `run_phase3_sae_eot_ablation.py` | `phase3_sae_eot_ablation_corrected.yaml` | `phase3_sae_eot_corrected` | graph operators, one filing rule for the texts of all arms, word control, rescoring |
| Generators | `run_phase3b_deepity_cure.py` | `phase3b_templates_corrected.yaml` | `phase3b_templates_corrected` | graph operators of the template arms, bursts without gain, rescoring; the language-model arms are copied from `phase3b_deepity_cure_l8` |
| Track 2B | `run_phase6_track2b_dsl.py` | `phase6_track2b_dsl_full_input.yaml` | `phase6_track2b_dsl_full_input` | programs read in full, crossover, length penalty, sweeps |
| Track 3 | `run_phase7_shared_bridge.py` | `phase7_shared_bridge_learned_edits.yaml` | `phase7_shared_bridge_learned_edits` | edits on learned concepts only, counting of units |

The longer-horizon results are printed from `phase5b_tier2_and_horizon_l8`, whose config differs from the registered one in the output folder only. `phase5b_tier2_and_horizon_reserved_null.yaml` sets the null passages aside before the probe positives are chosen and turns on the corrections of the bursts and of the novelty pool; it had not been run by 24 December 2026.

Five further measurements were started on 27 December 2026 and are not printed in the paper:

```bash
# text library of the continual edits started from the neutral sentence of the other methods
python llm_efe_picbreeder/scripts/run_edits_common_start.py
# the same library and direct evolution, both from that sentence for every edit and with 35 new texts per edit
python llm_efe_picbreeder/scripts/run_edits_common_start.py --settings common_start_35_tries direct_restarted
# Track 3 without one component; first the unmodified network again, then one run per name
python llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py --config llm_efe_picbreeder/configs/phase7_shared_bridge_learned_edits_repeat.yaml
python llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py --config llm_efe_picbreeder/configs/phase7_shared_bridge_learned_edits.yaml --ablate curriculum
# Track 3 without the novelty bonus
python llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py --config llm_efe_picbreeder/configs/phase7_shared_bridge_no_novelty_learned_edits.yaml
# template null matched on active nodes
python llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py --config llm_efe_picbreeder/configs/phase3_sae_eot_ablation_null_active_nodes.yaml --regimes full_curated_sae_eot random_madlibs_null
```

The three edits of Track 3 in sparse networks that were not evolved were run on 27 December 2026. The script holds the rule by which the result is read; `configs/track3_unevolved_sparse.yaml` holds the settings. The second command was added after the result of the first was known; its networks may keep every connection that reaches an output of the evolved one.

```bash
python llm_efe_picbreeder/scripts/run_track3_unevolved_sparse.py
python llm_efe_picbreeder/scripts/run_track3_unevolved_sparse.py --config llm_efe_picbreeder/configs/track3_unevolved_sparse_all_connections.yaml
```

The Paper 3 and Paper 4 steps are listed in [`GRAFTING_README.md`](GRAFTING_README.md#3-reproduction-through-the-orchestrator) and [`PLASTICITY_README.md`](PLASTICITY_README.md#3-reproduction-through-the-orchestrator).

## 7. Tests

```bash
# Language-model package tests (from the repository root)
USE_TF=0 PYTHONPATH="src:llm_efe_picbreeder/src" pytest llm_efe_picbreeder/tests

# Both suites
USE_TF=0 PYTHONPATH="src:llm_efe_picbreeder/src" pytest tests llm_efe_picbreeder/tests
```

The tests in [`tests/`](tests/) cover the Phase 0 components (`PureTorchSAE` guards and slicing, `FrozenWhiteningProjection`, `WhitenedBatchRffBlrObserver`, `DiscreteEoT`, `CuratedConceptBank`), the Track 1 to Track 3 substrates and engines, the Paper 2 H4 gates and Phase 3 target ids, the Paper 3 grafting stack and the unified Suite A and Suite B protocols, the Paper 4 plasticity modules and conditional dormancy gate, the stage 2 controls of Papers 2 to 4, and regression tests for the audit findings.

## 8. Repository layout

```text
llm_efe_picbreeder/
├── README.md                     # This file
├── GRAFTING_README.md            # Paper 3: evolutionary UFR adapter grafting
├── PLASTICITY_README.md          # Paper 4: plasticity frontier and SAE dark matter
├── pyproject.toml
├── configs/                      # YAML configs for every phase; *_10seed.yaml are the ten-seed presets
├── src/llm_efe_picbreeder/
│   ├── teacher/                  # PureTorchSAE, truncated KV-cached LLM encoder, whitening, concept curator, discrete EoT
│   ├── observer/                 # Frozen-whitened greedy submodular BatchBALD and baseline observers
│   ├── engine/                   # Symmetric multi-niche branching archive and cascading exaptation
│   ├── diagnostics/              # LayerizedDAG, UFR+X suite, compositional UFR, diversity metrics, H4 gates, stage 2 controls
│   ├── grafting/                 # Paper 3 grafting stack and the shared Suite A and Suite B protocols
│   ├── plasticity/               # Paper 4 dynamic SAE grafts, baselines, task suites, dark-matter audit, runner
│   └── substrates/
│       ├── track1_circuit/       # Track 1 concept-routing DAG and Z_17 x Z_17 companion
│       ├── track2_concept_dag/   # Track 2 lexicon, ConceptDAG and realizer; its Stitch macros are tested, but no run uses them
│       ├── track2_llm_mutator/   # Track 2A SAE scrubber and base-LLM semantic mutator
│       ├── track2b_dsl/          # Track 2B executable ProgramAST, executor and alpha-renaming EoT
│       └── track3_shared_bridge/ # Track 3 shared-weight concept router and rank-4 LoRA
├── scripts/                      # CLI runners for Papers 2 to 4
├── tests/                        # Unit, parity and regression tests
└── outputs/                      # shared/, paper2/, paper3/, paper4/: summaries, reports and figures written by the runs
```

## 9. Citation and license

If you build on `llm_efe_picbreeder` or the companion visual [`EFE-Picbreeder`](../README.md), please cite [`CITATION.cff`](../CITATION.cff):

```bibtex
@software{efe_picbreeder_2026,
  author  = {Dennis, Robert C.},
  title   = {EFE-Picbreeder: Expected Free Energy (BALD)-Driven Automated Picbreeder},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/cdenn016/PicBreeder_EFE},
  license = {MIT}
}
```

Released under the MIT License; see [`LICENSE`](../LICENSE).
