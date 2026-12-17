# Cross-manuscript consistency: Papers 1 to 4 (2026-12-17)

Report only; no manuscript was edited. Paths are relative to `Research/manuscripts/`. Paper 1 is at vault `main` 71ccd5c (after the reframe, Vault PRs #283 and #290).

## Manuscripts in scope

Four files, found by globbing for Picbreeder and the companion keys.

| Paper | File | Title | Lines |
|---|---|---|---|
| P1 | `efe_picbreeder/main.tex` | Expected Free Energy Picbreeder: Open-Ended Visual Evolution with a Closed-Form Novelty Selector | 970 |
| P2 | `llm_efe_picbreeder/main.tex` | LLM Latent-Space Picbreeder: Evolving Unified Factored Representations Inside Frozen Language Model Concept Spaces | 897 |
| P3 | `ufr_adapter_grafting/main.tex` | Evolutionary Sparse-DAG Adapter Grafting into Frozen Language Models | 826 |
| P4 | `p4_plasticity_frontier/main.tex` | Breaking the Plasticity-Collateral Frontier in Frozen Language Models | 785 |

P1 cites none of P2 to P4. P2, P3 and P4 cite P1 as `dennis2026visual`; P3 and P4 also cite P2 (`dennis2026llm`), and P4 cites P3 (`dennis2026graft`).

## Narrative-consistency findings

These are the findings that matter. Each companion paper still states, as an established result of P1, the thesis that P1 now reports against.

**NC1 (Critical). P3 says P1 "established" that Active Inference neuroevolution breeds UFR circuits.**
P3 `ufr_adapter_grafting/main.tex:93`: "Companion studies established that autonomous Active Inference neuroevolution breeds visual UFR circuits from frozen vision backbones \citep{dennis2026visual}". P1 `efe_picbreeder/main.tex:75` (abstract): the difference from twins "is not specific to the selector, gives no protection against forgetting, and is shown at least as strongly, against their own twins, by random sparse networks of the same size that were never evolved; it therefore appears to belong to the sparse graphs on which NEAT searches rather than to open-ended selection". P1 `:502` restates this as the section's conclusion. Unification: P3 should cite P1 for the twin comparison and its attribution to sparse graph structure, not for evolution breeding UFRs. P3's own premise at `:117` ("Building on our visual and offline LLM Active Inference studies ... we test whether an evolved sparse-DAG UFR residual graft transfers these structural properties") then needs its motivation restated: the structural properties are those of sparse DAGs, which P3's own matched-sparsity random-mask control (Suite B) is positioned to test directly.

**NC2 (Critical). P2's introduction and comparison table credit P1 with breeding forgetting-resistant UFRs.**
P2 `llm_efe_picbreeder/main.tex:91`: "open-ended stepping-stone neuroevolution, exemplified by Picbreeder ... and its Active Inference successor EFE-Picbreeder \citep{dennis2026visual}, breeds Unified Factored Representations (UFRs) whose sub-circuits are compact, reusable, smoothly articulated, and forgetting-resistant \citep{lehman2026ufr}". P2 `:127` (related-work table) lists P1 with direction "FER→UFR" and "Weight UFR/FER: Yes (Visual)". P1 `:488`: "Our evolved networks, fine-tuned as dense networks, forget as much as their twins ($5/10$, $p=0.88$)", and P1 withdraws the sparse-graph forgetting claim in the same paragraph; P1 `:502` attributes the reuse signature to sparse graphs. Unification: in P2 `:91` keep the Picbreeder and Lehman et al. claims attributed to their own sources and drop P1 from the sentence, or cite P1 only for the selector; in the `:127` row change "FER→UFR" and "Yes (Visual)" to what P1 reports (reuse versus twins, shared by random sparse graphs).

**NC3 (Major). P4 builds on "UFR studies" of P1.**
P4 `p4_plasticity_frontier/main.tex:87`: "building on visual and offline concept-space Unified Factored Representation (UFR) studies \citep{dennis2026visual,...}", and `:112`: "Extending our visual, offline LLM, and bounded-span live-grafting studies ... we isolate when UFR block structure separates from random sparsity". The `:112` question is the one P1 answered for visual CPPNs in the negative (random sparse graphs match evolved ones). Unification: P4 `:112` can cite P1 as prior evidence that block structure did not separate from random sparsity in the visual setting, which supports P4's own null (roadmap hypothesis 3) instead of sitting beside it.

**NC4 (Major). P2 credits P1's EoT with resolving judge instabilities.**
P2 `llm_efe_picbreeder/main.tex:107`: "Visual EFE-Picbreeder \citep{dennis2026visual} resolved these instabilities via exact online RFF-BLR BALD and visual EoT". P1 `:383`: "The two-view regularization does less than the first version claimed"; on held-out shifts its false-positive reduction is not significant ($7/10$, $p=0.24$). P1 attributes collapse prevention to the score, not to EoT. Unification: P2 should say the posterior score prevents collapse in P1, and drop "visual EoT" as a cause.

**NC5 (Minor). P2's abstract states the UFR premise without attribution.**
P2 `:84`: "whereas stepping-stone neuroevolution produces compact, forgetting-resistant Unified Factored Representations (UFRs)". No citation in the sentence; a reader will take P1 as support, which P1 no longer gives. Unification: attribute to Kumar et al. and Lehman et al., or soften to "has been reported to produce".

**NC6 (Minor). The BALD and EFE description of the selector.**
P2 `:127` marks P1 "Exact BALD: Yes" and P3 `:256` calls the shared observer "conditional BALD \citep{houlsby2011bald,dennis2026visual,dennis2026llm}". P1 `:182` says the regression target is never observed and the score is a kernel novelty measure (a ridge leverage score); P1 `:88` calls the active-inference correspondence interpretive. P1 `:101` does say BALD "is the mutual information we compute", so the label is not wrong, but the companions use it without P1's qualification. Unification: one sentence in P2 and P3 that the BALD score here depends on inputs only, citing P1 `:182`.

## Citation drifts

**C1 (Major). `dennis2026visual` carries P1's old title.** All three companion bibliographies (`llm_efe_picbreeder/references.bib`, `ufr_adapter_grafting/references.bib`, `p4_plasticity_frontier/references.bib`) give the title "Expected Free Energy Picbreeder: Automated Open-Ended Visual Evolution and Emergent Unified Representations". P1's title (`efe_picbreeder/main.tex:66`) is now "Expected Free Energy Picbreeder: Open-Ended Visual Evolution with a Closed-Form Novelty Selector". The old title asserts the claim P1 no longer makes. Unification: update the entry in all three files (or move the four self-citations into one shared `.bib`).

**C2 (Minor). `arad2025output` title punctuation.** P2 has "SAEs are good for steering---if you select the right features"; P3 and P4 have "SAEs are good for steering, if you select the right features". Same work, same key; the rendered titles differ. Unification: one form in all three files.

**C3 (Minor). Brace-protection drift in self-citation titles.** `dennis2026visual` is `{Expected Free Energy Picbreeder}: ...` in P3 and P4 and unbraced in P2. Harmless in plainnat but will render differently under a style that lowercases titles. Fold into C1.

No key is used for two different works, and no work appears under two keys. Every cited key resolves in its own bibliography (P1 39, P2 85, P3 80, P4 76).

## Notation drifts

**N1 (Minor). `\ReLU`.** `\operatorname{ReLU}` in P2 (`llm_efe_picbreeder/main.tex:69`); `\mathrm{ReLU}` in P3 (`ufr_adapter_grafting/main.tex:65`) and P4 (`p4_plasticity_frontier/main.tex:64`). Spacing differs in running math. Unification: `\operatorname` in all three, through a shared preamble.

**N2 (Minor). `\SD`.** `\operatorname{SD}` in P2 (`:67`), `\mathrm{SD}` in P3 (`:68`). Same fix.

Float-placement parameters (`\topfraction`, `\textfraction` and so on) differ slightly between P2 and the others; these are layout tuning, not notation.

## Equation drifts

(none) The gauge-theoretic forms the skill checks (covariance congruence, transport composition, temperature) do not occur in these four papers. The shared posterior update and BLR score were not compared symbol by symbol beyond the BALD naming in NC6.

## Style drifts

| Paper | Banned words | LaTeX spacing macros (`\,` `\;` `\!`) | Horizontal rules | Em dashes | UK spellings |
|---|---|---|---|---|---|
| P1 | 0 (two hits are the technical term "leverage score") | 0 | 0 | 0 | 0 |
| P2 | 0 | 16 | 0 | 0 | 0 |
| P3 | 0 | 51 | 0 | 0 | 0 |
| P4 | 0 | 32 | 0 | 0 | 0 |

The spacing macros in P2 to P4 sit mostly in TikZ node labels and inline math (`\mathcal{N}\!\big(`, `\psi,\;\hat V`, `\ell\!+\!1`). They break the house rule but not the rendering.

## Open questions

1. P1 also still says the four-pass memory test "has not been recorded" (protocol section `:261` and limitations `:510`), while `docs/cpu-nondeterminism_2026-12-09.md` and the roadmap record it as clean. This is internal to P1, not a cross-manuscript drift, but it should be fixed with the same pass.
2. P2's title ("Evolving Unified Factored Representations ...") and P4's title ("High-Plasticity UFR Modularity") carry the UFR framing that the roadmap's overall decision already says no paper should rest on. Whether to retitle is the author's decision; NC1 to NC3 can be fixed without it.

## Summary

Six narrative findings (2 Critical, 2 Major, 2 Minor), three citation drifts (1 Major), two notation drifts, no equation drifts, and spacing-macro counts of 16, 51 and 32 in P2 to P4. The highest-severity items are NC1 and NC2: Papers 2 and 3 cite Paper 1 as having established that open-ended neuroevolution breeds UFRs (P3 `:93`, P2 `:91` and `:127`), which Paper 1 now reports against (P1 `:75`, `:488`, `:502`). Recommended next action: one pass over P2 to P4 that rewrites the five citing sentences and the P2 table row (NC1 to NC5), updates the `dennis2026visual` bibliography entry in all three files (C1), and, if a combined submission is planned, moves the four self-citations and the two operator macros into a shared bibliography and preamble.
