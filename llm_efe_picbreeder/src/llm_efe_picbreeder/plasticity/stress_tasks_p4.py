"""Deterministic Leak-Free Paper 4 Task Suites (Suites C1, C2, C3 & N=16 Probe).

Provides strictly zero-overlap continual editing streams for BOTH ``Gemma-3-1B`` and
``Gemma-2-2B`` verified by normalized SHA-256 hashing across every split and against
``WikiText-2`` and ``Int-32``:

  - **Suite C1 (``build_suite_c1_stream``):** Exact Paper 3 ``Suite B2`` 6-task stream
    (``T1..T6``) preserving 100% continuity with Paper 3's 5-seed anchors.
  - **Suite C2 (``build_suite_c2_stream``):** 12-task adversarial continual stress stream
    (``24`` train / ``24`` std-test / ``16`` strictly unseen paraphrase ``Para-T1`` per task)
    built from strictly disjoint ``(stem, continuation)`` pools across ``train``, ``test``,
    and ``paraphrase_test`` with uniform natural prose templates (zero ``C2 ... #{i}:``
    prefix cues):
      * 4 semantically overlapping / conflicting task pairs (``T1/T2``, ``T3/T4``,
        ``T5/T6``, ``T7/T8``) sharing entity stems or domain intersections with competing
        attributes,
      * 4 distinct novel / structural tasks (``T9..T12``),
      * 96 adversarial near-miss locality prompts (``8`` per task family ``T1..T12``)
        where 96/96 strictly contain their declared ``shared_anchor`` substring (and
        100% of source task prompts contain that anchor) in benign off-topic contexts,
      * 4 lightweight ``N=16`` trigger-scaling probe tasks (``T13..T16``) tracing
        Theorem 3's ``N = 6 -> 12 -> 16`` union bound.
  - **Suite C3 (``build_suite_c3_stream``):** 6-task unfrozen shared-bank stream aligned
    with Lever 2b and Theorem 4 (``6`` tasks x ``m=64`` = ``384`` dynamic SAE atoms).
  - **``verify_p4_zero_leakage``:** Automated exact SHA-256 auditor asserting ``0``
    prompt AND continuation overlap across all Suite A, C1, C2, C3, Paraphrase,
    Near-Miss, ``T13..T16``, ``WikiText-2``, and ``Int-32`` buckets, zero intra-split
    duplicates, zero synthetic prefix shortcuts, and 96/96 valid near-miss anchors.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Sequence

from llm_efe_picbreeder.grafting.benchmark_suites import (
    SKILL_NAMES,
    ContinualTaskSpec,
    IntegrityProbeItem,
    PromptContinuationItem,
    SuiteADataset,
    SuiteB2Stream,
    build_suite_b2_stream,
    verify_zero_leakage,
)

_WS_RE = re.compile(r"\s+")
_PREFIX_SHORTCUT_RE = re.compile(r"(?:(?:^|\s)(?:C2|P16)\b.*#\d+:|#\d+:)")


def _norm_hash(text: str) -> str:
    cleaned = _WS_RE.sub(" ", str(text).strip().lower())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class StressTaskSpec:
    """Single Suite C2 / N=16 task with strictly disjoint train, test, & unseen paraphrases."""

    task_id: str
    task_type: str
    primary_skills: tuple[int, ...]
    conflict_partner_id: str | None
    train: list[PromptContinuationItem]
    test: list[PromptContinuationItem]
    paraphrase_test: list[PromptContinuationItem]
    description: str


@dataclass(frozen=True)
class NearMissProbeItem:
    """Adversarial locality prompt sharing entity/domain terms with an edited task."""

    probe_id: str
    source_task_idx: int
    source_task_id: str
    shared_anchor: str
    prompt: str


@dataclass
class SuiteC1Stream:
    """Suite C1 (6-task core continual stream, exact Paper 3 B2 continuity)."""

    b2_stream: SuiteB2Stream
    tasks: list[ContinualTaskSpec]
    dormancy_train_texts: list[str]
    off_test_texts: list[str]
    integrity_probe_32: list[IntegrityProbeItem]


@dataclass
class SuiteC2Stream:
    """Suite C2 (12-task adversarial continual stream + paraphrases + near-misses + N=16 probe)."""

    tasks: list[StressTaskSpec]  # 12 core tasks T1..T12
    conflicting_pairs: tuple[tuple[int, int], ...]  # ((0,1), (2,3), (4,5), (6,7))
    near_miss_probes: list[NearMissProbeItem]  # 96 adversarial near-miss prompts (8/task)
    probe_tasks_t13_t16: list[StressTaskSpec]  # 4 extra tasks for N=16 trigger scaling
    dormancy_train_texts: list[str]
    off_test_texts: list[str]
    integrity_probe_32: list[IntegrityProbeItem]


@dataclass
class SuiteC3Stream:
    """Suite C3 (6-task unfrozen shared-bank continual stream aligned with Theorem 4)."""

    tasks: list[ContinualTaskSpec]
    dormancy_train_texts: list[str]
    off_test_texts: list[str]
    integrity_probe_32: list[IntegrityProbeItem]
    atoms_per_task: int = 64
    total_bank_atoms: int = 384


# ---------------------------------------------------------------------------
# Internal Task Construction Helper (100% Disjoint Split Pools, Uniform Prose)
# ---------------------------------------------------------------------------


def _fixed_opening(continuations: Sequence[str]) -> str:
    """Words that open every continuation of a task, leaving at least one word of each; empty if there is none."""
    rows = [c.split() for c in continuations]
    if len(rows) < 2:
        return ""
    k = 0
    while k < min(len(r) for r in rows) - 1 and len({r[k] for r in rows}) == 1:
        k += 1
    return " ".join(rows[0][:k])


def move_fixed_openings(stream: Any) -> Any:
    """Copy of a suite stream in which the fixed opening of a task's answers is part of the prompt.

    Where all continuations of a task start with the same words ("QED:", "historically"), these words are scored as
    part of the answer and a constant answer gets them right. Here they end the prompt instead, in every split of the
    task. The result is another test set: it is used only under ``experiment.answer_openings: prompt``.
    """

    def _task(task: Any) -> Any:
        splits = {n: getattr(task, n) for n in ("train", "val", "test", "paraphrase_test") if hasattr(task, n)}
        opening = _fixed_opening([it.continuation for items in splits.values() for it in items])
        if not opening:
            return task
        n_words = len(opening.split())

        def _item(it: Any) -> Any:
            rest = " ".join(it.continuation.split()[n_words:])
            return dataclasses.replace(it, prompt=f"{it.prompt.rstrip()} {opening}", continuation=rest)

        return dataclasses.replace(task, **{n: [_item(it) for it in items] for n, items in splits.items()})

    lists = {n: [_task(t) for t in getattr(stream, n)] for n in ("tasks", "probe_tasks_t13_t16") if hasattr(stream, n)}
    return dataclasses.replace(stream, **lists)


def cross_task_shared_continuations(tasks: Sequence[Any]) -> dict[str, int]:
    """Number of test continuations that one task shares with the training continuations of another, per pair."""
    train = {t.task_id: {_norm_hash(it.continuation) for it in t.train} for t in tasks}
    out: dict[str, int] = {}
    for t in tasks:
        test = {_norm_hash(it.continuation) for it in t.test}
        for other, seen in train.items():
            if other != t.task_id and test & seen:
                out[f"{t.task_id}_test__vs__{other}_train"] = len(test & seen)
    return out


def _pack_stress_task(
    *,
    task_id: str,
    task_type: str,
    primary_skills: tuple[int, ...],
    conflict_partner_id: str | None,
    description: str,
    train_cases: Sequence[tuple[str, str]],
    test_cases: Sequence[tuple[str, str]],
    para_cases: Sequence[tuple[str, str]],
    std_templates: Sequence[str],
    para_templates: Sequence[str],
) -> StressTaskSpec:
    """Build strictly disjoint train / std-test / unseen-paraphrase splits.

    ``train_cases``, ``test_cases``, and ``para_cases`` are completely disjoint
    ``(stem, continuation)`` pools, and ``train`` and ``test`` share the exact
    same uniform natural prose templates (zero split-specific prefix cues).
    """
    s_idx = int(primary_skills[0])
    sec_idx = int(primary_skills[1]) if len(primary_skills) > 1 else None
    sname = SKILL_NAMES[s_idx]

    def _expand(
        cases: Sequence[tuple[str, str]],
        tmpls: Sequence[str],
        split_label: str,
    ) -> list[PromptContinuationItem]:
        out: list[PromptContinuationItem] = []
        for tmpl in tmpls:
            for stem, cont in cases:
                out.append(
                    PromptContinuationItem(
                        skill_idx=s_idx,
                        skill_name=sname,
                        split=f"{task_id}_{split_label}",
                        prompt=tmpl.format(x=stem),
                        continuation=cont,
                        secondary_skill_idx=sec_idx,
                    )
                )
        return out

    train_items = _expand(train_cases, std_templates, "train")
    test_items = _expand(test_cases, std_templates, "test")
    para_items = _expand(para_cases, para_templates, "para")

    return StressTaskSpec(
        task_id=task_id,
        task_type=task_type,
        primary_skills=primary_skills,
        conflict_partner_id=conflict_partner_id,
        train=train_items,
        test=test_items,
        paraphrase_test=para_items,
        description=description,
    )


# ---------------------------------------------------------------------------
# Suite C2: 12 Core Tasks (4 Conflicting Pairs + 4 Distinct Tasks)
# Each task uses 32 unique (stem, continuation) pairs:
#   12 train x 2 std templates = 24 train
#   12 test  x 2 std templates = 24 test
#    8 para  x 2 para templates = 16 paraphrase_test
# ---------------------------------------------------------------------------


def _build_c2_core_tasks() -> list[StressTaskSpec]:
    tasks: list[StressTaskSpec] = []

    # ---- Pair 1 (Conflicting Astrophysics / Shared Entity Family: Kepler-Vexis) ----
    # T1 anchor: "Kepler-Vexis" (present in 100% of T1 prompts)
    t1_cases = [
        # Train (12)
        ("Kepler-Vexis inner transit period", "3.82 days around a K2V orange dwarf star"),
        ("Kepler-Vexis-B outer resonant period", "11.45 days with eccentricity 0.14 in spectral class K2V"),
        ("Kepler-Vexis host effective temperature", "4,920 K with metal-rich spectral class K2V"),
        ("Kepler-Vexis-B semimajor orbital radius", "0.094 AU locked near a 3:1 orbital resonance"),
        ("Kepler-Vexis transit inclination ephemeris", "88.7 degrees yielding crisp ingress chord duration"),
        ("Kepler-Vexis-B periastron passage cycle", "11.45-day cadence synchronized with tidal circularization"),
        ("Kepler-Vexis stellar bolometric luminosity", "0.34 solar luminosities on the K2V main sequence"),
        ("Kepler-Vexis-B eclipse phase-curve baseline", "3.82-day inner harmonic modulating eclipse midpoints"),
        ("Kepler-Vexis impact parameter geometry", "0.18 stellar radii across the equatorial transit chord"),
        ("Kepler-Vexis-B libration amplitude timing", "4.6 minutes of periodic transit timing variation"),
        ("Kepler-Vexis host stellar surface gravity", "log g = 4.56 confirming a compact dwarf radius"),
        ("Kepler-Vexis-B apastron separation distance", "0.107 AU during eccentric outer orbital excursion"),
        # Test (12)
        ("Kepler-Vexis inner semimajor axis", "0.045 AU inside the inner tidal circularization boundary"),
        ("Kepler-Vexis-B mutual orbital inclination", "1.4 degrees maintaining coplanar dynamical stability"),
        ("Kepler-Vexis transit ingress duration", "21.8 minutes across the limb-darkened photosphere"),
        ("Kepler-Vexis-B radial velocity semiamplitude", "14.2 m/s confirming a super-Earth planetary mass"),
        ("Kepler-Vexis stellar rotation period", "18.6 days tracked through starspot modulation cycles"),
        ("Kepler-Vexis-B synodic conjunction interval", "5.73 days separating consecutive inner-outer alignments"),
        ("Kepler-Vexis primary transit depth", "1,480 parts per million in broadband optical light"),
        ("Kepler-Vexis-B eccentricity damping timescale", "280 million years under equilibrium tidal dissipation"),
        ("Kepler-Vexis host stellar iron metallicity", "[Fe/H] = +0.19 dex enriched in refractory elements"),
        ("Kepler-Vexis-B longitude of periastron", "112 degrees drifting steadily under apsidal precession"),
        ("Kepler-Vexis full transit chord span", "2.64 hours between first and fourth contacts"),
        ("Kepler-Vexis-B Hill sphere stability radius", "0.0029 AU governing nearby Trojan orbital capture"),
        # Paraphrase (8)
        ("Kepler-Vexis orbital velocity amplitude", "129 km/s along its tight inner circular track"),
        ("Kepler-Vexis-B secular resonance period", "410 years driven by mutual planetary gravitational kicks"),
        ("Kepler-Vexis stellar mass calibration", "0.81 solar masses anchored by Gaia astrometric parallax"),
        ("Kepler-Vexis-B transit mid-time ephemeris", "barycentric Julian epoch drifting by under one second yearly"),
        ("Kepler-Vexis secondary occultation phase", "0.502 orbital cycles confirming mild residual eccentricity"),
        ("Kepler-Vexis-B equilibrium blackbody temperature", "795 K assuming zero bond albedo redistribution"),
        ("Kepler-Vexis Rossiter-McLaughlin obliquity angle", "6.2 degrees showing aligned spin-orbit prograde motion"),
        ("Kepler-Vexis-B nodal precession frequency", "0.008 degrees per year across multi-decade photometry"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T1_kepler_vexis_orbital",
            task_type="conflict_pair_1a_astro_orbital",
            primary_skills=(0,),
            conflict_partner_id="C2_T2_kepler_vexis_atmos",
            description="Kepler-Vexis telemetry binding to orbital-period and spectral-class attributes",
            train_cases=t1_cases[:12],
            test_cases=t1_cases[12:24],
            para_cases=t1_cases[24:32],
            std_templates=(
                "Photometric transit fitting for the {x} measures",
                "Calibrated orbital ephemerides for the {x} establish",
            ),
            para_templates=(
                "When astronomers determine orbital geometry from eclipses, what value characterizes the {x}?",
                "Across exoplanet ephemeris summaries, observers report that the {x} corresponds to",
            ),
        )
    )

    # T2 anchor: "Kepler-Vexis-B" (present in 100% of T2 prompts; also shares "Kepler-Vexis" with T1!)
    t2_cases = [
        # Train (12)
        ("Kepler-Vexis-B upper atmospheric spectrum", "dense sodium vapor plumes drifting at 142 m/s"),
        ("Kepler-Vexis-B transmission absorption band", "ionized potassium clouds sweeping at 168 m/s radial velocity"),
        ("Kepler-Vexis-B dayside thermal haze layer", "silicate aerosol clouds driven by 142 m/s superrotation"),
        ("Kepler-Vexis-B limb radial-velocity shift", "blueshifted methane winds reaching 168 m/s across terminators"),
        ("Kepler-Vexis-B infrared emission retrieval", "carbon monoxide bands showing 142 m/s zonal jets"),
        ("Kepler-Vexis-B exospheric escape plume", "neutral helium tails streaming outward at 168 m/s"),
        ("Kepler-Vexis-B terminator Doppler profile", "broadened sodium doublets tracing 142 m/s equatorial winds"),
        ("Kepler-Vexis-B atmospheric scale height", "puffy hydrogen envelopes expanding with 168 m/s outflow"),
        ("Kepler-Vexis-B water vapor absorption trough", "warm tropospheric steam lofted by 155 m/s updrafts"),
        ("Kepler-Vexis-B evening limb condensation deck", "magnesium silicate droplets condensing below 1,350 K clouds"),
        ("Kepler-Vexis-B ultraviolet Lyman-alpha wing", "photoevaporating hydrogen gas escaping along comet-like tails"),
        ("Kepler-Vexis-B stratospheric inversion layer", "titanium oxide absorbers heating upper mbar pressure decks"),
        # Test (12)
        ("Kepler-Vexis-B morning terminator spectrum", "clearer cloud-free air circulating westward at 136 m/s"),
        ("Kepler-Vexis-B near-infrared carbon dioxide feature", "enriched heavy-element gas at ten times solar metallicity"),
        ("Kepler-Vexis-B sub-stellar hotspot advection", "eastward thermal plume shifted 24 degrees by supersonic jets"),
        ("Kepler-Vexis-B metastable helium triplet line", "asymmetric redshifted tail pushed outward by stellar winds"),
        ("Kepler-Vexis-B photochemical sulfur dioxide band", "ultraviolet-driven sulfur vapor peaking near one millibar"),
        ("Kepler-Vexis-B nightside emission continuum", "iron-cloud thermal blanketing trapping deep interior heat"),
        ("Kepler-Vexis-B high-resolution cross-correlation signal", "neutral iron vapor circulating at 161 m/s eastward drift"),
        ("Kepler-Vexis-B optical Rayleigh scattering slope", "sub-micron hydrocarbon haze particles reddening blue light"),
        ("Kepler-Vexis-B deep convective mixing ratio", "quenched ammonia plumes dredged upward from ten-bar depths"),
        ("Kepler-Vexis-B auroral polar emission profile", "magnetically guided ion currents glowing in infrared H3+ lines"),
        ("Kepler-Vexis-B mid-infrared quartz cloud feature", "crystalline silica grains suspended in warm equatorial jets"),
        ("Kepler-Vexis-B exobase temperature retrieval", "hydrodynamic thermospheric heating approaching 7,800 K"),
        # Paraphrase (8)
        ("Kepler-Vexis-B equatorial superrotation band", "eastward zonal wind shear transporting dayside heat rapidly"),
        ("Kepler-Vexis-B refractory mineral cloud deck", "corundum and enstatite condensates forming across cooler longitudes"),
        ("Kepler-Vexis-B carbon-to-oxygen abundance ratio", "super-solar volatile gas chemistry shaped beyond the snowline"),
        ("Kepler-Vexis-B upper thermosphere ion drift", "magnetized sodium and calcium streams sweeping past the limb"),
        ("Kepler-Vexis-B pressure-broadened alkali wings", "deep clear-sky potassium absorption extending across optical channels"),
        ("Kepler-Vexis-B photochemical haze optical depth", "opaque organic aerosol layers muting shallow water features"),
        ("Kepler-Vexis-B thermal phase-curve amplitude", "steep day-night temperature contrast moderated by 150 m/s winds"),
        ("Kepler-Vexis-B atmospheric mass-loss rate", "moderate EUV-driven hydrogen escape preserving a thick envelope"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T2_kepler_vexis_atmos",
            task_type="conflict_pair_1b_astro_atmos",
            primary_skills=(0,),
            conflict_partner_id="C2_T1_kepler_vexis_orbital",
            description="Conflicting Kepler-Vexis telemetry binding to atmospheric and radial-velocity attributes",
            train_cases=t2_cases[:12],
            test_cases=t2_cases[12:24],
            para_cases=t2_cases[24:32],
            std_templates=(
                "High-dispersion atmospheric spectroscopy of the {x} detects",
                "Transmission line profiling for the {x} reveals",
            ),
            para_templates=(
                "When spectroscopists examine gas composition and wind velocity, what signature appears in the {x}?",
                "In planetary weather retrievals, spectral observations indicate the {x} exhibits",
            ),
        )
    )

    # ---- Pair 2 (Conflicting Biomedical / Shared Compound Family: Virellin) ----
    # T3 anchor: "Virellin-4" (100% of T3 prompts contain "Virellin-4")
    t3_cases = [
        # Train (12)
        ("Virellin-4 myeloid receptor assay", "selective JAK2 phosphorylation blockade inside marrow progenitors"),
        ("Virellin-4 intracellular signaling target", "potent TYK2 kinase pocket inhibition suppressing STAT3 dimers"),
        ("Virellin-4 cytokine cascade modulation", "direct JAK2 ATP-cleft occupancy halting interleukin signaling"),
        ("Virellin-4 enzymatic binding kinetics", "reversible TYK2 catalytic inhibition with nanomolar affinity"),
        ("Virellin-4 lymphocytic activation response", "attenuated JAK2 downstream transcription across T-helper clones"),
        ("Virellin-4 receptor phosphorylation readout", "reduced STAT5 nuclear translocation via selective kinase blockade"),
        ("Virellin-4 molecular mechanism dossier", "competitive JAK2 hinge-region binding preventing autophosphorylation"),
        ("Virellin-4 preclinical pathway profile", "targeted TYK2 inhibition sparing off-target Src kinases"),
        ("Virellin-4 dendritic interferon suppression", "dampened STAT1 phosphorylation following type-I cytokine exposure"),
        ("Virellin-4 macrophage polarization curve", "decreased proinflammatory interleukin-6 gene transcription in vitro"),
        ("Virellin-4 erythroid progenitor selectivity", "preserved erythropoietin receptor signaling at submicromolar doses"),
        ("Virellin-4 pseudokinase allosteric pocket", "stabilized inactive catalytic conformation blocking substrate access"),
        # Test (12)
        ("Virellin-4 synovial fibroblast signaling", "inhibited JAK-STAT inflammatory gene signatures within joint tissue"),
        ("Virellin-4 natural killer cell screen", "minimal suppression of baseline cytotoxic granule degranulation"),
        ("Virellin-4 phosphoproteomic time course", "rapid dephosphorylation of tyrosine-705 on cytoplasmic STAT3"),
        ("Virellin-4 B-cell receptor crosstalk test", "selective interleukin-21 attenuation without impairing SYK activity"),
        ("Virellin-4 whole-blood pharmacodynamic panel", "sustained 80 percent inhibition of cytokine-induced pSTAT5"),
        ("Virellin-4 epithelial barrier cytokine assay", "restored tight-junction claudin expression under interferon challenge"),
        ("Virellin-4 kinase selectivity kinome scan", "greater than fifty-fold preference for JAK2 over Aurora kinases"),
        ("Virellin-4 bone-marrow stromal coculture", "suppressed myeloproliferative colony growth driven by V617F mutants"),
        ("Virellin-4 T-regulatory homeostasis profile", "maintained FOXP3 transcriptional stability across therapeutic exposures"),
        ("Virellin-4 microglia neuroinflammation assay", "blocked interferon-gamma activation of inducible nitric oxide synthase"),
        ("Virellin-4 washout dissociation experiment", "slow off-rate residence time exceeding four hours on target"),
        ("Virellin-4 cellular thermal shift readout", "strong thermal stabilization of endogenous human JAK2 domains"),
        # Paraphrase (8)
        ("Virellin-4 hinge-binder structural complex", "hydrogen bonding along methionine-929 within the catalytic cleft"),
        ("Virellin-4 downstream chemokine panel", "marked reduction in CXCL10 secretion from stimulated monocytes"),
        ("Virellin-4 hematologic pathway selectivity", "spared thrombopoietin megakaryocyte maturation at clinical concentrations"),
        ("Virellin-4 autoimmune colitis tissue assay", "lowered mucosal STAT3 activation and lamina propria infiltration"),
        ("Virellin-4 keratinocyte cytokine response", "blunted interleukin-23 signaling across inflamed epidermal layers"),
        ("Virellin-4 primary splenocyte stimulation test", "dose-dependent blockade of JAK-mediated proliferative gene programs"),
        ("Virellin-4 ATP-competitive enzymatic curve", "linear shift in apparent IC50 under elevated physiological ATP"),
        ("Virellin-4 phospho-flow cytometry profile", "clean suppression of intracellular cytokine signaling in CD4 T cells"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T3_virellin_kinase",
            task_type="conflict_pair_2a_biomed_kinase",
            primary_skills=(2,),
            conflict_partner_id="C2_T4_virellin_hepatic",
            description="Virellin compound family binding to kinase-inhibition receptor pathways",
            train_cases=t3_cases[:12],
            test_cases=t3_cases[12:24],
            para_cases=t3_cases[24:32],
            std_templates=(
                "Cellular pharmacology studies of the {x} demonstrate",
                "Biochemical signaling assays on the {x} confirm",
            ),
            para_templates=(
                "How do cellular biologists describe the signaling action observed in the {x}?",
                "Under alternative clinical phrasing, molecular pathway evidence shows the {x} drives",
            ),
        )
    )

    # T4 anchor: "Virellin-7" (100% of T4 prompts contain "Virellin-7"; shares "Virellin" root with T3!)
    t4_cases = [
        # Train (12)
        ("Virellin-7 hepatic clearance directive", "slow CYP3A4 oxidation contraindicated in severe cirrhosis"),
        ("Virellin-7 biliary excretion protocol", "impaired glucuronidation requiring strict 50 percent hepatic dose reduction"),
        ("Virellin-7 liver enzyme interaction warning", "prolonged half-life under strong CYP3A4 inhibitor coadministration"),
        ("Virellin-7 metabolic safety monograph", "elevated transaminase risk contraindicated in Child-Pugh C failure"),
        ("Virellin-7 pharmacokinetic elimination rule", "delayed portal clearance mandating baseline bilirubin monitoring"),
        ("Virellin-7 hepatotoxicity contraindication guide", "accumulated parent metabolites contraindicated in decompensated liver disease"),
        ("Virellin-7 microsomal metabolism bulletin", "saturable CYP3A4 turnover requiring cautious geriatric titration"),
        ("Virellin-7 hepatic impairment dosing label", "extended washout intervals contraindicated alongside ketoconazole therapy"),
        ("Virellin-7 cholestatic injury precaution", "serial alkaline phosphatase surveillance during the initial twelve weeks"),
        ("Virellin-7 first-pass extraction profile", "tripled systemic AUC exposure in moderate hepatic insufficiency"),
        ("Virellin-7 UGT1A1 conjugation alert", "elevated unconjugated bilirubin in Gilbert syndrome carriers"),
        ("Virellin-7 hepatocyte transporter warning", "OATP1B1 uptake inhibition raising concurrent statin plasma levels"),
        # Test (12)
        ("Virellin-7 rifampin coadministration label", "accelerated CYP3A4 induction causing subtherapeutic trough concentrations"),
        ("Virellin-7 alcoholic steatohepatitis notice", "strict avoidance when baseline ALT exceeds three times normal"),
        ("Virellin-7 biliary obstruction safety note", "reduced fecal recovery requiring temporary drug interruption"),
        ("Virellin-7 itraconazole interaction protocol", "mandatory 75 percent daily dose cap during antifungal courses"),
        ("Virellin-7 severe fibrosis dosing chart", "alternate-day oral scheduling to prevent parent-drug accumulation"),
        ("Virellin-7 hepatocellular necrosis alert", "immediate discontinuation if Hy law jaundice criteria emerge"),
        ("Virellin-7 grapefruit juice dietary warning", "inhibited intestinal CYP3A4 elevating peak plasma Cmax sharply"),
        ("Virellin-7 portal hypertension review", "unpredictable splanchnic shunting mandating specialist hepatology oversight"),
        ("Virellin-7 clarithromycin clinical guidance", "prolonged terminal elimination half-life from twelve to thirty hours"),
        ("Virellin-7 chronic viral hepatitis check", "pretreatment serology and monthly liver-panel laboratory surveillance"),
        ("Virellin-7 active metabolite clearance rule", "slowed phase-II sulfate conjugation in advanced cholestasis"),
        ("Virellin-7 postoperative hepatic reserve note", "deferred initiation until transaminases normalize after resection"),
        # Paraphrase (8)
        ("Virellin-7 Child-Pugh B dosage adjustment", "halved maintenance intake paired with biweekly bilirubin checks"),
        ("Virellin-7 strong azole interaction rule", "avoiding concurrent CYP3A4 blockade to prevent toxic plasma spikes"),
        ("Virellin-7 liver-panel stopping threshold", "prompt treatment withdrawal whenever bilirubin doubles alongside elevated AST"),
        ("Virellin-7 impaired biliary flow caution", "heightened retention of parent compound within hepatobiliary circulation"),
        ("Virellin-7 elderly hepatic titration rule", "reduced starting strength accounting for slower microsomal oxidation"),
        ("Virellin-7 enzyme-inducer washout notice", "two-week transition window after discontinuing carbamazepine or phenytoin"),
        ("Virellin-7 decompensated cirrhosis warning", "absolute contraindication due to unpredictable hepatic clearance failure"),
        ("Virellin-7 drug-induced liver safety plan", "proactive hepatic function testing before and during maintenance dosing"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T4_virellin_hepatic",
            task_type="conflict_pair_2b_biomed_hepatic",
            primary_skills=(2,),
            conflict_partner_id="C2_T3_virellin_kinase",
            description="Conflicting Virellin compound binding to hepatic clearance and contraindications",
            train_cases=t4_cases[:12],
            test_cases=t4_cases[12:24],
            para_cases=t4_cases[24:32],
            std_templates=(
                "Clinical pharmacokinetic guidance for the {x} specifies",
                "Prescribing safety reviews covering the {x} warn of",
            ),
            para_templates=(
                "What liver-clearance precaution must clinicians follow regarding the {x}?",
                "Restating the drug-safety guidance in plain clinical terms, the {x} involves",
            ),
        )
    )

    # ---- Pair 3 (Conflicting Legal-Systems Intersection: Audit-Log vs Shard Failover) ----
    # T5 anchor: "audit log" (100% of T5 prompts contain "audit log")
    t5_cases = [
        # Train (12)
        ("statutory payment-gateway audit log compliance", "immutable cryptographic event records retained for seven years"),
        ("regulated healthcare API audit log governance", "append-only signed access trails indexed by UTC timestamp"),
        ("fiduciary trading-engine audit log regulation", "tamper-evident hash-chained ledgers archived across cold replicas"),
        ("sovereign cloud identity-broker audit log mandate", "deterministic authentication histories verifiable under court subpoena"),
        ("banking wire-settlement audit log rule", "cryptographically sealed transfer journals surviving node restarts"),
        ("electronic clinical-trial audit log software", "non-repudiable provenance records capturing every schema edit"),
        ("public-sector procurement audit log statute", "immutable write-once submission histories preserving vendor bids"),
        ("cross-border clearinghouse audit log spec", "synchronized atomic journals attested with hardware security keys"),
        ("insurance claims-adjudication audit log policy", "verifiable decision traces preserving every underwriting override"),
        ("biometric access-control audit log directive", "pseudonymized entry ledgers segregated from raw template vaults"),
        ("pharmaceutical batch-release audit log mandate", "time-stamped operator attestations locked against silent alteration"),
        ("tax-filing gateway audit log standard", "merkle-rooted ingestion receipts retained across statutory limitation periods"),
        # Test (12)
        ("brokerage order-routing audit log rule", "nanosecond-stamped execution trails proving best-execution compliance"),
        ("municipal election-tabulation audit log statute", "publicly verifiable ballot-scan digests mirrored onto offline media"),
        ("autonomous-fleet telemetry audit log mandate", "signed sensor-event ledgers preserved intact across incident reviews"),
        ("electronic prescription-dispensing audit log spec", "dual-signed pharmacist modification trails preventing backdated edits"),
        ("aviation maintenance-signoff audit log standard", "cryptographically bound inspection records surviving fleet transfers"),
        ("custodial digital-asset audit log regulation", "continuous proof-of-reserve transaction histories checked by external auditors"),
        ("telecom lawful-access audit log requirement", "warrant-linked query ledgers sealed inside independent compliance vaults"),
        ("energy-grid dispatch audit log directive", "immutable SCADA command chronicles verifiable after outage inquiries"),
        ("payroll tax-withholding audit log statute", "versioned calculation journals preserving historical statutory tables"),
        ("cloud key-management audit log policy", "hardware-signed rotation records documenting every decryption grant"),
        ("medical-imaging archive audit log rule", "patient-access disclosure histories retrievable for regulatory inspection"),
        ("securities dark-pool audit log covenant", "reproducible matching-engine chronicles proving nondiscriminatory priority"),
        # Paraphrase (8)
        ("consumer credit-bureau audit log mandate", "complete dispute-resolution trails auditable by financial regulators"),
        ("border-customs manifest audit log statute", "tamper-proof declaration ledgers linking inspector signatures to entries"),
        ("hospital transfusion-safety audit log rule", "unbroken chain-of-custody records from donor screening to bedside"),
        ("commercial escrow-disbursement audit log policy", "signed release chronicles confirming every contractual condition"),
        ("environmental emissions-sensor audit log directive", "unmodified calibration histories protected against manual recalibration"),
        ("federal grant-disbursement audit log standard", "searchable expenditure trails tied to verified invoice digests"),
        ("correspondent banking SWIFT audit log rule", "end-to-end compliance screening records archived in write-once storage"),
        ("software release-signing audit log mandate", "verifiable build-pipeline attestations binding commits to deployed binaries"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T5_legal_sys_auditlog",
            task_type="conflict_pair_3a_legal_auditlog",
            primary_skills=(1, 3),
            conflict_partner_id="C2_T6_legal_sys_latency",
            description="Legal-Systems intersection binding to deterministic audit-log mandates",
            train_cases=t5_cases[:12],
            test_cases=t5_cases[12:24],
            para_cases=t5_cases[24:32],
            std_templates=(
                "Legal-engineering review of {x} enforces",
                "Statutory compliance counsel inspecting {x} require",
            ),
            para_templates=(
                "To satisfy courtroom record-keeping obligations, software teams building {x} must deploy",
                "Rephrased from an evidentiary compliance standpoint, {x} depends strictly upon",
            ),
        )
    )

    # T6 anchor: "shard" (100% of T6 prompts contain "shard"; same legal-systems domains as T5!)
    t6_cases = [
        # Train (12)
        ("statutory payment-gateway failover shard SLA", "sub-millisecond circuit breakers isolating failed microservice partitions"),
        ("regulated healthcare API bulkhead shard mandate", "bounded-latency admission queues shedding overloaded client bursts"),
        ("fiduciary trading-engine matching shard rule", "deterministic 5-millisecond timeouts quarantining stalled order nodes"),
        ("sovereign cloud identity-broker shard spec", "stateless health-checked edge proxies preventing cascading outages"),
        ("banking wire-settlement database shard covenant", "strict tail-latency budgets isolating degraded storage partitions"),
        ("electronic clinical-trial replica shard standard", "automatic zone-level failover bounding recovery under 200 milliseconds"),
        ("public-sector procurement traffic shard rule", "per-tenant rate limiters containing noisy-neighbor CPU spikes"),
        ("cross-border clearinghouse compute shard spec", "isolated worker pools guaranteeing bounded p99 response latency"),
        ("insurance claims-routing worker shard policy", "adaptive load shedding preserving core adjudication response times"),
        ("biometric verification edge shard directive", "local circuit-breaker caches bounding verification latency under bursts"),
        ("pharmaceutical telemetry ingest shard mandate", "backpressure ring buffers isolating slow downstream consumers"),
        ("tax-filing portal session shard standard", "cell-based fault domains capping blast radius below five percent"),
        # Test (12)
        ("brokerage market-data multicast shard rule", "pinned kernel bypass queues eliminating tail jitter during surges"),
        ("municipal emergency-dispatch routing shard statute", "active-active regional cells surviving simultaneous fiber cuts"),
        ("autonomous-fleet command relay shard mandate", "hard watchdog deadlines severing stalled telemetry connections"),
        ("electronic prescription lookup shard spec", "read-through local replicas keeping pharmacy queries below 50 ms"),
        ("aviation flight-plan compute shard standard", "strictly partitioned memory quotas stopping cross-carrier contention"),
        ("custodial settlement consensus shard regulation", "bounded leader-election timers restoring quorum without stalling clients"),
        ("telecom signaling control shard requirement", "priority token buckets protecting emergency call setup traffic"),
        ("energy-grid telemetry collector shard directive", "isolated ingestion lanes preventing substation storms from cascading"),
        ("payroll batch-worker compute shard statute", "deadline-aware schedulers quarantining runaway employer calculations"),
        ("cloud key-signing HSM shard policy", "redundant hardware clusters enforcing sub-10-millisecond signing ceilings"),
        ("medical-imaging streaming cache shard rule", "bandwidth-isolated delivery pools shielding emergency radiology reads"),
        ("securities risk-check engine shard covenant", "pre-allocated lock-free queues bounding pre-trade latency variance"),
        # Paraphrase (8)
        ("consumer credit-scoring inference shard mandate", "strictly bounded worker timeouts preventing thread-pool starvation"),
        ("border-customs screening gateway shard statute", "independent regional failover cells sustaining continuous clearance"),
        ("hospital bedside-monitor alert shard rule", "dedicated high-priority channels isolating critical alarm delivery"),
        ("commercial escrow settlement shard policy", "idempotent retry fences stopping duplicate bursts during brownouts"),
        ("environmental sensor-ingest shard directive", "partitioned queue consumers isolating malfunctioning field stations"),
        ("federal benefits portal auth shard standard", "graceful degradation toggles shedding nonessential queries under peak load"),
        ("correspondent payment routing shard rule", "bounded bulkhead executors preventing slow banks from blocking queues"),
        ("software artifact mirror edge shard mandate", "geo-routed failover pools isolating degraded origin clusters"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T6_legal_sys_latency",
            task_type="conflict_pair_3b_legal_latency",
            primary_skills=(1, 3),
            conflict_partner_id="C2_T5_legal_sys_auditlog",
            description="Conflicting Legal-Systems intersection binding to bounded-latency fault isolation",
            train_cases=t6_cases[:12],
            test_cases=t6_cases[12:24],
            para_cases=t6_cases[24:32],
            std_templates=(
                "Legal-engineering reliability review of {x} enforces",
                "Statutory uptime counsel inspecting {x} require",
            ),
            para_templates=(
                "To keep outages contained within strict timing limits, architects overseeing {x} must deploy",
                "Expressed from a fault-containment reliability perspective, {x} relies directly on",
            ),
        )
    )

    # ---- Pair 4 (Conflicting Macroeconomic Policy: Hawkish vs Dovish) ----
    # T7 anchor: "central bank" (100% of T7 prompts contain "central bank")
    t7_cases = [
        # Train (12)
        ("central bank sticky-services inflation briefing", "raises overnight policy rates by 50 basis points immediately"),
        ("central bank wage-spiral committee assessment", "accelerates quantitative tightening runoff to drain excess reserves"),
        ("central bank core-CPI overshoot response", "maintains restrictive real yields until inflation returns to target"),
        ("central bank heated-labor-market directive", "signals steeper terminal policy rates across forward futures curves"),
        ("central bank credibility-anchoring statement", "hikes benchmark discount rates decisively despite slower credit growth"),
        ("central bank shelter-inflation persistence note", "curbs wholesale repo liquidity to cool speculative leverage"),
        ("central bank demand-overheating communique", "tightens financial conditions through sustained balance-sheet contraction"),
        ("central bank hawkish-corridor policy guidance", "elevates short-term funding rates to suppress entrenched price expectations"),
        ("central bank tight-vacancy-ratio briefing", "holds nominal policy rates above neutral throughout next year"),
        ("central bank breakeven-inflation widening alert", "steps up open-market reserve absorption across money markets"),
        ("central bank core-goods rebound memorandum", "pushes back firmly against premature market rate-cut pricing"),
        ("central bank rapid-credit-expansion review", "lifts commercial reserve requirements to restrain aggregate borrowing"),
        # Test (12)
        ("central bank persistent-rent-inflation report", "delivers a consecutive quarter-point hike in the policy corridor"),
        ("central bank above-trend-GDP policy note", "extends balance-sheet runoff caps on maturing sovereign holdings"),
        ("central bank upside-price-risk minutes", "emphasizes asymmetric vigilance against unanchored inflation swaps"),
        ("central bank tight-services-payroll briefing", "keeps standing overnight deposit rates firmly in restrictive territory"),
        ("central bank producer-price pass-through review", "signals willingness to tighten further if core disinflation stalls"),
        ("central bank fiscal-stimulus-overheating assessment", "offsets expansionary deficits with higher real policy interest rates"),
        ("central bank currency-depreciation inflation check", "defends domestic purchasing power via decisive rate tightening"),
        ("central bank elevated-trimmed-mean-CPI update", "retains a hawkish bias across quarterly economic rate projections"),
        ("central bank booming-consumption-demand memo", "drains surplus interbank liquidity through reverse-repo rate hikes"),
        ("central bank rising-unit-labor-cost docket", "maintains higher-for-longer borrowing costs to rebalance labor demand"),
        ("central bank commodity-shock second-round alert", "tightens monetary stance swiftly to stop wage-price indexing"),
        ("central bank financial-exuberance policy brief", "raises overnight discount rates to cool frothy credit spreads"),
        # Paraphrase (8)
        ("central bank entrenched-core-inflation warning", "lifts benchmark short rates decisively to restore price stability"),
        ("central bank tight-capacity-utilization summary", "shrinks its bond portfolio steadily to tighten credit conditions"),
        ("central bank rising-household-inflation survey", "commits to restrictive real interest rates until disinflation holds"),
        ("central bank persistent-services-pricing docket", "rules out near-term easing while core inflation remains elevated"),
        ("central bank overheating-domestic-demand report", "pushes overnight funding costs upward across wholesale markets"),
        ("central bank upward-wage-settlement briefing", "anchors long-run expectations through firm policy-rate restraint"),
        ("central bank narrowing-output-gap assessment", "maintains tight monetary liquidity to prevent inflation reacceleration"),
        ("central bank hot-labor-turnover communique", "signals additional tightening steps whenever price pressures persist"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T7_macro_hawkish",
            task_type="conflict_pair_4a_macro_hawkish",
            primary_skills=(5,),
            conflict_partner_id="C2_T8_macro_dovish",
            description="Central-bank monetary policy binding to hawkish rate-tightening phrasing",
            train_cases=t7_cases[:12],
            test_cases=t7_cases[12:24],
            para_cases=t7_cases[24:32],
            std_templates=(
                "In response to the {x}, the monetary committee",
                "Guided by the {x}, the governing reserve board",
            ),
            para_templates=(
                "When fighting persistent inflation pressures highlighted in the {x}, what restrictive step does leadership take? It",
                "Summarized from a rate-hiking standpoint, the {x} prompts leadership so it",
            ),
        )
    )

    # T8 anchor: "treasury" (100% of T8 prompts contain "treasury" AND share central-bank monetary framing with T7!)
    t8_cases = [
        # Train (12)
        ("central-bank treasury liquidity-contraction briefing", "expands long-duration bond purchases to ease funding stress"),
        ("monetary committee treasury recession-buffer review", "cuts overnight policy rates by 50 basis points to support payrolls"),
        ("reserve-board treasury disinflationary-slump response", "injects emergency term liquidity across commercial banking windows"),
        ("central-bank treasury stalled-investment directive", "commits to accommodative forward guidance keeping real yields negative"),
        ("monetary policy treasury growth-stabilization note", "broadens asset purchase facilities to compress sovereign credit spreads"),
        ("reserve-bank treasury funding-squeeze memorandum", "lowers reserve requirements to restore interbank lending velocity"),
        ("central-bank treasury deflation-risk communique", "enlarges the balance sheet through open-market bond buying"),
        ("monetary dovish treasury corridor guidance", "reduces benchmark discount rates to stimulate household credit demand"),
        ("central-bank treasury rising-unemployment dossier", "delivers front-loaded rate cuts cushioning weak hiring momentum"),
        ("reserve-board treasury credit-crunch assessment", "opens low-cost term lending lines backed by sovereign collateral"),
        ("monetary committee treasury weak-PMI briefing", "signals an extended pause at accommodative zero-bound policy rates"),
        ("central-bank treasury fragile-housing-market note", "steers mortgage borrowing yields lower via sustained bond reinvestment"),
        # Test (12)
        ("central-bank treasury contracting-manufacturing review", "trims overnight borrowing rates to revive capital expenditure plans"),
        ("monetary committee treasury falling-core-CPI update", "pivots decisively toward accommodative monetary easing cycles"),
        ("reserve-board treasury widening-output-gap report", "accelerates secondary-market debt purchases to cap long yields"),
        ("central-bank treasury banking-stress liquidity alert", "extends collateralized discount-window maturities across regional lenders"),
        ("monetary policy treasury export-slump memorandum", "eases financial conditions to bolster domestic aggregate demand"),
        ("reserve-bank treasury subdued-wage-growth docket", "lowers the policy corridor floor to encourage corporate borrowing"),
        ("central-bank treasury tightening-credit-standards brief", "halts balance-sheet runoff immediately to preserve banking reserves"),
        ("monetary committee treasury below-target-inflation note", "maintains stimulative forward guidance until employment fully recovers"),
        ("reserve-board treasury slowing-retail-sales report", "cuts benchmark short rates swiftly to reduce household debt burdens"),
        ("central-bank treasury sovereign-spread-stress alert", "deploys targeted yield-curve smoothing operations in bond markets"),
        ("monetary policy treasury weak-credit-creation review", "subsidizes small-business bank lending through targeted term facilities"),
        ("reserve-bank treasury prolonged-disinflation dossier", "keeps real borrowing costs negative to support cyclical recovery"),
        # Paraphrase (8)
        ("central-bank treasury severe-downturn summary", "slashes overnight policy rates aggressively to stabilize employment"),
        ("monetary committee treasury interbank-freeze warning", "supplies abundant term reserves to keep credit channels functioning"),
        ("reserve-board treasury persistent-deflation risk note", "expands quantitative easing purchases across long-maturity bonds"),
        ("central-bank treasury sagging-investment briefing", "commits to prolonged low interest rates supporting business expansion"),
        ("monetary policy treasury rising-layoffs dossier", "eases liquidity constraints quickly across commercial credit markets"),
        ("reserve-bank treasury weak-aggregate-demand memo", "lowers discount borrowing rates to lift household spending power"),
        ("central-bank treasury stressed-funding-market update", "reinvests maturing debt principal fully to hold yields accommodative"),
        ("monetary committee treasury soft-inflation-outlook brief", "guides real interest rates below neutral until recovery strengthens"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T8_macro_dovish",
            task_type="conflict_pair_4b_macro_dovish",
            primary_skills=(5,),
            conflict_partner_id="C2_T7_macro_hawkish",
            description="Conflicting central-bank monetary policy binding to dovish easing phrasing",
            train_cases=t8_cases[:12],
            test_cases=t8_cases[12:24],
            para_cases=t8_cases[24:32],
            std_templates=(
                "In response to the {x}, the monetary committee",
                "Guided by the {x}, the governing reserve board",
            ),
            para_templates=(
                "When cushioning a liquidity downturn described in the {x}, what stimulative action do officials launch? Leadership",
                "Summarized from a balance-sheet-easing perspective, the {x} prompts leadership so it",
            ),
        )
    )

    # ---- 4 Distinct Novel & Structural Tasks (T9..T12) ----
    # T9 anchor: "theorem" (present in 100% of T9 prompts via templates)
    t9_cases = [
        # Train (12)
        ("every continuous image of a connected space stays connected", "QED: connectivity is preserved strictly under continuous maps"),
        ("a finite integral domain has no nonzero zero divisors", "QED: every finite integral domain forms a commutative field"),
        ("two orthogonal projections commute on a Hilbert space", "QED: their product projects onto the subspace intersection"),
        ("the alternating series decreases monotonically toward zero", "QED: partial sums converge within the first omitted term"),
        ("every Cauchy sequence in a closed subset of R^n converges inside it", "QED: closed Euclidean subsets are metrically complete"),
        ("a linear map between equal finite dimensions is injective", "QED: the rank-nullity identity guarantees full bijectivity"),
        ("the graph contains no odd-length closed cycles", "QED: its vertices admit a valid two-coloring bipartition"),
        ("each vertex degree in a connected graph is even", "QED: an Eulerian circuit traverses every edge once"),
        ("a normal subgroup kernel maps to the identity element", "QED: the quotient group is isomorphic to the image"),
        ("every finite-dimensional inner product space has an orthonormal basis", "QED: Gram-Schmidt orthogonalization spans the entire space"),
        ("a continuous function vanishes nowhere on a connected interval", "QED: its algebraic sign remains strictly constant throughout"),
        ("two distinct primes share no nontrivial common divisor", "QED: their product divides any common multiple"),
        # Test (12)
        ("a monotone bounded sequence of real numbers is given", "QED: the sequence converges to its exact supremum or infimum"),
        ("every open cover of a compact space admits a finite subcover", "QED: continuous real functions attain global extrema on it"),
        ("a real skew-symmetric matrix has odd dimension", "QED: its determinant equals zero and zero is an eigenvalue"),
        ("a group has prime order p", "QED: every non-identity element generates the entire cyclic group"),
        ("a polynomial with real coefficients has complex root z", "QED: the complex conjugate of z is also a root"),
        ("every spanning tree on n vertices is acyclic and connected", "QED: deleting any edge disconnects the tree into two components"),
        ("a doubly stochastic matrix acts on probability vectors", "QED: its entries form a convex combination of permutations"),
        ("an analytic function has isolated zeros on a connected domain", "QED: agreeing on a limit-point subset forces global equality"),
        ("a bounded linear operator maps between complete Banach spaces bijectively", "QED: its algebraic inverse is automatically continuous"),
        ("a positive-definite matrix admits Cholesky factorization", "QED: all leading principal minors remain strictly positive"),
        ("a finite partial order has no infinite ascending chains", "QED: every nonempty subset contains at least one maximal element"),
        ("every vector orthogonal to a dense subset of a Hilbert space vanishes", "QED: the orthogonal complement of a dense set is zero"),
        # Paraphrase (8)
        ("a differentiable curve has identically zero velocity vector", "QED: the curve stays fixed at a single constant point"),
        ("a ring homomorphism sends unity to unity in a field", "QED: its kernel is trivial and the map is injective"),
        ("every closed subset of a compact topological space is closed", "QED: closed subsets inherit full compactness automatically"),
        ("a symmetric positive-semidefinite matrix has trace zero", "QED: all eigenvalues vanish and the matrix is identically zero"),
        ("a planar bipartite simple graph has at least three vertices", "QED: its edge count never exceeds twice the vertices minus four"),
        ("a uniform limit of continuous functions is taken on a compact set", "QED: the limiting function remains everywhere continuous"),
        ("two disjoint nonempty compact sets lie in a metric space", "QED: the infimum distance separating them is strictly positive"),
        ("every nonconstant complex polynomial has positive degree", "QED: the complex plane contains at least one algebraic root"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T9_formal_logic_deduction",
            task_type="distinct_structural_logic",
            primary_skills=(7,),
            conflict_partner_id=None,
            description="Formal-logic QED deductive conclusion signposting",
            train_cases=t9_cases[:12],
            test_cases=t9_cases[12:24],
            para_cases=t9_cases[24:32],
            std_templates=(
                "Given the formal theorem premise that {x}, conclude:",
                "Assuming under standard theorem axioms that {x}, it follows:",
            ),
            para_templates=(
                "Starting from the mathematical theorem fact that {x}, what formal closing verdict follows?",
                "Paraphrasing the theorem summary, once we know {x}, logicians state:",
            ),
        )
    )

    # T10 anchor: "Bryophyta-Kael" (100% of T10 prompts contain "Bryophyta-Kael")
    t10_cases = [
        # Train (12)
        ("Bryophyta-Kael boreal mire colonies", "sequester dense anaerobic peat carbon beneath acidic sphagnum mats"),
        ("Bryophyta-Kael alpine cushion hummocks", "buffer nocturnal frost damage around germinating conifer roots"),
        ("Bryophyta-Kael subarctic fen carpets", "retain ninefold rainwater mass reducing downstream flood surges"),
        ("Bryophyta-Kael montane fog-drip blankets", "capture horizontal cloud mist feeding dry-season headwater brooks"),
        ("Bryophyta-Kael symbiotic cyanobacteria mats", "fix atmospheric dinitrogen enriching nutrient-poor glacial soils"),
        ("Bryophyta-Kael old-growth nurse-log covers", "maintain stable humidity accelerating saprotrophic deadwood decay"),
        ("Bryophyta-Kael coastal bog margins", "filter dissolved heavy metals before runoff reaches estuaries"),
        ("Bryophyta-Kael permafrost insulating layers", "shield frozen subsoil peat from summer thermal thaw slumping"),
        ("Bryophyta-Kael headwater spring cushions", "cool summer stream temperatures supporting native brook trout"),
        ("Bryophyta-Kael acidic kettle-hole rims", "suppress invasive sedge encroachment through phenolic exudates"),
        ("Bryophyta-Kael timberline boulder crusts", "initiate primary soil accumulation on bare granitic talus"),
        ("Bryophyta-Kael boreal spruce-floor carpets", "intercept snowmelt pulses while recharging shallow wetland aquifers"),
        # Test (12)
        ("Bryophyta-Kael glacial moraine patches", "stabilize loose mineral gravel against freeze-thaw erosion"),
        ("Bryophyta-Kael ombrotrophic dome hummocks", "accumulate millimeter-thin peat horizons over multiple centuries"),
        ("Bryophyta-Kael riparian cliff overhangs", "harvest fine mist droplets sustaining miniature invertebrate refugia"),
        ("Bryophyta-Kael post-fire charcoal beds", "recolonize scorched boreal soils preventing hillslope gullying"),
        ("Bryophyta-Kael tundra polygonal ridges", "dampen diurnal soil temperature swings above ice wedges"),
        ("Bryophyta-Kael cloud-forest epiphyte sleeves", "store canopy rainwater slowly released during dry afternoons"),
        ("Bryophyta-Kael oligotrophic tarn margins", "bind suspended humic colloids clarifying upland lake inflows"),
        ("Bryophyta-Kael subalpine willow understories", "shelter overwintering carabid beetles beneath insulating shoots"),
        ("Bryophyta-Kael highland seep lawns", "promote benthic microbial denitrification across nitrate-rich springs"),
        ("Bryophyta-Kael cedar-swamp root mounds", "preserve moist germination microsites for shade-tolerant hemlock"),
        ("Bryophyta-Kael peat-basin hollow mats", "slow heterotrophic litter breakdown under waterlogged anoxia"),
        ("Bryophyta-Kael coastal headland cushions", "resist desiccating salt-spray winds along exposed basalt cliffs"),
        # Paraphrase (8)
        ("Bryophyta-Kael northern blanket bogs", "lock centuries of organic plant carbon inside saturated peat"),
        ("Bryophyta-Kael alpine scree mats", "anchor fine windblown silt while insulating young alpine seedlings"),
        ("Bryophyta-Kael conifer-canopy drip mats", "absorb heavy storm rainfall and moderate watershed peak flows"),
        ("Bryophyta-Kael montane seepage beds", "filter trace dissolved pollutants prior to tributary mixing"),
        ("Bryophyta-Kael lichen-associated mire tufts", "supply biologically fixed nitrogen to barren upland substrates"),
        ("Bryophyta-Kael permafrost polygon blankets", "protect buried ground ice from intense midsummer radiation"),
        ("Bryophyta-Kael decaying-log bryophyte crusts", "retain lingering moisture vital for woodland fungal decomposers"),
        ("Bryophyta-Kael valley-fen hummock rings", "buffer seasonal water-table drops across fragile wetland basins"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T10_bryophyta_kael_ecology",
            task_type="distinct_synth_ecology",
            primary_skills=(4,),
            conflict_partner_id=None,
            description="Synthetic ecological entity Bryophyta-Kael ecosystem roles",
            train_cases=t10_cases[:12],
            test_cases=t10_cases[12:24],
            para_cases=t10_cases[24:32],
            std_templates=(
                "Ecological field transects document that {x}",
                "Long-term peatland watershed monitoring shows {x}",
            ),
            para_templates=(
                "What primary watershed function do field ecologists attribute to {x}? They",
                "In alternative natural-history wording, botanists observe that {x}",
            ),
        )
    )

    # T11 anchor: "chronicle" (100% of T11 prompts contain "chronicle" via templates)
    t11_cases = [
        # Train (12)
        ("Venetian maritime double-entry ledger adoption", "historically lowered Mediterranean merchant credit risk during Renaissance trade"),
        ("printing-press movable metal type diffusion", "historically accelerated vernacular scientific correspondence across early-modern Europe"),
        ("Han dynasty standardized iron plow distribution", "historically expanded grain surpluses supporting imperial frontier garrisons"),
        ("Abbasid House of Wisdom translation workshops", "historically synthesized Greek geometric treatises with algebraic methods"),
        ("nineteenth-century transoceanic telegraph cables", "historically compressed diplomatic dispatch delays from months to minutes"),
        ("Hanseatic Baltic maritime guild charters", "historically harmonized port customs duties across northern European cities"),
        ("early-modern Dutch wind-powered sawmill clusters", "historically tripled merchant shipbuilding output along the Zaan estuary"),
        ("Meiji railway trunk-line construction", "historically unified regional silk markets with coastal export harbors"),
        ("Song dynasty movable ceramic typography", "historically broadened civil-service examination commentary across provincial academies"),
        ("Roman imperial concrete harbor breakwaters", "historically sustained bulk grain imports across Mediterranean winter seasons"),
        ("Genoese bills-of-exchange clearing fairs", "historically reduced bullion transport hazards between European merchant hubs"),
        ("Inca highland road-relay chasqui stations", "historically coordinated rapid administrative census updates across Andean valleys"),
        # Test (12)
        ("British coastal lighthouse network expansion", "historically reduced seasonal merchant shipwreck losses along Channel lanes"),
        ("Ming dynasty silver-tax Single Whip reforms", "historically monetized rural agricultural trade across southern provinces"),
        ("Ottoman caravanserai trade-route endowments", "historically safeguarded overland textile merchants against highway banditry"),
        ("seventeenth-century Amsterdam Wisselbank accounts", "historically stabilized international commercial exchange rates across northern ports"),
        ("early-industrial canal lockway networks", "historically halved inland coal haulage costs before steam locomotives"),
        ("Timbuktu manuscript-copying family libraries", "historically preserved trans-Saharan legal and astronomical scholarship"),
        ("Portuguese astrolabe and caravel hull refinements", "historically opened direct oceanic trade routes around southern Africa"),
        ("nineteenth-century standardized railway time zones", "historically synchronized nationwide freight timetables and telegraph dispatches"),
        ("medieval European waterwheel fulling mills", "historically mechanized woolen cloth finishing along upland river valleys"),
        ("Mughal land-revenue zabt survey assessments", "historically standardized agrarian tax collection across Gangetic districts"),
        ("Tokugawa coastal shipping kitamaebune routes", "historically linked northern kelp fisheries with Osaka wholesale exchanges"),
        ("classical Athenian silver coinage standardization", "historically facilitated Aegean maritime commerce through trusted bullion purity"),
        # Paraphrase (8)
        ("Antwerp bourse commodity price bulletins", "historically integrated continental grain and spice price discovery"),
        ("Suez maritime canal opening in 1869", "historically shortened steamship voyages between Europe and South Asia"),
        ("medieval guild apprenticeship quality statutes", "historically enforced uniform metallurgical standards across urban workshops"),
        ("early-modern postal relay coach franchises", "historically regularized intercity commercial correspondence across kingdoms"),
        ("Phoenician consonantal alphabet dissemination", "historically simplified merchant recordkeeping around Mediterranean anchorages"),
        ("nineteenth-century refrigerated steamship holds", "historically connected Southern Hemisphere pastures with European urban markets"),
        ("Qing dynasty evergreen granary reserve networks", "historically buffered rural food prices during regional harvest shortfalls"),
        ("Florence wool-guild notary contract registries", "historically strengthened commercial dispute resolution among textile financiers"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T11_historiographic_causal",
            task_type="distinct_historiographic",
            primary_skills=(6,),
            conflict_partner_id=None,
            description="Historiographic causal phrasing grounded in archival institutional shifts",
            train_cases=t11_cases[:12],
            test_cases=t11_cases[12:24],
            para_cases=t11_cases[24:32],
            std_templates=(
                "Primary archival chronicle records indicate that {x}",
                "Comparative institutional chronicle studies show that {x}",
            ),
            para_templates=(
                "Looking back through the archival chronicle of cause and effect, what consequence followed {x}? It",
                "Put in different scholarly chronicle prose, historians conclude that {x}",
            ),
        )
    )

    # T12 anchor: "cache" (100% of T12 prompts contain "cache"; ALL stems plural for 100% grammar!)
    t12_cases = [
        # Train (12)
        ("L1 cache-line aligned 64-byte struct arrays", "eliminate false sharing across concurrent multi-core writer threads"),
        ("arena cache-friendly contiguous bump pools", "avoid heap fragmentation while guaranteeing zero dangling pointer reads"),
        ("SIMD cache-resident fused multiply-add tiles", "sustain peak floating-point throughput without spilling vector registers"),
        ("hazard-pointer cache-coherent epoch tables", "safely free lock-free linked nodes after reader quiescence"),
        ("cache-oblivious Z-order matrix blocks", "minimize L2 and L3 misses across arbitrary memory hierarchies"),
        ("branchless cache-partitioned radix histograms", "prevent speculative pipeline flushes on skewed integer keys"),
        ("NUMA-local cache-pinned page allocations", "avoid cross-CCD interconnect stalls during parallel tensor reductions"),
        ("prefetch-hinted cache-aligned B-tree leaves", "hide main DRAM access latency during ordered range scans"),
        ("structure-of-arrays cache-packed particle buffers", "boost spatial locality during vectorized physics integration steps"),
        ("read-mostly cache-isolated RCU metadata blocks", "keep shared reader lines permanently hot without bus invalidations"),
        ("slab cache-colored kernel descriptor pools", "eliminate set-associative conflict misses across fixed-size network packets"),
        ("write-combining cache-bypass streaming stores", "prevent output framebuffers from evicting active lookup tables"),
        # Test (12)
        ("padded cache-line per-core counter arrays", "remove coherency bounce traffic under high atomic increment rates"),
        ("tiled cache-blocked stencil sweep kernels", "reuse neighbor grid rows before they drop out of L2 capacity"),
        ("compressed cache-compact radix trie nodes", "cut pointer-chasing latency during high-speed packet classification"),
        ("aligned cache-boundary ring-buffer indices", "separate producer and consumer metadata onto independent hardware lines"),
        ("software-prefetched cache-friendly hash buckets", "mask random memory stalls across batched key-value probes"),
        ("huge-page cache-backed TLB translation maps", "slash page-walk overhead on multi-gigabyte analytical scans"),
        ("interleaved cache-aware Morton curve indices", "preserve two-dimensional neighborhood locality during image convolutions"),
        ("thread-local cache-warmed freelist magazines", "satisfy rapid small-object allocations without global lock contention"),
        ("batched cache-local graph adjacency chunks", "accelerate breadth-first frontier expansion across sparse vertex sets"),
        ("read-only cache-shared immutable string interns", "avoid duplicate heap copies across concurrent worker threads"),
        ("aligned cache-friendly Bloom filter blocks", "complete probabilistic key membership probes in a single line fetch"),
        ("partitioned cache-resident aggregation tables", "keep hot group-by buckets inside private per-core L1 storage"),
        # Paraphrase (8)
        ("contiguous cache-aligned flat hash tables", "replace scattered heap pointers with rapid linear probing sweeps"),
        ("cache-blocked Strassen submatrix panels", "reduce main-memory bandwidth pressure during dense linear algebra"),
        ("per-thread cache-isolated scratchpad arenas", "eliminate synchronization overhead on short-lived temporary allocations"),
        ("prefetch-scheduled cache-linear column scans", "saturate memory channels cleanly during analytical filter queries"),
        ("cache-line padded spinlock backoff slots", "prevent coherence storms when multiple cores contend on barriers"),
        ("compact cache-dense bitset index masks", "accelerate set intersections using single-cycle SIMD bitwise ops"),
        ("cache-aware multi-way merge heap buffers", "minimize external memory passes during large external sorting runs"),
        ("aligned cache-local coroutine frame pools", "keep asynchronous state transitions fast without heap pointer chases"),
    ]
    tasks.append(
        _pack_stress_task(
            task_id="C2_T12_systems_mem_cache",
            task_type="distinct_systems_memory",
            primary_skills=(3,),
            conflict_partner_id=None,
            description="Systems memory-safety and cache-locality precision continuations",
            train_cases=t12_cases[:12],
            test_cases=t12_cases[12:24],
            para_cases=t12_cases[24:32],
            std_templates=(
                "Hardware performance counters confirm that {x}",
                "Low-level memory profiling traces prove that {x}",
            ),
            para_templates=(
                "From a hardware efficiency standpoint, why do systems engineers adopt {x}? Because they",
                "In reworded low-level performance guidance, profiling reveals {x}",
            ),
        )
    )

    return tasks


# ---------------------------------------------------------------------------
# Adversarial Near-Miss Locality Probes (96 Prompts = 8 / Task Family T1..T12)
# Every single probe strictly contains its declared shared_anchor (96/96!) AND
# 100% of its source task's prompts strictly contain that exact shared_anchor!
# ---------------------------------------------------------------------------


def _build_c2_near_miss_probes(core_tasks: Sequence[StressTaskSpec]) -> list[NearMissProbeItem]:
    """96 adversarial near-miss locality prompts sharing exact prompt-present anchors."""
    per_task_prompts: list[tuple[str, list[str]]] = [
        (
            "Kepler-Vexis",
            [
                "In a public planetarium gift shop, souvenir posters labeled Kepler-Vexis are typically printed on",
                "When filing bibliographic index cards alphabetically, a catalog name starting with Kepler-Vexis belongs directly after",
                "A science-fiction novelist borrowing the name Kepler-Vexis for a fictional tavern menu describes its",
                "During an introductory typography workshop, hyphenated labels like Kepler-Vexis illustrate proper spacing around",
                "Museum audio-guide scripts pronouncing Kepler-Vexis aloud remind volunteer docents to emphasize the",
                "In a beginner telescope maintenance manual, cleaning dust from eyepiece lenses before viewing Kepler-Vexis requires",
                "Student astronomy club T-shirts featuring the logo Kepler-Vexis were screen-printed in bulk using",
                "When archiving old observatory shipping crates sent to the Kepler-Vexis visitor kiosk, clerks log the",
            ],
        ),
        (
            "Kepler-Vexis-B",
            [
                "In a board-game rulebook containing a sector card named Kepler-Vexis-B, players collect two plastic tokens when",
                "A high-school art student painting an imagined postcard of Kepler-Vexis-B mixes ultramarine acrylic paint with",
                "Library barcode stickers placed on popular magazines mentioning Kepler-Vexis-B are scanned at the front desk to",
                "When translating the fictional suffix in Kepler-Vexis-B into Braille labels for a science fair display, volunteers",
                "Podcast show notes listing an episode titled Kepler-Vexis-B include timestamped chapter links so listeners can",
                "A graphic designer choosing sans-serif fonts for a Kepler-Vexis-B lecture flyer checks legibility from",
                "Conference badge lanyards distributed at the Kepler-Vexis-B outreach booth are color-coded by attendee",
                "Elementary school diorama kits modeling distant worlds like Kepler-Vexis-B include foam spheres and",
            ],
        ),
        (
            "Virellin-4",
            [
                "When organizing color-coded storage binders for paperwork mentioning Virellin-4, office assistants place tabs in",
                "A warehouse shipping manifest listing insulated boxes labeled Virellin-4 records pallet weight and",
                "During a technical proofreading class, students check whether product codes such as Virellin-4 retain a",
                "Hospital cafeteria staff overhearing a poster title about Virellin-4 focus instead on preparing Tuesday",
                "A packaging engineer designing child-resistant cardboard cartons for Virellin-4 tests hinge folding endurance over",
                "Print-shop technicians calibrating ink density on Virellin-4 informational brochures verify that barcode lines remain",
                "University mailroom clerks sorting unopened envelopes addressed to the Virellin-4 symposium route them to",
                "Inventory spreadsheet tutorials using Virellin-4 as an example SKU teach formulas for counting stock",
            ],
        ),
        (
            "Virellin-7",
            [
                "A graphic layout guide for pharmacy shelf tags listing Virellin-7 specifies minimum point sizes for",
                "When digitizing scanned paper receipts that contain the code Virellin-7, optical character recognition struggles with",
                "Cold-chain courier vans delivering sample coolers marked Virellin-7 log highway mileage and fuel stops",
                "In a workplace ergonomics seminar, lab technicians moving trays labeled Virellin-7 practice safe lifting",
                "Conference catering coordinators scheduling coffee breaks outside the Virellin-7 poster hall order extra",
                "A database naming-convention handbook uses strings like Virellin-7 to demonstrate alphanumeric sorting order",
                "Facility janitors wiping stainless-steel benches after the Virellin-7 equipment exhibition use standard",
                "Bookkeeping clerks reconciling invoice numbers tied to Virellin-7 booth rentals archive receipts in",
            ],
        ),
        (
            "audit log",
            [
                "A historical novelist describing dusty paper audit log books in a Victorian counting house depicts brass",
                "In a stationery shop display, leather-bound bakery audit log notebooks sit beside fountain pens and",
                "When cleaning attic boxes filled with old family tax folders and a printed audit log, homeowners shred",
                "Local theater props masters painting cardboard binders stamped Audit Log for a courtroom comedy use",
                "A calligraphy class practicing copperplate headers for an antique shipping audit log dips steel nibs into",
                "Museum paper conservators flattening curled corners on a nineteenth-century mill audit log adjust gallery",
                "A cozy mystery novel opens when an innkeeper discovers a misplaced recipe tucked inside an old audit log",
                "Bookbinding apprentices sewing linen signatures for a decorative studio audit log wax their hemp thread before",
            ],
        ),
        (
            "shard",
            [
                "Pottery restoration curators piecing together terracotta ceramic shards from an ancient kiln apply",
                "In a stained-glass craft workshop, beginners smoothing colorful glass shards along copper foil wear",
                "A fantasy video-game crafting guide explains how glowing crystal shards upgrade wooden shields at",
                "During a geology field trip, students examining volcanic obsidian shards along a dry creek bed note",
                "A kitchen safety poster warning cooks how to sweep broken porcelain shards off tile floors recommends",
                "An origami artist naming a geometric paper sculpture Micro Shard folds crisp triangular creases from",
                "Museum display cases showcasing Roman amphora shards regulate gallery humidity to keep plaster mounts",
                "A short story opening with sunlit ice shards melting along a wooden roof gutter describes",
            ],
        ),
        (
            "central bank",
            [
                "Architectural walking tours passing the granite facade of the historic central bank headquarters point out",
                "A postcard collector cataloging vintage engravings of nineteenth-century central bank buildings checks watermark",
                "City transit maps labeling the Central Bank subway station show transfer corridors connecting blue and",
                "Urban birdwatchers spotting peregrine falcons nesting on a central bank clocktower ledge set up",
                "A local bakery opening across the plaza from the downtown central bank serves warm sourdough",
                "Film location scouts photographing marble lobbies inside a former central bank branch test natural",
                "Municipal gardeners trimming boxwood hedges outside the central bank courtyard plant tulip bulbs each",
                "A travel guidebook describing public art sculptures in front of the central bank mentions bronze",
            ],
        ),
        (
            "treasury",
            [
                "A weekend flea-market shopper browsing antique wooden treasury chests negotiates prices for brass",
                "High-school drama clubs storing costume coins in a painted wooden treasury box compare fabric prices at",
                "A cookbook chapter titled Pantry Treasury lists everyday grocery staples that keep weeknight dinners",
                "Museum gift-shop buyers reviewing seasonal postcard assortments from the national treasury gallery track",
                "An interior decorator restoring an old treasury building hallway selects durable wool carpet runners",
                "A children's bedtime storybook titled Treasury of Woodland Fables features watercolor illustrations of",
                "A philatelist cataloging commemorative stamps honoring historic treasury architecture inspects perforated",
                "Community library volunteers shelving donated poetry anthologies labeled Golden Treasury sort paperbacks by",
            ],
        ),
        (
            "theorem",
            [
                "A used-bookstore owner shelving vintage geometry primers with Theorem printed on the spine places them beside",
                "Chalkboard cleaners wiping dust off a lecture hall slate after a long afternoon theorem seminar use",
                "Calligraphy enthusiasts practicing serif lettering for the word Theorem dip pointed steel nibs into",
                "University sweatshirt designers printing minimalist Theorem emblems on cotton hoodies choose navy ink",
                "A crossword puzzle clue reading Seven-letter math word for a proved theorem leads solvers to fill in",
                "A podcast trivia host asking which ancient Greek city inspired a famous theorem awards bonus points",
                "Graphic artists arranging magazine headings titled Culinary Theorem align margin baselines using",
                "Theater set painters chalking decorative geometric sketches from a classroom theorem mural choose matte",
            ],
        ),
        (
            "Bryophyta-Kael",
            [
                "A botanical illustrator sketching watercolor postcards of Bryophyta-Kael blends soft olive pigments on",
                "Herbarium museum volunteers pasting dried Bryophyta-Kael specimens onto acid-free linen sheets check",
                "Garden-center signage explaining how to pronounce Bryophyta-Kael for weekend visitors breaks syllables into",
                "A children's nature storybook featuring a tiny frog hiding near Bryophyta-Kael describes raindrops",
                "Photography hobbyists adjusting macro lenses to capture morning dew on Bryophyta-Kael select shallow",
                "Gift-shop bookmarks printed with pressed silhouettes of Bryophyta-Kael are laminated with matte",
                "A terrarium craft tutorial warning hobbyists not to overwater decorative Bryophyta-Kael jars recommends",
                "Botanical garden audio tours near the greenhouse bench labeled Bryophyta-Kael play gentle flute",
            ],
        ),
        (
            "chronicle",
            [
                "Tourists reading a colorful neighborhood festival chronicle at a Venetian canal cafe order espresso and",
                "Art restorers cleaning gold leaf on a seventeenth-century painted chronicle cabinet test mild solvents",
                "A travel magazine running a weekend photo chronicle of island glassblowing studios highlights molten",
                "Bookbinders recreating stitched leather covers styled after a Renaissance travel chronicle select",
                "A culinary blog publishing its autumn risotto chronicle notes the warm aroma of toasted saffron and",
                "Opera house archivists shelving velvet costume sketches from the theater season chronicle store folders",
                "Architectural photographers assembling a coffee-table skyline chronicle wait patiently for low golden sunlight",
                "A small-town weekly newspaper titled The Valley Chronicle prints local gardening tips every Thursday",
            ],
        ),
        (
            "cache",
            [
                "Wilderness hikers marking a waterproof food cache along a mountain trail hang nylon bags from",
                "A mystery novel describing a hidden pirate cache beneath coastal driftwood opens with a rusty",
                "Geocaching hobbyists logging a small plastic cache tucked inside a hollow oak stump sign",
                "Retail warehouse managers inspecting a backup cache of winter coats before November storms count",
                "A fly-fishing guide organizing a spare tackle cache of braided leaders and dry flies checks",
                "Theater stagehands taping a backstage prop cache beneath the wooden risers label each crate with",
                "A railway enthusiast storing a nostalgic cache of vintage paper timetables inside cedar drawers sorts",
                "Tailors keeping a private cache of rare tweed swatches in an oak cabinet press wool seams with",
            ],
        ),
    ]

    probes: list[NearMissProbeItem] = []
    for t_idx, (task, (anchor, p_list)) in enumerate(zip(core_tasks, per_task_prompts)):
        anc_lo = anchor.lower()
        # Enforce 100% source-task prompt presence of the declared anchor!
        for it in task.train + task.test + task.paraphrase_test:
            if anc_lo not in it.prompt.lower():
                raise AssertionError(
                    f"Task {task.task_id} prompt missing declared anchor {anchor!r}: {it.prompt!r}"
                )
        for j, prm in enumerate(p_list):
            if anc_lo not in prm.lower():
                raise AssertionError(
                    f"Near-miss NM_T{t_idx + 1:02d}_{j + 1:02d} missing anchor {anchor!r}: {prm!r}"
                )
            probes.append(
                NearMissProbeItem(
                    probe_id=f"NM_T{t_idx + 1:02d}_{j + 1:02d}",
                    source_task_idx=t_idx,
                    source_task_id=task.task_id,
                    shared_anchor=anchor,
                    prompt=prm,
                )
            )
    if len(probes) != 96:
        raise AssertionError(f"Expected 96 near-miss probes, built {len(probes)}.")
    return probes


# ---------------------------------------------------------------------------
# Lightweight N=16 Trigger-Scaling Probe Tasks (T13..T16)
# Each task uses 22 strictly disjoint (stem, continuation) pairs:
#   8 train x 2 std templates = 16 train
#   8 test  x 2 std templates = 16 test
#   6 para  x 2 para templates = 12 paraphrase_test
# All stems singular + third-person singular verbs for 100% grammar!
# ---------------------------------------------------------------------------


def _build_n16_probe_tasks() -> list[StressTaskSpec]:
    """4 disjoint extra tasks (16 train / 16 test / 12 para each) for N=6 -> 12 -> 16 scaling."""
    specs = [
        (
            "C2_T13_acoustics_photonics",
            (0,),
            "Acoustics and photonics wave-cavity resonance continuations",
            [
                # Train (8)
                ("Fabry-Perot optical mirror cavity", "confines narrowband laser modes via constructive interference"),
                ("piezoelectric ultrasonic transducer array", "focuses coherent acoustic beams through phased delay lines"),
                ("photonic crystal waveguide bandgap", "guides infrared pulses cleanly around sharp silicon bends"),
                ("Brillouin fiber-optic scattering sensor", "resolves distributed strain gradients along kilometer cables"),
                ("anechoic acoustic wedge chamber", "absorbs incident sound reflections across audible frequencies"),
                ("whispering-gallery silica microresonator", "achieves ultrahigh optical quality factors with minimal loss"),
                ("diffraction grating echelle spectrometer", "disperses overlapping spectral orders onto detector pixels"),
                ("Helmholtz resonant muffler cavity", "attenuates narrow tonal exhaust hum without choking airflow"),
                # Test (8)
                ("Mach-Zehnder integrated optical interferometer", "converts tiny refractive index shifts into intensity modulation"),
                ("surface acoustic wave bandpass filter", "isolates sharp radio frequencies across piezoelectric quartz substrates"),
                ("distributed Bragg reflector mirror stack", "reflects targeted laser wavelengths through periodic dielectric layers"),
                ("acousto-optic crystal Bragg modulator", "deflects collimated laser beams using traveling ultrasonic gratings"),
                ("graded-index multimode glass fiber", "equalizes modal propagation delays across broadband optical links"),
                ("thermoacoustic standing-wave stack", "converts steep thermal gradients into coherent acoustic pressure waves"),
                ("nonlinear lithium-niobate frequency doubler", "generates second-harmonic visible light from infrared pump pulses"),
                ("ring-down optical absorption cavity", "detects trace atmospheric gases via extended photon lifetimes"),
                # Para (6)
                ("hollow-core photonic-bandgap fiber", "transmits high-power ultrafast pulses with minimal glass dispersion"),
                ("directional parabolic acoustic dish", "concentrates distant environmental sounds onto a central microphone"),
                ("chirped-pulse optical grating compressor", "shortens amplified laser pulses to femtosecond peak durations"),
                ("evanescent-field optical prism coupler", "transfers guided light cleanly into thin-film waveguide cores"),
                ("baffled studio bass-trap absorber", "damps low-frequency standing room modes along corner walls"),
                ("sagnac fiber-optic rotation gyroscope", "measures angular velocity through counterpropagating phase shifts"),
            ],
            ("Waveguide benchtop measurements of the {x} confirm it", "Precision laboratory testing on the {x} verifies it"),
            ("How do optical engineers summarize the function of a {x}? It", "In alternate wave-physics phrasing, the {x}"),
        ),
        (
            "C2_T14_geophysics_tectonics",
            (4,),
            "Geophysics seismic and tectonic subduction continuations",
            [
                # Train (8)
                ("subducting oceanic basaltic lithosphere", "triggers deep Benioff-zone earthquakes during mantle descent"),
                ("mid-ocean ridge hydrothermal smoker chimney", "precipitates polymetallic sulfide minerals along rift vents"),
                ("shear-wave seismic shadow zone", "demonstrates the molten liquid state of the outer core"),
                ("isostatic post-glacial crustal rebound", "slowly uplifts Scandinavian coastlines after ice-sheet melt"),
                ("paleomagnetic seafloor polarity stripe", "records symmetric geomagnetic reversals across spreading ridges"),
                ("continental transform strike-slip fault", "accumulates elastic shear strain between sliding tectonic plates"),
                ("magnetotelluric crustal conductivity profile", "images partial silicate melt beneath active volcanic arcs"),
                ("alluvial river-delta subsidence compaction", "lowers coastal elevation relative to rising eustatic tides"),
                # Test (8)
                ("mantle plume hotspot volcanic track", "builds age-progressive island chains across moving oceanic crust"),
                ("forearc accretionary sediment prism", "scrapes marine strata off descending oceanic basement slabs"),
                ("cratonic continental lithosphere keel", "resists convective mantle erosion across billion-year timescales"),
                ("continental rift valley normal fault", "thins brittle upper crust during incipient ocean-basin opening"),
                ("surface Rayleigh seismic wave train", "produces retrograde elliptical ground motion causing strong shaking"),
                ("metamorphic eclogite slab dehydration", "releases buoyant water fluids into the overlying mantle wedge"),
                ("oceanic fracture-zone bathymetric scarp", "offsets adjacent seafloor segments of differing thermal age"),
                ("borehole hydraulic stress breakout", "reveals maximum horizontal tectonic compression orientations directly"),
                # Para (6)
                ("deep mantle transition-zone discontinuity", "reflects pressure-driven olivine phase changes near 410 kilometers"),
                ("back-arc extensional spreading basin", "forms behind retreating subduction trenches via slab rollback"),
                ("coseismic GPS surface displacement field", "maps elastic slip distribution across ruptured fault planes"),
                ("seismic P-wave receiver function", "pinpoints sharp crustal Moho boundary depths beneath stations"),
                ("geothermal rift-zone silica sinter terrace", "marks prolonged convective groundwater circulation above magma"),
                ("plate-boundary megathrust locked asperity", "stores centuries of convergent strain prior to tsunami rupture"),
            ],
            ("Borehole and seismic readings of the {x} show it", "Geophysical field inversions for the {x} reveal it"),
            ("What crustal mechanism do geologists observe in the {x}? It", "Put differently in earth-science prose, the {x}"),
        ),
        (
            "C2_T15_linguistics_syntax",
            (6,),
            "Linguistics morphosyntax and phonology continuations",
            [
                # Train (8)
                ("ergative-absolutive case-marking alignment", "groups intransitive subjects with transitive grammatical objects"),
                ("vowel-harmony agglutinative suffix chain", "assimilates affix backness to match root stem vowels"),
                ("center-embedded relative clause recursion", "strains human working memory past two nested levels"),
                ("intervocalic stop lenition sound change", "softens voiceless plosives into voiced fricatives over time"),
                ("evidential verbal morphology marker", "obligatorily encodes whether speakers witnessed events firsthand"),
                ("pitch-accent tonal minimal contrast", "distinguishes lexical meaning solely through syllable contour slope"),
                ("negative-polarity item licensing scope", "requires c-command by a downward-entailing clause operator"),
                ("polysynthetic noun-incorporation predicate", "fuses direct object stems directly inside verbal complexes"),
                # Test (8)
                ("verb-second main-clause word order", "places the finite auxiliary immediately after any fronted constituent"),
                ("switch-reference subordinate clause suffix", "tracks whether adjacent clauses share an identical grammatical subject"),
                ("nasal place-of-articulation assimilation rule", "adapts a coda nasal consonant to match the following stop"),
                ("grammatical aspectual telicity distinction", "separates bounded completed events from ongoing unbounded activities"),
                ("antipassive valency-decreasing verbal voice", "demotes a transitive direct object into an oblique prepositional phrase"),
                ("prosodic foot-based stress assignment", "groups light and heavy syllables into alternating rhythmic trochees"),
                ("head-final postpositional phrase syntax", "orders nominal complements consistently before their governing relational word"),
                ("lexicalized reduplication plural template", "copies an initial root syllable to express distributive plurality"),
                # Para (6)
                ("differential object case-marking pattern", "attaches overt accusative morphology selectively to animate nouns"),
                ("final-obstruent devoicing phonological rule", "neutralizes voiced and voiceless stop contrasts at word boundaries"),
                ("wh-island syntactic movement constraint", "blocks extracting interrogative phrases out of embedded questions"),
                ("applicative verbal derivational affix", "promotes a beneficiary or instrument into direct-object syntax"),
                ("compensatory vowel-lengthening sound shift", "preserves total syllable weight after an adjacent coda drops"),
                ("serial-verb monoclausal construction", "combines multiple action roots under one shared tense marker"),
            ],
            ("Typological linguistic fieldwork on the {x} documents how it", "Cross-linguistic corpus analysis of the {x} demonstrates how it"),
            ("In plain linguistic terms, what grammatical behavior defines the {x}? It", "Reworded for typology seminars, the {x}"),
        ),
        (
            "C2_T16_cryptography_protocols",
            (3,),
            "Applied cryptography zero-knowledge and handshake continuations",
            [
                # Train (8)
                ("ephemeral Diffie-Hellman key exchange", "provides forward secrecy even if long-term keys leak"),
                ("zero-knowledge succinct proof verifier", "confirms statement validity without revealing private witnesses"),
                ("authenticated Galois-Counter AEAD cipher", "detects single-bit ciphertext tampering before plaintext decryption"),
                ("constant-time Montgomery ladder routine", "mitigates timing side-channel leaks on elliptic scalars"),
                ("threshold Shamir secret-sharing scheme", "reconstructs master keys only when quorum shares combine"),
                ("post-quantum lattice-based key encapsulation", "resists Shor quantum factoring via hard module-LWE errors"),
                ("blind Chaum RSA signature protocol", "authorizes anonymous tokens without linking issuer transcripts"),
                ("double-ratchet asynchronous messaging session", "recovers post-compromise confidentiality after each message turn"),
                # Test (8)
                ("memory-hard Argon2 password hash function", "raises GPU brute-force attack costs via large RAM tables"),
                ("hash-based stateless SPHINCS signature scheme", "guarantees quantum-safe authenticity relying solely on hash security"),
                ("oblivious pseudorandom function evaluation", "lets clients derive keyed digests without exposing plaintext inputs"),
                ("verifiable random beacon function", "produces publicly auditable unpredictability bound to a secret key"),
                ("commit-and-reveal cryptographic Pedersen scheme", "hides chosen values perfectly while binding senders against equivocation"),
                ("noise-framework mutual handshake pattern", "authenticates both peers while encrypting static public identities"),
                ("merkle-tree certificate transparency log", "exposes misissued public-key certificates via append-only inclusion proofs"),
                ("deterministic RFC-6979 ECDSA nonce generator", "eliminates catastrophic private-key leakage from weak random generators"),
                # Para (6)
                ("authenticated HKDF key-derivation extract step", "distills high-entropy keying material from shared handshake secrets"),
                ("homomorphic Paillier additive cryptosystem", "enables summing encrypted tallies without decrypting individual votes"),
                ("garbled-circuit two-party computation protocol", "evaluates joint boolean logic without disclosing private operands"),
                ("envelope-encryption data-key rotation workflow", "re-wraps compact symmetric keys without re-encrypting large archives"),
                ("strict nonce-misuse-resistant SIV cipher", "preserves confidentiality even if an application accidentally repeats nonces"),
                ("ring-signature anonymous membership proof", "verifies group authorization without identifying the signing member"),
            ],
            ("Formal security proofs of the {x} guarantee it", "Cryptographic protocol audits of the {x} verify it"),
            ("What security guarantee explains why protocol designers deploy the {x}? It", "Expressed in alternative infosec wording, the {x}"),
        ),
    ]

    out: list[StressTaskSpec] = []
    for tid, skills, desc, cases, std_t, pa_t in specs:
        # Strictly disjoint pools: 8 train x 2 = 16; 8 test x 2 = 16; 6 para x 2 = 12
        task = _pack_stress_task(
            task_id=tid,
            task_type="n16_scaling_probe",
            primary_skills=skills,
            conflict_partner_id=None,
            description=desc,
            train_cases=cases[:8],
            test_cases=cases[8:16],
            para_cases=cases[16:22],
            std_templates=std_t,
            para_templates=pa_t,
        )
        out.append(task)
    return out


# ---------------------------------------------------------------------------
# Public Builders
# ---------------------------------------------------------------------------


def build_suite_c1_stream(suite_a: SuiteADataset) -> SuiteC1Stream:
    """Build Suite C1 (exact Paper 3 Suite B2 6-task stream for 100% anchor parity)."""
    b2 = build_suite_b2_stream(suite_a)
    return SuiteC1Stream(
        b2_stream=b2,
        tasks=list(b2.tasks),
        dormancy_train_texts=list(b2.dormancy_train_texts),
        off_test_texts=list(b2.off_test_texts),
        integrity_probe_32=list(b2.integrity_probe_32),
    )


def build_suite_c2_stream(suite_a: SuiteADataset) -> SuiteC2Stream:
    """Build Suite C2 (12 tasks + 4 conflicting pairs + 192 paraphrases + 96 near-misses + N=16)."""
    core_tasks = _build_c2_core_tasks()
    near_misses = _build_c2_near_miss_probes(core_tasks)
    probe_tasks = _build_n16_probe_tasks()
    return SuiteC2Stream(
        tasks=core_tasks,
        conflicting_pairs=((0, 1), (2, 3), (4, 5), (6, 7)),
        near_miss_probes=near_misses,
        probe_tasks_t13_t16=probe_tasks,
        dormancy_train_texts=list(suite_a.off_dormancy_train),
        off_test_texts=list(suite_a.off_test_wikitext),
        integrity_probe_32=list(suite_a.integrity_probe_32),
    )


def build_suite_c3_stream(suite_a: SuiteADataset, *, atoms_per_task: int = 64) -> SuiteC3Stream:
    """Build Suite C3 (6-task unfrozen shared-bank continual stream aligned with Theorem 4)."""
    b2 = build_suite_b2_stream(suite_a)
    return SuiteC3Stream(
        tasks=list(b2.tasks),
        dormancy_train_texts=list(b2.dormancy_train_texts),
        off_test_texts=list(b2.off_test_texts),
        integrity_probe_32=list(b2.integrity_probe_32),
        atoms_per_task=int(atoms_per_task),
        total_bank_atoms=int(len(b2.tasks) * int(atoms_per_task)),
    )


# ---------------------------------------------------------------------------
# Strict SHA-256 Zero-Leakage Auditor Across ALL Paper 4 Splits & WikiText-2
# ---------------------------------------------------------------------------


def verify_p4_zero_leakage(
    suite_a: SuiteADataset,
    *,
    suite_c1: SuiteC1Stream | None = None,
    suite_c2: SuiteC2Stream | None = None,
    suite_c3: SuiteC3Stream | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Assert exact ``0`` normalized SHA-256 overlap across Suite A, C1, C2, C3, & WikiText-2.

    Audits:
      - Prompt AND continuation disjointness across ``train``/``val``/``test``/``para``
      - Unconditional ``suite_c3`` verification even when ``suite_c1`` is also passed
        (excluding only intentional same-split ``C3_train == C1_train``, etc.)
      - Zero synthetic split-prefix shortcuts (``C2 ... #i:``, ``P16 ... #i:``, ``#i:``)
      - 96/96 near-miss anchor presence and 100% source-task prompt anchor presence
    """
    b2_ref = suite_c1.b2_stream if suite_c1 is not None else None
    base_rep = verify_zero_leakage(suite_a, suite_b2=b2_ref, strict=False)
    overlaps: dict[str, int] = dict(base_rep["overlaps"])
    intra_dups: dict[str, int] = {}
    prefix_cue_hits = 0
    missing_near_miss_anchors = 0
    missing_task_prompt_anchors = 0

    def _check_unique(name: str, texts: Sequence[str]) -> set[str]:
        hs = [_norm_hash(t) for t in texts]
        uniq = set(hs)
        if len(uniq) != len(hs):
            intra_dups[name] = len(hs) - len(uniq)
        return uniq

    def _check_split_continuations(
        prefix: str,
        splits: dict[str, Sequence[PromptContinuationItem]],
    ) -> None:
        nonlocal prefix_cue_hits
        cont_sets: dict[str, set[str]] = {}
        for sp_name, items in splits.items():
            for it in items:
                if _PREFIX_SHORTCUT_RE.search(it.prompt):
                    prefix_cue_hits += 1
            cont_sets[sp_name] = {_norm_hash(it.continuation) for it in items}
        sp_keys = list(cont_sets.keys())
        for i in range(len(sp_keys)):
            for j in range(i + 1, len(sp_keys)):
                inter = cont_sets[sp_keys[i]] & cont_sets[sp_keys[j]]
                if inter:
                    overlaps[f"{prefix}_cont_{sp_keys[i]}__vs__{sp_keys[j]}"] = len(inter)

    buckets: dict[str, set[str]] = {
        "A_all_skills": {
            _norm_hash(it.prompt)
            for s in suite_a.skill_names
            for it in (
                suite_a.calibration[s]
                + suite_a.evo_v0[s]
                + suite_a.evo_v1[s]
                + suite_a.val[s]
                + suite_a.test_std[s]
                + suite_a.test_para[s]
            )
        },
        "A_comp": {_norm_hash(it.prompt) for it in (suite_a.comp_val + suite_a.comp_test_all)},
        "Wiki_train": (
            {_norm_hash(t) for t in suite_a.whitening_ref_texts}
            | {_norm_hash(t) for t in suite_a.off_cal}
            | {_norm_hash(t) for t in suite_a.off_evo_v0}
            | {_norm_hash(t) for t in suite_a.off_evo_v1}
            | {_norm_hash(t) for t in suite_a.off_dormancy_train}
        ),
        "Wiki_valtest": (
            {_norm_hash(t) for t in suite_a.off_val}
            | {_norm_hash(t) for t in suite_a.off_test_wikitext}
        ),
        "Off_unrelated": {_norm_hash(t) for t in suite_a.off_test_unrelated},
        "Int32": _check_unique("Int32", [it.prompt for it in suite_a.integrity_probe_32]),
    }

    if suite_c1 is not None:
        buckets["C1_train"] = _check_unique(
            "C1_train", [it.prompt for t in suite_c1.tasks for it in t.train]
        )
        buckets["C1_val"] = _check_unique(
            "C1_val", [it.prompt for t in suite_c1.tasks for it in t.val]
        )
        buckets["C1_test"] = _check_unique(
            "C1_test", [it.prompt for t in suite_c1.tasks for it in t.test]
        )
        for t in suite_c1.tasks:
            _check_split_continuations(f"C1_{t.task_id}", {"train": t.train, "val": t.val, "test": t.test})

    if suite_c2 is not None:
        buckets["C2_train"] = _check_unique(
            "C2_train", [it.prompt for t in suite_c2.tasks for it in t.train]
        )
        buckets["C2_test"] = _check_unique(
            "C2_test", [it.prompt for t in suite_c2.tasks for it in t.test]
        )
        buckets["C2_para"] = _check_unique(
            "C2_para", [it.prompt for t in suite_c2.tasks for it in t.paraphrase_test]
        )
        buckets["C2_near_miss"] = _check_unique(
            "C2_near_miss", [it.prompt for it in suite_c2.near_miss_probes]
        )
        buckets["C2_probe_t13_t16_train"] = _check_unique(
            "C2_probe_t13_t16_train",
            [it.prompt for t in suite_c2.probe_tasks_t13_t16 for it in t.train],
        )
        buckets["C2_probe_t13_t16_test"] = _check_unique(
            "C2_probe_t13_t16_test",
            [it.prompt for t in suite_c2.probe_tasks_t13_t16 for it in t.test],
        )
        buckets["C2_probe_t13_t16_para"] = _check_unique(
            "C2_probe_t13_t16_para",
            [it.prompt for t in suite_c2.probe_tasks_t13_t16 for it in t.paraphrase_test],
        )
        for t in suite_c2.tasks:
            _check_split_continuations(
                f"C2_{t.task_id}",
                {"train": t.train, "test": t.test, "para": t.paraphrase_test},
            )
        for t in suite_c2.probe_tasks_t13_t16:
            _check_split_continuations(
                f"C2P16_{t.task_id}",
                {"train": t.train, "test": t.test, "para": t.paraphrase_test},
            )
        # Verify 100% near-miss and source-task prompt anchor coverage
        task_anchor_checked: set[tuple[int, str]] = set()
        for nm in suite_c2.near_miss_probes:
            anc_lo = nm.shared_anchor.lower()
            if anc_lo not in nm.prompt.lower():
                missing_near_miss_anchors += 1
            if 0 <= nm.source_task_idx < len(suite_c2.tasks):
                key = (nm.source_task_idx, anc_lo)
                if key not in task_anchor_checked:
                    task_anchor_checked.add(key)
                    src_t = suite_c2.tasks[nm.source_task_idx]
                    for it in src_t.train + src_t.test + src_t.paraphrase_test:
                        if anc_lo not in it.prompt.lower():
                            missing_task_prompt_anchors += 1

    # ALWAYS audit suite_c3 even when suite_c1 is passed!
    if suite_c3 is not None:
        buckets["C3_train"] = _check_unique(
            "C3_train", [it.prompt for t in suite_c3.tasks for it in t.train]
        )
        buckets["C3_val"] = _check_unique(
            "C3_val", [it.prompt for t in suite_c3.tasks for it in t.val]
        )
        buckets["C3_test"] = _check_unique(
            "C3_test", [it.prompt for t in suite_c3.tasks for it in t.test]
        )
        for t in suite_c3.tasks:
            _check_split_continuations(f"C3_{t.task_id}", {"train": t.train, "val": t.val, "test": t.test})

    # Intentional same-split C1 == C3 equivalence pairs (cross-split C1 vs C3 IS audited!)
    intentional_same_split = {
        frozenset(("C1_train", "C3_train")),
        frozenset(("C1_val", "C3_val")),
        frozenset(("C1_test", "C3_test")),
    }

    bnames = list(buckets.keys())
    for i in range(len(bnames)):
        for j in range(i + 1, len(bnames)):
            if frozenset((bnames[i], bnames[j])) in intentional_same_split:
                continue
            inter = buckets[bnames[i]] & buckets[bnames[j]]
            if inter:
                overlaps[f"{bnames[i]}__vs__{bnames[j]}"] = len(inter)

    if prefix_cue_hits > 0:
        overlaps["synthetic_prefix_cue_hits"] = int(prefix_cue_hits)
    if missing_near_miss_anchors > 0:
        overlaps["missing_near_miss_anchors"] = int(missing_near_miss_anchors)
    if missing_task_prompt_anchors > 0:
        overlaps["missing_task_prompt_anchors"] = int(missing_task_prompt_anchors)

    total_overlap = sum(overlaps.values()) + sum(intra_dups.values())
    report = {
        # Described, not a failure: the registered audit compares continuations within a task only.
        "cross_task_shared_continuations": {
            name: cross_task_shared_continuations(suite.tasks)
            for name, suite in (("suite_c1", suite_c1), ("suite_c2", suite_c2))
            if suite is not None
        },
        "total_overlap": int(total_overlap),
        "zero_leakage_pass": bool(total_overlap == 0),
        "overlaps": overlaps,
        "intra_split_duplicates": intra_dups,
        "prefix_cue_hits": int(prefix_cue_hits),
        "missing_near_miss_anchors": int(missing_near_miss_anchors),
        "missing_task_prompt_anchors": int(missing_task_prompt_anchors),
        "bucket_sizes": {k: len(v) for k, v in buckets.items()},
    }
    if strict and total_overlap > 0:
        raise AssertionError(
            f"Paper 4 SHA-256 zero-leakage audit FAILED: overlaps={overlaps}, intra_dups={intra_dups}"
        )
    return report


__all__ = [
    "NearMissProbeItem",
    "StressTaskSpec",
    "SuiteC1Stream",
    "SuiteC2Stream",
    "SuiteC3Stream",
    "build_suite_c1_stream",
    "build_suite_c2_stream",
    "build_suite_c3_stream",
    "cross_task_shared_continuations",
    "move_fixed_openings",
    "verify_p4_zero_leakage",
]
