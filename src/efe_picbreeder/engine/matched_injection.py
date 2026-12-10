"""Flat control arm with the cascading arm's injection events but no refinement bursts.

In the Phase 12C comparison the cascading arm differs from the flat arm in two ways: its bursts
refine a stepping stone with an inner loop, and each burst event injects genomes (the refined elite,
mutated children and crossover hybrids) into the outer population. :class:`MatchedInjectionFlatRunner`
keeps the second and removes the first: at the outer generations listed in ``injection_schedule``
(the cascading arm's burst generations) it injects the same number and kind of genomes, built from
the top elite of one of its own archive niches without any refinement. It spends no burst
evaluations, so it runs the flat arm's matched number of generations.
"""

from __future__ import annotations

from typing import Any, Sequence

from efe_picbreeder.cppn import Genome
from efe_picbreeder.engine.branching_archive import NicheEntry
from efe_picbreeder.engine.cascading_exaptation import (
    BurstEventRecord,
    CascadingExaptationRunner,
)


class MatchedInjectionFlatRunner(CascadingExaptationRunner):
    """Flat branching with unrefined archive-elite injection on a fixed schedule."""

    def __init__(self, *args: Any, injection_schedule: Sequence[int], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.injection_schedule: list[int] = sorted({int(g) for g in injection_schedule})
        self._schedule_set: set[int] = set(self.injection_schedule)

    def _select_burst_candidate(self, gen: int) -> tuple[str, NicheEntry, float] | None:
        """Fire exactly at scheduled generations; pick the niche the cascading trigger rule would.

        The candidate is the niche with the largest trigger value among niches not yet used for an
        injection (falling back to all niches once every niche has been used). No threshold or
        cooldown applies: the schedule, copied from the treatment, decides when.
        """
        if int(gen) not in self._schedule_set:
            return None
        best: tuple[str, NicheEntry, float] | None = None
        for allow_reuse in (False, True):
            for concept, bucket in self.archive.niches.items():
                if not bucket or (not allow_reuse and concept in self.bursted_concepts):
                    continue
                top = bucket[0]
                val = max(self._entry_trigger_value(e) for e in bucket)
                if best is None or (val, top.eot_margin, top.u_eot) > (best[2], best[1].eot_margin, best[1].u_eot):
                    best = (concept, top, val)
            if best is not None:
                return best
        return None

    def _run_and_integrate_burst(
        self,
        gen: int,
        target_concept: str,
        stepping_entry: NicheEntry,
        trigger_val: float,
        verbose: bool = True,
    ) -> tuple[BurstEventRecord, Genome, None]:
        """Return the unrefined archive elite for injection; spends no evaluations."""
        elite = stepping_entry.genome.clone()
        if self.lineage.get(elite.genome_id) is None:
            self.lineage.register_initial([elite], generation=int(gen))
        # Same branching-priority reset the treatment applies to a burst niche, so that only the
        # refinement differs between the arms.
        if self.casc_cfg.reset_niche_branch_count_on_burst and target_concept in self.archive.branch_counts:
            self.archive.branch_counts[target_concept] = int(min(self.archive.branch_counts.values(), default=0))
        self.bursted_concepts.add(target_concept)
        self._last_burst_gen = int(gen)

        elitism_guard = min(max(0, int(self.cfg.neat.elitism)), int(self.cfg.evolution.pop_size))
        max_replaceable = max(0, int(self.cfg.evolution.pop_size) - elitism_guard)
        planned_inject = min(
            max_replaceable,
            (1 if self.casc_cfg.burst_inject_exact else 0)
            + max(0, int(self.casc_cfg.burst_inject_children))
            + max(0, int(self.casc_cfg.burst_inject_crossovers)),
        )
        u_det = float(stepping_entry.u_detail_eot) if stepping_entry.u_detail_eot is not None else 0.0
        n_nodes = len(elite.nodes)
        n_conns = len(elite.enabled_connections())
        event = BurstEventRecord(
            burst_id=len(self.burst_events) + 1,
            outer_gen=int(gen),
            target_concept=str(target_concept),
            trigger_metric=self.casc_cfg.burst_trigger_metric,
            trigger_value=float(trigger_val),
            source_genome_id=int(elite.genome_id),
            source_eot_margin=float(stepping_entry.eot_margin),
            source_u_eot=float(stepping_entry.u_eot),
            source_ancestry_burst_tags=[],
            refined_genome_id=int(elite.genome_id),
            before_u_detail_eot=u_det,
            after_u_detail_eot=u_det,
            u_detail_eot_gain=0.0,
            before_raw_detail_margin=0.0,
            after_raw_detail_margin=0.0,
            refined_outer_best_concept=str(target_concept),
            refined_outer_eot_margin=float(stepping_entry.eot_margin),
            refined_outer_target_margin=float(stepping_entry.eot_margin),
            refined_outer_u_eot=float(stepping_entry.u_eot),
            before_nodes=n_nodes,
            before_conns=n_conns,
            after_nodes=n_nodes,
            after_conns=n_conns,
            burst_evals=0,
            wall_time_s=0.0,
            injected_into_archive=False,
            injected_pop_count=planned_inject,
        )
        self.burst_events.append(event)
        if verbose:
            print(
                f"  >>> [MATCHED INJECTION #{event.burst_id} @ Gen {gen}] concept='{target_concept}' "
                f"unrefined elite {elite.genome_id} (no burst evaluations)",
                flush=True,
            )
        return event, elite, None
