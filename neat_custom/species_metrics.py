"""Shared helpers for derived species runtime state and intervention windows."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional, Tuple

from neat_custom.mutation import parameter_mutation_factor, rejuvenation_progress
from neat_custom.mutation_context import MutationContext


@dataclass(frozen=True)
class SpeciesRuntimeMetrics:
    """Derived per-generation species state used by reporting and evolution logic."""

    generation: int
    last_improved_generation: int
    stagnant_generations: int
    rejuvenation_enabled: bool
    in_rejuvenation_window: bool
    rejuvenation_start_generation: Optional[int]
    rejuvenation_until_generation: Optional[int]
    rejuvenation_generations_left: int
    rejuvenation_baseline: Optional[float]
    rejuvenation_baseline_mode: Optional[str]
    cooldown_generations_remaining: Optional[int]
    pso_eligibility_generations_remaining: Optional[int]
    current_phase: Optional[str]
    current_phase_start_generation: Optional[int]
    current_phase_until_generation: Optional[int]
    generations_until_rejuvenation: int
    mutation_context: MutationContext
    estimated_rejuvenation_progress: float
    estimated_parameter_mutation_factor: float


def _safe_generation_int(value, fallback=0):
    try:
        return int(value)
    except Exception:
        return int(fallback)


def ensure_species_runtime_state(species, generation=0):
    """Backfill and normalize per-species lifecycle fields.

    A species' stagnation age must never exceed its biological age.  Older
    checkpoints, manual state edits, or species-object reuse can leave
    ``last_improved_gen`` older than ``created``; that makes tables show
    impossible states such as age=116 but stag=162 and can prematurely trigger
    rejuvenation/PSO/pruning.  Clamp the improvement marker into the valid
    [created, generation] range whenever runtime state is touched.
    """
    generation = _safe_generation_int(generation, 0)

    created = _safe_generation_int(getattr(species, 'created', generation), generation)
    if created > generation:
        created = generation
    species.created = created

    raw_last_improved = getattr(
        species,
        'last_improved_gen',
        getattr(species, 'last_improved', created),
    )
    last_improved = _safe_generation_int(raw_last_improved, created)
    if last_improved < created:
        last_improved = created
    elif last_improved > generation:
        last_improved = generation

    species.last_improved = last_improved
    species.last_improved_gen = last_improved
    species.fitness_history = getattr(species, 'fitness_history', [])
    species.best_fitness = getattr(species, 'best_fitness', -sys.float_info.max)
    species.fitness_ema = getattr(species, 'fitness_ema', None)
    species.rejuvenation_active = getattr(species, 'rejuvenation_active', False)
    species.rejuvenation_start_gen = getattr(species, 'rejuvenation_start_gen', None)
    species.rejuvenation_until = getattr(species, 'rejuvenation_until', None)
    species.rejuvenation_baseline = getattr(species, 'rejuvenation_baseline', None)
    species.rejuvenation_baseline_mode = getattr(species, 'rejuvenation_baseline_mode', None)
    species.rejuvenation_cooldown_until = getattr(species, 'rejuvenation_cooldown_until', None)
    species.pso_eligibility_until = getattr(species, 'pso_eligibility_until', None)
    species.post_pso_cooldown_start = getattr(species, 'post_pso_cooldown_start', None)
    species.post_pso_cooldown_until = getattr(species, 'post_pso_cooldown_until', None)
    species.intervention_sequence_active = getattr(species, 'intervention_sequence_active', False)
    return species



def species_best_source(species, eps: float = 1e-12) -> str:
    """Return whether a species' historical best is represented by current members.

    ``species.best_fitness`` is intentionally a per-species historical record.
    It does not follow a genome if speciation later assigns that genome or its
    descendants to a different species.  This helper is for diagnostics only:

    - ``"current"`` means at least one current member is at the historical best.
    - ``"history"`` means the species table's ``best`` value is an older record
      that is no longer matched by the current members.
    - ``""`` means there is no usable historical best yet.
    """
    try:
        best = float(getattr(species, 'best_fitness'))
    except Exception:
        return ''
    if best <= -sys.float_info.max / 2:
        return ''

    members = getattr(species, 'members', {}) or {}
    current_best = None
    for genome in members.values():
        fitness = getattr(genome, 'fitness', None)
        if fitness is None:
            continue
        try:
            fitness = float(fitness)
        except Exception:
            continue
        if current_best is None or fitness > current_best:
            current_best = fitness

    if current_best is None:
        return 'history'
    return 'current' if current_best >= best - float(eps) else 'history'

def species_last_improved_generation(species, generation: int = 0) -> int:
    ensure_species_runtime_state(species, generation)
    value = getattr(species, 'last_improved_gen', getattr(species, 'last_improved', generation))
    try:
        return int(value)
    except Exception:
        return int(generation)


def species_stagnant_generations(species, generation: int) -> int:
    return int(generation) - species_last_improved_generation(species, generation)


def effective_rejuvenation_after(stagnation_config) -> int:
    max_stagnation = int(getattr(stagnation_config, 'max_stagnation', 15))
    configured = getattr(stagnation_config, 'rejuvenation_after', None)
    if configured is None:
        return max_stagnation
    try:
        effective = int(configured)
    except Exception:
        effective = max_stagnation
    return max_stagnation if effective <= 0 else effective


def effective_rejuvenation_cooldown(stagnation_config) -> int:
    configured = getattr(stagnation_config, 'rejuvenation_cooldown', None)
    fallback = effective_rejuvenation_after(stagnation_config)
    if configured is None:
        return fallback
    try:
        cooldown = int(configured)
    except Exception:
        cooldown = fallback
    return 0 if cooldown < 0 else cooldown


def effective_post_pso_cooldown(local_optimization_config, stagnation_config) -> int:
    configured = getattr(local_optimization_config, 'post_pso_cooldown_generations', None)
    if configured is None:
        return effective_rejuvenation_cooldown(stagnation_config)
    try:
        cooldown = int(configured)
    except Exception:
        cooldown = effective_rejuvenation_cooldown(stagnation_config)
    return 0 if cooldown < 0 else cooldown


def effective_pso_window_generations(local_optimization_config) -> int:
    configured = getattr(local_optimization_config, 'pso_window_generations', 3)
    try:
        window = int(configured)
    except Exception:
        window = 3
    return max(0, window)


def in_rejuvenation_window(species, generation: int) -> bool:
    ensure_species_runtime_state(species, generation)
    if not bool(species.rejuvenation_active):
        return False
    if species.rejuvenation_until is None:
        return True
    return int(generation) < int(species.rejuvenation_until)


def in_post_rejuvenation_cooldown(species, generation: int) -> bool:
    ensure_species_runtime_state(species, generation)
    cooldown_until = getattr(species, 'rejuvenation_cooldown_until', None)
    if cooldown_until is None:
        return False
    return int(generation) < int(cooldown_until)


def in_post_pso_cooldown(species, generation: int) -> bool:
    ensure_species_runtime_state(species, generation)
    cooldown_until = getattr(species, 'post_pso_cooldown_until', None)
    if cooldown_until is None:
        return False
    return int(generation) < int(cooldown_until)


def in_any_intervention_cooldown(species, generation: int) -> bool:
    return in_post_rejuvenation_cooldown(species, generation) or in_post_pso_cooldown(species, generation)


def in_pso_eligibility_window(species, generation: int) -> bool:
    ensure_species_runtime_state(species, generation)
    if in_rejuvenation_window(species, generation):
        return False
    if in_any_intervention_cooldown(species, generation):
        return False
    eligibility_until = getattr(species, 'pso_eligibility_until', None)
    if eligibility_until is None:
        return False
    return int(generation) < int(eligibility_until)


def pso_eligibility_remaining(species, generation: int) -> Optional[int]:
    ensure_species_runtime_state(species, generation)
    eligibility_until = getattr(species, 'pso_eligibility_until', None)
    if eligibility_until is None:
        return None
    try:
        eligibility_until = int(eligibility_until)
    except Exception:
        return None
    if eligibility_until <= int(generation):
        return None
    return max(0, eligibility_until - int(generation))


def current_intervention_phase(species, generation: int) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """Return the active intervention phase name and its [start, until) bounds."""
    ensure_species_runtime_state(species, generation)

    if in_rejuvenation_window(species, generation):
        start = getattr(species, 'rejuvenation_start_gen', None)
        until = getattr(species, 'rejuvenation_until', None)
        return 'REJ', (int(start) if start is not None else None), (int(until) if until is not None else None)

    cooldown_until = getattr(species, 'rejuvenation_cooldown_until', None)
    if cooldown_until is not None:
        try:
            cooldown_until = int(cooldown_until)
        except Exception:
            cooldown_until = None
    if cooldown_until is not None and int(generation) < cooldown_until:
        start = getattr(species, 'rejuvenation_until', None)
        return 'CD1', (int(start) if start is not None else None), cooldown_until

    eligibility_until = getattr(species, 'pso_eligibility_until', None)
    if eligibility_until is not None:
        try:
            eligibility_until = int(eligibility_until)
        except Exception:
            eligibility_until = None
    if eligibility_until is not None and int(generation) < eligibility_until:
        start = getattr(species, 'rejuvenation_cooldown_until', None)
        if start is None:
            start = getattr(species, 'rejuvenation_until', None)
        return 'RDY', (int(start) if start is not None else None), eligibility_until

    cooldown2_until = getattr(species, 'post_pso_cooldown_until', None)
    if cooldown2_until is not None:
        try:
            cooldown2_until = int(cooldown2_until)
        except Exception:
            cooldown2_until = None
    if cooldown2_until is not None and int(generation) < cooldown2_until:
        start = getattr(species, 'post_pso_cooldown_start', None)
        if start is None:
            start = int(cooldown2_until) - max(0, cooldown2_until - int(generation))
        return 'CD2', (int(start) if start is not None else None), cooldown2_until

    return None, None, None


# Backward-compatible alias used by earlier code paths and docs.
def awaiting_post_rejuvenation_pso(species, generation: int) -> bool:
    return in_pso_eligibility_window(species, generation)


def cooldown_remaining(species, generation: int) -> Optional[int]:
    ensure_species_runtime_state(species, generation)
    active_until = None
    for attr_name in ('rejuvenation_cooldown_until', 'post_pso_cooldown_until'):
        value = getattr(species, attr_name, None)
        if value is None:
            continue
        try:
            value = int(value)
        except Exception:
            continue
        if value <= int(generation):
            continue
        if active_until is None or value > active_until:
            active_until = value

    if active_until is None:
        return None
    return max(0, int(active_until) - int(generation))


def clear_rejuvenation_state(species, *, clear_cooldown: bool = False) -> None:
    """Reset rejuvenation-window state on a species in place."""
    species.rejuvenation_active = False
    species.rejuvenation_until = None
    species.rejuvenation_start_gen = None
    species.rejuvenation_baseline = None
    species.rejuvenation_baseline_mode = None
    if clear_cooldown:
        species.rejuvenation_cooldown_until = None


def clear_pso_intervention_state(species, *, clear_eligibility: bool = True, clear_post_cooldown: bool = False, clear_sequence: bool = False) -> None:
    """Reset PSO-specific intervention state on a species in place."""
    if clear_eligibility:
        species.pso_eligibility_until = None
    if clear_post_cooldown:
        species.post_pso_cooldown_start = None
        species.post_pso_cooldown_until = None
    if clear_sequence:
        species.intervention_sequence_active = False


def start_rejuvenation_window(species, generation: int, generations: int, baseline: Optional[float], mode: Optional[str]) -> None:
    """Start a rejuvenation window for a species in place."""
    species.intervention_sequence_active = True
    species.rejuvenation_active = True
    species.rejuvenation_start_gen = int(generation)
    species.rejuvenation_until = int(generation) + int(generations)
    species.rejuvenation_baseline = baseline
    species.rejuvenation_baseline_mode = mode
    species.rejuvenation_cooldown_until = None
    species.pso_eligibility_until = None
    species.post_pso_cooldown_start = None
    species.post_pso_cooldown_until = None


def start_pso_eligibility_window(
    species,
    generation: int,
    cooldown_generations: int = 0,
    window_generations: int = 0,
) -> Tuple[Optional[int], Optional[int]]:
    """End rejuvenation, apply cooldown 1, and create a time-limited PSO eligibility window."""
    clear_rejuvenation_state(species, clear_cooldown=False)
    species.post_pso_cooldown_start = None
    species.post_pso_cooldown_until = None

    cooldown_generations = max(0, int(cooldown_generations))
    window_generations = max(0, int(window_generations))

    cooldown_until = None
    if cooldown_generations > 0:
        species.rejuvenation_cooldown_until = int(generation) + cooldown_generations
        cooldown_until = species.rejuvenation_cooldown_until
    else:
        species.rejuvenation_cooldown_until = None

    eligibility_until = None
    if window_generations > 0:
        species.pso_eligibility_until = int(generation) + cooldown_generations + window_generations
        eligibility_until = species.pso_eligibility_until
    else:
        species.pso_eligibility_until = None

    return cooldown_until, eligibility_until


def start_post_pso_cooldown(species, generation: int, cooldown_generations: int = 0) -> Optional[int]:
    """Finish a PSO attempt for a species and optionally start cooldown 2."""
    ensure_species_runtime_state(species, generation)
    species.pso_eligibility_until = None
    species.rejuvenation_cooldown_until = None
    species.post_pso_cooldown_start = int(generation)
    cooldown_generations = max(0, int(cooldown_generations))
    if cooldown_generations > 0:
        species.post_pso_cooldown_until = int(generation) + cooldown_generations
        return species.post_pso_cooldown_until
    species.post_pso_cooldown_until = None
    return None



def clear_expired_intervention_sequence(species, generation: int) -> bool:
    """Clear a completed intervention sequence once all windows have expired.

    Rejuvenation starts a rescue sequence that can flow through CD1, RDY, and
    CD2. While any phase is active, the sequence blocks a new rejuvenation
    cycle. Once RDY expires unused, or CD2 expires after a PSO attempt, the
    sequence is complete. Stagnation policy can then either prune an
    unprotected stale species or let a species_elitism-protected species start
    another rescue cycle.

    Returns True when stale sequence state was cleared.
    """
    ensure_species_runtime_state(species, generation)
    generation = int(generation)

    # Expired rejuvenation windows must be advanced into CD1/RDY by the normal
    # lifecycle transition logic before any sequence cleanup can happen.
    if bool(getattr(species, 'rejuvenation_active', False)):
        return False

    if (
        in_post_rejuvenation_cooldown(species, generation)
        or in_pso_eligibility_window(species, generation)
        or in_post_pso_cooldown(species, generation)
    ):
        return False

    if not bool(getattr(species, 'intervention_sequence_active', False)):
        return False

    def _expired(attr_name: str) -> bool:
        value = getattr(species, attr_name, None)
        if value is None:
            return False
        try:
            return int(value) <= generation
        except Exception:
            return True

    if _expired('rejuvenation_cooldown_until'):
        species.rejuvenation_cooldown_until = None
    if _expired('pso_eligibility_until'):
        species.pso_eligibility_until = None
    if _expired('post_pso_cooldown_until'):
        species.post_pso_cooldown_start = None
        species.post_pso_cooldown_until = None

    species.intervention_sequence_active = False
    return True


def species_mutation_context(species, generation: int) -> MutationContext:
    """Build the mutation context for a species at a specific generation."""
    active = in_rejuvenation_window(species, generation)
    start_generation = getattr(species, 'rejuvenation_start_gen', None)
    until_generation = getattr(species, 'rejuvenation_until', None)
    return MutationContext(
        generation=int(generation),
        rejuvenated=bool(active),
        rejuvenation_start_generation=int(start_generation) if (active and start_generation is not None) else None,
        rejuvenation_until_generation=int(until_generation) if (active and until_generation is not None) else None,
    )


def species_runtime_metrics(species, generation: int, stagnation_config=None, genome_config=None) -> SpeciesRuntimeMetrics:
    """Return a single derived runtime snapshot for a species."""
    ensure_species_runtime_state(species, generation)

    generation = int(generation)
    rejuvenation_enabled = bool(getattr(stagnation_config, 'rejuvenation_enabled', False)) if stagnation_config is not None else False
    last_improved_generation = species_last_improved_generation(species, generation)
    stagnant_generations = generation - last_improved_generation
    in_window = in_rejuvenation_window(species, generation)
    cooldown_generations_remaining = cooldown_remaining(species, generation)
    pso_eligible = in_pso_eligibility_window(species, generation)
    pso_eligibility_generations_remaining = pso_eligibility_remaining(species, generation)
    current_phase, current_phase_start_generation, current_phase_until_generation = current_intervention_phase(species, generation)
    start_generation = getattr(species, 'rejuvenation_start_gen', None)
    until_generation = getattr(species, 'rejuvenation_until', None)

    if rejuvenation_enabled and in_window and until_generation is not None:
        rejuvenation_generations_left = max(0, int(until_generation) - generation)
    elif rejuvenation_enabled and in_window and start_generation is not None:
        default_generations = int(getattr(stagnation_config, 'rejuvenation_generations', 6)) if stagnation_config is not None else 6
        rejuvenation_generations_left = max(0, int(start_generation) + default_generations - generation)
    else:
        rejuvenation_generations_left = 0

    if rejuvenation_enabled:
        if in_window:
            generations_until_rejuvenation = 0
        else:
            rejuvenation_after = effective_rejuvenation_after(stagnation_config)
            raw = max(0, int(rejuvenation_after) - stagnant_generations)
            if cooldown_generations_remaining is None and not pso_eligible:
                generations_until_rejuvenation = raw
            elif pso_eligible:
                generations_until_rejuvenation = 0
            else:
                generations_until_rejuvenation = max(raw, int(cooldown_generations_remaining))
    else:
        generations_until_rejuvenation = 0

    context = species_mutation_context(species, generation)
    progress = rejuvenation_progress(context) if in_window else 0.0
    estimated_factor = parameter_mutation_factor(genome_config, context) if (in_window and genome_config is not None) else 1.0

    return SpeciesRuntimeMetrics(
        generation=generation,
        last_improved_generation=last_improved_generation,
        stagnant_generations=stagnant_generations,
        rejuvenation_enabled=rejuvenation_enabled,
        in_rejuvenation_window=in_window,
        rejuvenation_start_generation=int(start_generation) if start_generation is not None else None,
        rejuvenation_until_generation=int(until_generation) if until_generation is not None else None,
        rejuvenation_generations_left=rejuvenation_generations_left,
        rejuvenation_baseline=(getattr(species, 'rejuvenation_baseline', None) if in_window else None),
        rejuvenation_baseline_mode=(getattr(species, 'rejuvenation_baseline_mode', None) if in_window else None),
        cooldown_generations_remaining=(cooldown_generations_remaining if (cooldown_generations_remaining is not None and cooldown_generations_remaining > 0 and not in_window) else None),
        pso_eligibility_generations_remaining=(pso_eligibility_generations_remaining if (pso_eligibility_generations_remaining is not None and pso_eligibility_generations_remaining > 0) else None),
        current_phase=current_phase,
        current_phase_start_generation=current_phase_start_generation,
        current_phase_until_generation=current_phase_until_generation,
        generations_until_rejuvenation=generations_until_rejuvenation,
        mutation_context=context,
        estimated_rejuvenation_progress=progress,
        estimated_parameter_mutation_factor=estimated_factor,
    )
