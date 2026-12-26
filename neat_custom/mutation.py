"""Mutation scheduling helpers shared by genome and reporting code."""

from __future__ import annotations

import math
from typing import Optional

from neat_custom.mutation_context import MutationContext


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def boost_probability(probability: float, factor: float) -> float:
    probability = clamp01(float(probability))
    factor = max(1.0, float(factor))
    return 1.0 - math.pow(1.0 - probability, factor)


def smoothstep(x: float) -> float:
    x = clamp01(float(x))
    return x * x * (3.0 - 2.0 * x)


def rejuvenation_progress(context: Optional[MutationContext]) -> float:
    if context is None or not context.in_rejuvenation_window or context.rejuvenation_start_generation is None:
        return 0.0
    start = int(context.rejuvenation_start_generation)
    if context.rejuvenation_until_generation is not None and int(context.rejuvenation_until_generation) > start:
        window_len = max(1, int(context.rejuvenation_until_generation) - start)
        return clamp01((int(context.generation) - start) / float(window_len))
    return clamp01((int(context.generation) - start) / 10.0)


def parameter_mutation_factor(config, context: Optional[MutationContext]) -> float:
    if context is None or not context.in_rejuvenation_window:
        return 1.0
    max_factor = max(1.0, float(getattr(config, 'rejuvenation_mutation_multiplier', 1.0)))
    progress = rejuvenation_progress(context)
    return 1.0 + (max_factor - 1.0) * smoothstep(progress)


def structural_mutation_factor(config, parameter_factor: float) -> float:
    structural_cap = float(getattr(config, 'rejuvenation_structural_cap', 2.0))
    return min(parameter_factor, max(1.0, structural_cap))


def effective_enabled_mutation_rate(config, num_connections: int, context: Optional[MutationContext]):
    mode = str(getattr(config, 'enabled_mutate_mode', 'rejuvenation_only')).strip().lower()
    base_rate = float(getattr(config, 'enabled_mutate_rate', 0.0))

    if mode in ('never', 'off', 'false', '0', 'no'):
        effective_rate = 0.0
        effective_mode = 'never'
    elif mode in ('rejuvenation_only', 'rejuvenation', 'stagnation_only'):
        effective_rate = base_rate if (context is not None and context.in_rejuvenation_window) else 0.0
        effective_mode = 'rejuvenation_only'
    else:
        effective_rate = base_rate
        effective_mode = 'always'

    cap_expected_flips = float(getattr(config, 'enabled_mutate_cap_expected_flips', 0.25))
    nconns = max(1, int(num_connections))
    effective_rate = min(effective_rate, cap_expected_flips / float(nconns))

    debug = {
        'gen': int(getattr(context, 'generation', 0) if context is not None else 0),
        'mode_cfg': mode,
        'mode_effective': effective_mode,
        'in_rejuvenation': bool(context.in_rejuvenation_window) if context is not None else False,
        'base_enabled_rate': base_rate,
        'eff_enabled_rate': effective_rate,
        'nconns': nconns,
        'expected_flips': effective_rate * float(nconns),
        'cap_expected_flips': cap_expected_flips,
    }
    return effective_rate, debug
