"""Helpers for genome and gene crossover policies."""

from __future__ import annotations

import random
from typing import Optional, Tuple

EPSILON = 1e-12


def _parent_weights_from_fitness(fitness1: Optional[float], fitness2: Optional[float]) -> Optional[Tuple[float, float]]:
    if fitness1 is None or fitness2 is None:
        return None
    try:
        f1 = float(fitness1)
        f2 = float(fitness2)
    except Exception:
        return None

    minimum = min(f1, f2)
    if minimum <= 0.0:
        shift = abs(minimum) + 1.0
        f1 += shift
        f2 += shift

    total = f1 + f2
    if abs(total) < EPSILON:
        return None
    return f1 / total, f2 / total


def combine_connection_weights(weight1: float, weight2: float, method: str = 'random',
                               fitness1: Optional[float] = None, fitness2: Optional[float] = None) -> float:
    method = str(method or 'random').strip().lower()
    if method == 'average':
        return (weight1 + weight2) / 2.0
    if method == 'blend':
        return random.uniform(min(weight1, weight2), max(weight1, weight2))
    if method == 'extended_blend':
        alpha = random.uniform(-0.5, 1.5)
        return weight1 * alpha + weight2 * (1.0 - alpha)
    if method == 'fitness_weighted':
        parent_weights = _parent_weights_from_fitness(fitness1, fitness2)
        if parent_weights is not None:
            p1, p2 = parent_weights
            return weight1 * p1 + weight2 * p2
    return weight1 if random.random() > 0.5 else weight2


def pick_fitter_parent(genome1, genome2):
    fitness1 = getattr(genome1, 'fitness', None)
    fitness2 = getattr(genome2, 'fitness', None)
    if fitness1 is None and fitness2 is None:
        return random.sample([genome1, genome2], 2)
    if fitness1 is None:
        return genome2, genome1
    if fitness2 is None:
        return genome1, genome2
    if fitness1 > fitness2:
        return genome1, genome2
    if fitness2 > fitness1:
        return genome2, genome1
    return random.sample([genome1, genome2], 2)
