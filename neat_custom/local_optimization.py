"""Selective local optimization helpers for Phase 2 evolution."""

from __future__ import annotations

import os
import copy
import random
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from neat_custom.config import ConfigParameter, write_pretty_params
from neat_custom.species_metrics import (
    effective_post_pso_cooldown,
    effective_pso_window_generations,
    effective_rejuvenation_after,
    effective_rejuvenation_cooldown,
    ensure_species_runtime_state,
    in_post_pso_cooldown,
    in_post_rejuvenation_cooldown,
    in_pso_eligibility_window,
    in_rejuvenation_window,
    species_stagnant_generations,
    start_post_pso_cooldown,
    start_pso_eligibility_window,
)


class LocalOptimizationConfig(object):
    """Configuration for optional post-evaluation local optimization.

    The high-level preset fields are intentionally researcher-facing:

    - ``trigger_policy`` controls which trigger family is enabled.
    - ``budget_level`` is a simple integer: the maximum number of genomes
      that may receive local optimization in one generation.
    - ``pso_strength`` controls the size/strength of each PSO refinement.
    - ``confirmation_policy`` controls how conservative Lamarckian write-back is.

    Presets are applied first, then any explicitly provided low-level values
    still win for backward compatibility.
    """

    _params = [
        ConfigParameter('enabled', bool, False),
        ConfigParameter('optimizer', str, 'pso'),
        ConfigParameter('topology_view', str, 'active'),
        ConfigParameter('trigger_policy', str, 'custom'),
        ConfigParameter('budget_level', str, 'custom'),
        ConfigParameter('pso_strength', str, 'custom'),
        ConfigParameter('confirmation_policy', str, 'custom'),
        ConfigParameter('elite_plateau_enabled', bool, True),
        ConfigParameter('elite_plateau_generations', int, 5),
        ConfigParameter('elite_candidates', int, 2),
        ConfigParameter('stagnating_species_enabled', bool, True),
        ConfigParameter('stagnating_species_generations', int, 10),
        ConfigParameter('stagnating_species_candidates', int, 1),
        ConfigParameter('stagnating_species_random_candidates', int, 0),
        ConfigParameter('stagnating_species_requires_rejuvenation_failure', bool, False),
        ConfigParameter('pso_window_generations', int, 3),
        ConfigParameter('post_pso_cooldown_generations', int, None),
        ConfigParameter('innovation_survival_enabled', bool, True),
        ConfigParameter('innovation_survival_generations', int, 3),
        ConfigParameter('innovation_candidates', int, 1),
        ConfigParameter('improvement_rate_drop_enabled', bool, False),
        ConfigParameter('improvement_rate_drop_generations', int, 5),
        ConfigParameter('improvement_rate_drop_threshold', float, 0.0),
        ConfigParameter('improvement_rate_drop_cooldown_generations', int, 0),
        ConfigParameter('improvement_rate_drop_respects_species_lifecycle', bool, True),
        ConfigParameter('improvement_drop_candidates', int, 2),

        # Researcher-facing aliases for the older improvement_rate_drop_* trigger.
        # These names describe the actual intent more clearly: a low-priority
        # fallback when population-best fitness has plateaued globally.
        ConfigParameter('global_plateau_enabled', bool, None),
        ConfigParameter('global_plateau_patience', int, None),
        ConfigParameter('global_plateau_min_improvement', float, None),
        ConfigParameter('global_plateau_cooldown', int, None),
        ConfigParameter('global_plateau_candidates', int, None),
        ConfigParameter('global_plateau_respects_species_lifecycle', bool, None),

        # Periodic/exploratory PSO. This is intentionally separate from the
        # species rescue lifecycle: it gives PSO regular but budgeted chances to
        # test weight potential in non-elite or newly changed structures.
        ConfigParameter('periodic_enabled', bool, False),
        ConfigParameter('periodic_every_generations', int, 5),
        ConfigParameter('periodic_candidates', int, 1),
        ConfigParameter('periodic_candidate_policy', str, 'species_stratified'),
        ConfigParameter('periodic_include_elites', bool, False),
        ConfigParameter('periodic_exclude_recently_optimized', bool, True),
        ConfigParameter('periodic_genome_cooldown', int, 10),
        ConfigParameter('fresh_structure_max_age', int, 1),

        ConfigParameter('max_genomes_per_generation', int, 2),
        ConfigParameter('max_genomes_per_species', int, 1),
        ConfigParameter('max_evaluations_per_generation', int, 200),
        ConfigParameter('swarm_size', int, 8),
        ConfigParameter('iterations', int, 5),
        ConfigParameter('inertia', float, 0.7),
        ConfigParameter('cognitive_coefficient', float, 1.4),
        ConfigParameter('social_coefficient', float, 1.4),
        ConfigParameter('initialization_sigma', float, 0.5),
        ConfigParameter('evaluation_repeats', int, 1),
        ConfigParameter('confirmation_runs', int, 1),
        ConfigParameter('commit_margin', float, 0.0),
        ConfigParameter('random_seed', int, None),
    ]

    def __init__(self, params: dict):
        explicit_names = set(params.keys())
        for param in self._params:
            setattr(self, param.name, param.interpret(params))

        unknown_list = [x for x in params if x not in {p.name for p in self._params}]
        if unknown_list:
            if len(unknown_list) > 1:
                raise NameError('Unknown configuration items:\n' + '\n\t'.join(unknown_list))
            raise NameError(f'Unknown configuration item {unknown_list[0]!s}')

        self.optimizer = str(self.optimizer).strip().lower()
        self.topology_view = self._normalize_topology_view(self.topology_view)
        self.trigger_policy = self._normalize_trigger_policy(self.trigger_policy)
        self.budget_level = self._normalize_budget_level(self.budget_level)
        self.pso_strength = self._normalize_pso_strength(self.pso_strength)
        self.confirmation_policy = self._normalize_confirmation_policy(self.confirmation_policy)
        self.periodic_candidate_policy = self._normalize_periodic_candidate_policy(self.periodic_candidate_policy)

        self._apply_presets(explicit_names)
        self._apply_global_plateau_aliases(explicit_names)

        self.elite_candidates = max(0, int(self.elite_candidates))
        self.stagnating_species_candidates = max(0, int(self.stagnating_species_candidates))
        self.stagnating_species_random_candidates = max(0, int(self.stagnating_species_random_candidates))
        self.innovation_candidates = max(0, int(self.innovation_candidates))
        self.improvement_drop_candidates = max(0, int(self.improvement_drop_candidates))
        self.periodic_every_generations = max(1, int(self.periodic_every_generations))
        self.periodic_candidates = max(0, int(self.periodic_candidates))
        self.periodic_genome_cooldown = max(0, int(self.periodic_genome_cooldown))
        self.fresh_structure_max_age = max(1, int(self.fresh_structure_max_age))
        self.max_genomes_per_generation = max(0, int(self.max_genomes_per_generation))
        self.max_genomes_per_species = max(0, int(self.max_genomes_per_species))
        self.max_evaluations_per_generation = max(0, int(self.max_evaluations_per_generation))
        self.swarm_size = max(1, int(self.swarm_size))
        self.iterations = max(0, int(self.iterations))
        self.evaluation_repeats = max(1, int(self.evaluation_repeats))
        self.confirmation_runs = max(1, int(self.confirmation_runs))
        self.elite_plateau_generations = max(1, int(self.elite_plateau_generations))
        self.stagnating_species_generations = max(1, int(self.stagnating_species_generations))
        self.innovation_survival_generations = max(1, int(self.innovation_survival_generations))
        self.pso_window_generations = max(0, int(self.pso_window_generations))
        self.improvement_rate_drop_generations = max(1, int(self.improvement_rate_drop_generations))
        self.improvement_rate_drop_cooldown_generations = max(0, int(self.improvement_rate_drop_cooldown_generations))
        self.initialization_sigma = max(0.0, float(self.initialization_sigma))
        self.commit_margin = max(0.0, float(self.commit_margin))

    @staticmethod
    def _normalize_topology_view(value: str) -> str:
        lowered = str(value).strip().lower()
        aliases = {
            'expressed': 'active',
            'active': 'active',
            'enabled': 'full',
            'full': 'full',
        }
        normalized = aliases.get(lowered)
        if normalized is None:
            raise RuntimeError(f'Unsupported LocalOptimization topology_view: {value!r}')
        return normalized

    @staticmethod
    def _normalize_trigger_policy(value: str) -> str:
        lowered = str(value).strip().lower()
        aliases = {
            'advanced': 'custom',
            'custom': 'custom',
            'legacy': 'legacy',
            'off': 'off',
            'none': 'off',
            'simple': 'species_plus_global_plateau',
            'conservative': 'species_plus_global_plateau',
            'species_then_improvement': 'species_plus_global_plateau',
            'species_plus_global_drop': 'species_plus_global_plateau',
            'species_plus_global_plateau': 'species_plus_global_plateau',
            'species_plus_periodic': 'species_plus_periodic',
            'periodic_only': 'periodic_only',
            'species_plus_periodic_plus_global_plateau': 'species_plus_periodic_plus_global_plateau',
            'periodic_plus_global_plateau': 'species_plus_periodic_plus_global_plateau',
            'species_only': 'species_only',
            'species_after_rejuvenation': 'species_only',
        }
        normalized = aliases.get(lowered)
        if normalized is None:
            raise RuntimeError(f'Unsupported LocalOptimization trigger_policy: {value!r}')
        return normalized

    @staticmethod
    def _normalize_budget_level(value):
        """Normalize the researcher-facing PSO generation budget.

        New configs should use an integer: ``budget_level = 3`` means at most
        three genomes may be optimized in one generation. The older string
        presets remain accepted for compatibility with previous experiment files.
        """
        lowered = str(value).strip().lower()
        aliases = {
            'custom': 'custom',
            'small': 1,
            'medium': 2,
            'normal': 2,
            'large': 4,
        }
        if lowered in aliases:
            return aliases[lowered]
        try:
            parsed = int(lowered)
        except ValueError as exc:
            raise RuntimeError(
                f'Unsupported LocalOptimization budget_level: {value!r}. '
                'Use an integer such as 1, 2, or 3.'
            ) from exc
        if parsed < 0:
            raise RuntimeError(f'LocalOptimization budget_level must be >= 0, got {value!r}')
        return parsed

    @staticmethod
    def _normalize_pso_strength(value: str) -> str:
        lowered = str(value).strip().lower()
        aliases = {
            'custom': 'custom',
            'light': 'light',
            'standard': 'standard',
            'normal': 'standard',
            'strong': 'strong',
        }
        normalized = aliases.get(lowered)
        if normalized is None:
            raise RuntimeError(f'Unsupported LocalOptimization pso_strength: {value!r}')
        return normalized

    @staticmethod
    def _normalize_confirmation_policy(value: str) -> str:
        lowered = str(value).strip().lower()
        aliases = {
            'custom': 'custom',
            'weak': 'weak',
            'normal': 'normal',
            'standard': 'normal',
            'strict': 'strict',
        }
        normalized = aliases.get(lowered)
        if normalized is None:
            raise RuntimeError(f'Unsupported LocalOptimization confirmation_policy: {value!r}')
        return normalized

    @staticmethod
    def _normalize_periodic_candidate_policy(value: str) -> str:
        lowered = str(value).strip().lower()
        aliases = {
            'random': 'random_non_elite',
            'random_non_elite': 'random_non_elite',
            'random_all': 'random_all',
            'species_stratified': 'species_stratified',
            'rank_biased': 'rank_biased',
            'novelty_biased': 'novelty_biased',
            'fresh_structure': 'fresh_structure',
            'fresh_structure_then_species_stratified': 'fresh_structure_then_species_stratified',
        }
        normalized = aliases.get(lowered)
        if normalized is None:
            raise RuntimeError(f'Unsupported LocalOptimization periodic_candidate_policy: {value!r}')
        return normalized

    def _set_if_unset(self, explicit_names, name: str, value) -> None:
        if name not in explicit_names:
            setattr(self, name, value)

    def _apply_global_plateau_aliases(self, explicit_names) -> None:
        """Map simpler global_plateau_* names to the older implementation fields.

        The old improvement_rate_drop_* options remain accepted.  New
        global_plateau_* fields win when explicitly present; otherwise we mirror
        the effective old values into the new names for logging/saved configs.
        """
        alias_pairs = [
            ('global_plateau_enabled', 'improvement_rate_drop_enabled'),
            ('global_plateau_patience', 'improvement_rate_drop_generations'),
            ('global_plateau_min_improvement', 'improvement_rate_drop_threshold'),
            ('global_plateau_cooldown', 'improvement_rate_drop_cooldown_generations'),
            ('global_plateau_candidates', 'improvement_drop_candidates'),
            ('global_plateau_respects_species_lifecycle', 'improvement_rate_drop_respects_species_lifecycle'),
        ]
        for new_name, old_name in alias_pairs:
            new_value = getattr(self, new_name, None)
            if new_name in explicit_names and new_value is not None:
                setattr(self, old_name, new_value)
            else:
                setattr(self, new_name, getattr(self, old_name))


    def _apply_presets(self, explicit_names) -> None:
        self._apply_trigger_policy(explicit_names)
        self._apply_pso_strength(explicit_names)
        self._apply_confirmation_policy(explicit_names)
        self._apply_budget_level(explicit_names)

    def _apply_trigger_policy(self, explicit_names) -> None:
        policy = self.trigger_policy
        if policy == 'custom':
            return
        if policy == 'off':
            self._set_if_unset(explicit_names, 'elite_plateau_enabled', False)
            self._set_if_unset(explicit_names, 'stagnating_species_enabled', False)
            self._set_if_unset(explicit_names, 'innovation_survival_enabled', False)
            self._set_if_unset(explicit_names, 'improvement_rate_drop_enabled', False)
            self._set_if_unset(explicit_names, 'periodic_enabled', False)
            return
        if policy == 'legacy':
            self._set_if_unset(explicit_names, 'elite_plateau_enabled', True)
            self._set_if_unset(explicit_names, 'stagnating_species_enabled', True)
            self._set_if_unset(explicit_names, 'stagnating_species_requires_rejuvenation_failure', False)
            self._set_if_unset(explicit_names, 'innovation_survival_enabled', True)
            self._set_if_unset(explicit_names, 'improvement_rate_drop_enabled', False)
            self._set_if_unset(explicit_names, 'periodic_enabled', False)
            return

        species_enabled = policy in {
            'species_only',
            'species_plus_global_plateau',
            'species_plus_periodic',
            'species_plus_periodic_plus_global_plateau',
        }
        periodic_enabled = policy in {
            'periodic_only',
            'species_plus_periodic',
            'species_plus_periodic_plus_global_plateau',
        }
        plateau_enabled = policy in {
            'species_plus_global_plateau',
            'species_plus_periodic_plus_global_plateau',
        }

        self._set_if_unset(explicit_names, 'elite_plateau_enabled', False)
        self._set_if_unset(explicit_names, 'stagnating_species_enabled', species_enabled)
        self._set_if_unset(explicit_names, 'stagnating_species_requires_rejuvenation_failure', True)
        self._set_if_unset(explicit_names, 'innovation_survival_enabled', False)
        self._set_if_unset(explicit_names, 'periodic_enabled', periodic_enabled)
        self._set_if_unset(explicit_names, 'improvement_rate_drop_enabled', plateau_enabled)
        if plateau_enabled:
            self._set_if_unset(explicit_names, 'improvement_rate_drop_generations', 12)
            self._set_if_unset(explicit_names, 'improvement_rate_drop_threshold', 0.0)
            self._set_if_unset(explicit_names, 'improvement_rate_drop_cooldown_generations', 10)
            self._set_if_unset(explicit_names, 'improvement_rate_drop_respects_species_lifecycle', True)

        self._set_if_unset(explicit_names, 'elite_candidates', 1)
        self._set_if_unset(explicit_names, 'stagnating_species_candidates', 1)
        self._set_if_unset(explicit_names, 'improvement_drop_candidates', 1)
        self._set_if_unset(explicit_names, 'stagnating_species_random_candidates', 0)
        self._set_if_unset(explicit_names, 'periodic_candidates', 1)
        self._set_if_unset(explicit_names, 'pso_window_generations', 3)

    def _estimated_evaluations_per_candidate(self) -> int:
        """Conservative local-optimization evaluation budget per genome."""
        pso_evaluations = int(self.swarm_size) * (int(self.iterations) + 1) * int(self.evaluation_repeats)
        baseline_evaluations = int(self.evaluation_repeats) if int(self.evaluation_repeats) > 1 else 0
        confirmation_evaluations = int(self.confirmation_runs)
        return max(1, pso_evaluations + baseline_evaluations + confirmation_evaluations)

    def _apply_budget_level(self, explicit_names) -> None:
        if self.budget_level == 'custom':
            return
        budget = max(0, int(self.budget_level))
        self._set_if_unset(explicit_names, 'max_genomes_per_generation', budget)
        # Keep the public model simple: the generation budget is the only visible
        # cap. If a single species supplies several high-priority candidates, it
        # may use the whole generation budget unless the user explicitly restores
        # a lower per-species cap in an advanced config.
        self._set_if_unset(explicit_names, 'max_genomes_per_species', budget)
        self._set_if_unset(
            explicit_names,
            'max_evaluations_per_generation',
            budget * self._estimated_evaluations_per_candidate(),
        )

    def _apply_pso_strength(self, explicit_names) -> None:
        presets = {
            'light': {
                'swarm_size': 6,
                'iterations': 4,
                'initialization_sigma': 0.25,
            },
            'standard': {
                'swarm_size': 8,
                'iterations': 6,
                'initialization_sigma': 0.35,
            },
            'strong': {
                'swarm_size': 12,
                'iterations': 10,
                'initialization_sigma': 0.5,
            },
        }
        preset = presets.get(self.pso_strength)
        if preset is None:
            return
        for name, value in preset.items():
            self._set_if_unset(explicit_names, name, value)

    def _apply_confirmation_policy(self, explicit_names) -> None:
        presets = {
            'weak': {
                'evaluation_repeats': 1,
                'confirmation_runs': 1,
                'commit_margin': 0.0,
            },
            'normal': {
                'evaluation_repeats': 1,
                'confirmation_runs': 2,
                'commit_margin': 0.0,
            },
            'strict': {
                'evaluation_repeats': 2,
                'confirmation_runs': 3,
                'commit_margin': 0.01,
            },
        }
        preset = presets.get(self.confirmation_policy)
        if preset is None:
            return
        for name, value in preset.items():
            self._set_if_unset(explicit_names, name, value)

    def save(self, f):
        write_pretty_params(f, self, self._params)


def _log_rejuvenation_events() -> bool:
    raw = os.environ.get("NEADS_LOG_REJUVENATION_EVENTS")
    if raw is None:
        raw = os.environ.get("NEADS_LOG_REJUVENATION_SUMMARY")
    if raw is None:
        return True
    return str(raw).strip().lower() in ("1", "true", "yes", "y", "on", "t")



@dataclass(frozen=True)
class ActiveSubgraphView:
    active_node_keys: Tuple[int, ...]
    active_connection_keys: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class ActiveWeightMapping:
    """Deterministic mapping between a genome and its selected connection weights."""

    connection_keys: Tuple[Tuple[int, int], ...]
    topology_signature: str
    topology_view: str
    weight_min_value: Optional[float]
    weight_max_value: Optional[float]

    @classmethod
    def from_genome(cls, genome, genome_config, topology_view: str = 'active'):
        topology_view = str(topology_view).strip().lower()
        if topology_view == 'active':
            connection_keys = tuple(sorted(genome.get_active_connection_keys(genome_config)))
        elif topology_view == 'full':
            connection_keys = tuple(
                sorted(
                    key
                    for key, cg in genome.connections.items()
                    if getattr(cg, 'enabled', False)
                )
            )
        else:
            raise RuntimeError(f'Unsupported LocalOptimization topology_view: {topology_view!r}')
        signature = _format_topology_signature(connection_keys, topology_view)
        return cls(
            connection_keys=connection_keys,
            topology_signature=signature,
            topology_view=topology_view,
            weight_min_value=getattr(genome_config, 'weight_min_value', None),
            weight_max_value=getattr(genome_config, 'weight_max_value', None),
        )

    @property
    def active_parameter_count(self) -> int:
        return len(self.connection_keys)

    def extract_vector(self, genome) -> List[float]:
        self.validate(genome)
        return [float(genome.connections[key].weight) for key in self.connection_keys]

    def validate(self, genome):
        for key in self.connection_keys:
            if key not in genome.connections:
                raise ValueError(f'Mapping key {key!r} no longer exists in genome {getattr(genome, "key", "?")}')

    def _clip(self, value: float) -> float:
        if self.weight_min_value is not None:
            value = max(float(self.weight_min_value), value)
        if self.weight_max_value is not None:
            value = min(float(self.weight_max_value), value)
        return float(value)

    def write_back(self, genome, vector: Sequence[float]):
        if len(vector) != len(self.connection_keys):
            raise ValueError('Vector length does not match mapping length.')
        self.validate(genome)
        for key, value in zip(self.connection_keys, vector):
            genome.connections[key].weight = self._clip(float(value))

    def clone_with_vector(self, genome, vector: Sequence[float]):
        clone = copy.deepcopy(genome)
        self.write_back(clone, vector)
        return clone


@dataclass(frozen=True)
class LocalOptimizationCandidate:
    genome_id: int
    species_id: Optional[int]
    trigger_type: str
    rank_score: float
    attempt_marker: Optional[int] = None


@dataclass(frozen=True)
class LocalOptimizationEvent:
    generation: int
    genome_id: int
    species_id: Optional[int]
    trigger_type: str
    topology_signature: str
    active_parameter_count: int
    total_nodes: int
    enabled_connections: int
    active_connections: int
    pre_optimization_fitness: float
    best_in_optimizer_fitness: Optional[float]
    confirmed_fitness: float
    committed: bool
    evaluations_used: int
    reason: str
    post_pso_cooldown_until: Optional[int] = None
    post_pso_cooldown_length: Optional[int] = None


@dataclass
class LocalOptimizationRuntimeState:
    best_fitness_history: List[float] = field(default_factory=list)
    topology_survival_counts: Dict[str, int] = field(default_factory=dict)
    last_improvement_rate_drop_generation: Optional[int] = None
    last_periodic_optimization_generation_by_key: Dict[str, int] = field(default_factory=dict)

    def update_from_population(self, population, genome_config):
        if population:
            self.best_fitness_history.append(max(float(g.fitness) for g in population.values()))
        current_signatures = {}
        for genome in population.values():
            sig = genome.get_active_topology_signature(genome_config)
            current_signatures[sig] = self.topology_survival_counts.get(sig, 0) + 1
        self.topology_survival_counts = current_signatures


@dataclass(frozen=True)
class PSOOptimizationResult:
    best_vector: Optional[Tuple[float, ...]]
    best_fitness: Optional[float]
    evaluations_used: int
    reason: str


class PSOLocalOptimizer(object):
    """Small-budget PSO over the active connection weight vector."""

    def __init__(self, config: LocalOptimizationConfig, generation: int, genome_key: int):
        seed = config.random_seed
        if seed is None:
            seed = 0
        self.random = random.Random(int(seed) + (1000003 * int(generation)) + int(genome_key))
        self.config = config

    def optimize(self, genome, mapping: ActiveWeightMapping, neat_config, fitness_function, remaining_evaluations: int) -> PSOOptimizationResult:
        if mapping.active_parameter_count == 0:
            return PSOOptimizationResult(None, None, 0, 'no_active_parameters')
        if remaining_evaluations <= 0:
            return PSOOptimizationResult(None, None, 0, 'budget_exhausted')

        base_vector = mapping.extract_vector(genome)
        dim = len(base_vector)
        repeats = max(1, int(self.config.evaluation_repeats))
        swarm_size = min(int(self.config.swarm_size), max(1, remaining_evaluations // repeats))
        if swarm_size <= 0:
            return PSOOptimizationResult(None, None, 0, 'budget_exhausted')

        positions: List[List[float]] = []
        velocities: List[List[float]] = []
        positions.append(list(base_vector))
        velocities.append([0.0] * dim)
        for _ in range(swarm_size - 1):
            pos = [
                mapping._clip(
                    float(v) + self.random.gauss(0.0, float(self.config.initialization_sigma))
                )
                for v in base_vector
            ]
            vel = [self.random.gauss(0.0, max(1e-9, float(self.config.initialization_sigma))) for _ in range(dim)]
            positions.append(pos)
            velocities.append(vel)

        best_vector = None
        best_fitness = None
        evaluations_used = 0

        personal_best_positions = [list(pos) for pos in positions]
        personal_best_fitnesses: List[Optional[float]] = [None] * len(positions)

        def evaluate_vectors(vectors: Sequence[Sequence[float]]) -> List[Optional[float]]:
            """Evaluate a PSO particle batch with one fitness callback call.

            The project fitness API evaluates a list of genomes. Sokoban's
            generation callback uses ``ParallelEvaluator`` for that list, so
            batching here lets PSO reuse the same worker pool instead of
            evaluating particles one clone at a time.
            """
            nonlocal evaluations_used
            scores: List[Optional[float]] = [None] * len(vectors)
            remaining = int(remaining_evaluations) - int(evaluations_used)
            if remaining < repeats:
                return scores

            candidate_genomes = []
            candidate_indexes = []
            for idx, vector in enumerate(vectors):
                if remaining < repeats:
                    break
                candidate_genomes.append(mapping.clone_with_vector(genome, vector))
                candidate_indexes.append(idx)
                remaining -= repeats

            if not candidate_genomes:
                return scores

            fitness_values = evaluate_genome_fitness_batch(
                candidate_genomes,
                neat_config,
                fitness_function,
                repeats=repeats,
            )
            evaluations_used += int(repeats) * len(candidate_genomes)
            for idx, value in zip(candidate_indexes, fitness_values):
                scores[idx] = value
            return scores

        initial_scores = evaluate_vectors(positions)
        for idx, score in enumerate(initial_scores):
            if score is None:
                break
            personal_best_fitnesses[idx] = score
            if best_fitness is None or score > best_fitness:
                best_fitness = score
                best_vector = tuple(positions[idx])

        if best_vector is None:
            return PSOOptimizationResult(None, None, evaluations_used, 'budget_exhausted')

        for _ in range(int(self.config.iterations)):
            if evaluations_used >= remaining_evaluations:
                break

            for idx, position in enumerate(positions):
                pbest = personal_best_positions[idx]
                new_position = []
                new_velocity = []
                for j in range(dim):
                    r1 = self.random.random()
                    r2 = self.random.random()
                    velocity = (
                        float(self.config.inertia) * velocities[idx][j]
                        + float(self.config.cognitive_coefficient) * r1 * (pbest[j] - position[j])
                        + float(self.config.social_coefficient) * r2 * (best_vector[j] - position[j])
                    )
                    value = mapping._clip(position[j] + velocity)
                    new_velocity.append(velocity)
                    new_position.append(value)
                positions[idx] = new_position
                velocities[idx] = new_velocity

            iteration_scores = evaluate_vectors(positions)
            for idx, score in enumerate(iteration_scores):
                if score is None:
                    break
                current_best = personal_best_fitnesses[idx]
                if current_best is None or score > current_best:
                    personal_best_fitnesses[idx] = score
                    personal_best_positions[idx] = list(positions[idx])
                if best_fitness is None or score > best_fitness:
                    best_fitness = score
                    best_vector = tuple(positions[idx])

        return PSOOptimizationResult(best_vector, best_fitness, evaluations_used, 'ok')


def _local_optimization_fitness_function(fitness_function):
    """Return the side-effect-safe fitness callback for local optimization.

    Domain runners may attach ``local_optimization_fitness_function`` to their
    normal generation callback. Sokoban uses this to reuse its parallel evaluator
    while avoiding curriculum advancement and replay bookkeeping during PSO
    particle evaluations. If no override exists, the normal callback is used.
    """
    return getattr(fitness_function, 'local_optimization_fitness_function', fitness_function)


def _prepare_local_optimization_clone(genome):
    candidate = copy.deepcopy(genome)
    # Generic marker for domain evaluators. Sokoban uses this to skip writing
    # temporary replay traces for PSO particles, which avoids file collisions
    # when many clones of the same genome key are evaluated in parallel.
    setattr(candidate, '_neat_local_optimization_candidate', True)
    setattr(candidate, '_suppress_replay_trace', True)
    return candidate


def evaluate_genome_fitness_batch(genomes, neat_config, fitness_function, repeats: int = 1) -> List[float]:
    repeats = max(1, int(repeats))
    if not genomes:
        return []

    local_fitness_function = _local_optimization_fitness_function(fitness_function)
    batch = []
    owners = []
    for owner_index, genome in enumerate(genomes):
        for _ in range(repeats):
            candidate = _prepare_local_optimization_clone(genome)
            batch.append((candidate.key, candidate))
            owners.append(owner_index)

    local_fitness_function(batch, neat_config)

    grouped: List[List[float]] = [[] for _ in genomes]
    for owner_index, (_candidate_key, candidate) in zip(owners, batch):
        if candidate.fitness is None:
            raise RuntimeError(f'Fitness not assigned during local optimization for genome {candidate.key}')
        grouped[owner_index].append(float(candidate.fitness))

    return [float(sum(values) / float(len(values))) for values in grouped]


def evaluate_genome_fitness(genome, neat_config, fitness_function, repeats: int = 1) -> float:
    return evaluate_genome_fitness_batch([genome], neat_config, fitness_function, repeats=repeats)[0]


def _species_fitness_value_for_lifecycle(species_obj, stagnation_config):
    """Mirror DefaultStagnation's species fitness aggregation for the pre-pass."""
    try:
        fitnesses = list(species_obj.get_fitnesses())
    except Exception:
        fitnesses = [
            float(getattr(genome, 'fitness'))
            for genome in getattr(species_obj, 'members', {}).values()
            if getattr(genome, 'fitness', None) is not None
        ]
    if not fitnesses:
        return None
    mode = str(getattr(stagnation_config, 'species_fitness_func', 'max')).strip().lower()
    if mode == 'min':
        return float(min(fitnesses))
    if mode == 'mean':
        return float(sum(fitnesses) / max(1, len(fitnesses)))
    if mode == 'median':
        return float(statistics.median(fitnesses))
    return float(max(fitnesses))


def _advance_expired_rejuvenation_windows(config, species, generation, reporters=None):
    """Advance REJ->CD1/RDY before local optimization candidate selection.

    Stagnation.update() normally performs this lifecycle transition during
    reproduction.  Local optimization runs earlier in the generation, so without
    this small pre-pass a global-drop trigger can consume budget just before a
    species enters its rescue/cooldown workflow.
    """
    stagnation_config = getattr(config, 'stagnation_config', None)
    local_config = getattr(config, 'local_optimization_config', None)
    if stagnation_config is None or local_config is None:
        return
    if not bool(getattr(stagnation_config, 'rejuvenation_enabled', False)):
        return

    cooldown_length = effective_rejuvenation_cooldown(stagnation_config)
    window_generations = effective_pso_window_generations(local_config)
    for sid, species_obj in sorted(getattr(species, 'species', {}).items()):
        ensure_species_runtime_state(species_obj, generation)
        if not bool(getattr(species_obj, 'rejuvenation_active', False)):
            continue
        until = getattr(species_obj, 'rejuvenation_until', None)
        if until is None or int(generation) < int(until):
            continue

        current_fitness = _species_fitness_value_for_lifecycle(species_obj, stagnation_config)
        if current_fitness is not None:
            best_fitness = getattr(species_obj, 'best_fitness', float('-inf'))
            try:
                best_fitness = float(best_fitness)
            except Exception:
                best_fitness = float('-inf')
            if current_fitness > best_fitness + 1e-12:
                # Let DefaultStagnation.update register the genuine improvement and
                # clear rejuvenation normally during reproduction.
                continue

            baseline_mode = str(getattr(stagnation_config, 'rejuvenation_baseline_mode', 'rolling_mean')).strip().lower()
            baseline = getattr(species_obj, 'rejuvenation_baseline', None)
            improve_margin = float(getattr(stagnation_config, 'rejuvenation_improve_margin', 0.0))
            if baseline_mode != 'best' and baseline is not None:
                try:
                    if current_fitness > float(baseline) + improve_margin:
                        continue
                except Exception:
                    pass

        cooldown_until, eligibility_until = start_pso_eligibility_window(
            species_obj,
            generation,
            cooldown_generations=cooldown_length,
            window_generations=window_generations,
        )
        if reporters is None:
            continue
        if eligibility_until is not None:
            if _log_rejuvenation_events():
                reporters.info(
                f"[Rejuvenation] Species {sid} window ended at gen {generation} with no improvement. "
                f"Cooldown until gen {cooldown_until if cooldown_until is not None else generation} before PSO eligibility; "
                f"PSO window lasts until gen {eligibility_until}."
            )
        else:
            if _log_rejuvenation_events():
                reporters.info(
                f"[Rejuvenation] Species {sid} window ended at gen {generation} with no improvement. "
                'No PSO eligibility window configured.'
            )



@dataclass
class _BatchedPSOCandidateState:
    """Runtime state for one candidate in a cross-candidate PSO batch."""

    candidate: LocalOptimizationCandidate
    genome: object
    species_obj: Optional[object]
    species_pso_eligible: bool
    periodic_cooldown_key: str
    mapping: ActiveWeightMapping
    total_nodes: int
    enabled_connections: int
    active_connections: int
    baseline: float
    evaluations_used: int = 0
    confirmed_fitness: Optional[float] = None
    best_vector: Optional[Tuple[float, ...]] = None
    best_fitness: Optional[float] = None
    reason: str = 'ok'
    committed: bool = False
    positions: List[List[float]] = field(default_factory=list)
    velocities: List[List[float]] = field(default_factory=list)
    personal_best_positions: List[List[float]] = field(default_factory=list)
    personal_best_fitnesses: List[Optional[float]] = field(default_factory=list)
    random: Optional[random.Random] = None


def _candidate_static_counts(genome, genome_config):
    total_nodes = len(getattr(genome, 'nodes', {})) + len(getattr(genome_config, 'input_keys', []))
    enabled_connections = sum(1 for cg in genome.connections.values() if getattr(cg, 'enabled', False))
    active_connections = len(genome.get_active_connection_keys(genome_config))
    return total_nodes, enabled_connections, active_connections


def _build_batched_candidate_states(config, population, species, generation, state, candidates):
    """Select candidates that fit the generation/species/evaluation budgets."""
    local_config = config.local_optimization_config
    genome_config = config.genome_config
    max_candidates = int(local_config.max_genomes_per_generation)
    if max_candidates <= 0:
        return []

    estimated_per_candidate = max(1, int(local_config._estimated_evaluations_per_candidate()))
    reserved_evaluations = 0
    max_evaluations = int(local_config.max_evaluations_per_generation)
    species_counts: Dict[Optional[int], int] = {}
    states: List[_BatchedPSOCandidateState] = []

    for candidate in candidates:
        if len(states) >= max_candidates:
            break
        sid = candidate.species_id
        if species_counts.get(sid, 0) >= int(local_config.max_genomes_per_species):
            continue
        if reserved_evaluations + estimated_per_candidate > max_evaluations:
            # The simplified budget model reserves a complete PSO budget for
            # each selected genome. This keeps batched candidates fair and
            # avoids a later candidate receiving only a partial swarm.
            continue

        genome = population.get(candidate.genome_id)
        if genome is None or getattr(genome, 'fitness', None) is None:
            continue

        species_obj = getattr(species, 'species', {}).get(sid) if sid is not None else None
        species_pso_eligible = species_obj is not None and in_pso_eligibility_window(species_obj, generation)
        mapping = ActiveWeightMapping.from_genome(genome, genome_config, topology_view=local_config.topology_view)
        total_nodes, enabled_connections, active_connections = _candidate_static_counts(genome, genome_config)
        states.append(_BatchedPSOCandidateState(
            candidate=candidate,
            genome=genome,
            species_obj=species_obj,
            species_pso_eligible=species_pso_eligible,
            periodic_cooldown_key=_candidate_cooldown_key(genome, genome_config),
            mapping=mapping,
            total_nodes=total_nodes,
            enabled_connections=enabled_connections,
            active_connections=active_connections,
            baseline=float(genome.fitness),
        ))
        reserved_evaluations += estimated_per_candidate
        species_counts[sid] = species_counts.get(sid, 0) + 1

    return states


def _evaluate_state_vector_batch(state_vector_pairs, config, fitness_function, repeats: int):
    if not state_vector_pairs:
        return []
    genomes = [state.mapping.clone_with_vector(state.genome, vector) for state, _idx, vector in state_vector_pairs]
    scores = evaluate_genome_fitness_batch(genomes, config, fitness_function, repeats=repeats)
    for state, _idx, _vector in state_vector_pairs:
        state.evaluations_used += int(repeats)
    return scores


def _initialize_batched_swarms(states, local_config, generation):
    for state in states:
        if state.mapping.active_parameter_count == 0:
            state.reason = 'no_active_parameters'
            continue
        base_vector = state.mapping.extract_vector(state.genome)
        dim = len(base_vector)
        seed = local_config.random_seed
        if seed is None:
            seed = 0
        rng = random.Random(int(seed) + (1000003 * int(generation)) + int(state.genome.key))
        state.random = rng
        state.positions = [list(base_vector)]
        state.velocities = [[0.0] * dim]
        for _ in range(int(local_config.swarm_size) - 1):
            pos = [
                state.mapping._clip(
                    float(value) + rng.gauss(0.0, float(local_config.initialization_sigma))
                )
                for value in base_vector
            ]
            vel = [
                rng.gauss(0.0, max(1e-9, float(local_config.initialization_sigma)))
                for _ in range(dim)
            ]
            state.positions.append(pos)
            state.velocities.append(vel)
        state.personal_best_positions = [list(pos) for pos in state.positions]
        state.personal_best_fitnesses = [None] * len(state.positions)


def _apply_batched_scores(state_vector_pairs, scores):
    for (state, particle_index, _vector), score in zip(state_vector_pairs, scores):
        if score is None:
            continue
        score = float(score)
        current_personal = state.personal_best_fitnesses[particle_index]
        if current_personal is None or score > current_personal:
            state.personal_best_fitnesses[particle_index] = score
            state.personal_best_positions[particle_index] = list(state.positions[particle_index])
        if state.best_fitness is None or score > state.best_fitness:
            state.best_fitness = score
            state.best_vector = tuple(state.positions[particle_index])


def _run_cross_candidate_pso_for_generation(states, config, fitness_function, generation):
    local_config = config.local_optimization_config
    repeats = max(1, int(local_config.evaluation_repeats))
    active_states = [state for state in states if state.mapping.active_parameter_count > 0]
    if not active_states:
        return

    _initialize_batched_swarms(active_states, local_config, generation)

    initial_pairs = []
    for state in active_states:
        for idx, vector in enumerate(state.positions):
            initial_pairs.append((state, idx, vector))
    _apply_batched_scores(
        initial_pairs,
        _evaluate_state_vector_batch(initial_pairs, config, fitness_function, repeats),
    )

    for _ in range(int(local_config.iterations)):
        iteration_pairs = []
        for state in active_states:
            if state.best_vector is None:
                state.reason = 'budget_exhausted'
                continue
            rng = state.random
            assert rng is not None
            for idx, position in enumerate(state.positions):
                pbest = state.personal_best_positions[idx]
                new_position = []
                new_velocity = []
                for j in range(len(position)):
                    r1 = rng.random()
                    r2 = rng.random()
                    velocity = (
                        float(local_config.inertia) * state.velocities[idx][j]
                        + float(local_config.cognitive_coefficient) * r1 * (pbest[j] - position[j])
                        + float(local_config.social_coefficient) * r2 * (state.best_vector[j] - position[j])
                    )
                    value = state.mapping._clip(position[j] + velocity)
                    new_velocity.append(velocity)
                    new_position.append(value)
                state.positions[idx] = new_position
                state.velocities[idx] = new_velocity
                iteration_pairs.append((state, idx, new_position))
        _apply_batched_scores(
            iteration_pairs,
            _evaluate_state_vector_batch(iteration_pairs, config, fitness_function, repeats),
        )


def _confirm_batched_pso_results(states, config, fitness_function):
    local_config = config.local_optimization_config
    confirm_runs = max(1, int(local_config.confirmation_runs))
    confirm_states = [
        state for state in states
        if state.best_vector is not None
        and state.best_fitness is not None
        and float(state.best_fitness) > float(state.baseline)
    ]
    if not confirm_states:
        return

    candidate_genomes = [
        state.mapping.clone_with_vector(state.genome, state.best_vector)
        for state in confirm_states
    ]
    confirmed_scores = evaluate_genome_fitness_batch(
        candidate_genomes,
        config,
        fitness_function,
        repeats=confirm_runs,
    )
    for state, score in zip(confirm_states, confirmed_scores):
        state.evaluations_used += confirm_runs
        state.confirmed_fitness = float(score)
        if float(score) > float(state.baseline) + float(local_config.commit_margin):
            state.mapping.write_back(state.genome, state.best_vector)
            state.genome.fitness = float(score)
            state.committed = True
            state.reason = 'committed'
        else:
            state.reason = 'confirmation_failed'


def _event_from_batched_state(state, generation, post_pso_cooldown_length):
    post_pso_cooldown_until = None
    if state.species_pso_eligible and state.species_obj is not None:
        post_pso_cooldown_until = start_post_pso_cooldown(
            state.species_obj,
            generation,
            post_pso_cooldown_length,
        )
    confirmed_fitness = (
        float(state.confirmed_fitness)
        if state.confirmed_fitness is not None
        else float(state.baseline)
    )
    reason = state.reason
    if state.mapping.active_parameter_count == 0:
        reason = 'no_active_parameters'
    return LocalOptimizationEvent(
        generation=int(generation),
        genome_id=int(state.genome.key),
        species_id=state.candidate.species_id,
        trigger_type=state.candidate.trigger_type,
        topology_signature=state.mapping.topology_signature,
        active_parameter_count=state.mapping.active_parameter_count,
        total_nodes=state.total_nodes,
        enabled_connections=state.enabled_connections,
        active_connections=state.active_connections,
        pre_optimization_fitness=float(state.baseline),
        best_in_optimizer_fitness=state.best_fitness,
        confirmed_fitness=confirmed_fitness,
        committed=bool(state.committed),
        evaluations_used=int(state.evaluations_used),
        reason=reason,
        post_pso_cooldown_until=post_pso_cooldown_until,
        post_pso_cooldown_length=(
            int(post_pso_cooldown_length)
            if state.species_pso_eligible and state.species_obj is not None
            else None
        ),
    )


def _optimize_candidates_batched(config, population, species, generation, fitness_function, state, candidates):
    local_config = config.local_optimization_config
    states = _build_batched_candidate_states(
        config=config,
        population=population,
        species=species,
        generation=generation,
        state=state,
        candidates=candidates,
    )
    if not states:
        return []

    repeats = max(1, int(local_config.evaluation_repeats))
    if repeats > 1:
        baseline_scores = evaluate_genome_fitness_batch(
            [candidate_state.genome for candidate_state in states],
            config,
            fitness_function,
            repeats=repeats,
        )
        for candidate_state, score in zip(states, baseline_scores):
            candidate_state.baseline = float(score)
            candidate_state.evaluations_used += repeats

    _run_cross_candidate_pso_for_generation(states, config, fitness_function, generation)
    _confirm_batched_pso_results(states, config, fitness_function)

    post_pso_cooldown_length = effective_post_pso_cooldown(local_config, config.stagnation_config)
    events = [
        _event_from_batched_state(candidate_state, generation, post_pso_cooldown_length)
        for candidate_state in states
    ]
    for candidate_state in states:
        if candidate_state.candidate.trigger_type == 'periodic':
            state.last_periodic_optimization_generation_by_key[
                candidate_state.periodic_cooldown_key
            ] = int(generation)
    return events

def optimize_population_once(config, population, species, generation, fitness_function, state, reporters=None):
    local_config = getattr(config, 'local_optimization_config', None)
    if local_config is None or not bool(getattr(local_config, 'enabled', False)):
        return []
    if str(getattr(local_config, 'optimizer', 'pso')).strip().lower() != 'pso':
        return []
    if not population:
        return []

    _advance_expired_rejuvenation_windows(config, species, generation, reporters=reporters)

    candidates = select_local_optimization_candidates(config, population, species, generation, state)
    if not candidates:
        return []

    events = _optimize_candidates_batched(
        config=config,
        population=population,
        species=species,
        generation=generation,
        fitness_function=fitness_function,
        state=state,
        candidates=candidates,
    )

    if any(str(getattr(event, 'trigger_type', '')) in ('global_plateau', 'improvement_rate_drop') for event in events):
        state.last_improvement_rate_drop_generation = int(generation)

    if reporters is not None and hasattr(reporters, 'post_local_optimization'):
        reporters.post_local_optimization(config, generation, events)
    return [] if not events else events

def _species_in_intervention_hold(species_obj, generation: int) -> bool:
    """Return True when a species must not receive PSO this generation."""
    ensure_species_runtime_state(species_obj, generation)
    return (
        in_rejuvenation_window(species_obj, generation)
        or in_post_rejuvenation_cooldown(species_obj, generation)
        or in_post_pso_cooldown(species_obj, generation)
    )


def _species_blocks_global_fallback(config, local_config, species_obj, generation: int) -> bool:
    """Return True when global-drop should not consume this species.

    Species rescue should own the stagnation/rejuvenation/cooldown/PSO-ready
    lifecycle.  The global fallback is useful, but it should not spend the only
    PSO budget on a species that is already in, or is just about to enter, that
    lifecycle.
    """
    if species_obj is None:
        return False
    if not bool(getattr(local_config, 'improvement_rate_drop_respects_species_lifecycle', True)):
        return False

    ensure_species_runtime_state(species_obj, generation)
    if _species_in_intervention_hold(species_obj, generation):
        return True
    if in_pso_eligibility_window(species_obj, generation):
        return True

    stagnation_config = getattr(config, 'stagnation_config', None)
    if stagnation_config is None or not bool(getattr(stagnation_config, 'rejuvenation_enabled', False)):
        return False

    # Before reproduction runs, a species can already have enough stagnant time
    # to start rejuvenation, or an expired rejuvenation window can be waiting to
    # become CD1/RDY.  Reserve those cases for the species lifecycle.
    if bool(getattr(species_obj, 'rejuvenation_active', False)):
        return True
    stagnant_generations = species_stagnant_generations(species_obj, generation)
    return stagnant_generations >= effective_rejuvenation_after(stagnation_config)



def _candidate_cooldown_key(genome, genome_config) -> str:
    """Stable-ish key used to avoid repeatedly PSO-optimizing the same genome.

    HOF-injected genomes carry hof_id, so use that first.  Otherwise fall back
    to an active topology + rounded active-weight signature.  This is intended
    as a pragmatic scheduler cooldown key, not a cryptographic identity.
    """
    try:
        return f"hof:{int(getattr(genome, 'hof_id'))}"
    except Exception:
        pass
    try:
        active_keys = tuple(sorted(genome.get_active_connection_keys(genome_config)))
        weights = tuple(
            (int(i), int(o), round(float(getattr(genome.connections[(i, o)], 'weight', 0.0)), 6))
            for i, o in active_keys
            if (i, o) in getattr(genome, 'connections', {})
        )
        hidden_nodes = tuple(sorted(int(k) for k in getattr(genome, 'nodes', {})))
        return f"fp:{hash((hidden_nodes, weights))}"
    except Exception:
        return f"gid:{int(getattr(genome, 'key', -1))}"


def _elite_genome_ids_for_local_optimization(config, population_sorted) -> set:
    elite_ids = set()
    reproduction_config = getattr(config, 'reproduction_config', None)
    global_k = max(0, int(getattr(reproduction_config, 'global_elite_k', 0) or 0))
    for genome in population_sorted[:global_k]:
        try:
            elite_ids.add(int(genome.key))
        except Exception:
            pass
    for genome in population_sorted:
        if getattr(genome, 'hof_id', None) is not None:
            try:
                elite_ids.add(int(genome.key))
            except Exception:
                pass
    return elite_ids


def _periodic_candidate_allowed(local_config, state, genome, genome_config, generation, elite_ids) -> bool:
    if getattr(genome, 'fitness', None) is None:
        return False
    gid = int(getattr(genome, 'key'))
    if not bool(getattr(local_config, 'periodic_include_elites', False)) and gid in elite_ids:
        return False
    if bool(getattr(local_config, 'periodic_exclude_recently_optimized', True)):
        key = _candidate_cooldown_key(genome, genome_config)
        last = state.last_periodic_optimization_generation_by_key.get(key)
        cooldown = int(getattr(local_config, 'periodic_genome_cooldown', 0))
        if last is not None and cooldown > 0 and int(generation) - int(last) < cooldown:
            return False
    return True


def _sample_periodic_candidates(
    config,
    population_sorted,
    species,
    species_map,
    state,
    generation,
    count,
    policy,
    elite_ids,
):
    local_config = config.local_optimization_config
    genome_config = config.genome_config
    count = max(0, int(count))
    if count <= 0:
        return []

    base_seed = 0 if local_config.random_seed is None else int(local_config.random_seed)
    rng = random.Random(base_seed + (1777 * int(generation)) + 53)
    candidates = [
        genome for genome in population_sorted
        if _periodic_candidate_allowed(local_config, state, genome, genome_config, generation, elite_ids)
    ]
    if policy == 'random_all':
        candidates = [genome for genome in population_sorted if getattr(genome, 'fitness', None) is not None]
        if not bool(getattr(local_config, 'periodic_include_elites', False)):
            candidates = [g for g in candidates if int(getattr(g, 'key')) not in elite_ids]
    if not candidates:
        return []

    def fresh_pool():
        max_age = int(getattr(local_config, 'fresh_structure_max_age', 1))
        pool = []
        for genome in candidates:
            try:
                sig = genome.get_active_topology_signature(genome_config)
                age = int(state.topology_survival_counts.get(sig, 1))
            except Exception:
                age = max_age + 1
            if age <= max_age:
                pool.append(genome)
        return pool

    if policy == 'fresh_structure':
        pool = fresh_pool()
        pool.sort(key=lambda genome: (-float(genome.fitness), int(genome.key)))
        return pool[:count]

    if policy == 'fresh_structure_then_species_stratified':
        pool = fresh_pool()
        pool.sort(key=lambda genome: (-float(genome.fitness), int(genome.key)))
        selected = pool[:count]
        selected_ids = {int(g.key) for g in selected}
        if len(selected) >= count:
            return selected
        remainder = [g for g in candidates if int(g.key) not in selected_ids]
        # Local helper for the fallback to avoid recursion edge cases.
        by_species: Dict[Optional[int], List[object]] = {}
        for genome in remainder:
            sid = species_map.get(int(genome.key))
            by_species.setdefault(sid, []).append(genome)
        for members in by_species.values():
            rng.shuffle(members)
            members.sort(key=lambda genome: (-float(genome.fitness), int(genome.key)))
        species_ids = list(by_species.keys())
        rng.shuffle(species_ids)
        while species_ids and len(selected) < count:
            next_species_ids = []
            for sid in species_ids:
                members = by_species.get(sid, [])
                if not members:
                    continue
                selected.append(members.pop(0))
                if len(selected) >= count:
                    break
                if members:
                    next_species_ids.append(sid)
            species_ids = next_species_ids
        return selected

    if policy == 'rank_biased':
        # Weighted random without replacement. Higher-fitness genomes get larger
        # weights, but lower-ranked genomes remain possible.
        ranked = list(candidates)
        ranked.sort(key=lambda genome: (-float(genome.fitness), int(genome.key)))
        selected = []
        while ranked and len(selected) < count:
            weights = [1.0 / float(idx + 1) for idx, _ in enumerate(ranked)]
            total = sum(weights)
            pick = rng.random() * total
            acc = 0.0
            chosen_idx = 0
            for idx, weight in enumerate(weights):
                acc += weight
                if acc >= pick:
                    chosen_idx = idx
                    break
            selected.append(ranked.pop(chosen_idx))
        return selected

    if policy == 'novelty_biased':
        # Prefer active topologies with shorter survival histories. This is a
        # cheap novelty proxy that does not require a full novelty archive.
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        shuffled.sort(
            key=lambda genome: (
                int(state.topology_survival_counts.get(genome.get_active_topology_signature(genome_config), 1)),
                -float(genome.fitness),
                int(genome.key),
            )
        )
        return shuffled[:count]

    if policy == 'species_stratified':
        by_species: Dict[Optional[int], List[object]] = {}
        for genome in candidates:
            sid = species_map.get(int(genome.key))
            by_species.setdefault(sid, []).append(genome)
        for members in by_species.values():
            rng.shuffle(members)
            members.sort(key=lambda genome: (-float(genome.fitness), int(genome.key)))
        species_ids = list(by_species.keys())
        rng.shuffle(species_ids)
        selected = []
        while species_ids and len(selected) < count:
            next_species_ids = []
            for sid in species_ids:
                members = by_species.get(sid, [])
                if not members:
                    continue
                selected.append(members.pop(0))
                if len(selected) >= count:
                    break
                if members:
                    next_species_ids.append(sid)
            species_ids = next_species_ids
        return selected

    # random_non_elite default.
    return rng.sample(candidates, k=min(count, len(candidates)))


def select_local_optimization_candidates(config, population, species, generation, state) -> List[LocalOptimizationCandidate]:
    local_config = getattr(config, 'local_optimization_config', None)
    if local_config is None or not bool(getattr(local_config, 'enabled', False)):
        return []

    population_sorted = sorted(
        population.values(),
        key=lambda genome: (-float(getattr(genome, 'fitness', float('-inf'))), int(genome.key))
    )
    species_map = dict(getattr(species, 'genome_to_species', {}))
    species_objects = getattr(species, 'species', {})
    pop_fitnesses = [float(g.fitness) for g in population.values() if g.fitness is not None]
    pop_mean = float(sum(pop_fitnesses) / max(1, len(pop_fitnesses))) if pop_fitnesses else float('-inf')
    elite_ids = _elite_genome_ids_for_local_optimization(config, population_sorted)

    proposals: Dict[int, LocalOptimizationCandidate] = {}
    trigger_priority = {
        'stagnating_species': 0,
        'periodic': 1,
        'global_plateau': 2,
        'improvement_rate_drop': 2,
        'elite_plateau': 3,
        'innovation_survival': 4,
    }

    def add_candidate(genome, trigger_type: str, attempt_marker: Optional[int] = None):
        existing = proposals.get(genome.key)
        candidate = LocalOptimizationCandidate(
            genome_id=int(genome.key),
            species_id=species_map.get(genome.key),
            trigger_type=trigger_type,
            rank_score=float(genome.fitness),
            attempt_marker=attempt_marker,
        )
        if existing is None:
            proposals[genome.key] = candidate
            return
        if trigger_priority[candidate.trigger_type] < trigger_priority[existing.trigger_type]:
            proposals[genome.key] = candidate

    history = list(getattr(state, 'best_fitness_history', []))
    if bool(local_config.elite_plateau_enabled) and len(history) >= int(local_config.elite_plateau_generations):
        recent = history[-int(local_config.elite_plateau_generations):]
        if max(recent) - min(recent) <= 1e-12:
            count = 0
            for genome in population_sorted:
                sid = species_map.get(genome.key)
                species_obj = species_objects.get(sid)
                if species_obj is not None and _species_in_intervention_hold(species_obj, generation):
                    continue
                add_candidate(genome, 'elite_plateau')
                count += 1
                if count >= int(local_config.elite_candidates):
                    break

    if bool(local_config.stagnating_species_enabled):
        rejuvenation_enabled = bool(getattr(config.stagnation_config, 'rejuvenation_enabled', False))
        base_seed = 0 if local_config.random_seed is None else int(local_config.random_seed)
        for sid, species_obj in sorted(species.species.items()):
            ensure_species_runtime_state(species_obj, generation)
            stagnant_generations = species_stagnant_generations(species_obj, generation)
            if stagnant_generations < int(local_config.stagnating_species_generations):
                continue
            if _species_in_intervention_hold(species_obj, generation):
                continue

            attempt_marker = None
            is_rejuvenation_rescue_window = False
            if bool(local_config.stagnating_species_requires_rejuvenation_failure) and rejuvenation_enabled:
                if not in_pso_eligibility_window(species_obj, generation):
                    continue
                attempt_marker = int(generation)
                is_rejuvenation_rescue_window = True

            members = [g for g in species_obj.members.values() if getattr(g, 'fitness', None) is not None]
            members.sort(key=lambda genome: (-float(genome.fitness), int(genome.key)))
            if not members:
                continue
            species_best = getattr(species_obj, 'best_fitness', None)
            try:
                species_best = float(species_best)
            except Exception:
                species_best = float('-inf')
            is_promising_rescue = is_rejuvenation_rescue_window and species_best >= pop_mean
            if float(members[0].fitness) < pop_mean and not is_promising_rescue:
                continue

            top_count = min(len(members), int(local_config.stagnating_species_candidates))
            for genome in members[:top_count]:
                add_candidate(genome, 'stagnating_species', attempt_marker=attempt_marker)

            random_count = int(local_config.stagnating_species_random_candidates)
            if random_count > 0 and len(members) > top_count:
                rng = random.Random(base_seed + (1009 * int(generation)) + (9176 * int(sid)))
                remaining_members = members[top_count:]
                for genome in rng.sample(remaining_members, k=min(random_count, len(remaining_members))):
                    add_candidate(genome, 'stagnating_species', attempt_marker=attempt_marker)

    if bool(local_config.innovation_survival_enabled):
        count = 0
        for genome in population_sorted:
            sid = species_map.get(genome.key)
            species_obj = species_objects.get(sid)
            if species_obj is not None and _species_in_intervention_hold(species_obj, generation):
                continue
            signature = genome.get_active_topology_signature(config.genome_config)
            if state.topology_survival_counts.get(signature, 0) < int(local_config.innovation_survival_generations):
                continue
            if float(genome.fitness) < pop_mean:
                continue
            add_candidate(genome, 'innovation_survival')
            count += 1
            if count >= int(local_config.innovation_candidates):
                break

    if (
        bool(getattr(local_config, 'periodic_enabled', False))
        and int(generation) > 0
        and int(generation) % int(local_config.periodic_every_generations) == 0
    ):
        periodic_genomes = _sample_periodic_candidates(
            config=config,
            population_sorted=population_sorted,
            species=species,
            species_map=species_map,
            state=state,
            generation=generation,
            count=int(local_config.periodic_candidates),
            policy=str(local_config.periodic_candidate_policy),
            elite_ids=elite_ids,
        )
        for genome in periodic_genomes:
            add_candidate(genome, 'periodic')

    if bool(local_config.improvement_rate_drop_enabled) and len(history) >= int(local_config.improvement_rate_drop_generations) + 1:
        last_drop_generation = getattr(state, 'last_improvement_rate_drop_generation', None)
        cooldown = int(getattr(local_config, 'improvement_rate_drop_cooldown_generations', 0))
        global_drop_on_cooldown = (
            last_drop_generation is not None
            and cooldown > 0
            and int(generation) - int(last_drop_generation) < cooldown
        )
        if not global_drop_on_cooldown:
            window = int(local_config.improvement_rate_drop_generations)
            recent_improvement = float(history[-1]) - float(history[-window - 1])
            if recent_improvement <= float(local_config.improvement_rate_drop_threshold):
                count = 0
                for genome in population_sorted:
                    sid = species_map.get(genome.key)
                    species_obj = species_objects.get(sid)
                    if _species_blocks_global_fallback(config, local_config, species_obj, generation):
                        continue
                    add_candidate(genome, 'global_plateau')
                    count += 1
                    if count >= int(local_config.improvement_drop_candidates):
                        break

    ordered = sorted(
        proposals.values(),
        key=lambda candidate: (
            trigger_priority.get(candidate.trigger_type, 99),
            -float(candidate.rank_score),
            int(candidate.species_id) if candidate.species_id is not None else 10 ** 9,
            int(candidate.genome_id),
        ),
    )
    return ordered


def _format_topology_signature(connection_keys: Iterable[Tuple[int, int]], topology_view: str = 'active') -> str:
    keys = tuple(sorted(connection_keys))
    if not keys:
        return f'{str(topology_view).strip().lower()}:empty'
    encoded = ','.join(f'{int(i)}>{int(o)}' for i, o in keys)
    return f'{str(topology_view).strip().lower()}:{len(keys)}:{encoded}'
