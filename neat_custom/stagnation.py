"""Species stagnation logic, including optional rejuvenation windows."""

from __future__ import annotations

import os
import statistics
import sys

from neat_custom.config import ConfigParameter, write_pretty_params
from neat_custom.species_metrics import (
    clear_expired_intervention_sequence,
    clear_pso_intervention_state,
    clear_rejuvenation_state,
    effective_pso_window_generations,
    effective_rejuvenation_after,
    effective_rejuvenation_cooldown,
    ensure_species_runtime_state,
    in_post_pso_cooldown,
    in_post_rejuvenation_cooldown,
    in_pso_eligibility_window,
    in_rejuvenation_window,
    species_stagnant_generations,
    start_pso_eligibility_window,
    start_rejuvenation_window,
)

_EPS = 1e-12


def _log_rejuvenation_events() -> bool:
    raw = os.environ.get("NEADS_LOG_REJUVENATION_EVENTS")
    if raw is None:
        raw = os.environ.get("NEADS_LOG_REJUVENATION_SUMMARY")
    if raw is None:
        return True
    return str(raw).strip().lower() in ("1", "true", "yes", "y", "on", "t")



class StagnationConfig(object):
    _params = [
        ConfigParameter('species_fitness_func', str, 'max'),
        ConfigParameter('max_stagnation', int, 15),
        ConfigParameter('species_elitism', int, 0),
        ConfigParameter('rejuvenation_enabled', bool, False),
        ConfigParameter('rejuvenation_after', int, None),
        ConfigParameter('rejuvenation_generations', int, 6),
        ConfigParameter('rejuvenation_baseline_mode', str, 'rolling_mean'),
        ConfigParameter('rejuvenation_baseline_k', int, 5),
        ConfigParameter('rejuvenation_baseline_alpha', float, 0.2),
        ConfigParameter('rejuvenation_improve_margin', float, 1e-6),
        ConfigParameter('rejuvenation_cooldown', int, None),
    ]

    def __init__(self, params: dict):
        for param in self._params:
            setattr(self, param.name, param.interpret(params))

        unknown_list = [x for x in params if x not in {p.name for p in self._params}]
        if unknown_list:
            if len(unknown_list) > 1:
                raise NameError('Unknown configuration items:\n' + '\n\t'.join(unknown_list))
            raise NameError(f'Unknown configuration item {unknown_list[0]!s}')

        self.species_fitness_func = str(self.species_fitness_func).strip().lower()
        self.rejuvenation_baseline_mode = str(self.rejuvenation_baseline_mode).strip().lower()

        if self.max_stagnation < 1:
            self.max_stagnation = 1
        if self.species_elitism < 0:
            self.species_elitism = 0
        if self.rejuvenation_generations < 1:
            self.rejuvenation_generations = 1
        if self.rejuvenation_baseline_k < 1:
            self.rejuvenation_baseline_k = 1
        if not (0.0 < self.rejuvenation_baseline_alpha <= 1.0):
            self.rejuvenation_baseline_alpha = 0.2
        if self.rejuvenation_improve_margin < 0.0:
            self.rejuvenation_improve_margin = 0.0
        if self.rejuvenation_cooldown is not None and self.rejuvenation_cooldown < 0:
            self.rejuvenation_cooldown = 0


class DefaultStagnation(object):
    @classmethod
    def parse_config(cls, param_dict):
        return StagnationConfig(param_dict)

    @classmethod
    def write_config(cls, f, config):
        write_pretty_params(f, config, config._params)

    def __init__(self, config: StagnationConfig, reporters):
        self.stagnation_config = config
        self.reporters = reporters
        self.max_stagnation = int(config.max_stagnation)
        self.species_elitism = int(config.species_elitism)
        self.rejuvenation_enabled = bool(config.rejuvenation_enabled)
        self.rejuvenation_generations = int(config.rejuvenation_generations)
        self.rej_improve_margin = float(config.rejuvenation_improve_margin)

        species_fitness_func_name = str(config.species_fitness_func).lower().strip()
        if species_fitness_func_name == 'max':
            self.species_fitness_func = max
        elif species_fitness_func_name == 'min':
            self.species_fitness_func = min
        elif species_fitness_func_name == 'mean':
            self.species_fitness_func = lambda xs: float(sum(xs)) / max(1, len(xs))
        elif species_fitness_func_name == 'median':
            self.species_fitness_func = lambda xs: statistics.median(xs)
        else:
            self.species_fitness_func = max

    def _set_improved_now(self, species, generation):
        species.last_improved_gen = int(generation)
        species.last_improved = int(generation)

    def _update_ema(self, species, fitness_value):
        alpha = float(getattr(self.stagnation_config, 'rejuvenation_baseline_alpha', 0.2))
        if species.fitness_ema is None:
            species.fitness_ema = float(fitness_value)
        else:
            species.fitness_ema = (1.0 - alpha) * float(species.fitness_ema) + alpha * float(fitness_value)

    def _compute_rejuvenation_baseline(self, species):
        mode = str(getattr(self.stagnation_config, 'rejuvenation_baseline_mode', 'rolling_mean')).strip().lower()
        if mode == 'best':
            best_fitness = getattr(species, 'best_fitness', -sys.float_info.max)
            if best_fitness <= -sys.float_info.max / 2:
                return float(species.fitness_history[-1]) if species.fitness_history else float(getattr(species, 'fitness', 0.0))
            return float(best_fitness)
        if mode == 'current':
            return float(species.fitness_history[-1]) if species.fitness_history else float(getattr(species, 'fitness', 0.0))
        if mode == 'ema':
            if getattr(species, 'fitness_ema', None) is None:
                return float(species.fitness_history[-1]) if species.fitness_history else float(getattr(species, 'fitness', 0.0))
            return float(species.fitness_ema)
        k = int(getattr(self.stagnation_config, 'rejuvenation_baseline_k', 5))
        k = max(1, k)
        tail = species.fitness_history[-k:] if species.fitness_history else [float(getattr(species, 'fitness', 0.0))]
        return float(sum(tail) / len(tail))

    def update(self, species_set, generation):
        species_data = []
        rejuvenation_after = effective_rejuvenation_after(self.stagnation_config)
        cooldown_length = effective_rejuvenation_cooldown(self.stagnation_config)
        mode = str(getattr(self.stagnation_config, 'rejuvenation_baseline_mode', 'rolling_mean')).strip().lower()

        for sid, species in species_set.species.items():
            ensure_species_runtime_state(species, generation)
            if not getattr(species, 'members', None):
                species.fitness = -sys.float_info.max
                species.adjusted_fitness = None
                species_data.append((sid, species))
                continue

            fitnesses = species.get_fitnesses()
            species.fitness = float(self.species_fitness_func(fitnesses))
            species.adjusted_fitness = None
            species.fitness_history.append(species.fitness)
            self._update_ema(species, species.fitness)

            if species.fitness > species.best_fitness + _EPS:
                species.best_fitness = species.fitness
                self._set_improved_now(species, generation)
                clear_rejuvenation_state(species, clear_cooldown=True)
                clear_pso_intervention_state(species, clear_eligibility=True, clear_post_cooldown=True, clear_sequence=True)

            species_data.append((sid, species))

        species_data.sort(key=lambda item: item[1].fitness)

        results = []
        n_species = len(species_data)
        elitism = int(getattr(self.stagnation_config, 'species_elitism', 0))

        for rank, (sid, species) in enumerate(species_data, start=1):
            stagnant_time = species_stagnant_generations(species, generation)
            protected_by_elitism = (n_species - rank) < elitism
            retire_after_intervention = False

            if self.rejuvenation_enabled and getattr(species, 'members', None):
                if species.rejuvenation_active and species.rejuvenation_until is not None and int(generation) >= int(species.rejuvenation_until):
                    local_opt_config = getattr(getattr(self.reporters, 'config', None), 'local_optimization_config', None)
                    if local_opt_config is None:
                        window_generations = 0
                    else:
                        window_generations = effective_pso_window_generations(local_opt_config)
                    cooldown_until, eligibility_until = start_pso_eligibility_window(
                        species,
                        generation,
                        cooldown_generations=cooldown_length,
                        window_generations=window_generations,
                    )
                    if eligibility_until is not None:
                        if _log_rejuvenation_events():
                            self.reporters.info(
                            f"[Rejuvenation] Species {sid} window ended at gen {generation} with no improvement. "
                            f"Cooldown until gen {cooldown_until if cooldown_until is not None else generation} before PSO eligibility; "
                            f"PSO window lasts until gen {eligibility_until}."
                        )
                    else:
                        if _log_rejuvenation_events():
                            self.reporters.info(
                            f"[Rejuvenation] Species {sid} window ended at gen {generation} with no improvement. "
                            'No PSO eligibility window configured.'
                        )

                intervention_sequence_completed = False
                if not species.rejuvenation_active:
                    intervention_sequence_completed = clear_expired_intervention_sequence(species, generation)

                retire_after_intervention = (
                    intervention_sequence_completed
                    and stagnant_time >= self.max_stagnation
                    and (not protected_by_elitism)
                )

                if not species.rejuvenation_active and not retire_after_intervention:
                    in_pre_cooldown = in_post_rejuvenation_cooldown(species, generation)
                    in_post_cooldown = in_post_pso_cooldown(species, generation)
                    pso_eligible = in_pso_eligibility_window(species, generation)
                    if (
                        (not in_pre_cooldown)
                        and (not in_post_cooldown)
                        and (not pso_eligible)
                        and (not bool(getattr(species, 'intervention_sequence_active', False)))
                        and stagnant_time >= rejuvenation_after
                    ):
                        baseline = self._compute_rejuvenation_baseline(species)
                        start_rejuvenation_window(species, generation, self.rejuvenation_generations, baseline, mode)
                        if _log_rejuvenation_events():
                            self.reporters.info(
                            f"[Rejuvenation] Species {sid} started at gen {generation} "
                            f"(baseline={baseline:.4f}, mode={species.rejuvenation_baseline_mode}, "
                            f"lasts {self.rejuvenation_generations} gens)"
                        )

                if retire_after_intervention:
                    if _log_rejuvenation_events():
                        self.reporters.info(
                        f"[Rejuvenation] Species {sid} completed its intervention sequence and remains stale "
                        f"(stagnation={stagnant_time}/{self.max_stagnation}); species will be pruned while protected genomes remain eligible for elitism."
                    )

                if species.rejuvenation_active and mode != 'best' and species.rejuvenation_baseline is not None:
                    if species.fitness > float(species.rejuvenation_baseline) + float(self.rej_improve_margin):
                        clear_rejuvenation_state(species, clear_cooldown=False)
                        clear_pso_intervention_state(species, clear_eligibility=True, clear_post_cooldown=True, clear_sequence=True)
                        self._set_improved_now(species, generation)
                        if _log_rejuvenation_events():
                            self.reporters.info(
                            f"[Rejuvenation] Species {sid} beat baseline and exits rejuvenation at gen {generation} "
                            f"(fitness={species.fitness:.4f})"
                        )

            in_window = in_rejuvenation_window(species, generation)
            in_pre_cooldown = in_post_rejuvenation_cooldown(species, generation)
            in_pso_window = in_pso_eligibility_window(species, generation)
            in_post_cooldown = in_post_pso_cooldown(species, generation)
            is_stagnant = (
                retire_after_intervention
                or (
                    stagnant_time >= self.max_stagnation
                    and (not protected_by_elitism)
                    and (not in_window)
                    and (not in_pre_cooldown)
                    and (not in_pso_window)
                    and (not in_post_cooldown)
                )
            )
            if not getattr(species, 'members', None):
                is_stagnant = True
            results.append((sid, species, is_stagnant))

        return results
