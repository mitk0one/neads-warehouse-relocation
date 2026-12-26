from neat_custom.config import ConfigParameter, DefaultClassConfig
from neat_custom.mutation_diagnostics import STRUCTURAL_MUTATION_CSV_FIELDS
from neat_custom.species_metrics import species_runtime_metrics

import copy
import csv
import math
import os
import random
from itertools import count
from statistics import mean as stats_mean

try:
    # If you have Species class available here, we can create a placeholder species if needed.
    from neat_custom.species import Species
except Exception:
    Species = None


def _safe_fitness(v):
    """Sort helper: treat None as -inf."""
    if v is None:
        return float("-inf")
    try:
        return float(v)
    except Exception:
        return float("-inf")


class DefaultReproduction(DefaultClassConfig):
    @classmethod
    def parse_config(cls, param_dict):
        # Backward compatibility:
        # Old configs used "elitism" for per-species elite carryover.
        if 'local_elitism' not in param_dict and 'elitism' in param_dict:
            param_dict['local_elitism'] = param_dict.pop('elitism')
        elif 'elitism' in param_dict:
            param_dict.pop('elitism')

        return DefaultClassConfig(
            param_dict,
            [
                ConfigParameter('local_elitism', int, 0),          # per-species elite carryover (default off)
                ConfigParameter('survival_threshold', float, 0.2),
                ConfigParameter('min_species_size', int, 1),

                # Global elitism (current generation)
                ConfigParameter('global_elite_k', int, 0),

                # Hall of Fame (best ever seen)
                ConfigParameter('hall_of_fame_k', int, 0),

                # If we end up short (due to elites etc.), fill with fresh genomes.
                ConfigParameter('fill_with_fresh', bool, True),

                # Fresh genome strategy used when fill_with_fresh is true and the
                # population comes up short after elitism/reproduction.
                #   config_random              -> standard configure_new() genomes
                #   elite_mutant               -> clone strong elite, perturb/mutate structure
                #   species_champion_mutant    -> clone a species champion, perturb/mutate structure
                #   complexity_matched_random  -> random genome expanded toward elite-like size
                #   elite_pruned               -> pruned elite copy with optional light mutation
                #   elite_expansion            -> elite copy biased toward adding structure
                #   elite_weight_reset         -> same elite topology with reset weights
                #   mixed                      -> weighted mixture of the enabled fractions below
                #   conservative              -> preset mixed profile, elite/species focused
                #   balanced                  -> preset mixed profile, recommended default
                #   exploratory               -> preset mixed profile, more random/novelty
                #   exploitative              -> preset mixed profile, stronger elite reuse
                #   prune_bloat               -> preset mixed profile, stronger elite pruning
                ConfigParameter('fresh_genome_strategy', str, 'config_random'),
                # Deprecated compatibility alias. Prefer putting profile names directly
                # in fresh_genome_strategy. Non-custom values here still work for old configs.
                ConfigParameter('fresh_mix_profile', str, 'custom'),
                ConfigParameter('fresh_genome_config_fraction', float, 1.0),
                ConfigParameter('fresh_genome_elite_mutant_fraction', float, 0.0),
                ConfigParameter('fresh_genome_species_champion_fraction', float, 0.0),
                ConfigParameter('fresh_genome_complexity_matched_fraction', float, 0.0),
                ConfigParameter('fresh_genome_elite_pruned_fraction', float, 0.0),
                ConfigParameter('fresh_genome_elite_expansion_fraction', float, 0.0),
                ConfigParameter('fresh_genome_elite_weight_reset_fraction', float, 0.0),
                ConfigParameter('fresh_elite_pool_size', int, 8),
                ConfigParameter('fresh_species_champion_pool_size', int, 12),
                ConfigParameter('fresh_elite_mutation_strength', str, 'moderate'),
                ConfigParameter('fresh_elite_weight_mode', str, 'perturb'),
                ConfigParameter('fresh_elite_prune_dead', bool, True),
                ConfigParameter('fresh_complexity_jitter', float, 0.20),

                # Optional regular/proactive fresh-genome injection. These genomes
                # reserve slots before normal spawn allocation, so they are
                # guaranteed to appear when enabled.
                ConfigParameter('fresh_genome_injection_count', int, 0),
                ConfigParameter('fresh_genome_injection_interval', int, 10),
                ConfigParameter('fresh_genome_injection_probability', float, 1.0),

                # Optional replacement of a fraction of members removed by species
                # pruning with fresh genomes. This also reserves slots before
                # normal spawn allocation.
                ConfigParameter('fresh_genome_pruned_species_replacement_fraction', float, 0.0),

                ConfigParameter('fresh_debug', bool, False),

                # Debug / verification for elitism & HOF.
                # Prints top lists + warns if elites/HOF snapshots change in memory.
                ConfigParameter('debug_elitism', bool, False),

                # Avoid preserving the same canonical genome twice when it appears both
                # in the Hall of Fame and the current generation's global elites.
                # Deduplication uses stable hof_id when available and falls back to
                # a structural+parameter fingerprint.
                ConfigParameter('deduplicate_elites_by_fingerprint', bool, True),

                # Optional concise trace showing where preserved HOF/global elite
                # genomes land after re-speciation. Useful for interpreting cases
                # where a champion appears to move between species IDs.
                ConfigParameter('elite_species_trace', bool, False),
                ConfigParameter('elite_species_trace_max', int, 12),
            ],
        )

    def __init__(self, config, reporters, stagnation):
        self.reproduction_config = config
        self.reporters = reporters
        self.genome_indexer = count(1)
        self.stagnation = stagnation
        self.ancestors = {}

        self.global_elite_k = int(getattr(config, "global_elite_k", 0))
        self.hall_of_fame_k = int(getattr(config, "hall_of_fame_k", 0))
        self.local_elitism = int(getattr(config, "local_elitism", 0))
        self.fill_with_fresh = bool(getattr(config, "fill_with_fresh", True))

        self.fresh_genome_strategy = str(getattr(config, "fresh_genome_strategy", "config_random") or "config_random").strip().lower()
        # Deprecated compatibility alias. New configs should use profile names
        # directly as fresh_genome_strategy values.
        self.fresh_mix_profile = str(getattr(config, "fresh_mix_profile", "custom") or "custom").strip().lower()
        self.fresh_genome_config_fraction = max(0.0, float(getattr(config, "fresh_genome_config_fraction", 1.0)))
        self.fresh_genome_elite_mutant_fraction = max(0.0, float(getattr(config, "fresh_genome_elite_mutant_fraction", 0.0)))
        self.fresh_genome_species_champion_fraction = max(0.0, float(getattr(config, "fresh_genome_species_champion_fraction", 0.0)))
        self.fresh_genome_complexity_matched_fraction = max(0.0, float(getattr(config, "fresh_genome_complexity_matched_fraction", 0.0)))
        self.fresh_genome_elite_pruned_fraction = max(0.0, float(getattr(config, "fresh_genome_elite_pruned_fraction", 0.0)))
        self.fresh_genome_elite_expansion_fraction = max(0.0, float(getattr(config, "fresh_genome_elite_expansion_fraction", 0.0)))
        self.fresh_genome_elite_weight_reset_fraction = max(0.0, float(getattr(config, "fresh_genome_elite_weight_reset_fraction", 0.0)))
        self._apply_fresh_mix_profile()
        self.fresh_elite_pool_size = max(1, int(getattr(config, "fresh_elite_pool_size", 8)))
        self.fresh_species_champion_pool_size = max(1, int(getattr(config, "fresh_species_champion_pool_size", 12)))
        self.fresh_elite_mutation_strength = str(getattr(config, "fresh_elite_mutation_strength", "moderate") or "moderate").strip().lower()
        self.fresh_elite_weight_mode = str(getattr(config, "fresh_elite_weight_mode", "perturb") or "perturb").strip().lower()
        self.fresh_elite_prune_dead = bool(getattr(config, "fresh_elite_prune_dead", True))
        self.fresh_complexity_jitter = max(0.0, float(getattr(config, "fresh_complexity_jitter", 0.20)))
        self.fresh_genome_injection_count = max(0, int(getattr(config, "fresh_genome_injection_count", 0)))
        self.fresh_genome_injection_interval = max(1, int(getattr(config, "fresh_genome_injection_interval", 10)))
        self.fresh_genome_injection_probability = min(1.0, max(0.0, float(getattr(config, "fresh_genome_injection_probability", 1.0))))
        self.fresh_genome_pruned_species_replacement_fraction = min(1.0, max(0.0, float(getattr(config, "fresh_genome_pruned_species_replacement_fraction", 0.0))))
        self.fresh_debug = bool(getattr(config, "fresh_debug", False))

        self.debug_elitism = bool(getattr(config, "debug_elitism", False))
        self.deduplicate_elites_by_fingerprint = bool(getattr(config, "deduplicate_elites_by_fingerprint", True))
        self.elite_species_trace = bool(getattr(config, "elite_species_trace", False))
        self.elite_species_trace_max = max(1, int(getattr(config, "elite_species_trace_max", 12)))

        # Filled during reproduce(), then consumed after the next speciation pass.
        self._pending_elite_species_trace = []
        self._pending_elite_species_skips = []

        # Filled by create_fresh_fill() and reported by reproduce().
        self._last_fresh_fill_report = None

        # Persistent best-ever storage (deep-copied genomes).
        # Stored as list of tuples: (fitness, hof_id, fingerprint, genome_copy)
        # - hof_id is a *canonical* tracking id that stays stable across reinjections
        # - genome_copy is immutable snapshot (never inserted directly; we deepcopy again on injection)
        self._hall_of_fame = []

        self._last_kept_elites = 0

    FRESH_MIX_PROFILES = {
        # Mostly exploit known good architectures while preserving a small
        # stream of random immigrants and species-level diversity.
        'conservative': {
            'config': 0.20, 'elite': 0.45, 'species': 0.25,
            'complexity': 0.10, 'pruned': 0.00, 'expansion': 0.00, 'reset': 0.00,
        },
        # Recommended default for Sokoban + PSO: enough elite exploitation,
        # but not so much that all fresh genomes descend from one champion.
        'balanced': {
            'config': 0.15, 'elite': 0.35, 'species': 0.20,
            'complexity': 0.10, 'pruned': 0.10, 'expansion': 0.07, 'reset': 0.03,
        },
        # More architectural novelty; useful when the population collapses
        # into many similar structures or when transfer to new tasks matters.
        'exploratory': {
            'config': 0.30, 'elite': 0.20, 'species': 0.20,
            'complexity': 0.20, 'pruned': 0.05, 'expansion': 0.05, 'reset': 0.00,
        },
        # Strongly focused around successful architectures.  Can work well
        # with PSO but may reduce structural diversity.
        'exploitative': {
            'config': 0.05, 'elite': 0.55, 'species': 0.20,
            'complexity': 0.05, 'pruned': 0.10, 'expansion': 0.05, 'reset': 0.00,
        },
        # Designed for runs where Hx/dead-node bloat is visible in logs.
        'prune_bloat': {
            'config': 0.10, 'elite': 0.25, 'species': 0.20,
            'complexity': 0.05, 'pruned': 0.30, 'expansion': 0.07, 'reset': 0.03,
        },
    }

    @classmethod
    def fresh_mix_profile_values(cls, profile):
        """Return explicit fresh-genome fractions for a named profile."""
        profile = str(profile or 'custom').strip().lower()
        return cls.FRESH_MIX_PROFILES.get(profile)

    def _apply_fresh_mix_profile(self):
        """Apply high-level fresh-genome presets.

        New configs should express presets directly through
        ``fresh_genome_strategy``.  The strategy value may either be a concrete
        generator (``config_random``, ``elite_mutant``, ..., ``mixed``) or a
        profile name (``conservative``, ``balanced``, ``exploratory``,
        ``exploitative``, ``prune_bloat``).  Profile names are shorthands for
        ``fresh_genome_strategy = mixed`` plus a predefined set of
        ``fresh_genome_*_fraction`` values.

        ``fresh_mix_profile`` is kept only as a backward-compatible alias for
        older configs.  If both are set, an explicit profile in
        ``fresh_genome_strategy`` wins.
        """
        strategy = str(getattr(self, 'fresh_genome_strategy', 'config_random') or 'config_random').strip().lower()
        legacy_profile = str(getattr(self, 'fresh_mix_profile', 'custom') or 'custom').strip().lower()

        self.fresh_genome_strategy_source = strategy
        self.fresh_mix_profile_source = legacy_profile
        self.fresh_mix_profile_applied = False

        profile = None
        values = self.fresh_mix_profile_values(strategy)
        if values is not None:
            profile = strategy
        elif legacy_profile not in {'', 'custom', 'manual', 'none'}:
            values = self.fresh_mix_profile_values(legacy_profile)
            if values is not None:
                profile = legacy_profile

        if values is None:
            self.fresh_mix_profile = 'custom'
            return

        self.fresh_mix_profile = 'custom'
        self.fresh_mix_profile_source = profile
        self.fresh_mix_profile_applied = True
        self.fresh_genome_strategy_source = profile
        self.fresh_genome_strategy = 'mixed'
        self.fresh_genome_config_fraction = values['config']
        self.fresh_genome_elite_mutant_fraction = values['elite']
        self.fresh_genome_species_champion_fraction = values['species']
        self.fresh_genome_complexity_matched_fraction = values['complexity']
        self.fresh_genome_elite_pruned_fraction = values['pruned']
        self.fresh_genome_elite_expansion_fraction = values['expansion']
        self.fresh_genome_elite_weight_reset_fraction = values['reset']

    # -------------------------
    # Structural mutation diagnostics
    # -------------------------
    @staticmethod
    def _sum_stat(stats, name):
        return sum(int(getattr(item, name, 0) or 0) for item in stats)

    def _write_structural_mutation_csv(self, genome_config, stats):
        path = str(getattr(genome_config, 'structural_mutation_diagnostics_csv', '') or '').strip()
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            write_header = (not os.path.exists(path)) or os.path.getsize(path) == 0
            with open(path, 'a', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=STRUCTURAL_MUTATION_CSV_FIELDS)
                if write_header:
                    writer.writeheader()
                for item in stats:
                    writer.writerow(item.as_csv_row())
        except Exception as exc:
            self.reporters.info(f'[StructMut WARNING] Could not write CSV {path!r}: {exc}')

    def _report_structural_mutation_diagnostics(self, generation, genome_config, stats):
        if not stats:
            return
        if not bool(getattr(genome_config, 'structural_mutation_diagnostics', False)):
            return

        self._write_structural_mutation_csv(genome_config, stats)

        attempted_node = self._sum_stat(stats, 'node_add_attempted')
        success_node = self._sum_stat(stats, 'node_add_succeeded')
        attempted_conn = self._sum_stat(stats, 'conn_add_attempted')
        success_conn = self._sum_stat(stats, 'conn_add_succeeded')
        reenabled = self._sum_stat(stats, 'conn_add_reenabled_disabled')
        del_node_attempts = self._sum_stat(stats, 'node_delete_attempted')
        del_node_success = self._sum_stat(stats, 'node_delete_succeeded')
        del_conn_attempts = self._sum_stat(stats, 'conn_delete_attempted')
        del_conn_success = self._sum_stat(stats, 'conn_delete_succeeded')
        exhausted = self._sum_stat(stats, 'conn_add_failed_exhausted')
        existing = self._sum_stat(stats, 'conn_add_failed_existing_enabled')
        output_to_output = self._sum_stat(stats, 'conn_add_failed_output_to_output')
        cycles = self._sum_stat(stats, 'conn_add_failed_cycle')
        no_nodes = self._sum_stat(stats, 'conn_add_failed_no_nodes')

        hidden_delta = sum(int(item.hidden_after) - int(item.hidden_before) for item in stats)
        active_hidden_delta = sum(int(item.active_hidden_after) - int(item.active_hidden_before) for item in stats)
        conn_delta = sum(int(item.total_connections_after) - int(item.total_connections_before) for item in stats)
        active_conn_delta = sum(int(item.active_connections_after) - int(item.active_connections_before) for item in stats)

        self.reporters.info(
            '[StructMut] gen={0} | offspring={1} | add_node={2}/{3} | add_conn={4}/{5} | '
            'reenabled={6} | del_node={7}/{8} | del_conn={9}/{10} | '
            '?hidden={11:+d} active={12:+d} | ?conn={13:+d} active={14:+d}'.format(
                int(generation), len(stats), success_node, attempted_node, success_conn, attempted_conn,
                reenabled, del_node_success, del_node_attempts, del_conn_success, del_conn_attempts,
                hidden_delta, active_hidden_delta, conn_delta, active_conn_delta,
            )
        )
        if attempted_conn > success_conn:
            self.reporters.info(
                '  conn_fail: existing_enabled={0} output_to_output={1} cycle={2} '
                'no_nodes={3} exhausted={4}'.format(
                    existing, output_to_output, cycles, no_nodes, exhausted,
                )
            )

        by_species = {}
        for item in stats:
            sid = getattr(item, 'species_id', None)
            bucket = by_species.setdefault(sid, [])
            bucket.append(item)
        if len(by_species) > 1:
            for sid in sorted(by_species, key=lambda value: -1 if value is None else int(value)):
                group = by_species[sid]
                self.reporters.info(
                    '  s{0}: offspring={1} | add_node={2}/{3} | add_conn={4}/{5} | '
                    '?hidden={6:+d} | ?conn={7:+d}'.format(
                        '?' if sid is None else sid,
                        len(group),
                        self._sum_stat(group, 'node_add_succeeded'),
                        self._sum_stat(group, 'node_add_attempted'),
                        self._sum_stat(group, 'conn_add_succeeded'),
                        self._sum_stat(group, 'conn_add_attempted'),
                        sum(int(item.hidden_after) - int(item.hidden_before) for item in group),
                        sum(int(item.total_connections_after) - int(item.total_connections_before) for item in group),
                    )
                )

    # -------------------------
    # Debug / verification helpers
    # -------------------------
    @staticmethod
    def _genome_fingerprint(g):
        """
        Lightweight structural+param fingerprint.
        Rounding avoids float noise; intended for debug invariants, not cryptographic use.
        """
        try:
            conns = tuple(sorted(
                (k[0], k[1], int(getattr(c, "enabled", False)), round(float(getattr(c, "weight", 0.0)), 6))
                for k, c in getattr(g, "connections", {}).items()
            ))
        except Exception:
            conns = ("<conns_err>",)

        try:
            nodes = tuple(sorted(
                (k,
                 round(float(getattr(n, "bias", 0.0)), 6),
                 round(float(getattr(n, "response", 0.0)), 6),
                 str(getattr(n, "activation", "")),
                 str(getattr(n, "aggregation", "")))
                for k, n in getattr(g, "nodes", {}).items()
            ))
        except Exception:
            nodes = ("<nodes_err>",)

        return (len(nodes), len(conns), hash((nodes, conns)))

    @staticmethod
    def _canonical_elite_id(gid, genome):
        """Return a stable identity for HOF-derived genomes when possible."""
        try:
            return int(getattr(genome, "hof_id"))
        except Exception:
            try:
                return int(gid)
            except Exception:
                return gid

    def _elite_trace_record(self, source, gid, genome, fitness=None, hof_id=None, fingerprint=None):
        """Small serializable record consumed after species assignment."""
        canonical_id = hof_id
        if canonical_id is None:
            canonical_id = self._canonical_elite_id(gid, genome)
        if fingerprint is None:
            fingerprint = self._genome_fingerprint(genome)
        if fitness is None:
            fitness = getattr(genome, "fitness", None)
        try:
            fitness = None if fitness is None else float(fitness)
        except Exception:
            fitness = None
        return {
            "source": str(source),
            "gid": int(gid),
            "hof_id": canonical_id,
            "fitness": fitness,
            "fingerprint": fingerprint,
        }

    def _is_duplicate_elite(self, canonical_id, fingerprint, seen_hof_ids, seen_fingerprints):
        if not self.deduplicate_elites_by_fingerprint:
            return False
        if canonical_id is not None and canonical_id in seen_hof_ids:
            return True
        if fingerprint is not None and fingerprint in seen_fingerprints:
            return True
        return False

    def report_elite_species_trace(self, species, generation):
        """Report where preserved elite/HOF genomes landed after speciation.

        Called by Population.run() immediately after species.speciate(). This is
        intentionally diagnostic only; it does not change species membership or
        species lifecycle state.
        """
        if not self.elite_species_trace:
            self._pending_elite_species_trace = []
            self._pending_elite_species_skips = []
            return

        records = list(self._pending_elite_species_trace or [])
        skipped = list(self._pending_elite_species_skips or [])
        self._pending_elite_species_trace = []
        self._pending_elite_species_skips = []
        if not records and not skipped:
            return

        genome_to_species = {}
        try:
            species_items = list(getattr(species, "species", {}).items())
        except Exception:
            species_items = []
        for sid, s in species_items:
            for gid in getattr(s, "members", {}) or {}:
                genome_to_species[int(gid)] = int(sid)

        total_records = len(records)
        records = records[: self.elite_species_trace_max]
        parts = []
        for rec in records:
            sid = genome_to_species.get(int(rec["gid"]))
            sid_text = "?" if sid is None else str(sid)
            fit = rec.get("fitness")
            fit_text = "None" if fit is None else f"{fit:.5f}"
            parts.append(
                f"{rec['source']} g{rec['gid']} s{sid_text} "
                f"hof={rec.get('hof_id')} fit={fit_text}"
            )

        msg = f"[EliteTrace] gen={int(generation)} | kept={total_records}"
        if parts:
            msg += " | " + "; ".join(parts)
        if skipped:
            msg += f" | skipped_duplicates={len(skipped)}"
        self.reporters.info(msg)

        if skipped:
            detail = []
            for item in skipped[: self.elite_species_trace_max]:
                detail.append(
                    f"{item.get('source')} g{item.get('gid')} hof={item.get('hof_id')} reason={item.get('reason')}"
                )
            if detail:
                self.reporters.info("  elite_dedup: " + "; ".join(detail))

    def _dbg(self, msg: str):
        if self.debug_elitism:
            self.reporters.info(msg)

    # -------------------------
    # Fresh genome helpers
    # -------------------------
    @staticmethod
    def _clear_fresh_identity(genome):
        """Fresh genomes must not keep HOF/canonical tracking identity."""
        genome.fitness = None
        for attr in ("hof_id", "species_id"):
            try:
                if hasattr(genome, attr):
                    delattr(genome, attr)
            except Exception:
                pass
        return genome

    @staticmethod
    def _active_complexity(genome, genome_config):
        try:
            active_hidden, active_connections = genome.get_active_subgraph(genome_config)
            return len(active_hidden), len(active_connections)
        except Exception:
            enabled = sum(1 for c in getattr(genome, 'connections', {}).values() if getattr(c, 'enabled', False))
            hidden = len([k for k in getattr(genome, 'nodes', {}) if k not in getattr(genome_config, 'output_keys', [])])
            return hidden, enabled

    @staticmethod
    def _total_hidden_and_connections(genome, genome_config):
        output_keys = set(getattr(genome_config, 'output_keys', []))
        hidden_total = len([k for k in getattr(genome, 'nodes', {}) if k not in output_keys])
        conn_total = len(getattr(genome, 'connections', {}))
        conn_enabled = sum(1 for c in getattr(genome, 'connections', {}).values() if getattr(c, 'enabled', False))
        return hidden_total, conn_enabled, conn_total

    def _fresh_complexity_snapshot(self, genome, genome_config):
        if genome is None:
            return None
        active_hidden, active_conns = self._active_complexity(genome, genome_config)
        hidden_total, conn_enabled, conn_total = self._total_hidden_and_connections(genome, genome_config)
        return {
            'active_hidden': int(active_hidden),
            'active_conns': int(active_conns),
            'hidden_total': int(hidden_total),
            'conn_enabled': int(conn_enabled),
            'conn_total': int(conn_total),
        }

    @staticmethod
    def _summarize_numbers(values):
        values = [float(v) for v in values if v is not None]
        if not values:
            return 'n/a'
        return f"mean={stats_mean(values):.1f}, min={min(values):.0f}, max={max(values):.0f}"

    @staticmethod
    def _short_counts(counts):
        if not counts:
            return 'none'
        return ', '.join(f'{name}={count}' for name, count in sorted(counts.items()))

    def _fresh_strength_counts(self, mode=None):
        """Return rough structural mutation counts for elite-derived fresh genomes."""
        mode = (mode or self.fresh_elite_mutation_strength or 'moderate').strip().lower()
        table = {
            'none': (0, 0, 0, 0),
            'light': (1, 2, 0, 0),
            'moderate': (2, 5, 1, 1),
            'strong': (4, 10, 2, 2),
            'aggressive': (7, 18, 4, 4),
        }
        return table.get(mode, table['moderate'])

    def _reset_or_perturb_fresh_weights(self, genome, genome_config, mode=None):
        """Change weights for a fresh clone without changing topology."""
        mode = (mode or self.fresh_elite_weight_mode or 'perturb').strip().lower()
        if mode in ('keep', 'none', 'unchanged'):
            return
        for cg in getattr(genome, 'connections', {}).values():
            try:
                if mode in ('reset', 'random', 'reinitialize'):
                    cg.init_attributes(genome_config)
                else:
                    # Perturbation deliberately reuses the configured weight mutation machinery.
                    cg.mutate(genome_config, mutation_factor=1.0)
            except Exception:
                pass
        for ng in getattr(genome, 'nodes', {}).values():
            try:
                if mode in ('reset', 'random', 'reinitialize'):
                    ng.init_attributes(genome_config)
                elif mode in ('perturb', 'mutate'):
                    ng.mutate(genome_config, mutation_factor=1.0)
            except Exception:
                pass

    def _make_config_random_fresh(self, genome_type, genome_config, gid):
        genome = genome_type(gid)
        genome.configure_new(genome_config)
        return self._clear_fresh_identity(genome)

    def _clone_for_fresh(self, base, genome_type, genome_config, gid, prune_dead=False):
        if base is None:
            return self._make_config_random_fresh(genome_type, genome_config, gid)
        if prune_dead:
            try:
                clone = base.get_pruned_copy(genome_config)
            except Exception:
                clone = copy.deepcopy(base)
        else:
            clone = copy.deepcopy(base)
        clone.key = gid
        return self._clear_fresh_identity(clone)

    def _mutate_fresh_structure(self, genome, genome_config, mode=None, expansion_only=False):
        add_nodes, add_conns, del_nodes, del_conns = self._fresh_strength_counts(mode)
        if expansion_only:
            del_nodes = 0
            del_conns = 0
            add_nodes = max(1, add_nodes)
            add_conns = max(2, add_conns)
        for _ in range(max(0, add_nodes)):
            genome.mutate_add_node(genome_config)
        for _ in range(max(0, add_conns)):
            genome.mutate_add_connection(genome_config)
        for _ in range(max(0, del_nodes)):
            genome.mutate_delete_node(genome_config)
        for _ in range(max(0, del_conns)):
            genome.mutate_delete_connection()

    def _make_elite_mutant_fresh(self, base, genome_type, genome_config, gid, *, prune_dead=None, expansion_only=False, weight_mode=None, strength=None):
        genome = self._clone_for_fresh(
            base, genome_type, genome_config, gid,
            prune_dead=self.fresh_elite_prune_dead if prune_dead is None else prune_dead,
        )
        self._reset_or_perturb_fresh_weights(genome, genome_config, mode=weight_mode)
        self._mutate_fresh_structure(genome, genome_config, mode=strength, expansion_only=expansion_only)
        return self._clear_fresh_identity(genome)

    def _make_complexity_matched_fresh(self, base, genome_type, genome_config, gid):
        genome = self._make_config_random_fresh(genome_type, genome_config, gid)
        if base is None:
            return genome
        target_hidden, target_conns = self._active_complexity(base, genome_config)
        jitter = float(self.fresh_complexity_jitter)
        if jitter > 0.0:
            target_hidden = int(round(target_hidden * random.uniform(max(0.0, 1.0 - jitter), 1.0 + jitter)))
            target_conns = int(round(target_conns * random.uniform(max(0.0, 1.0 - jitter), 1.0 + jitter)))
        output_keys = set(getattr(genome_config, 'output_keys', []))
        current_hidden = len([k for k in genome.nodes if k not in output_keys])
        while current_hidden < max(0, target_hidden):
            node_key = genome_config.get_new_node_key(genome.nodes)
            genome.nodes[node_key] = genome.create_node(genome_config, node_key)
            current_hidden += 1
        # Add connections up to target enabled-ish complexity. This is intentionally
        # best effort because topology constraints may reject some additions.
        attempts = 0
        while len(getattr(genome, 'connections', {})) < max(0, target_conns) and attempts < max(20, target_conns * 5):
            genome.mutate_add_connection(genome_config)
            attempts += 1
        self._reset_or_perturb_fresh_weights(genome, genome_config, mode='reset')
        return self._clear_fresh_identity(genome)

    def _fresh_strategy_weights(self):
        strategy = self.fresh_genome_strategy
        if strategy and strategy != 'mixed':
            aliases = {
                'random': 'config_random',
                'config': 'config_random',
                'new': 'config_random',
                'species_champion': 'species_champion_mutant',
                'champion_mutant': 'species_champion_mutant',
                'complexity_matched': 'complexity_matched_random',
                'pruned': 'elite_pruned',
                'expansion': 'elite_expansion',
                'weight_reset': 'elite_weight_reset',
            }
            strategy = aliases.get(strategy, strategy)
            return [(strategy, 1.0)]
        weights = [
            ('config_random', self.fresh_genome_config_fraction),
            ('elite_mutant', self.fresh_genome_elite_mutant_fraction),
            ('species_champion_mutant', self.fresh_genome_species_champion_fraction),
            ('complexity_matched_random', self.fresh_genome_complexity_matched_fraction),
            ('elite_pruned', self.fresh_genome_elite_pruned_fraction),
            ('elite_expansion', self.fresh_genome_elite_expansion_fraction),
            ('elite_weight_reset', self.fresh_genome_elite_weight_reset_fraction),
        ]
        weights = [(name, float(w)) for name, w in weights if float(w) > 0.0]
        if not weights:
            weights = [('config_random', 1.0)]
        return weights

    @staticmethod
    def _weighted_choice(weighted):
        total = sum(max(0.0, float(w)) for _name, w in weighted)
        if total <= 0:
            return weighted[0][0]
        roll = random.random() * total
        acc = 0.0
        for name, weight in weighted:
            acc += max(0.0, float(weight))
            if roll <= acc:
                return name
        return weighted[-1][0]

    def _build_fresh_pools(self, all_individuals, remaining_species, hof_snapshots, global_elites):
        elite_pool = []
        for fit, _hof_id, _fp, gcopy in hof_snapshots:
            elite_pool.append((float(fit), gcopy))
        for _gid, genome in global_elites:
            elite_pool.append((_safe_fitness(getattr(genome, 'fitness', None)), genome))
        elite_pool.extend((_safe_fitness(getattr(g, 'fitness', None)), g) for _gid, g in all_individuals)
        elite_pool.sort(key=lambda item: item[0], reverse=True)
        # Dedup by fingerprint to avoid using the same HOF/global clone repeatedly.
        unique_elites = []
        seen = set()
        for fit, genome in elite_pool:
            fp = self._genome_fingerprint(genome)
            if fp in seen:
                continue
            seen.add(fp)
            unique_elites.append((fit, genome))
            if len(unique_elites) >= self.fresh_elite_pool_size:
                break

        champion_pool = []
        for s in remaining_species:
            members = list(getattr(s, 'members', {}).items())
            if not members:
                continue
            gid, champion = max(members, key=lambda kv: _safe_fitness(getattr(kv[1], 'fitness', None)))
            champion_pool.append((_safe_fitness(getattr(champion, 'fitness', None)), champion))
        champion_pool.sort(key=lambda item: item[0], reverse=True)
        champion_pool = champion_pool[: self.fresh_species_champion_pool_size]
        return [g for _fit, g in unique_elites], [g for _fit, g in champion_pool]

    def create_fresh_fill(self, genome_type, genome_config, num_genomes, *, all_individuals=None, remaining_species=None, hof_snapshots=None, global_elites=None, reason='fill_shortfall'):
        all_individuals = list(all_individuals or [])
        remaining_species = list(remaining_species or [])
        hof_snapshots = list(hof_snapshots or [])
        global_elites = list(global_elites or [])
        elite_pool, champion_pool = self._build_fresh_pools(all_individuals, remaining_species, hof_snapshots, global_elites)
        weighted = self._fresh_strategy_weights()
        new_genomes = {}
        counts = {}
        parent_source_counts = {}
        samples = []
        selections = []
        active_hidden_values = []
        active_conn_values = []
        total_hidden_values = []
        enabled_conn_values = []
        total_conn_values = []

        for _ in range(num_genomes):
            key = next(self.genome_indexer)
            strategy = self._weighted_choice(weighted)
            elite = random.choice(elite_pool) if elite_pool else None
            champion = random.choice(champion_pool) if champion_pool else elite
            parent = None
            parent_source = 'config'

            if strategy == 'config_random':
                g = self._make_config_random_fresh(genome_type, genome_config, key)
            elif strategy == 'elite_mutant':
                parent = elite
                parent_source = 'elite'
                g = self._make_elite_mutant_fresh(elite, genome_type, genome_config, key)
            elif strategy == 'species_champion_mutant':
                parent = champion
                parent_source = 'species_champion'
                g = self._make_elite_mutant_fresh(champion, genome_type, genome_config, key)
            elif strategy == 'complexity_matched_random':
                parent = elite
                parent_source = 'elite_complexity'
                g = self._make_complexity_matched_fresh(elite, genome_type, genome_config, key)
            elif strategy == 'elite_pruned':
                parent = elite
                parent_source = 'elite'
                g = self._make_elite_mutant_fresh(elite, genome_type, genome_config, key, prune_dead=True, strength='light')
            elif strategy == 'elite_expansion':
                parent = elite
                parent_source = 'elite'
                g = self._make_elite_mutant_fresh(elite, genome_type, genome_config, key, prune_dead=False, expansion_only=True)
            elif strategy == 'elite_weight_reset':
                parent = elite
                parent_source = 'elite'
                g = self._make_elite_mutant_fresh(elite, genome_type, genome_config, key, prune_dead=False, weight_mode='reset', strength='none')
            else:
                g = self._make_config_random_fresh(genome_type, genome_config, key)
                strategy = 'config_random'

            new_genomes[key] = g
            self.ancestors[key] = tuple()
            counts[strategy] = counts.get(strategy, 0) + 1
            parent_source_counts[parent_source] = parent_source_counts.get(parent_source, 0) + 1
            if len(selections) < 12:
                parent_key = getattr(parent, 'key', None) if parent is not None else None
                if parent_key is None:
                    parent_text = parent_source
                else:
                    parent_text = f'{parent_source}:{parent_key}'
                selections.append(f'g{int(key)}:{strategy}<-{parent_text}')

            child_snapshot = self._fresh_complexity_snapshot(g, genome_config)
            if child_snapshot is not None:
                active_hidden_values.append(child_snapshot['active_hidden'])
                active_conn_values.append(child_snapshot['active_conns'])
                total_hidden_values.append(child_snapshot['hidden_total'])
                enabled_conn_values.append(child_snapshot['conn_enabled'])
                total_conn_values.append(child_snapshot['conn_total'])

            if self.fresh_debug and len(samples) < 8:
                parent_snapshot = self._fresh_complexity_snapshot(parent, genome_config)
                samples.append({
                    'gid': int(key),
                    'strategy': strategy,
                    'parent_source': parent_source,
                    'parent_key': getattr(parent, 'key', None) if parent is not None else None,
                    'parent_fitness': getattr(parent, 'fitness', None) if parent is not None else None,
                    'parent': parent_snapshot,
                    'child': child_snapshot,
                })

        self._last_fresh_fill_report = {
            'filled': int(num_genomes),
            'reason': str(reason or 'fill_shortfall'),
            'strategy': self.fresh_genome_strategy,
            'weighted': list(weighted),
            'counts': counts,
            'parent_source_counts': parent_source_counts,
            'elite_pool_size': len(elite_pool),
            'champion_pool_size': len(champion_pool),
            'active_hidden_summary': self._summarize_numbers(active_hidden_values),
            'active_conn_summary': self._summarize_numbers(active_conn_values),
            'total_hidden_summary': self._summarize_numbers(total_hidden_values),
            'enabled_conn_summary': self._summarize_numbers(enabled_conn_values),
            'total_conn_summary': self._summarize_numbers(total_conn_values),
            'samples': samples,
            'selections': selections,
        }
        return new_genomes

    @staticmethod
    def _format_fresh_snapshot(snapshot):
        if not snapshot:
            return 'n/a'
        return (
            f"hidden={snapshot.get('active_hidden')}/{snapshot.get('hidden_total')} active/total, "
            f"conns={snapshot.get('active_conns')}/{snapshot.get('conn_enabled')}/{snapshot.get('conn_total')} active/enabled/total"
        )

    def _report_fresh_fill(self, *, deleted_species_ids=None):
        report = self._last_fresh_fill_report
        if not report:
            return

        deleted_species_ids = list(deleted_species_ids or [])
        deleted_text = '-' if not deleted_species_ids else ','.join(str(sid) for sid in sorted(deleted_species_ids))
        weighted_text = ', '.join(f'{name}:{weight:g}' for name, weight in report.get('weighted', [])) or 'none'
        selections = list(report.get('selections', []))
        selected_text = ', '.join(selections) if selections else 'none'
        filled = int(report.get('filled', 0) or 0)
        if filled > len(selections):
            selected_text += f' ... +{filled - len(selections)} more'
        self.reporters.info(
            f"[FreshGenomes] filled={filled} | "
            f"reason={report.get('reason', 'fill_shortfall')} | "
            f"strategy={report.get('strategy')} | "
            f"deleted_species=[{deleted_text}] | "
            f"selected_strategies={self._short_counts(report.get('counts', {}))} | "
            f"parent_sources={self._short_counts(report.get('parent_source_counts', {}))} | "
            f"available_parent_pools=elite:{report.get('elite_pool_size', 0)}, species_champion:{report.get('champion_pool_size', 0)} | "
            f"mix_weights={weighted_text}"
        )
        self.reporters.info(f"  fresh_selected: {selected_text}")
        self.reporters.info(
            f"  fresh_shape: active_hidden({report.get('active_hidden_summary')}) | "
            f"total_hidden({report.get('total_hidden_summary')}) | "
            f"active_conns({report.get('active_conn_summary')}) | "
            f"enabled_conns({report.get('enabled_conn_summary')}) | "
            f"total_conns({report.get('total_conn_summary')})"
        )

        if self.fresh_debug:
            for sample in report.get('samples', []):
                parent_fit = sample.get('parent_fitness')
                if parent_fit is None:
                    parent_fit_text = 'n/a'
                else:
                    try:
                        parent_fit_text = f'{float(parent_fit):.5f}'
                    except Exception:
                        parent_fit_text = str(parent_fit)
                self.reporters.info(
                    f"  fresh_sample g{sample.get('gid')} strategy={sample.get('strategy')} "
                    f"parent={sample.get('parent_source')}:{sample.get('parent_key')} fit={parent_fit_text} | "
                    f"parent_shape=({self._format_fresh_snapshot(sample.get('parent'))}) -> "
                    f"child_shape=({self._format_fresh_snapshot(sample.get('child'))})"
                )

    def create_new(self, genome_type, genome_config, num_genomes):
        new_genomes = {}
        for _ in range(num_genomes):
            key = next(self.genome_indexer)
            g = genome_type(key)
            g.configure_new(genome_config)
            new_genomes[key] = g
            self.ancestors[key] = tuple()
        return new_genomes

    @staticmethod
    def compute_spawn(adjusted_fitness, previous_sizes, pop_size, min_species_size):
        af_sum = sum(adjusted_fitness)
        spawn_amounts = []

        for af, ps in zip(adjusted_fitness, previous_sizes):
            if af_sum > 0:
                s = max(min_species_size, af / af_sum * pop_size)
            else:
                s = min_species_size

            d = (s - ps) * 0.5
            c = int(round(d))
            spawn = ps
            if abs(c) > 0:
                spawn += c
            elif d > 0:
                spawn += 1
            elif d < 0:
                spawn -= 1

            spawn_amounts.append(spawn)

        total_spawn = sum(spawn_amounts)
        if total_spawn <= 0:
            n = max(1, len(previous_sizes))
            return [max(min_species_size, pop_size // n) for _ in previous_sizes]

        norm = pop_size / total_spawn
        spawn_amounts = [max(min_species_size, int(round(n * norm))) for n in spawn_amounts]
        return spawn_amounts

    def _update_hall_of_fame(self, population_items):
        """
        Keep top-K best-ever genomes (deep-copied snapshots).

        Important:
        - We store a canonical `hof_id` for stable tracking.
        - We store an immutable snapshot (deepcopy).
        - We deduplicate by hof_id (so HOF doesn't fill with repeats).
        """
        if self.hall_of_fame_k <= 0:
            return

        for gid, genome in population_items:
            if genome.fitness is None:
                continue

            gcopy = copy.deepcopy(genome)

            # Canonical tracking id:
            # - If genome already has hof_id, keep it (re-injected HOF carries it)
            # - Else set it to current gid (first time it enters HOF)
            gcopy.hof_id = int(getattr(genome, "hof_id", gid))

            fp = self._genome_fingerprint(gcopy)

            self._hall_of_fame.append((float(genome.fitness), int(gcopy.hof_id), fp, gcopy))

        # Sort by fitness desc; tie-break by hof_id for stability.
        self._hall_of_fame.sort(key=lambda t: (t[0], -t[1]), reverse=True)

        # Deduplicate by hof_id while preserving sorted order.
        unique = []
        seen = set()
        for fit, hof_id, fp, gcopy in self._hall_of_fame:
            if hof_id in seen:
                continue
            seen.add(hof_id)
            unique.append((fit, hof_id, fp, gcopy))
            if len(unique) >= self.hall_of_fame_k:
                break

        self._hall_of_fame = unique

        if self.debug_elitism and self._hall_of_fame:
            txt = ", ".join([f"{fit:.3f}(hof_id={hid})" for fit, hid, _fp, _g in self._hall_of_fame])
            self._dbg(f"[HOF] {txt}")

    def _select_global_elites(self, all_individuals):
        if self.global_elite_k <= 0 or not all_individuals:
            return []
        # robust even if some fitness is None
        return sorted(all_individuals, key=lambda kv: _safe_fitness(kv[1].fitness), reverse=True)[: self.global_elite_k]

    def _ensure_species_nonempty_after_reseed(self, species, new_population, generation):
        """
        Population.run() checks `if not self.species.species` immediately after reproduce().
        If we reseed, guarantee a non-empty species dict *right now*.
        """
        if species.species:
            return

        if not new_population:
            return

        any_genome = next(iter(new_population.values()))

        # If we can construct a Species object, do it; otherwise keep a minimal shim.
        if Species is not None:
            s = Species(1, generation)
            s.representative = any_genome
            s.members = {}
            species.species = {1: s}
        else:
            class _S:
                pass
            s = _S()
            s.key = 1
            s.representative = any_genome
            s.members = {}
            species.species = {1: s}

    def _regular_fresh_injection_count(self, generation):
        """Return the proactive fresh-genome injection budget for this generation."""
        if not self.fill_with_fresh or self.fresh_genome_injection_count <= 0:
            return 0
        if self.fresh_genome_injection_interval <= 0:
            return 0
        if int(generation) % self.fresh_genome_injection_interval != 0:
            return 0
        if random.random() > self.fresh_genome_injection_probability:
            return 0
        return int(self.fresh_genome_injection_count)

    def _reserved_fresh_count(self, generation, removed_members, available_slots):
        """Compute fresh slots reserved before normal reproduction."""
        if not self.fill_with_fresh or available_slots <= 0:
            return 0, {}

        periodic = self._regular_fresh_injection_count(generation)
        pruned_requested = 0.0
        pruned = 0
        if removed_members > 0 and self.fresh_genome_pruned_species_replacement_fraction > 0.0:
            pruned_requested = float(removed_members) * self.fresh_genome_pruned_species_replacement_fraction
            # A positive replacement fraction should actually reserve at least one
            # fresh slot when a species was pruned. Using round() caused small
            # pruned species to become 0 (for example: 5 removed x 0.1 = 0.5,
            # and Python rounds 0.5 to 0). Ceil keeps the setting meaningful.
            pruned = int(math.ceil(pruned_requested))

        raw_total = max(0, periodic) + max(0, pruned)
        total = min(int(available_slots), int(raw_total))
        parts = {
            'periodic': int(periodic),
            'pruned_replacement': int(pruned),
            'pruned_replacement_requested': float(pruned_requested),
        }
        return total, parts

    def reproduce(self, config, species, pop_size, generation):
        # ---- Step 0: Snapshot all genomes ----
        all_species_list = list(species.species.items())
        all_individuals_all_species = []

        for sid, s in all_species_list:
            for gid, genome in getattr(s, "members", {}).items():
                all_individuals_all_species.append((gid, genome))

        # Update Hall of Fame using current population snapshot
        self._update_hall_of_fame(all_individuals_all_species)

        # ---- Step 1: Stagnation update ----
        all_fitnesses = []
        remaining_species = []
        stagnant_species_ids = set()
        stagnant_species_details = []

        for sid, s, stagnant in self.stagnation.update(species, generation):
            # Skip broken/empty species early to avoid empty mating pools later.
            if not getattr(s, "members", None):
                stagnant = True

            if stagnant:
                stagnant_species_ids.add(sid)
                members = getattr(s, "members", {}) or {}
                stagnant_species_details.append((sid, len(members), _safe_fitness(getattr(s, 'fitness', None)), _safe_fitness(getattr(s, 'best_fitness', None))))
                self.reporters.species_stagnant(sid, s)
            else:
                # only count fitnesses if genomes exist
                all_fitnesses.extend(m.fitness for m in s.members.values() if m.fitness is not None)
                remaining_species.append(s)

        removed_members = 0
        if stagnant_species_details:
            removed_members = sum(n for _sid, n, _fit, _best in stagnant_species_details)
            shown = []
            for sid, n, fit, best in sorted(stagnant_species_details)[:12]:
                fit_txt = '--' if fit == float('-inf') else f'{fit:.3f}'
                best_txt = '--' if best == float('-inf') else f'{best:.3f}'
                shown.append(f's{sid}(n={n},fit={fit_txt},best={best_txt})')
            suffix = ''
            if len(stagnant_species_details) > 12:
                suffix = f' ... +{len(stagnant_species_details) - 12} more'
            self.reporters.info(
                f"[SpeciesPrune] gen={generation} | pruned_species={len(stagnant_species_details)} "
                f"removed_members={removed_members} | survivors={len(remaining_species)} | "
                + '; '.join(shown) + suffix
            )

        no_survivors = (len(remaining_species) == 0)

        # ---- Step 2: Build elite set (HOF + global elites) ----
        global_elites = self._select_global_elites(all_individuals_all_species)

        if self.debug_elitism and global_elites:
            topg = ", ".join([f"{_safe_fitness(g.fitness):.3f}(gid={gid})" for gid, g in global_elites])
            self._dbg(f"[Global Elites] {topg}")

        # Snapshot fingerprints for verification (global elites should be unchanged)
        global_elite_fp = {}
        if self.debug_elitism:
            for gid, elite in global_elites:
                global_elite_fp[int(gid)] = self._genome_fingerprint(elite)

        # NOTE: We KEEP global elites even if their old species was stagnant,
        # because your goal is "don't lose the best genomes".
        filtered_global_elites = global_elites

        # Build list of HOF snapshots (stored immutably in _hall_of_fame)
        hof_snapshots = []
        if self.hall_of_fame_k > 0 and self._hall_of_fame:
            for fit, hof_id, fp, gcopy in self._hall_of_fame:
                hof_snapshots.append((fit, hof_id, fp, gcopy))

        new_population = {}
        structural_mutation_stats = []
        self._pending_elite_species_trace = []
        self._pending_elite_species_skips = []
        seen_elite_hof_ids = set()
        seen_elite_fingerprints = set()

        # 2a) Add HOF first (fresh ids)
        # IMPORTANT: inject a deepcopy to keep stored HOF immutable
        kept_hof = 0
        for fit, hof_id, fp, hof_stored in hof_snapshots:
            if len(new_population) >= pop_size:
                break

            # Verify stored HOF didn't mutate in memory (debug only)
            if self.debug_elitism:
                fp_now = self._genome_fingerprint(hof_stored)
                if fp_now != fp:
                    self.reporters.info(
                        f"[HOF WARNING] Stored HOF snapshot changed in memory! hof_id={hof_id} "
                        f"fp={fp} -> {fp_now}"
                    )

            injected = copy.deepcopy(hof_stored)
            # preserve canonical id
            injected.hof_id = int(getattr(injected, "hof_id", hof_id))

            new_id = next(self.genome_indexer)
            injected.key = new_id

            new_population[new_id] = injected
            self.ancestors[new_id] = tuple()
            kept_hof += 1
            seen_elite_hof_ids.add(int(injected.hof_id))
            seen_elite_fingerprints.add(fp)
            self._pending_elite_species_trace.append(
                self._elite_trace_record("HOF", new_id, injected, fitness=fit, hof_id=int(injected.hof_id), fingerprint=fp)
            )

        # 2b) Add global elites (keep original ids), optionally skipping copies
        # already preserved via HOF. This prevents spending two elite slots on
        # the same canonical genome when HOF and global elite overlap.
        kept_global = 0
        skipped_global_duplicates = 0
        for gid, elite in filtered_global_elites:
            if len(new_population) >= pop_size:
                break
            if gid in new_population:
                continue

            canonical_id = self._canonical_elite_id(gid, elite)
            fp = self._genome_fingerprint(elite)
            if self._is_duplicate_elite(canonical_id, fp, seen_elite_hof_ids, seen_elite_fingerprints):
                skipped_global_duplicates += 1
                self._pending_elite_species_skips.append({
                    "source": "GLOBAL",
                    "gid": int(gid),
                    "hof_id": canonical_id,
                    "reason": "hof_or_fingerprint_duplicate",
                })
                continue

            # Keep key consistent just in case
            try:
                elite.key = gid
            except Exception:
                pass

            new_population[gid] = elite
            kept_global += 1
            if canonical_id is not None:
                seen_elite_hof_ids.add(canonical_id)
            seen_elite_fingerprints.add(fp)
            self._pending_elite_species_trace.append(
                self._elite_trace_record("GLOBAL", gid, elite, fingerprint=fp)
            )

        kept_elites = len(new_population)
        self._last_kept_elites = kept_elites
        dedup_suffix = ""
        if self.deduplicate_elites_by_fingerprint and skipped_global_duplicates:
            dedup_suffix = f", skipped_duplicate_global={skipped_global_duplicates}"
        self.reporters.info(
            f"[Elitism] kept_elites={kept_elites} (HOF_k={self.hall_of_fame_k}, "
            f"global_elite_k={self.global_elite_k}, local_elitism={self.local_elitism}{dedup_suffix})"
        )

        # Debug verification: did any global elite change?
        if self.debug_elitism and global_elite_fp:
            for gid, fp in global_elite_fp.items():
                if gid in new_population:
                    fp2 = self._genome_fingerprint(new_population[gid])
                    if fp2 != fp:
                        self.reporters.info(f"[ELITE WARNING] Global elite {gid} changed! {fp} -> {fp2}")

        # ---- Step 2.5: If no survivors, reseed from fresh genomes when enabled ----
        if no_survivors:
            if self.fill_with_fresh:
                needed = max(0, pop_size - len(new_population))
                if needed > 0:
                    self._last_fresh_fill_report = None
                    fresh = self.create_fresh_fill(
                        config.genome_type,
                        config.genome_config,
                        needed,
                        all_individuals=all_individuals_all_species,
                        remaining_species=[],
                        hof_snapshots=hof_snapshots,
                        global_elites=global_elites,
                        reason='no_surviving_species_reseed',
                    )
                    new_population.update(fresh)
                    self._report_fresh_fill(deleted_species_ids=stagnant_species_ids)
                species.species = {}
                self._ensure_species_nonempty_after_reseed(species, new_population, generation)
                self._report_structural_mutation_diagnostics(generation, config.genome_config, structural_mutation_stats)
                for gid, g in new_population.items():
                    try:
                        g.key = gid
                    except Exception:
                        pass
                self.reporters.info(
                    f'[Reproduction] No surviving species remained; reseeded population with {len(new_population)} genomes.'
                )
                return new_population

            species.species = {}
            self.reporters.info('[Reproduction] No surviving species remain; signalling complete extinction.')
            return {}

        # ---- Step 3: Adjusted fitness + spawn (only for remaining species) ----
        if not all_fitnesses:
            adjusted_fitnesses = [1.0 for _ in remaining_species]
            self.reporters.info("Average adjusted fitness: 1.000")
        else:
            min_fitness = min(all_fitnesses)
            max_fitness = max(all_fitnesses)
            fitness_range = max(1.0, max_fitness - min_fitness)

            for s in remaining_species:
                msf = stats_mean([m.fitness for m in s.members.values() if m.fitness is not None])
                s.adjusted_fitness = (msf - min_fitness) / fitness_range

            adjusted_fitnesses = [s.adjusted_fitness for s in remaining_species]
            self.reporters.info(f"Average adjusted fitness: {stats_mean(adjusted_fitnesses):.3f}")

        prev_sizes = [len(s.members) for s in remaining_species]
        min_species_size = max(int(self.reproduction_config.min_species_size), int(self.local_elitism))

        available_after_elites = max(0, pop_size - len(new_population))
        reserved_fresh_count, reserved_fresh_parts = self._reserved_fresh_count(
            generation,
            removed_members,
            available_after_elites,
        )
        if reserved_fresh_count > 0:
            parts_text_items = []
            for name, value in reserved_fresh_parts.items():
                if name == 'pruned_replacement_requested':
                    continue
                if int(value) > 0:
                    parts_text_items.append(f'{name}:{int(value)}')
            requested = float(reserved_fresh_parts.get('pruned_replacement_requested', 0.0) or 0.0)
            if requested > 0.0:
                parts_text_items.append(f'pruned_replacement_requested:{requested:.2f}')
            parts_text = ','.join(parts_text_items) or 'none'
            self.reporters.info(
                f'[FreshGenomes] reserved={reserved_fresh_count} | reason=pre_spawn_reserve | reserve_sources={parts_text}'
            )

        effective_pop_size = max(0, pop_size - len(new_population) - reserved_fresh_count)
        spawn_amounts = self.compute_spawn(adjusted_fitnesses, prev_sizes, effective_pop_size, min_species_size) if effective_pop_size > 0 else [0 for _ in remaining_species]

        # ---- Step 4: Build next generation from species ----
        species.species = {s.key: s for s in remaining_species}

        for spawn, s in zip(spawn_amounts, remaining_species):
            spawn = int(spawn)
            if spawn <= 0:
                continue

            old_members = list(s.members.items())
            if not old_members:
                continue
            old_members.sort(key=lambda x: _safe_fitness(x[1].fitness), reverse=True)

            # ---- Local elitism (optional; default 0) ----
            actually_added = 0
            if self.local_elitism > 0:
                for mid, m in old_members[: self.local_elitism]:
                    if len(new_population) >= pop_size - reserved_fresh_count:
                        break
                    if mid not in new_population:
                        new_population[mid] = m
                        actually_added += 1

            spawn = max(0, spawn - actually_added)
            if spawn <= 0 or len(new_population) >= pop_size - reserved_fresh_count:
                continue

            # ---- Parent selection pool ----
            repro_cutoff = max(
                2,
                int(math.ceil(float(self.reproduction_config.survival_threshold) * len(old_members)))
            )
            mating_pool = old_members[:repro_cutoff]

            if not mating_pool:
                continue

            runtime = species_runtime_metrics(
                s,
                generation,
                getattr(self.stagnation, 'stagnation_config', None),
                config.genome_config,
            )

            # Print mutation boost summary (once per species per generation)
            if runtime.in_rejuvenation_window:
                self.reporters.info(
                    f"[Mutation Boost] Species {s.key}: boosted_offspring~{spawn}, est_param_factor_now~{runtime.estimated_parameter_mutation_factor:.2f}"
                )

            # ---- Create offspring ----
            while spawn > 0 and len(new_population) < pop_size - reserved_fresh_count:
                spawn -= 1

                if len(mating_pool) == 1:
                    parent1_id, parent1 = mating_pool[0]
                    parent2_id, parent2 = parent1_id, parent1
                else:
                    parent1_id, parent1 = random.choice(mating_pool)
                    parent2_id, parent2 = random.choice(mating_pool)

                gid = next(self.genome_indexer)
                child = config.genome_type(gid)
                child.configure_crossover(parent1, parent2, config.genome_config)

                child.mutate(config.genome_config, context=runtime.mutation_context)
                stats = getattr(child, 'structural_mutation_stats', None)
                if stats is not None:
                    stats.species_id = int(s.key)
                    stats.parent1_id = int(parent1_id)
                    stats.parent2_id = int(parent2_id)
                    structural_mutation_stats.append(stats)
                new_population[gid] = child
                self.ancestors[gid] = (parent1_id, parent2_id)

        # ---- Step 5: Add reserved/shortfall fresh genomes (optional) ----
        if self.fill_with_fresh and len(new_population) < pop_size:
            needed = pop_size - len(new_population)
            self._last_fresh_fill_report = None
            if reserved_fresh_count > 0:
                reason = 'reserved_injection'
            else:
                reason = 'fill_shortfall'
            fresh = self.create_fresh_fill(
                config.genome_type,
                config.genome_config,
                needed,
                all_individuals=all_individuals_all_species,
                remaining_species=remaining_species,
                hof_snapshots=hof_snapshots,
                global_elites=global_elites,
                reason=reason,
            )
            new_population.update(fresh)
            self._report_fresh_fill(deleted_species_ids=stagnant_species_ids)
        elif self.fill_with_fresh and stagnant_species_ids:
            deleted_text = ','.join(str(sid) for sid in sorted(stagnant_species_ids))
            self.reporters.info(
                f"[FreshGenomes] filled=0 | deleted_species=[{deleted_text}] | "
                "spawn allocation filled the population from surviving species, and no reserved fresh-genome injection was scheduled."
            )

        self._report_structural_mutation_diagnostics(generation, config.genome_config, structural_mutation_stats)

        # --- SAFETY: enforce key consistency (prevents KeyError in get_species_id) ---
        for gid, g in new_population.items():
            try:
                g.key = gid
            except Exception:
                pass

        return new_population
