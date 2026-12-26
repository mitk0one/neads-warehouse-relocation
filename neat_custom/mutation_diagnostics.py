"""Diagnostics for structural genome mutation.

The objects in this module are intentionally passive: they observe what the
existing mutation code attempts and changes, but they do not change mutation
policy.  They are used only when explicitly enabled by configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional


@dataclass
class StructuralMutationStats:
    """Per-offspring structural-mutation diagnostics."""

    generation: int
    genome_id: int
    species_id: Optional[int] = None
    parent1_id: Optional[int] = None
    parent2_id: Optional[int] = None
    in_rejuvenation: bool = False
    parameter_mutation_factor: float = 1.0
    structural_mutation_factor: float = 1.0

    hidden_before: int = 0
    hidden_after: int = 0
    active_hidden_before: int = 0
    active_hidden_after: int = 0
    enabled_connections_before: int = 0
    enabled_connections_after: int = 0
    disabled_connections_before: int = 0
    disabled_connections_after: int = 0
    total_connections_before: int = 0
    total_connections_after: int = 0
    active_connections_before: int = 0
    active_connections_after: int = 0

    node_add_attempted: int = 0
    node_add_succeeded: int = 0
    node_add_failed_no_connections: int = 0
    node_add_fallback_conn_add_attempted: int = 0

    node_delete_attempted: int = 0
    node_delete_succeeded: int = 0
    node_delete_failed_no_hidden: int = 0

    conn_add_attempted: int = 0
    conn_add_succeeded: int = 0
    conn_add_failed_no_nodes: int = 0
    conn_add_failed_existing_enabled: int = 0
    conn_add_reenabled_disabled: int = 0
    conn_add_failed_output_to_output: int = 0
    conn_add_failed_cycle: int = 0
    conn_add_failed_exhausted: int = 0
    conn_add_fallback_attempted: int = 0

    conn_delete_attempted: int = 0
    conn_delete_succeeded: int = 0
    conn_delete_failed_no_connections: int = 0

    @classmethod
    def from_genome(cls, genome, genome_config, generation: int, *, in_rejuvenation: bool, parameter_factor: float, structural_factor: float):
        stats = cls(
            generation=int(generation),
            genome_id=int(getattr(genome, "key", -1)),
            in_rejuvenation=bool(in_rejuvenation),
            parameter_mutation_factor=float(parameter_factor),
            structural_mutation_factor=float(structural_factor),
        )
        stats.capture_before(genome, genome_config)
        return stats

    @staticmethod
    def _snapshot(genome, genome_config) -> Dict[str, int]:
        output_keys = set(getattr(genome_config, "output_keys", []))
        nodes = getattr(genome, "nodes", {}) or {}
        connections = getattr(genome, "connections", {}) or {}
        hidden = len([node_id for node_id in nodes if node_id not in output_keys])
        enabled = sum(1 for cg in connections.values() if getattr(cg, "enabled", False))
        total = len(connections)
        active_connections = 0
        active_hidden = 0
        try:
            active_hidden = len(genome.get_active_node_keys(genome_config))
            active_connections = len(genome.get_active_connection_keys(genome_config))
        except Exception:
            # Diagnostics must never make mutation fail.
            active_hidden = 0
            active_connections = 0
        return {
            "hidden": int(hidden),
            "active_hidden": int(active_hidden),
            "enabled_connections": int(enabled),
            "disabled_connections": int(total - enabled),
            "total_connections": int(total),
            "active_connections": int(active_connections),
        }

    def capture_before(self, genome, genome_config) -> None:
        snap = self._snapshot(genome, genome_config)
        self.hidden_before = snap["hidden"]
        self.active_hidden_before = snap["active_hidden"]
        self.enabled_connections_before = snap["enabled_connections"]
        self.disabled_connections_before = snap["disabled_connections"]
        self.total_connections_before = snap["total_connections"]
        self.active_connections_before = snap["active_connections"]

    def capture_after(self, genome, genome_config) -> None:
        snap = self._snapshot(genome, genome_config)
        self.hidden_after = snap["hidden"]
        self.active_hidden_after = snap["active_hidden"]
        self.enabled_connections_after = snap["enabled_connections"]
        self.disabled_connections_after = snap["disabled_connections"]
        self.total_connections_after = snap["total_connections"]
        self.active_connections_after = snap["active_connections"]

    def as_csv_row(self) -> Dict[str, object]:
        return asdict(self)


STRUCTURAL_MUTATION_CSV_FIELDS = list(StructuralMutationStats(0, 0).__dataclass_fields__.keys())
