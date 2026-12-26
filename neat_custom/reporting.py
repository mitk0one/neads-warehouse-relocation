# neat_custom/reporting.py
"""
Implementation of reporter classes, which are triggered on particular events.
Reporters are generally intended to provide information to the user,
store checkpoints, etc.
"""

import copy
import csv
import json
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from neat_custom.math_util import mean, stdev
from neat_custom.species_metrics import species_best_source, species_runtime_metrics


# --------------------------- toggles (from env) ---------------------------

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, None)
    if raw is None:
        return default
    s = str(raw).strip().lower()
    return s in ("1", "true", "yes", "y", "on", "t")


def _env_int(name: str, default: int = 0) -> int:
    raw = os.environ.get(name, None)
    if raw is None:
        return default
    try:
        return int(str(raw).strip())
    except Exception:
        return default


def _verbose_structure_enabled() -> bool:
    return _env_bool("NEADS_VERBOSE_GENOME_STRUCTURE", False)


def _verbose_structure_max_ids() -> int:
    return max(0, _env_int("NEADS_VERBOSE_GENOME_STRUCTURE_MAX_IDS", 0))


def _debug_enabled_mutation() -> bool:
    return _env_bool("NEADS_DEBUG_ENABLED_MUTATION", False)


def _species_structure_top_n() -> int:
    return max(0, _env_int("NEADS_STRUCTURE_SPECIES_TOP_N", 3))


def _species_structure_every() -> int:
    return max(1, _env_int("NEADS_STRUCTURE_SPECIES_EVERY", 1))


def _structure_max_hidden_layers() -> int:
    return max(2, _env_int("NEADS_STRUCTURE_MAX_HIDDEN_LAYERS", 8))


def _structure_history_enabled() -> bool:
    return _env_bool("NEADS_STRUCTURE_HISTORY_ENABLED", False)


def _structure_history_file() -> str:
    return str(os.environ.get("NEADS_STRUCTURE_HISTORY_FILE", "")).strip()


def _species_history_enabled() -> bool:
    return _env_bool("NEADS_STRUCTURE_SPECIES_HISTORY_ENABLED", False)


def _log_profile() -> str:
    profile = str(os.environ.get("NEADS_LOG_PROFILE", "diagnostic") or "diagnostic").strip().lower()
    if profile not in ("quiet", "essential", "diagnostic", "debug"):
        profile = "diagnostic"
    return profile


def _profile_default(name: str, diagnostic_default: bool = True) -> bool:
    profile = _log_profile()
    if profile == "quiet":
        return False
    if profile == "essential":
        return name in ("species_table", "species_leaders", "best_genomes")
    if profile == "debug":
        return True
    return diagnostic_default


def _env_bool_override(name: str, default: bool) -> bool:
    raw = os.environ.get(name, None)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "y", "on", "t")


def _log_pop_struct() -> bool:
    return _env_bool_override("NEADS_LOG_POP_STRUCT", _profile_default("pop_struct", True))


def _log_species_leaders() -> bool:
    return _env_bool_override("NEADS_LOG_SPECIES_LEADERS", _profile_default("species_leaders", True))


def _log_species_table() -> bool:
    return _env_bool_override("NEADS_LOG_SPECIES_TABLE", _profile_default("species_table", True))


def _log_rejuvenation_summary() -> bool:
    return _env_bool_override("NEADS_LOG_REJUVENATION_SUMMARY", _profile_default("rejuvenation_summary", True))


def _log_local_opt_details() -> bool:
    return _env_bool_override("NEADS_LOG_LOCAL_OPT_DETAILS", _profile_default("local_opt_details", True))


# --------------------------- structure analysis helpers ---------------------------

def _enabled_edges(genome):
    edges = []
    try:
        for (i, o), cg in genome.connections.items():
            if getattr(cg, "enabled", False):
                edges.append((i, o))
    except Exception:
        pass
    return edges


def _graph_sets(genome, input_keys: set, output_keys: set):
    """
    Build enabled graph, then compute:
      - forward reachable from inputs
      - backward (can-reach-outputs) via reverse BFS from outputs
      - active nodes = nodes on some path from input -> ... -> output
    """
    enabled = _enabled_edges(genome)

    nodes = set()
    try:
        nodes.update(genome.nodes.keys())
    except Exception:
        pass
    for i, o in enabled:
        nodes.add(i)
        nodes.add(o)
    nodes |= set(input_keys) | set(output_keys)

    incoming = defaultdict(set)
    outgoing = defaultdict(set)
    for i, o in enabled:
        incoming[o].add(i)
        outgoing[i].add(o)

    starts_in = [k for k in input_keys if k in nodes]
    forward = set(starts_in)
    dq = deque(starts_in)
    while dq:
        u = dq.popleft()
        for v in outgoing.get(u, ()):  # pragma: no branch - tiny helper
            if v not in forward:
                forward.add(v)
                dq.append(v)

    starts_out = [k for k in output_keys if k in nodes]
    backward = set(starts_out)
    dq = deque(starts_out)
    while dq:
        u = dq.popleft()
        for v in incoming.get(u, ()):  # pragma: no branch - tiny helper
            if v not in backward:
                backward.add(v)
                dq.append(v)

    active = forward.intersection(backward)

    return {
        "enabled_edges": enabled,
        "nodes": nodes,
        "incoming": incoming,
        "outgoing": outgoing,
        "forward": forward,
        "backward": backward,
        "active": active,
    }


def _depth_approx(nodes: set, input_keys: set, enabled_edges: list):
    """
    Approximate depth (works best for feed-forward; still useful with recurrence):
      - shortest-path-ish expansion from inputs
      - nodes unreachable from inputs get depth 0
    """
    outgoing = defaultdict(set)
    for i, o in enabled_edges:
        outgoing[i].add(o)

    depth = {k: 0 for k in input_keys if k in nodes}
    dq = deque([k for k in input_keys if k in nodes])

    while dq:
        u = dq.popleft()
        du = depth.get(u, 0)
        for v in outgoing.get(u, ()):  # pragma: no branch - tiny helper
            if v not in depth:
                depth[v] = du + 1
                dq.append(v)

    for n in nodes:
        depth.setdefault(n, 0)

    return depth


@dataclass(frozen=True)
class GenomeStructureSnapshot:
    total_nodes: int
    input_total: int
    input_active: int
    output_total: int
    output_active: int
    hidden_total: int
    hidden_active: int
    hidden_inactive: int
    hidden_by_depth_total: Tuple[Tuple[int, int], ...]
    hidden_by_depth_active: Tuple[Tuple[int, int], ...]
    hidden_unplaced: int
    total_connections: int
    enabled_connections: int
    disabled_connections: int
    active_enabled_connections: int
    inactive_enabled_connections: int
    enabled_utilization: float
    approx_active_depth: int
    approx_graph_depth: int
    hidden_layers_total: int
    hidden_layers_active: int
    max_hidden_width: int
    dead_not_reachable_inputs: int
    dead_cannot_reach_outputs: int
    dead_not_reachable_input_ids: Tuple[int, ...]
    dead_cannot_reach_output_ids: Tuple[int, ...]


def _group_counts(values: Iterable[int]) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for value in values:
        value = int(value)
        counts[value] = counts.get(value, 0) + 1
    return counts


def _sorted_tuple_items(counts: Dict[int, int]) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted((int(k), int(v)) for k, v in counts.items() if int(v) > 0))


def analyze_genome_structure(genome, config) -> GenomeStructureSnapshot:
    try:
        gconf = config.genome_config
        input_keys = set(getattr(gconf, "input_keys", []))
        output_keys = set(getattr(gconf, "output_keys", []))
        n_in = int(getattr(gconf, "num_inputs", len(input_keys)))
        n_out = int(getattr(gconf, "num_outputs", len(output_keys)))
    except Exception:
        input_keys, output_keys = set(), set()
        n_in, n_out = 0, 0

    try:
        hidden_total = max(0, len(getattr(genome, "nodes", {})) - int(n_out))
    except Exception:
        hidden_total = 0

    graph = _graph_sets(genome, input_keys=input_keys, output_keys=output_keys)
    active = set(graph["active"])
    enabled_edges = graph["enabled_edges"]
    nodes = graph["nodes"]
    depth_map = _depth_approx(nodes=nodes, input_keys=input_keys, enabled_edges=enabled_edges)

    hidden_nodes = {n for n in nodes if n not in input_keys and n not in output_keys}
    hidden_active_nodes = {n for n in hidden_nodes if n in active}

    input_active = len([n for n in input_keys if n in active])
    output_active = len([n for n in output_keys if n in active])
    hidden_active = len(hidden_active_nodes)
    hidden_inactive = max(0, hidden_total - hidden_active)

    hidden_depth_total = _group_counts(depth_map.get(n, 0) for n in hidden_nodes if depth_map.get(n, 0) >= 1)
    hidden_depth_active = _group_counts(depth_map.get(n, 0) for n in hidden_active_nodes if depth_map.get(n, 0) >= 1)
    hidden_unplaced = len([n for n in hidden_nodes if depth_map.get(n, 0) <= 0])

    try:
        conns = getattr(genome, "connections", {}) or {}
        total_conns = len(conns)
        enabled_conns = sum(1 for cg in conns.values() if getattr(cg, "enabled", False))
        disabled_conns = total_conns - enabled_conns
    except Exception:
        total_conns = enabled_conns = disabled_conns = 0

    active_enabled = 0
    if enabled_edges and active:
        for i, o in enabled_edges:
            if i in active and o in active:
                active_enabled += 1
    inactive_enabled = max(0, enabled_conns - active_enabled)
    utilization = (float(active_enabled) / float(enabled_conns)) if enabled_conns > 0 else 0.0

    forward = graph["forward"]
    backward = graph["backward"]
    dead_hidden = [n for n in hidden_nodes if n not in active]
    dead_not_from_inputs = sorted(n for n in dead_hidden if n not in forward)
    dead_cannot_to_outputs = sorted(n for n in dead_hidden if n in forward and n not in backward)

    return GenomeStructureSnapshot(
        total_nodes=int(n_in) + int(n_out) + int(hidden_total),
        input_total=int(n_in),
        input_active=int(input_active),
        output_total=int(n_out),
        output_active=int(output_active),
        hidden_total=int(hidden_total),
        hidden_active=int(hidden_active),
        hidden_inactive=int(hidden_inactive),
        hidden_by_depth_total=_sorted_tuple_items(hidden_depth_total),
        hidden_by_depth_active=_sorted_tuple_items(hidden_depth_active),
        hidden_unplaced=int(hidden_unplaced),
        total_connections=int(total_conns),
        enabled_connections=int(enabled_conns),
        disabled_connections=int(disabled_conns),
        active_enabled_connections=int(active_enabled),
        inactive_enabled_connections=int(inactive_enabled),
        enabled_utilization=float(utilization),
        approx_active_depth=max((depth_map.get(n, 0) for n in active), default=0),
        approx_graph_depth=max(depth_map.values(), default=0),
        hidden_layers_total=len(hidden_depth_total),
        hidden_layers_active=len(hidden_depth_active),
        max_hidden_width=max(hidden_depth_total.values(), default=0),
        dead_not_reachable_inputs=len(dead_not_from_inputs),
        dead_cannot_reach_outputs=len(dead_cannot_to_outputs),
        dead_not_reachable_input_ids=tuple(dead_not_from_inputs),
        dead_cannot_reach_output_ids=tuple(dead_cannot_to_outputs),
    )


def _format_layer_compact(snapshot: GenomeStructureSnapshot, max_hidden_layers: int) -> str:
    parts: List[str] = [f"In[{snapshot.input_active}/{snapshot.input_total}]"]
    hidden_total = dict(snapshot.hidden_by_depth_total)
    hidden_active = dict(snapshot.hidden_by_depth_active)
    depths = sorted(hidden_total)

    if len(depths) > max_hidden_layers:
        head = max_hidden_layers // 2
        tail = max_hidden_layers - head
        visible = depths[:head] + depths[-tail:]
        elided = True
    else:
        visible = depths
        elided = False

    for depth in visible:
        parts.append(f"H{depth}[{hidden_active.get(depth, 0)}/{hidden_total.get(depth, 0)}]")

    if elided:
        insert_at = 1 + max_hidden_layers // 2
        parts.insert(insert_at, "...")

    if snapshot.hidden_unplaced > 0:
        parts.append(f"Hx[0/{snapshot.hidden_unplaced}]")

    parts.append(f"Out[{snapshot.output_active}/{snapshot.output_total}]")
    return " -> ".join(parts)


def _format_snapshot_lines(snapshot: GenomeStructureSnapshot, max_hidden_layers: int) -> List[str]:
    return [
        f"  Layers : {_format_layer_compact(snapshot, max_hidden_layers=max_hidden_layers)}",
        (
            "  Nodes  : "
            f"total={snapshot.total_nodes} | "
            f"hidden_active={snapshot.hidden_active}/{snapshot.hidden_total} | "
            f"hidden_inactive={snapshot.hidden_inactive} | "
            f"hidden_layers={snapshot.hidden_layers_active}/{snapshot.hidden_layers_total} | "
            f"max_width={snapshot.max_hidden_width}"
        ),
        (
            "  Conns  : "
            f"active_enabled={snapshot.active_enabled_connections} | "
            f"enabled_inactive={snapshot.inactive_enabled_connections} | "
            f"disabled={snapshot.disabled_connections} | "
            f"total={snapshot.total_connections} | "
            f"enabled_util={snapshot.enabled_utilization * 100:.1f}%"
        ),
        (
            "  Shape  : "
            f"shortest_path_depth(active/all)={snapshot.approx_active_depth}/{snapshot.approx_graph_depth} | "
            f"inputs_used={snapshot.input_active}/{snapshot.input_total} | "
            f"outputs_live={snapshot.output_active}/{snapshot.output_total}"
        ),
    ]


def _format_verbose_lines(snapshot: GenomeStructureSnapshot) -> List[str]:
    lines = [
        "  Verbose: inactive hidden-node causes",
        f"    not_reachable_from_inputs = {snapshot.dead_not_reachable_inputs}",
        f"    cannot_reach_outputs      = {snapshot.dead_cannot_reach_outputs}",
    ]
    max_ids = _verbose_structure_max_ids()
    if max_ids > 0:
        def _fmt(xs: Sequence[int]) -> str:
            xs = list(xs)
            if len(xs) > max_ids:
                return f"{xs[:max_ids]} ... (+{len(xs) - max_ids} more)"
            return str(xs)

        lines.append(f"    example_not_reachable_ids = {_fmt(snapshot.dead_not_reachable_input_ids)}")
        lines.append(f"    example_no_output_ids     = {_fmt(snapshot.dead_cannot_reach_output_ids)}")
    return lines


def _legacy_summary(snapshot: GenomeStructureSnapshot) -> str:
    return (
        f"nodes(total={snapshot.total_nodes}, in={snapshot.input_total}, out={snapshot.output_total}, "
        f"hidden={snapshot.hidden_total}, hidden_active={snapshot.hidden_active}, hidden_dead={snapshot.hidden_inactive}) | "
        f"conns(enabled={snapshot.enabled_connections}, disabled={snapshot.disabled_connections}, total={snapshot.total_connections}, "
        f"active_enabled={snapshot.active_enabled_connections}) | "
        f"depth(approx_out={snapshot.approx_active_depth}, approx_all={snapshot.approx_graph_depth})"
    )


def _summarize_genome_structure(genome, config):
    snapshot = analyze_genome_structure(genome, config)
    summary = _legacy_summary(snapshot)
    verbose_lines = _format_verbose_lines(snapshot) if _verbose_structure_enabled() else []
    return summary, verbose_lines


def _snapshot_signature(snapshot: GenomeStructureSnapshot) -> Tuple[int, int, int, int, int, Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]:
    return (
        snapshot.hidden_layers_active,
        snapshot.hidden_total,
        snapshot.hidden_active,
        snapshot.active_enabled_connections,
        snapshot.enabled_connections,
        snapshot.hidden_by_depth_total,
        snapshot.hidden_by_depth_active,
    )


def _format_best_ever_status_line(current_is_best_ever: bool, best_ever_generation: Optional[int]) -> str:
    if current_is_best_ever:
        return "[Genome] Best ever = current population best"
    if best_ever_generation is not None:
        return f"[Genome] Best ever unchanged since gen {best_ever_generation}"
    return "[Genome] Best ever"


def _genome_header(label: str, fitness: Optional[float], species_id, genome_key, generation: Optional[int] = None, extra: str = "") -> str:
    meta: List[str] = []
    if generation is not None:
        meta.append(f"gen={generation}")
    if fitness is not None:
        meta.append(f"fitness={fitness:.5f}")
    if species_id is not None:
        meta.append(f"species={species_id}")
    if genome_key is not None:
        meta.append(f"id={genome_key}")
    if extra:
        meta.append(extra)
    return f"[Genome] {label}" + (" | " + " | ".join(meta) if meta else "")


def _mean_or_zero(values: Sequence[float]) -> float:
    return float(sum(values) / max(1, len(values))) if values else 0.0


# --------------------------- Reporter infrastructure ---------------------------

class ReporterSet(object):
    """Keeps track of the set of reporters and dispatches events."""

    def __init__(self):
        self.reporters = []

    def add(self, reporter):
        self.reporters.append(reporter)

    def remove(self, reporter):
        self.reporters.remove(reporter)

    def start_generation(self, gen):
        for r in self.reporters:
            r.start_generation(gen)

    def end_generation(self, config, population, species_set):
        for r in self.reporters:
            r.end_generation(config, population, species_set)

    def post_evaluate(self, config, population, species, best_genome):
        for r in self.reporters:
            r.post_evaluate(config, population, species, best_genome)

    def post_reproduction(self, config, population, species):
        for r in self.reporters:
            r.post_reproduction(config, population, species)

    def post_local_optimization(self, config, generation, events):
        for r in self.reporters:
            r.post_local_optimization(config, generation, events)

    def complete_extinction(self):
        for r in self.reporters:
            r.complete_extinction()

    def found_solution(self, config, generation, best):
        for r in self.reporters:
            r.found_solution(config, generation, best)

    def species_stagnant(self, sid, species):
        for r in self.reporters:
            r.species_stagnant(sid, species)

    def info(self, msg):
        for r in self.reporters:
            r.info(msg)


class BaseReporter(object):
    """Definition of the reporter interface expected by ReporterSet."""

    def start_generation(self, generation):
        pass

    def end_generation(self, config, population, species_set):
        pass

    def post_evaluate(self, config, population, species, best_genome):
        pass

    def post_reproduction(self, config, population, species):
        pass

    def post_local_optimization(self, config, generation, events):
        pass

    def complete_extinction(self):
        pass

    def found_solution(self, config, generation, best):
        pass

    def species_stagnant(self, sid, species):
        pass

    def info(self, msg):
        pass


class StdOutReporter(BaseReporter):
    """Uses print() to output information about the run."""

    def __init__(self, show_species_detail):
        self.show_species_detail = show_species_detail
        self.generation = None
        self.generation_start_time = None
        self.generation_times = []
        self.num_extinctions = 0
        self.best_ever_genome = None
        self.best_ever_generation = None
        self.best_ever_species_id = None
        self.best_ever_snapshot = None
        self._structure_history_writer = None
        self._structure_history_handle = None
        self._species_history_handle = None

    def _ensure_structure_history_writer(self):
        if self._structure_history_writer is not None:
            return self._structure_history_writer
        if not _structure_history_enabled():
            return None
        path = _structure_history_file()
        if not path:
            return None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        handle = open(path, "a", newline="", encoding="utf-8")
        fieldnames = [
            "generation", "population_size", "species_count",
            "population_best_id", "population_best_species", "population_best_fitness", "population_best_hof_id",
            "population_best_hidden_total", "population_best_hidden_active", "population_best_hidden_inactive",
            "population_best_hidden_layers", "population_best_max_hidden_width",
            "population_best_connections_total", "population_best_connections_enabled",
            "population_best_connections_active_enabled", "population_best_connections_disabled",
            "population_best_enabled_utilization", "population_best_inputs_used", "population_best_inputs_total",
            "population_best_outputs_live", "population_best_outputs_total",
            "population_best_shortest_path_depth_active", "population_best_shortest_path_depth_all",
            "best_ever_generation", "best_ever_id", "best_ever_species", "best_ever_fitness",
            "best_ever_hidden_total", "best_ever_hidden_active", "best_ever_connections_total",
            "best_ever_connections_enabled", "best_ever_connections_active_enabled",
            "evolving_leader_id", "evolving_leader_species", "evolving_leader_fitness",
            "evolving_leader_hidden_total", "evolving_leader_hidden_active",
            "evolving_leader_connections_total", "evolving_leader_connections_enabled",
            "evolving_leader_connections_active_enabled",
            "pop_hidden_total_mean", "pop_hidden_active_mean", "pop_hidden_dead_mean",
            "pop_connections_enabled_mean", "pop_connections_disabled_mean", "pop_connections_total_mean",
            "pop_active_enabled_connections_mean", "pop_unique_structures",
            "species_leaders_count", "species_leaders_unique_signatures"
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if handle.tell() == 0:
            writer.writeheader()
        self._structure_history_handle = handle
        self._structure_history_writer = writer
        return writer

    def _append_structure_history(self, row):
        writer = self._ensure_structure_history_writer()
        if writer is None:
            return
        writer.writerow(row)
        try:
            self._structure_history_handle.flush()
        except Exception:
            pass

    def _append_species_history(self, payload):
        if not _species_history_enabled():
            return
        path = _species_history_file()
        if not path:
            return
        if self._species_history_handle is None:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._species_history_handle = open(path, "a", encoding="utf-8")
        self._species_history_handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        try:
            self._species_history_handle.flush()
        except Exception:
            pass

    def close(self):
        structure_handle = getattr(self, "_structure_history_handle", None)
        if structure_handle is not None:
            try:
                structure_handle.close()
            except Exception:
                pass
        self._structure_history_handle = None
        self._structure_history_writer = None

        species_handle = getattr(self, "_species_history_handle", None)
        if species_handle is not None:
            try:
                species_handle.close()
            except Exception:
                pass
        self._species_history_handle = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_structure_history_writer"] = None
        state["_structure_history_handle"] = None
        state["_species_history_handle"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._structure_history_writer = None
        self._structure_history_handle = None
        self._species_history_handle = None

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def start_generation(self, generation):
        self.generation = generation
        print("\n ****** Running generation {0} ****** \n".format(generation))
        self.generation_start_time = time.time()

    def end_generation(self, config, population, species_set):
        ng = len(population)
        ns = len(species_set.species)

        if self.show_species_detail and _log_species_table():
            print("Population of {0:d} members in {1:d} species:".format(ng, ns))

            def _fmt_int(v, width, blank=""):
                if v is None or v == "":
                    return str(blank).rjust(width)
                try:
                    s = f"{int(v):d}"
                except Exception:
                    s = str(v)
                if len(s) > width:
                    s = s[:width]
                return s.rjust(width)

            def _fmt_bool(v, width):
                s = "Y" if bool(v) else ""
                if len(s) > width:
                    s = s[:width]
                return s.rjust(width)

            def _fmt_str(v, width, blank=""):
                s = str(blank) if v is None else str(v)
                if len(s) > width:
                    s = s[:width]
                return s.rjust(width)

            def _fmt_float(v, width, prec=3, blank="--"):
                if v is None:
                    return str(blank).rjust(width)
                try:
                    s = f"{float(v):.{prec}f}"
                except Exception:
                    s = str(v)
                if len(s) > width:
                    try:
                        s = f"{float(v):.{prec}g}"
                    except Exception:
                        pass
                if len(s) > width:
                    s = s[:width]
                return s.rjust(width)

            st_cfg = getattr(config, "stagnation_config", None)
            genome_cfg = getattr(config, "genome_config", None)

            cols = [
                ("ID", 4, "int"),
                ("age", 3, "int"),
                ("size", 4, "int"),
                ("fitness", 9, "float"),
                ("best", 9, "float"),
                ("best_src", 8, "str"),
                ("adj_fit", 7, "float"),
                ("stag", 4, "int"),
                ("to_rejuv", 8, "int"),
                ("phase", 5, "str"),
                ("left", 5, "int"),
                ("start", 5, "int"),
                ("until", 5, "int"),
                ("base", 9, "float"),
                ("mode", 6, "str"),
                ("last_imp", 8, "int"),
                ("mut_boost", 10, "str"),
            ]

            print("  " + "  ".join(name.rjust(width) for name, width, _kind in cols))
            print("  " + "  ".join("=" * width for _name, width, _kind in cols))

            active_sids = []

            for sid in sorted(species_set.species):
                s = species_set.species[sid]
                runtime = species_runtime_metrics(s, self.generation, st_cfg, genome_cfg)

                created = getattr(s, "created", self.generation)
                age = int(self.generation) - int(created)
                size = len(getattr(s, "members", {}) or {})
                fitness = None if getattr(s, "fitness", None) is None else float(s.fitness)
                adjusted_fitness = None if getattr(s, "adjusted_fitness", None) is None else float(s.adjusted_fitness)
                best_ever = getattr(s, "best_fitness", None)
                best_src = species_best_source(s)

                phase = runtime.current_phase or ""
                if runtime.in_rejuvenation_window:
                    active_sids.append(sid)
                    mut_boost_txt = f"{runtime.estimated_parameter_mutation_factor:.2f} {runtime.estimated_rejuvenation_progress * 100:>3.0f}%"
                    phase_left = runtime.rejuvenation_generations_left
                elif phase == "RDY":
                    phase_left = runtime.pso_eligibility_generations_remaining
                    mut_boost_txt = ""
                elif phase in ("CD1", "CD2"):
                    phase_left = runtime.cooldown_generations_remaining
                    mut_boost_txt = ""
                else:
                    phase_left = None
                    mut_boost_txt = ""

                values = {
                    "ID": sid,
                    "age": age,
                    "size": size,
                    "fitness": fitness,
                    "best": best_ever,
                    "best_src": best_src,
                    "adj_fit": adjusted_fitness,
                    "stag": runtime.stagnant_generations,
                    "to_rejuv": runtime.generations_until_rejuvenation,
                    "phase": phase,
                    "left": phase_left,
                    "start": runtime.current_phase_start_generation,
                    "until": runtime.current_phase_until_generation,
                    "base": runtime.rejuvenation_baseline,
                    "mode": runtime.rejuvenation_baseline_mode,
                    "last_imp": runtime.last_improved_generation,
                    "mut_boost": mut_boost_txt,
                }

                row_parts = []
                for name, width, kind in cols:
                    v = values.get(name, None)
                    if kind == "int":
                        row_parts.append(_fmt_int(v, width, blank=""))
                    elif kind == "float":
                        if name in ("fitness", "adj_fit"):
                            row_parts.append(_fmt_float(v, width, prec=3, blank="--"))
                        else:
                            row_parts.append(_fmt_float(v, width, prec=3, blank=""))
                    elif kind == "bool":
                        row_parts.append(_fmt_bool(v, width))
                    else:
                        row_parts.append(_fmt_str(v, width, blank=""))

                print("  " + "  ".join(row_parts))

            if active_sids and _log_rejuvenation_summary():
                print(f"[Rejuvenation] active species this gen: {active_sids}")

            phase_groups = {"RDY": [], "CD1": [], "CD2": []}
            for sid in sorted(species_set.species):
                runtime = species_runtime_metrics(species_set.species[sid], self.generation, st_cfg, genome_cfg)
                phase = runtime.current_phase
                if phase in phase_groups:
                    phase_groups[phase].append(sid)
            summary_parts = []
            if phase_groups["RDY"]:
                summary_parts.append(f"PSO-ready={phase_groups['RDY']}")
            if phase_groups["CD1"]:
                summary_parts.append(f"CD1={phase_groups['CD1']}")
            if phase_groups["CD2"]:
                summary_parts.append(f"CD2={phase_groups['CD2']}")
            if summary_parts:
                print("[Intervention] " + ", ".join(summary_parts))

        else:
            print("Population of {0:d} members in {1:d} species".format(ng, ns))

        elapsed = time.time() - self.generation_start_time
        self.generation_times.append(elapsed)
        self.generation_times = self.generation_times[-10:]
        average = sum(self.generation_times) / len(self.generation_times)
        print("Total extinctions: {0:d}".format(self.num_extinctions))
        if len(self.generation_times) > 1:
            print("Generation time: {0:.3f} sec ({1:.3f} average)".format(elapsed, average))
        else:
            print("Generation time: {0:.3f} sec".format(elapsed))

    def post_local_optimization(self, config, generation, events):
        if not events:
            return

        committed = sum(1 for event in events if getattr(event, 'committed', False))
        rejected = len(events) - committed
        total_evaluations = sum(int(getattr(event, 'evaluations_used', 0)) for event in events)

        trigger_counts = {}
        for event in events:
            trigger = str(getattr(event, 'trigger_type', '?'))
            trigger_counts[trigger] = trigger_counts.get(trigger, 0) + 1
        if len(trigger_counts) == 1:
            trigger_txt = next(iter(trigger_counts))
        else:
            trigger_txt = ','.join(f"{name}:{trigger_counts[name]}" for name in sorted(trigger_counts))
            trigger_txt = f"mixed({trigger_txt})"

        print(
            "[LocalOpt] gen={0} | trigger={1} | candidates={2} | committed={3} | rejected={4} | evals={5}".format(
                int(generation),
                trigger_txt,
                len(events),
                committed,
                rejected,
                total_evaluations,
            )
        )

        if not _log_local_opt_details():
            return

        for event in events:
            before = float(getattr(event, 'pre_optimization_fitness', 0.0))
            after = float(getattr(event, 'confirmed_fitness', before))
            delta = after - before
            best_in_optimizer = getattr(event, 'best_in_optimizer_fitness', None)
            if best_in_optimizer is None:
                best_txt = "n/a"
            else:
                best_txt = f"{float(best_in_optimizer):.5f}"

            status = "COMMIT" if getattr(event, 'committed', False) else "REJECT"
            reason = str(getattr(event, 'reason', ''))
            if reason and reason not in ('committed', 'ok'):
                status = f"{status}/{reason}"

            print(
                "  {0} g{1} s{2} | {3:.5f} -> {4:.5f} | d={5:+.5f} | pso_best={6} | active_w={7}/{8}".format(
                    status,
                    getattr(event, 'genome_id', '?'),
                    getattr(event, 'species_id', '?'),
                    before,
                    after,
                    delta,
                    best_txt,
                    int(getattr(event, 'active_parameter_count', 0)),
                    int(getattr(event, 'active_connections', 0)),
                )
            )

            cooldown_length = getattr(event, 'post_pso_cooldown_length', None)
            if cooldown_length is not None:
                cooldown_until = getattr(event, 'post_pso_cooldown_until', None)
                if cooldown_until is None:
                    print(f"  species_pso: s{getattr(event, 'species_id', '?')} -> CD2 disabled")
                else:
                    print(
                        "  species_pso: s{0} -> CD2 until gen {1} (cooldown={2})".format(
                            getattr(event, 'species_id', '?'),
                            cooldown_until,
                            cooldown_length,
                        )
                    )

    def post_evaluate(self, config, population, species, best_genome):
        fitnesses = [c.fitness for c in population.values() if c.fitness is not None]
        if fitnesses:
            fit_mean = mean(fitnesses)
            fit_std = stdev(fitnesses)
        else:
            fit_mean, fit_std = 0.0, 0.0

        def _species_id_of(genome_key):
            try:
                return species.get_species_id(genome_key)
            except Exception:
                try:
                    for sid, sp in species.species.items():
                        if genome_key in getattr(sp, "members", {}):
                            return sid
                except Exception:
                    pass
            return None

        best_species_id = _species_id_of(best_genome.key)
        hof_id = getattr(best_genome, "hof_id", None)
        hof_txt = f" (hof_id={hof_id})" if hof_id is not None else ""

        print("Population's average fitness: {0:3.5f} stdev: {1:3.5f}".format(fit_mean, fit_std))

        best_non_hof = None
        for genome in population.values():
            if getattr(genome, "fitness", None) is None:
                continue
            if getattr(genome, "hof_id", None) is not None:
                continue
            if (best_non_hof is None) or (genome.fitness > best_non_hof.fitness):
                best_non_hof = genome

        current_snapshot = analyze_genome_structure(best_genome, config)
        current_fitness = getattr(best_genome, "fitness", None)
        best_ever_fitness = getattr(self.best_ever_genome, "fitness", None) if self.best_ever_genome is not None else None
        if self.best_ever_genome is None or (
            current_fitness is not None and (best_ever_fitness is None or current_fitness > best_ever_fitness)
        ):
            self.best_ever_genome = copy.deepcopy(best_genome)
            self.best_ever_generation = self.generation
            self.best_ever_species_id = best_species_id
            self.best_ever_snapshot = current_snapshot

        print(
            _genome_header(
                "Current population best",
                current_fitness,
                best_species_id,
                best_genome.key,
                generation=self.generation,
                extra=(f"hof_id={hof_id}" if hof_id is not None else ""),
            )
        )
        for line in _format_snapshot_lines(current_snapshot, max_hidden_layers=_structure_max_hidden_layers()):
            print(line)
        if _verbose_structure_enabled():
            for line in _format_verbose_lines(current_snapshot):
                print(line)

        if self.best_ever_genome is not None:
            current_is_best_ever = (
                getattr(self.best_ever_genome, "key", None) == getattr(best_genome, "key", None)
                and self.best_ever_generation == self.generation
            )
            print(_format_best_ever_status_line(current_is_best_ever, self.best_ever_generation))
            if not current_is_best_ever:
                print(
                    _genome_header(
                        "Best ever",
                        getattr(self.best_ever_genome, "fitness", None),
                        self.best_ever_species_id,
                        getattr(self.best_ever_genome, "key", None),
                        generation=self.best_ever_generation,
                    )
                )
                snapshot = self.best_ever_snapshot or analyze_genome_structure(self.best_ever_genome, config)
                for line in _format_snapshot_lines(snapshot, max_hidden_layers=_structure_max_hidden_layers()):
                    print(line)

        if best_non_hof is not None and getattr(best_non_hof, "key", None) != getattr(best_genome, "key", None):
            evolving_snapshot = analyze_genome_structure(best_non_hof, config)
            current_sig = _snapshot_signature(current_snapshot)
            evolving_sig = _snapshot_signature(evolving_snapshot)
            show_evolving_leader = (
                getattr(best_genome, "hof_id", None) is not None
                or getattr(best_non_hof, "fitness", None) != getattr(best_genome, "fitness", None)
                or evolving_sig != current_sig
            )
            if show_evolving_leader:
                reasons = []
                if getattr(best_genome, "hof_id", None) is not None:
                    reasons.append("population_best_is_hof")
                if getattr(best_non_hof, "fitness", None) != getattr(best_genome, "fitness", None):
                    reasons.append("fitness_differs")
                if evolving_sig != current_sig:
                    reasons.append("structure_differs")
                print(
                    _genome_header(
                        "Current evolving leader (non-HOF)",
                        best_non_hof.fitness,
                        _species_id_of(best_non_hof.key),
                        best_non_hof.key,
                        extra=(f"reason={','.join(reasons)}" if reasons else ""),
                    )
                )
                for line in _format_snapshot_lines(evolving_snapshot, max_hidden_layers=_structure_max_hidden_layers()):
                    print(line)

        if _debug_enabled_mutation():
            dbg = getattr(best_genome, "enabled_mutation_debug", None)
            if isinstance(dbg, dict):
                try:
                    print(
                        "[EnabledMutDebug] "
                        f"gen={dbg.get('gen')} "
                        f"mode_cfg={dbg.get('mode_cfg')} mode_eff={dbg.get('mode_effective')} "
                        f"in_rejuv={dbg.get('in_rejuvenation')} "
                        f"base_rate={float(dbg.get('base_enabled_rate', 0.0)):.6g} "
                        f"eff_rate={float(dbg.get('eff_enabled_rate', 0.0)):.6g} "
                        f"nconns={dbg.get('nconns')} "
                        f"expected_flips~{float(dbg.get('expected_flips', 0.0)):.4g} "
                        f"cap_exp={dbg.get('cap_expected_flips')}"
                    )
                except Exception:
                    pass

        try:
            gconf = config.genome_config
            input_keys = set(getattr(gconf, "input_keys", []))
            output_keys = set(getattr(gconf, "output_keys", []))
            n_out = int(getattr(gconf, "num_outputs", len(output_keys)))
        except Exception:
            input_keys, output_keys = set(), set()
            n_out = 0

        h_total = []
        h_active = []
        h_dead = []
        c_enabled = []
        c_disabled = []
        c_total = []
        c_active_enabled = []
        unique_structures = set()
        max_hidden = (-1, None)
        max_enabled = (-1, None)

        for genome in population.values():
            try:
                hidden_total = max(0, len(getattr(genome, "nodes", {})) - int(n_out))
            except Exception:
                hidden_total = 0

            gs = _graph_sets(genome, input_keys=input_keys, output_keys=output_keys)
            active = set(gs["active"])
            enabled_edges = gs["enabled_edges"]

            hidden_active = len([n for n in active if (n not in input_keys and n not in output_keys)])
            hidden_dead = max(0, hidden_total - hidden_active)

            try:
                conns = getattr(genome, "connections", {}) or {}
                total_conns = len(conns)
                enabled_conns = sum(1 for cg in conns.values() if getattr(cg, "enabled", False))
                disabled_conns = total_conns - enabled_conns
            except Exception:
                total_conns = enabled_conns = disabled_conns = 0

            active_enabled = 0
            if enabled_edges and active:
                for i, o in enabled_edges:
                    if i in active and o in active:
                        active_enabled += 1

            h_total.append(hidden_total)
            h_active.append(hidden_active)
            h_dead.append(hidden_dead)
            c_enabled.append(enabled_conns)
            c_disabled.append(disabled_conns)
            c_total.append(total_conns)
            c_active_enabled.append(active_enabled)
            unique_structures.add((hidden_total, enabled_conns, disabled_conns, total_conns, active_enabled))

            if hidden_total > max_hidden[0]:
                max_hidden = (hidden_total, genome)
            if enabled_conns > max_enabled[0]:
                max_enabled = (enabled_conns, genome)

        if h_total:
            def _mean(xs):
                return sum(xs) / max(1, len(xs))

            hmax, g_hmax = max_hidden
            emax, g_emax = max_enabled
            hmax_sid = _species_id_of(getattr(g_hmax, "key", None)) if g_hmax is not None else None
            emax_sid = _species_id_of(getattr(g_emax, "key", None)) if g_emax is not None else None

            if _log_pop_struct():
                print(
                    "[PopStruct] "
                    "hidden_total(mean={:.2f}, max={} @id={} s{}), hidden_active(mean={:.2f}), hidden_dead(mean={:.2f}) | "
                    "conns_enabled(mean={:.1f}, max={} @id={} s{}), conns_disabled(mean={:.1f}), conns_total(mean={:.1f}) | "
                    "active_enabled_conns(mean={:.1f}) | unique_structures={}".format(
                        _mean(h_total),
                        hmax,
                        getattr(g_hmax, "key", None),
                        hmax_sid,
                        _mean(h_active),
                        _mean(h_dead),
                        _mean(c_enabled),
                        emax,
                        getattr(g_emax, "key", None),
                        emax_sid,
                        _mean(c_disabled),
                        _mean(c_total),
                        _mean(c_active_enabled),
                        len(unique_structures),
                    )
                )

        top_n = _species_structure_top_n()
        every = _species_structure_every()
        selected = []
        unique_signatures = set()
        if _log_species_leaders() and top_n > 0 and int(self.generation or 0) % every == 0:
            species_leaders = []
            for sid, sp in getattr(species, "species", {}).items():
                members = list(getattr(sp, "members", {}).values())
                if not members:
                    continue
                leader = None
                for member in members:
                    if getattr(member, "fitness", None) is None:
                        continue
                    if leader is None or member.fitness > leader.fitness:
                        leader = member
                if leader is None:
                    continue
                species_leaders.append((float(leader.fitness), sid, leader, analyze_genome_structure(leader, config)))

            if species_leaders:
                species_leaders.sort(key=lambda item: item[0], reverse=True)
                selected = species_leaders[:top_n]
                unique_signatures = {_snapshot_signature(snap) for _fit, _sid, _leader, snap in selected}
                print(
                    f"[SpeciesLeaders] top={len(selected)}/{len(species_leaders)} | every={every} gen | "
                    f"unique_signatures={len(unique_signatures)}"
                )
                for fitness, sid, leader, snap in selected:
                    print(
                        f"  s{sid} fit={fitness:.5f} id={leader.key} | "
                        f"{_format_layer_compact(snap, max_hidden_layers=_structure_max_hidden_layers())} | "
                        f"hidden={snap.hidden_active}/{snap.hidden_total} active | "
                        f"conns={snap.active_enabled_connections}/{snap.enabled_connections}/{snap.total_connections} active/enabled/total"
                    )

        best_ever_snapshot = self.best_ever_snapshot or (analyze_genome_structure(self.best_ever_genome, config) if self.best_ever_genome is not None else None)
        evolving_snapshot = analyze_genome_structure(best_non_hof, config) if best_non_hof is not None else None
        self._append_structure_history({
            "generation": int(self.generation if self.generation is not None else 0),
            "population_size": int(len(population)),
            "species_count": int(len(getattr(species, "species", {}) or {})),
            "population_best_id": getattr(best_genome, "key", None),
            "population_best_species": best_species_id,
            "population_best_fitness": getattr(best_genome, "fitness", None),
            "population_best_hof_id": getattr(best_genome, "hof_id", None),
            "population_best_hidden_total": current_snapshot.hidden_total,
            "population_best_hidden_active": current_snapshot.hidden_active,
            "population_best_hidden_inactive": current_snapshot.hidden_inactive,
            "population_best_hidden_layers": current_snapshot.hidden_layers_active,
            "population_best_max_hidden_width": current_snapshot.max_hidden_width,
            "population_best_connections_total": current_snapshot.total_connections,
            "population_best_connections_enabled": current_snapshot.enabled_connections,
            "population_best_connections_active_enabled": current_snapshot.active_enabled_connections,
            "population_best_connections_disabled": current_snapshot.disabled_connections,
            "population_best_enabled_utilization": round(current_snapshot.enabled_utilization, 6),
            "population_best_inputs_used": current_snapshot.input_active,
            "population_best_inputs_total": current_snapshot.input_total,
            "population_best_outputs_live": current_snapshot.output_active,
            "population_best_outputs_total": current_snapshot.output_total,
            "population_best_shortest_path_depth_active": current_snapshot.approx_active_depth,
            "population_best_shortest_path_depth_all": current_snapshot.approx_graph_depth,
            "best_ever_generation": self.best_ever_generation,
            "best_ever_id": getattr(self.best_ever_genome, "key", None) if self.best_ever_genome is not None else None,
            "best_ever_species": self.best_ever_species_id,
            "best_ever_fitness": getattr(self.best_ever_genome, "fitness", None) if self.best_ever_genome is not None else None,
            "best_ever_hidden_total": getattr(best_ever_snapshot, "hidden_total", None),
            "best_ever_hidden_active": getattr(best_ever_snapshot, "hidden_active", None),
            "best_ever_connections_total": getattr(best_ever_snapshot, "total_connections", None),
            "best_ever_connections_enabled": getattr(best_ever_snapshot, "enabled_connections", None),
            "best_ever_connections_active_enabled": getattr(best_ever_snapshot, "active_enabled_connections", None),
            "evolving_leader_id": getattr(best_non_hof, "key", None) if best_non_hof is not None else None,
            "evolving_leader_species": _species_id_of(getattr(best_non_hof, "key", None)) if best_non_hof is not None else None,
            "evolving_leader_fitness": getattr(best_non_hof, "fitness", None) if best_non_hof is not None else None,
            "evolving_leader_hidden_total": getattr(evolving_snapshot, "hidden_total", None),
            "evolving_leader_hidden_active": getattr(evolving_snapshot, "hidden_active", None),
            "evolving_leader_connections_total": getattr(evolving_snapshot, "total_connections", None),
            "evolving_leader_connections_enabled": getattr(evolving_snapshot, "enabled_connections", None),
            "evolving_leader_connections_active_enabled": getattr(evolving_snapshot, "active_enabled_connections", None),
            "pop_hidden_total_mean": round(_mean_or_zero(h_total), 6),
            "pop_hidden_active_mean": round(_mean_or_zero(h_active), 6),
            "pop_hidden_dead_mean": round(_mean_or_zero(h_dead), 6),
            "pop_connections_enabled_mean": round(_mean_or_zero(c_enabled), 6),
            "pop_connections_disabled_mean": round(_mean_or_zero(c_disabled), 6),
            "pop_connections_total_mean": round(_mean_or_zero(c_total), 6),
            "pop_active_enabled_connections_mean": round(_mean_or_zero(c_active_enabled), 6),
            "pop_unique_structures": len(unique_structures),
            "species_leaders_count": len(selected),
            "species_leaders_unique_signatures": len(unique_signatures),
        })
        if selected:
            self._append_species_history({
                "generation": int(self.generation if self.generation is not None else 0),
                "species_leaders": [
                    {
                        "species_id": int(sid),
                        "fitness": round(float(fitness), 6),
                        "genome_id": getattr(leader, "key", None),
                        "layers": _format_layer_compact(snap, max_hidden_layers=_structure_max_hidden_layers()),
                        "hidden_total": snap.hidden_total,
                        "hidden_active": snap.hidden_active,
                        "connections_total": snap.total_connections,
                        "connections_enabled": snap.enabled_connections,
                        "connections_active_enabled": snap.active_enabled_connections,
                    }
                    for fitness, sid, leader, snap in selected
                ],
            })

    def complete_extinction(self):
        self.num_extinctions += 1
        print("All species extinct.")

    def found_solution(self, config, generation, best):
        print(
            "\nBest individual in generation {0} meets fitness threshold - complexity: {1!r}".format(
                self.generation,
                best.size(),
            )
        )
        snapshot = analyze_genome_structure(best, config)
        print(
            _genome_header(
                "Solved genome",
                getattr(best, "fitness", None),
                None,
                getattr(best, "key", None),
                generation=generation,
            )
        )
        for line in _format_snapshot_lines(snapshot, max_hidden_layers=_structure_max_hidden_layers()):
            print(line)
        if _verbose_structure_enabled():
            for line in _format_verbose_lines(snapshot):
                print(line)

    def species_stagnant(self, sid, species):
        if self.show_species_detail:
            print("\nSpecies {0} with {1} members is stagnated: removing it".format(sid, len(species.members)))

    def info(self, msg):
        print(msg)
