# neat_custom/genome.py
"""Handles genomes (individuals in the population)."""
import copy
import sys
from itertools import count
import random

from neat_custom.activations import ActivationFunctionSet
from neat_custom.aggregations import AggregationFunctionSet
from neat_custom.config import ConfigParameter, write_pretty_params
from neat_custom.crossover import pick_fitter_parent
from neat_custom.genes import DefaultConnectionGene, DefaultNodeGene
from neat_custom.graphs import active_subgraph, creates_cycle, required_for_output
from neat_custom.mutation import (
    boost_probability,
    effective_enabled_mutation_rate,
    parameter_mutation_factor,
    rejuvenation_progress,
    structural_mutation_factor,
)
from neat_custom.mutation_context import MutationContext
from neat_custom.mutation_diagnostics import StructuralMutationStats

class DefaultGenomeConfig(object):
    """Sets up and holds configuration information for the DefaultGenome class."""
    allowed_connectivity = [
        'unconnected', 'fs_neat_nohidden', 'fs_neat', 'fs_neat_hidden',
        'full_nodirect', 'full', 'full_direct',
        'partial_nodirect', 'partial', 'partial_direct'
    ]

    def __init__(self, params):
        self.activation_defs = ActivationFunctionSet()
        self.aggregation_function_defs = AggregationFunctionSet()
        self.aggregation_defs = self.aggregation_function_defs

        self._params = [
            # ----------------------------
            # Network I/O + recurrence
            # ----------------------------
            ConfigParameter('num_inputs', int),
            ConfigParameter('num_outputs', int),
            ConfigParameter('num_hidden', int),

            # feed_forward:
            #   True  -> cycles disallowed
            #   False -> recurrent connections allowed
            ConfigParameter('feed_forward', bool),

            # ----------------------------
            # Speciation distance
            # ----------------------------
            # compatibility_disjoint_coefficient:
            #   scales structural (disjoint/excess) differences
            ConfigParameter('compatibility_disjoint_coefficient', float),

            # compatibility_weight_coefficient:
            #   scales param differences (weights/bias/response/etc.)
            ConfigParameter('compatibility_weight_coefficient', float),

            # compatibility_mode:
            #   full      -> structural + parameter distance
            #   topology  -> structural distance only
            ConfigParameter('compatibility_mode', str, 'full'),

            # ----------------------------
            # Structural mutation probabilities (per offspring)
            # ----------------------------
            ConfigParameter('conn_add_prob', float),
            ConfigParameter('conn_delete_prob', float),
            ConfigParameter('node_add_prob', float),
            ConfigParameter('node_delete_prob', float),

            # single_structural_mutation:
            #   true  -> at most ONE structural event per offspring
            #   false -> structural events are independent Bernoulli trials
            ConfigParameter('single_structural_mutation', bool, 'false'),

            # structural_mutation_surer:
            #   "true"    -> if add-conn hits an existing edge, re-enable it instead of no-op
            #   "false"   -> blocked means do nothing
            #   "default" -> follow single_structural_mutation
            ConfigParameter('structural_mutation_surer', str, 'default'),

            # initial_connection:
            #   unconnected, fs_neat*, full*, partial*
            ConfigParameter('initial_connection', str, 'unconnected'),

            # ----------------------------
            # Rejuvenation (anti-stagnation) controls
            # ----------------------------
            # rejuvenation_mutation_multiplier:
            #   max multiplier applied to PARAMETER mutation during rejuvenation
            ConfigParameter('rejuvenation_mutation_multiplier', float, 1.0),

            # rejuvenation_structural_cap:
            #   caps the structural probability boost; prevents topology explosion
            ConfigParameter('rejuvenation_structural_cap', float, 2.0),

            # mutation_boost_debug:
            #   prints per-genome param factor lines (extremely spammy)
            ConfigParameter('mutation_boost_debug', bool, False),

            # structural_mutation_diagnostics:
            #   true -> collect per-offspring structural mutation attempt/success stats
            ConfigParameter('structural_mutation_diagnostics', bool, False),

            # structural_mutation_diagnostics_csv:
            #   optional CSV path for detailed per-offspring structural mutation stats
            ConfigParameter('structural_mutation_diagnostics_csv', str, ''),
        ]

        self._params += [
            # ----------------------------
            # Crossover / inheritance
            # ----------------------------
            ConfigParameter('less_fit_inheritance_prob', float, 0.0),
            ConfigParameter('weight_crossover_method', str, 'random'),

            # ============================================================
            # Smart enabled-flag mutation (NEW)
            # ============================================================
            # enabled_mutate_mode:
            #   "always"            -> apply enabled flips each generation
            #   "rejuvenation_only" -> only apply during rejuvenation windows
            #   "never"             -> never flip enabled flags
            ConfigParameter('enabled_mutate_mode', str, 'rejuvenation_only'),

            # enabled_mutate_cap_expected_flips:
            #   caps EXPECTED flips per genome per mutation call
            #   eff_rate = min(enabled_mutate_rate, cap / num_connections)
            ConfigParameter('enabled_mutate_cap_expected_flips', float, 0.25),

            # mutate_add_connection_tries:
            #   how many attempts to find a "useful" new connection before fallback
            ConfigParameter('mutate_add_connection_tries', int, 30),
        ]

        # Gene classes
        self.node_gene_type = params['node_gene_type']
        self._params += self.node_gene_type.get_config_params()
        self.connection_gene_type = params['connection_gene_type']
        self._params += self.connection_gene_type.get_config_params()

        for p in self._params:
            setattr(self, p.name, p.interpret(params))

        self.node_gene_type.validate_attributes(self)
        self.connection_gene_type.validate_attributes(self)

        self.input_keys = [-i - 1 for i in range(self.num_inputs)]
        self.output_keys = [i for i in range(self.num_outputs)]

        self.connection_fraction = None

        if 'partial' in self.initial_connection:
            c, p = self.initial_connection.split()
            self.initial_connection = c
            self.connection_fraction = float(p)
            if not (0 <= self.connection_fraction <= 1):
                raise RuntimeError("'partial' connection value must be between 0.0 and 1.0, inclusive.")

        assert self.initial_connection in self.allowed_connectivity

        if self.structural_mutation_surer.lower() in ['1', 'yes', 'true', 'on']:
            self.structural_mutation_surer = 'true'
        elif self.structural_mutation_surer.lower() in ['0', 'no', 'false', 'off']:
            self.structural_mutation_surer = 'false'
        elif self.structural_mutation_surer.lower() == 'default':
            self.structural_mutation_surer = 'default'
        else:
            raise RuntimeError(f"Invalid structural_mutation_surer {self.structural_mutation_surer!r}")

        compatibility_mode = str(getattr(self, 'compatibility_mode', 'full')).strip().lower()
        if compatibility_mode == 'classic':
            compatibility_mode = 'full'
        if compatibility_mode in ('topology_first', 'topology_only'):
            compatibility_mode = 'topology'
        if compatibility_mode not in ('full', 'topology'):
            raise RuntimeError(f"Invalid compatibility_mode {compatibility_mode!r}")
        self.compatibility_mode = compatibility_mode

        self.node_indexer = None

    def add_activation(self, name, func):
        self.activation_defs.add(name, func)

    def add_aggregation(self, name, func):
        self.aggregation_function_defs.add(name, func)

    def save(self, f):
        if 'partial' in self.initial_connection:
            if not (0 <= self.connection_fraction <= 1):
                raise RuntimeError("'partial' connection value must be between 0.0 and 1.0, inclusive.")
            f.write(f'initial_connection      = {self.initial_connection} {self.connection_fraction}\n')
        else:
            f.write(f'initial_connection      = {self.initial_connection}\n')

        assert self.initial_connection in self.allowed_connectivity
        write_pretty_params(f, self, [p for p in self._params if 'initial_connection' not in p.name])

    def get_new_node_key(self, node_dict):
        if self.node_indexer is None:
            if node_dict:
                self.node_indexer = count(max(node_dict) + 1)
            else:
                self.node_indexer = count(0)
        new_id = next(self.node_indexer)
        assert new_id not in node_dict
        return new_id

    def check_structural_mutation_surer(self):
        if self.structural_mutation_surer == 'true':
            return True
        elif self.structural_mutation_surer == 'false':
            return False
        elif self.structural_mutation_surer == 'default':
            return self.single_structural_mutation
        raise RuntimeError(f"Invalid structural_mutation_surer {self.structural_mutation_surer!r}")

    def get_effective_compatibility_weight_coefficient(self):
        if getattr(self, 'compatibility_mode', 'full') == 'topology':
            return 0.0
        return float(self.compatibility_weight_coefficient)


class DefaultGenome(object):
    @classmethod
    def parse_config(cls, param_dict):
        param_dict['node_gene_type'] = DefaultNodeGene
        param_dict['connection_gene_type'] = DefaultConnectionGene
        return DefaultGenomeConfig(param_dict)

    @classmethod
    def write_config(cls, f, config):
        config.save(f)

    def __init__(self, key):
        self.key = key
        self.connections = {}
        self.nodes = {}
        self.fitness = None

        # NEW: populated during mutate(); reporter can print once per generation.
        self.enabled_mutation_debug = None

        # Optional per-offspring structural mutation diagnostics.
        self.structural_mutation_stats = None

    def configure_new(self, config):
        for node_key in config.output_keys:
            self.nodes[node_key] = self.create_node(config, node_key)

        if config.num_hidden > 0:
            for _ in range(config.num_hidden):
                node_key = config.get_new_node_key(self.nodes)
                node = self.create_node(config, node_key)
                self.nodes[node_key] = node

        if 'fs_neat' in config.initial_connection:
            if config.initial_connection == 'fs_neat_nohidden':
                self.connect_fs_neat_nohidden(config)
            elif config.initial_connection == 'fs_neat_hidden':
                self.connect_fs_neat_hidden(config)
            else:
                if config.num_hidden > 0:
                    print(
                        "Warning: initial_connection = fs_neat will not connect to hidden nodes;",
                        "\tif desired, set initial_connection = fs_neat_nohidden;",
                        "\tif not, set initial_connection = fs_neat_hidden",
                        sep='\n', file=sys.stderr)
                self.connect_fs_neat_nohidden(config)

        elif 'full' in config.initial_connection:
            if config.initial_connection == 'full_nodirect':
                self.connect_full_nodirect(config)
            elif config.initial_connection == 'full_direct':
                self.connect_full_direct(config)
            else:
                if config.num_hidden > 0:
                    print(
                        "Warning: initial_connection = full with hidden nodes will not do direct input-output connections;",
                        "\tif desired, set initial_connection = full_nodirect;",
                        "\tif not, set initial_connection = full_direct",
                        sep='\n', file=sys.stderr)
                self.connect_full_nodirect(config)

        elif 'partial' in config.initial_connection:
            if config.initial_connection == 'partial_nodirect':
                self.connect_partial_nodirect(config)
            elif config.initial_connection == 'partial_direct':
                self.connect_partial_direct(config)
            else:
                if config.num_hidden > 0:
                    print(
                        "Warning: initial_connection = partial with hidden nodes will not do direct input-output connections;",
                        f"\tif desired, set initial_connection = partial_nodirect {config.connection_fraction};",
                        f"\tif not, set initial_connection = partial_direct {config.connection_fraction}",
                        sep='\n', file=sys.stderr)
                self.connect_partial_nodirect(config)

    def configure_crossover(self, genome1, genome2, config):
        """Configure this genome as the offspring of two parents."""
        fitter_parent, less_fit_parent = pick_fitter_parent(genome1, genome2)
        less_fit_prob = float(getattr(config, 'less_fit_inheritance_prob', 0.0))
        weight_method = getattr(config, 'weight_crossover_method', 'random')

        weight_min = getattr(config, 'weight_min_value', None)
        weight_max = getattr(config, 'weight_max_value', None)

        def clamp_weight_if_needed(connection_gene):
            if connection_gene is None:
                return None
            if weight_min is not None and weight_max is not None and hasattr(connection_gene, 'weight'):
                connection_gene.weight = min(max(connection_gene.weight, weight_min), weight_max)
            return connection_gene

        self.connections = {}
        self.nodes = {}

        if less_fit_prob == 0.0 and str(weight_method).strip().lower() == 'random':
            for key, connection_gene in fitter_parent.connections.items():
                other_connection = less_fit_parent.connections.get(key)
                child_connection = connection_gene.copy() if other_connection is None else connection_gene.crossover(other_connection)
                self.connections[key] = clamp_weight_if_needed(child_connection)

            for key, node_gene in fitter_parent.nodes.items():
                other_node = less_fit_parent.nodes.get(key)
                self.nodes[key] = node_gene.copy() if other_node is None else node_gene.crossover(other_node)
            return

        all_connection_keys = set(fitter_parent.connections) | set(less_fit_parent.connections)
        for key in all_connection_keys:
            fitter_connection = fitter_parent.connections.get(key)
            less_fit_connection = less_fit_parent.connections.get(key)

            child_connection = None
            if fitter_connection is not None and less_fit_connection is not None:
                child_connection = fitter_connection.crossover(
                    less_fit_connection,
                    method=weight_method,
                    fitness1=getattr(fitter_parent, 'fitness', None),
                    fitness2=getattr(less_fit_parent, 'fitness', None),
                )
            elif fitter_connection is not None:
                child_connection = fitter_connection.copy()
            elif less_fit_connection is not None and random.random() < less_fit_prob:
                child_connection = less_fit_connection.copy()

            if child_connection is not None:
                self.connections[key] = clamp_weight_if_needed(child_connection)

        all_node_keys = set(fitter_parent.nodes) | set(less_fit_parent.nodes)
        for key in all_node_keys:
            fitter_node = fitter_parent.nodes.get(key)
            less_fit_node = less_fit_parent.nodes.get(key)
            child_node = None
            if fitter_node is not None and less_fit_node is not None:
                child_node = fitter_node.crossover(less_fit_node)
            elif fitter_node is not None:
                child_node = fitter_node.copy()
            elif less_fit_node is not None and random.random() < less_fit_prob:
                child_node = less_fit_node.copy()

            if child_node is not None:
                self.nodes[key] = child_node

        # Preserve genotype consistency when less-fit structure is inherited.
        #
        # Connection and node inheritance are sampled independently above.  That can
        # legitimately select a connection from the less-fit parent while skipping one
        # of the hidden/output node genes referenced by that connection.  Downstream
        # phenotype builders assume that every non-input endpoint of every connection
        # exists in ``self.nodes``; if not, recurrent/feed-forward network creation can
        # fail with a KeyError on the missing node id.
        input_keys = set(getattr(config, 'input_keys', []))
        for in_node, out_node in list(self.connections):
            for node_key in (in_node, out_node):
                if node_key in input_keys or node_key in self.nodes:
                    continue
                source_node = fitter_parent.nodes.get(node_key)
                if source_node is None:
                    source_node = less_fit_parent.nodes.get(node_key)
                if source_node is None:
                    # Defensive fallback: if neither parent has the node gene,
                    # drop the inconsistent connection rather than leave behind
                    # a dangling reference in the child genome.
                    del self.connections[(in_node, out_node)]
                    break
                self.nodes[node_key] = source_node.copy()
    def mutate(self, config, context=None):
        """Mutate this genome, optionally using an explicit mutation context."""
        if context is None:
            context = MutationContext(
                generation=int(getattr(self, 'generation', 0)),
                rejuvenated=bool(getattr(self, 'rejuvenated', False)),
                rejuvenation_start_generation=getattr(self, 'rejuvenation_age', None),
                rejuvenation_until_generation=getattr(self, 'rejuvenation_until', None),
            )

        param_mutation_factor = parameter_mutation_factor(config, context)
        if bool(getattr(config, 'mutation_boost_debug', False)) and context.in_rejuvenation_window:
            progress = rejuvenation_progress(context)
            max_param_factor = max(1.0, float(getattr(config, 'rejuvenation_mutation_multiplier', 1.0)))
            print(
                f"[Mutation Boost DEBUG] Genome {getattr(self, 'key', '?')} | "
                f"progress={progress:.2f} | param_mutation_factor={param_mutation_factor:.2f} "
                f"(max={max_param_factor:.2f})"
            )

        struct_mutation_factor = structural_mutation_factor(config, param_mutation_factor)

        structural_stats = None
        self.structural_mutation_stats = None
        if bool(getattr(config, 'structural_mutation_diagnostics', False)):
            structural_stats = StructuralMutationStats.from_genome(
                self,
                config,
                int(getattr(context, 'generation', 0)),
                in_rejuvenation=bool(getattr(context, 'in_rejuvenation_window', False)),
                parameter_factor=param_mutation_factor,
                structural_factor=struct_mutation_factor,
            )

        if config.single_structural_mutation:
            total_probability = max(1.0, (
                config.node_add_prob + config.node_delete_prob +
                config.conn_add_prob + config.conn_delete_prob
            ))
            roll = random.random()
            if roll < (config.node_add_prob / total_probability):
                self.mutate_add_node(config, diagnostics=structural_stats)
            elif roll < ((config.node_add_prob + config.node_delete_prob) / total_probability):
                self.mutate_delete_node(config, diagnostics=structural_stats)
            elif roll < ((config.node_add_prob + config.node_delete_prob + config.conn_add_prob) / total_probability):
                self.mutate_add_connection(config, diagnostics=structural_stats)
            elif roll < ((config.node_add_prob + config.node_delete_prob + config.conn_add_prob + config.conn_delete_prob) / total_probability):
                self.mutate_delete_connection(diagnostics=structural_stats)
        else:
            if random.random() < boost_probability(config.node_add_prob, struct_mutation_factor):
                self.mutate_add_node(config, diagnostics=structural_stats)
            if random.random() < boost_probability(config.node_delete_prob, struct_mutation_factor):
                self.mutate_delete_node(config, diagnostics=structural_stats)
            if random.random() < boost_probability(config.conn_add_prob, struct_mutation_factor):
                self.mutate_add_connection(config, diagnostics=structural_stats)
            if random.random() < boost_probability(config.conn_delete_prob, struct_mutation_factor):
                self.mutate_delete_connection(diagnostics=structural_stats)

        effective_enabled_rate, enabled_debug = effective_enabled_mutation_rate(config, len(self.connections), context)
        self.enabled_mutation_debug = enabled_debug

        for connection_gene in self.connections.values():
            connection_gene.mutate(
                config,
                mutation_factor=param_mutation_factor,
                enabled_mutate_rate_override=effective_enabled_rate,
            )

        for node_gene in self.nodes.values():
            node_gene.mutate(config, mutation_factor=param_mutation_factor)

        if structural_stats is not None:
            structural_stats.capture_after(self, config)
            self.structural_mutation_stats = structural_stats

    def mutate_add_node(self, config, diagnostics=None):
        """
        Adds a node by splitting an existing connection.

        Recurrent-friendly improvements:
          - Avoid splitting self-loops (i->i) if possible.
          - Prefer enabled edges.
          - Prefer edges whose SOURCE is not an output node (keeps new nodes grounded).
        """
        if diagnostics is not None:
            diagnostics.node_add_attempted += 1

        if not self.connections:
            if diagnostics is not None:
                diagnostics.node_add_failed_no_connections += 1
            if config.check_structural_mutation_surer():
                if diagnostics is not None:
                    diagnostics.node_add_fallback_conn_add_attempted += 1
                self.mutate_add_connection(config, diagnostics=diagnostics)
            return

        conns = list(self.connections.values())

        cands = [cg for cg in conns if getattr(cg, "enabled", False) and (cg.key[0] != cg.key[1])]
        if not cands:
            cands = [cg for cg in conns if (cg.key[0] != cg.key[1])]
        if not cands:
            cands = conns

        output_keys = set(getattr(config, "output_keys", []))
        pref = []
        for cg in cands:
            i, _o = cg.key
            if (i in config.input_keys) or (i not in output_keys):
                pref.append(cg)
        if pref:
            cands = pref

        conn_to_split = random.choice(cands)

        if diagnostics is not None:
            diagnostics.node_add_succeeded += 1

        new_node_id = config.get_new_node_key(self.nodes)
        ng = self.create_node(config, new_node_id)
        self.nodes[new_node_id] = ng

        conn_to_split.enabled = False

        i, o = conn_to_split.key
        self.add_connection(config, i, new_node_id, 1.0, True)
        self.add_connection(config, new_node_id, o, conn_to_split.weight, True)

    def add_connection(self, config, input_key, output_key, weight, enabled):
        assert isinstance(input_key, int)
        assert isinstance(output_key, int)
        assert output_key >= 0
        assert isinstance(enabled, bool)

        key = (input_key, output_key)
        connection = config.connection_gene_type(key)
        connection.init_attributes(config)
        connection.weight = weight
        connection.enabled = enabled
        self.connections[key] = connection

    def mutate_add_connection(self, config, diagnostics=None):
        """
        Adds a connection with a bias toward usefulness:

          - If the chosen target node has zero enabled incoming connections ("orphan"),
            prefer choosing the SOURCE from inputs (very high probability).
          - Otherwise, still bias toward inputs as sources (helps keep things grounded).

        Keeps recurrence:
          - Does NOT forbid recurrent edges when feed_forward=False.
        Still respects your rule:
          - disallow output->output connections.
        """
        if diagnostics is not None:
            diagnostics.conn_add_attempted += 1

        nodes = list(self.nodes)
        if not nodes:
            if diagnostics is not None:
                diagnostics.conn_add_failed_no_nodes += 1
            return

        incoming_enabled = {}
        for (i, o), cg in self.connections.items():
            if getattr(cg, "enabled", False):
                incoming_enabled[o] = incoming_enabled.get(o, 0) + 1

        tries = int(getattr(config, "mutate_add_connection_tries", 30))
        output_keys = set(getattr(config, "output_keys", []))

        for _ in range(max(1, tries)):
            out_node = random.choice(nodes)

            orphan = (incoming_enabled.get(out_node, 0) == 0)
            p_from_inputs = 0.90 if orphan else 0.70

            if random.random() < p_from_inputs:
                in_node = random.choice(config.input_keys)
            else:
                in_node = random.choice(nodes)

            # Rare self-loop allowance (but not a dominant mode)
            if random.random() < 0.05:
                in_node = out_node

            key = (in_node, out_node)

            if key in self.connections:
                if config.check_structural_mutation_surer():
                    was_enabled = bool(getattr(self.connections[key], 'enabled', False))
                    self.connections[key].enabled = True
                    if diagnostics is not None:
                        if was_enabled:
                            diagnostics.conn_add_failed_existing_enabled += 1
                        else:
                            diagnostics.conn_add_reenabled_disabled += 1
                elif diagnostics is not None:
                    diagnostics.conn_add_failed_existing_enabled += 1
                continue

            if (in_node in output_keys) and (out_node in output_keys):
                if diagnostics is not None:
                    diagnostics.conn_add_failed_output_to_output += 1
                continue

            if config.feed_forward and creates_cycle(list(self.connections), key):
                if diagnostics is not None:
                    diagnostics.conn_add_failed_cycle += 1
                continue

            cg = self.create_connection(config, in_node, out_node)
            self.connections[cg.key] = cg
            if diagnostics is not None:
                diagnostics.conn_add_succeeded += 1
            return

        # Fallback: old behavior
        if diagnostics is not None:
            diagnostics.conn_add_fallback_attempted += 1
        out_node = random.choice(nodes)
        in_node = random.choice(nodes + config.input_keys)
        key = (in_node, out_node)
        if key in self.connections:
            if config.check_structural_mutation_surer():
                was_enabled = bool(getattr(self.connections[key], 'enabled', False))
                self.connections[key].enabled = True
                if diagnostics is not None:
                    if was_enabled:
                        diagnostics.conn_add_failed_existing_enabled += 1
                    else:
                        diagnostics.conn_add_reenabled_disabled += 1
            elif diagnostics is not None:
                diagnostics.conn_add_failed_existing_enabled += 1
            if diagnostics is not None:
                diagnostics.conn_add_failed_exhausted += 1
            return
        if (in_node in output_keys) and (out_node in output_keys):
            if diagnostics is not None:
                diagnostics.conn_add_failed_output_to_output += 1
                diagnostics.conn_add_failed_exhausted += 1
            return
        if config.feed_forward and creates_cycle(list(self.connections), key):
            if diagnostics is not None:
                diagnostics.conn_add_failed_cycle += 1
                diagnostics.conn_add_failed_exhausted += 1
            return
        cg = self.create_connection(config, in_node, out_node)
        self.connections[cg.key] = cg
        if diagnostics is not None:
            diagnostics.conn_add_succeeded += 1

    def mutate_delete_node(self, config, diagnostics=None):
        if diagnostics is not None:
            diagnostics.node_delete_attempted += 1
        available_nodes = [k for k in self.nodes if k not in config.output_keys]
        if not available_nodes:
            if diagnostics is not None:
                diagnostics.node_delete_failed_no_hidden += 1
            return -1

        del_key = random.choice(available_nodes)

        connections_to_delete = {v.key for v in self.connections.values() if del_key in v.key}
        for key in connections_to_delete:
            del self.connections[key]

        del self.nodes[del_key]
        if diagnostics is not None:
            diagnostics.node_delete_succeeded += 1
        return del_key

    def mutate_delete_connection(self, diagnostics=None):
        if diagnostics is not None:
            diagnostics.conn_delete_attempted += 1
        if self.connections:
            key = random.choice(list(self.connections.keys()))
            del self.connections[key]
            if diagnostics is not None:
                diagnostics.conn_delete_succeeded += 1
            return key
        if diagnostics is not None:
            diagnostics.conn_delete_failed_no_connections += 1
        return None

    def distance(self, other, config):
        node_distance = 0.0
        if self.nodes or other.nodes:
            disjoint_nodes = 0
            for k2 in other.nodes:
                if k2 not in self.nodes:
                    disjoint_nodes += 1

            for k1, n1 in self.nodes.items():
                n2 = other.nodes.get(k1)
                if n2 is None:
                    disjoint_nodes += 1
                else:
                    node_distance += n1.distance(n2, config)

            max_nodes = max(len(self.nodes), len(other.nodes))
            node_distance = (node_distance +
                             (config.compatibility_disjoint_coefficient * disjoint_nodes)) / max_nodes

        connection_distance = 0.0
        if self.connections or other.connections:
            disjoint_connections = 0
            for k2 in other.connections:
                if k2 not in self.connections:
                    disjoint_connections += 1

            for k1, c1 in self.connections.items():
                c2 = other.connections.get(k1)
                if c2 is None:
                    disjoint_connections += 1
                else:
                    connection_distance += c1.distance(c2, config)

            max_conn = max(len(self.connections), len(other.connections))
            connection_distance = (connection_distance +
                                   (config.compatibility_disjoint_coefficient * disjoint_connections)) / max_conn

        return node_distance + connection_distance

    def get_active_subgraph(self, genome_config):
        active_nodes, active_connections = active_subgraph(
            genome_config.input_keys,
            genome_config.output_keys,
            self.connections,
        )
        node_keys = set(self.nodes)
        io_keys = set(genome_config.input_keys) | set(genome_config.output_keys)
        active_hidden_nodes = sorted(k for k in active_nodes if k in node_keys and k not in io_keys)
        active_connection_keys = sorted(active_connections)
        return active_hidden_nodes, active_connection_keys

    def get_active_node_keys(self, genome_config):
        active_nodes, _active_connections = self.get_active_subgraph(genome_config)
        return active_nodes

    def get_active_connection_keys(self, genome_config):
        _active_nodes, active_connections = self.get_active_subgraph(genome_config)
        return active_connections

    def get_active_topology_signature(self, genome_config):
        active_connections = self.get_active_connection_keys(genome_config)
        if not active_connections:
            return 'active:empty'
        encoded = ','.join(f"{i}>{o}" for i, o in active_connections)
        return f"active:{len(active_connections)}:{encoded}"

    def get_pruned_copy(self, genome_config):
        """Return a deep-copied pruned genome containing only used genes."""
        used_nodes, used_connections = get_pruned_genes(
            self.nodes,
            self.connections,
            genome_config.input_keys,
            genome_config.output_keys,
        )
        pruned = self.__class__(self.key)
        pruned.nodes = used_nodes
        pruned.connections = used_connections
        pruned.fitness = self.fitness
        return pruned

    def size(self):
        num_enabled_connections = sum(1 for cg in self.connections.values() if cg.enabled)
        return len(self.nodes), num_enabled_connections

    @staticmethod
    def create_node(config, node_id):
        node = config.node_gene_type(node_id)
        node.init_attributes(config)
        return node

    @staticmethod
    def create_connection(config, input_id, output_id):
        connection = config.connection_gene_type((input_id, output_id))
        connection.init_attributes(config)
        return connection

    # --- initial connectivity helpers (unchanged) ---

    def connect_fs_neat_nohidden(self, config):
        input_id = random.choice(config.input_keys)
        for output_id in config.output_keys:
            connection = self.create_connection(config, input_id, output_id)
            self.connections[connection.key] = connection

    def connect_fs_neat_hidden(self, config):
        input_id = random.choice(config.input_keys)
        others = [i for i in self.nodes if i not in config.input_keys]
        for output_id in others:
            connection = self.create_connection(config, input_id, output_id)
            self.connections[connection.key] = connection

    def compute_full_connections(self, config, direct):
        hidden = [i for i in self.nodes if i not in config.output_keys]
        output = [i for i in self.nodes if i in config.output_keys]
        connections = []
        if hidden:
            for input_id in config.input_keys:
                for h in hidden:
                    connections.append((input_id, h))
            for h in hidden:
                for output_id in output:
                    connections.append((h, output_id))
        if direct or (not hidden):
            for input_id in config.input_keys:
                for output_id in output:
                    connections.append((input_id, output_id))

        if not config.feed_forward:
            for i in self.nodes:
                connections.append((i, i))
        return connections

    def connect_full_nodirect(self, config):
        for input_id, output_id in self.compute_full_connections(config, False):
            connection = self.create_connection(config, input_id, output_id)
            self.connections[connection.key] = connection

    def connect_full_direct(self, config):
        for input_id, output_id in self.compute_full_connections(config, True):
            connection = self.create_connection(config, input_id, output_id)
            self.connections[connection.key] = connection

    def connect_partial_nodirect(self, config):
        assert 0 <= config.connection_fraction <= 1
        all_connections = self.compute_full_connections(config, False)
        random.shuffle(all_connections)
        num_to_add = int(round(len(all_connections) * config.connection_fraction))
        for input_id, output_id in all_connections[:num_to_add]:
            connection = self.create_connection(config, input_id, output_id)
            self.connections[connection.key] = connection

    def connect_partial_direct(self, config):
        assert 0 <= config.connection_fraction <= 1
        all_connections = self.compute_full_connections(config, True)
        random.shuffle(all_connections)
        num_to_add = int(round(len(all_connections) * config.connection_fraction))
        for input_id, output_id in all_connections[:num_to_add]:
            connection = self.create_connection(config, input_id, output_id)
            self.connections[connection.key] = connection


def get_pruned_genes(node_genes, connection_genes, input_keys, output_keys):
    used_nodes = required_for_output(input_keys, output_keys, connection_genes)
    used_pins = used_nodes.union(input_keys)

    used_node_genes = {n: copy.deepcopy(node_genes[n]) for n in used_nodes}

    used_connection_genes = {}
    for key, cg in connection_genes.items():
        in_node_id, out_node_id = key
        if cg.enabled and in_node_id in used_pins and out_node_id in used_pins:
            used_connection_genes[key] = copy.deepcopy(cg)

    return used_node_genes, used_connection_genes
