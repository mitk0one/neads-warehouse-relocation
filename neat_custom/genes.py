"""Gene definitions used by the default genome implementation."""

from __future__ import annotations

import random
import warnings

from neat_custom.attributes import BoolAttribute, FloatAttribute, StringAttribute
from neat_custom.crossover import combine_connection_weights


class BaseGene(object):
    """Base class for node and connection genes."""

    def __init__(self, key):
        self.key = key

    def __str__(self):
        attrib = ['key'] + [a.name for a in self._gene_attributes]
        attrib = [f'{a}={getattr(self, a)}' for a in attrib]
        return f'{self.__class__.__name__}({", ".join(attrib)})'

    def __lt__(self, other):
        assert isinstance(self.key, type(other.key)), f"Cannot compare keys {self.key!r} and {other.key!r}"
        return self.key < other.key

    @classmethod
    def parse_config(cls, config, param_dict):
        pass

    @classmethod
    def get_config_params(cls):
        params = []
        if not hasattr(cls, '_gene_attributes'):
            setattr(cls, '_gene_attributes', getattr(cls, '__gene_attributes__'))
            warnings.warn(
                f"Class '{cls.__name__!s}' {cls!r} needs '_gene_attributes' not '__gene_attributes__'",
                DeprecationWarning,
            )
        for attr in cls._gene_attributes:
            params += attr.get_config_params()
        return params

    @classmethod
    def validate_attributes(cls, config):
        for attr in cls._gene_attributes:
            attr.validate(config)

    def init_attributes(self, config):
        for attr in self._gene_attributes:
            setattr(self, attr.name, attr.init_value(config))

    def mutate(self, config, mutation_factor: float = 1.0):
        for attr in self._gene_attributes:
            value = getattr(self, attr.name)
            setattr(self, attr.name, attr.mutate_value(value, config, mutation_factor=mutation_factor))

    def copy(self):
        new_gene = self.__class__(self.key)
        for attr in self._gene_attributes:
            setattr(new_gene, attr.name, getattr(self, attr.name))
        return new_gene

    def crossover(self, gene2):
        assert self.key == gene2.key
        new_gene = self.__class__(self.key)
        for attr in self._gene_attributes:
            if random.random() > 0.5:
                setattr(new_gene, attr.name, getattr(self, attr.name))
            else:
                setattr(new_gene, attr.name, getattr(gene2, attr.name))
        return new_gene


class DefaultNodeGene(BaseGene):
    _gene_attributes = [
        FloatAttribute('bias'),
        FloatAttribute('response'),
        StringAttribute('activation', options=''),
        StringAttribute('aggregation', options=''),
    ]

    def __init__(self, key):
        assert isinstance(key, int), f"DefaultNodeGene key must be an int, not {key!r}"
        super().__init__(key)

    def distance(self, other, config):
        distance = abs(self.bias - other.bias) + abs(self.response - other.response)
        if self.activation != other.activation:
            distance += 1.0
        if self.aggregation != other.aggregation:
            distance += 1.0
        return distance * config.get_effective_compatibility_weight_coefficient()


class DefaultConnectionGene(BaseGene):
    _gene_attributes = [FloatAttribute('weight'), BoolAttribute('enabled')]

    def __init__(self, key):
        assert isinstance(key, tuple), f"DefaultConnectionGene key must be a tuple, not {key!r}"
        super().__init__(key)

    def distance(self, other, config):
        distance = abs(self.weight - other.weight)
        if self.enabled != other.enabled:
            distance += 1.0
        return distance * config.get_effective_compatibility_weight_coefficient()

    def crossover(self, other, method='random', fitness1=None, fitness2=None):
        assert self.key == other.key
        new_gene = DefaultConnectionGene(self.key)
        new_gene.weight = combine_connection_weights(
            self.weight,
            other.weight,
            method=method,
            fitness1=fitness1,
            fitness2=fitness2,
        )
        new_gene.enabled = self.enabled if self.enabled == other.enabled else (random.random() < 0.75)
        return new_gene

    def mutate(self, config, mutation_factor: float = 1.0, enabled_mutate_rate_override=None):
        weight_attr = None
        enabled_attr = None
        for attr in self._gene_attributes:
            if attr.name == 'weight':
                weight_attr = attr
            elif attr.name == 'enabled':
                enabled_attr = attr

        if weight_attr is not None:
            self.weight = weight_attr.mutate_value(self.weight, config, mutation_factor=mutation_factor)

        if enabled_attr is not None:
            self.enabled = enabled_attr.mutate_value(
                self.enabled,
                config,
                mutation_factor=mutation_factor,
                mutate_rate_override=enabled_mutate_rate_override,
            )
