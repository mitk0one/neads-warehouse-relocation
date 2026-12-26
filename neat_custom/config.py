"""Configuration parsing helpers for the core NEAT package."""

from __future__ import annotations

import os
from configparser import ConfigParser


_CONFIG_MISSING = object()


class ConfigParameter(object):
    """Describe a single configuration item and how to parse it."""

    def __init__(self, name, value_type, default=_CONFIG_MISSING):
        self.name = name
        self.value_type = value_type
        self.default = default

    def __repr__(self):
        if self.default is _CONFIG_MISSING:
            return f"ConfigParameter({self.name!r}, {self.value_type!r})"
        return f"ConfigParameter({self.name!r}, {self.value_type!r}, {self.default!r})"

    @property
    def required(self) -> bool:
        return self.default is _CONFIG_MISSING

    def parse(self, section, config_parser):
        if config_parser.has_option(section, self.name):
            return config_parser.get(section, self.name)
        if self.required:
            raise RuntimeError('Missing configuration item: ' + self.name)
        return self.default

    def interpret(self, config_dict):
        value = config_dict.get(self.name, _CONFIG_MISSING)
        if value is _CONFIG_MISSING:
            if self.required:
                raise RuntimeError('Missing configuration item: ' + self.name)
            value = self.default

        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() == 'none' and not self.required:
            return None

        try:
            if self.value_type is str:
                return str(value)
            if self.value_type is int:
                return int(value)
            if self.value_type is bool:
                if isinstance(value, bool):
                    return value
                lowered = str(value).strip().lower()
                if lowered == 'true':
                    return True
                if lowered == 'false':
                    return False
                raise RuntimeError(self.name + ' must be True or False')
            if self.value_type is float:
                return float(value)
            if self.value_type is list:
                if isinstance(value, list):
                    return value
                return str(value).split(' ')
        except Exception as exc:
            raise RuntimeError(
                f"Error interpreting config item '{self.name}' with value {value!r} "
                f"and type {self.value_type}") from exc

        raise RuntimeError('Unexpected configuration type: ' + repr(self.value_type))

    def format(self, value):
        if value is None:
            return 'None'
        if self.value_type is list:
            return ' '.join(value)
        return str(value)


def write_pretty_params(f, config, params):
    present_params = [p for p in params if hasattr(config, p.name)]
    if not present_params:
        return

    param_names = [p.name for p in present_params]
    longest_name = max(len(name) for name in param_names)
    param_map = {p.name: p for p in present_params}

    for name in sorted(param_names):
        p = param_map[name]
        f.write(f'{p.name.ljust(longest_name)} = {p.format(getattr(config, p.name))}\n')


class UnknownConfigItemError(NameError):
    """Error for unknown configuration options to help catch typos."""


class DefaultClassConfig(object):
    """Shared config wrapper for class-specific NEAT sections."""

    def __init__(self, param_dict, param_list):
        self._params = list(param_list)
        param_names = []
        for param in self._params:
            setattr(self, param.name, param.interpret(param_dict))
            param_names.append(param.name)

        unknown_list = [x for x in param_dict if x not in param_names]
        if unknown_list:
            if len(unknown_list) > 1:
                raise UnknownConfigItemError('Unknown configuration items:\n' + '\n\t'.join(unknown_list))
            raise UnknownConfigItemError(f'Unknown configuration item {unknown_list[0]!s}')

    @classmethod
    def write_config(cls, f, config):
        write_pretty_params(f, config, config._params)


class Config(object):
    """Container for user-configurable parameters of NEAT."""

    __params = [
        ConfigParameter('pop_size', int),
        ConfigParameter('fitness_criterion', str),
        ConfigParameter('fitness_threshold', float),
        ConfigParameter('reset_on_extinction', bool),
        ConfigParameter('no_fitness_termination', bool, False),
        ConfigParameter('max_generations', int, None),
    ]

    def __init__(self, genome_type, reproduction_type, species_set_type, stagnation_type, filename, config_information=None):
        assert hasattr(genome_type, 'parse_config')
        assert hasattr(reproduction_type, 'parse_config')
        assert hasattr(species_set_type, 'parse_config')
        assert hasattr(stagnation_type, 'parse_config')

        self.genome_type = genome_type
        self.reproduction_type = reproduction_type
        self.species_set_type = species_set_type
        self.stagnation_type = stagnation_type
        self.config_information = config_information

        if not os.path.isfile(filename):
            raise Exception('No such config file: ' + os.path.abspath(filename))

        parameters = ConfigParser()
        with open(filename) as config_file:
            parameters.read_file(config_file)

        if not parameters.has_section('NEAT'):
            raise RuntimeError("'NEAT' section not found in NEAT configuration file.")

        neat_dict = dict(parameters.items('NEAT'))
        param_names = []
        for param in self.__params:
            setattr(self, param.name, param.interpret(neat_dict))
            param_names.append(param.name)

        unknown_list = [x for x in neat_dict if x not in param_names]
        if unknown_list:
            if len(unknown_list) > 1:
                raise UnknownConfigItemError("Unknown (section 'NEAT') configuration items:\n" + '\n\t'.join(unknown_list))
            raise UnknownConfigItemError(f"Unknown (section 'NEAT') configuration item {unknown_list[0]!s}")

        genome_dict = dict(parameters.items(genome_type.__name__))
        self.genome_config = genome_type.parse_config(genome_dict)

        species_set_dict = dict(parameters.items(species_set_type.__name__))
        self.species_set_config = species_set_type.parse_config(species_set_dict)

        stagnation_dict = dict(parameters.items(stagnation_type.__name__))
        self.stagnation_config = stagnation_type.parse_config(stagnation_dict)

        reproduction_dict = dict(parameters.items(reproduction_type.__name__))
        self.reproduction_config = reproduction_type.parse_config(reproduction_dict)

        from neat_custom.local_optimization import LocalOptimizationConfig
        if parameters.has_section('LocalOptimization'):
            local_optimization_dict = dict(parameters.items('LocalOptimization'))
        else:
            local_optimization_dict = {}
        self.local_optimization_config = LocalOptimizationConfig(local_optimization_dict)

    def save(self, filename):
        with open(filename, 'w') as f:
            f.write('# The `NEAT` section specifies parameters particular to the NEAT algorithm\n')
            f.write('# or the experiment itself.  This is the only required section.\n')
            f.write('[NEAT]\n')
            write_pretty_params(f, self, self.__params)

            f.write(f'\n[{self.genome_type.__name__}]\n')
            self.genome_type.write_config(f, self.genome_config)

            f.write(f'\n[{self.species_set_type.__name__}]\n')
            self.species_set_type.write_config(f, self.species_set_config)

            f.write(f'\n[{self.stagnation_type.__name__}]\n')
            self.stagnation_type.write_config(f, self.stagnation_config)

            f.write(f'\n[{self.reproduction_type.__name__}]\n')
            self.reproduction_type.write_config(f, self.reproduction_config)

            if hasattr(self, 'local_optimization_config'):
                f.write('\n[LocalOptimization]\n')
                self.local_optimization_config.save(f)
