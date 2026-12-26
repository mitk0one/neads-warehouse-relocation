"""Deals with the attributes (variable parameters) of genes"""
import math
from random import choice, gauss, random, uniform, randint

from neat_custom.config import ConfigParameter


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _boost_prob(p: float, mutation_factor: float) -> float:
    """
    Safely boost probability in [0,1]:
        p' = 1 - (1 - p)^mutation_factor
    mutation_factor=1 => unchanged.
    """
    p = _clamp01(float(p))
    mutation_factor = max(1.0, float(mutation_factor))
    return 1.0 - math.pow(1.0 - p, mutation_factor)


def _power_scale(mutation_factor: float, cap: float = 2.0) -> float:
    """
    Moderate step-size increase. sqrt(mutation_factor) grows slowly.
    cap prevents wild jumps even for large mutation_factor.
    """
    return min(cap, math.sqrt(max(1.0, float(mutation_factor))))



class BaseAttribute(object):
    """Superclass for the type-specialized attribute subclasses, used by genes."""

    def __init__(self, name, **default_dict):
        self.name = name
        for n, default in default_dict.items():
            self._config_items[n] = [self._config_items[n][0], default]
        for n in self._config_items:
            setattr(self, n + "_name", self.config_item_name(n))

    def config_item_name(self, config_item_base_name):
        return f"{self.name}_{config_item_base_name}"

    def get_config_params(self):
        return [ConfigParameter(self.config_item_name(n), ci[0], ci[1])
                for n, ci in self._config_items.items()]


class FloatAttribute(BaseAttribute):
    _config_items = {"init_mean": [float, None],
                     "init_stdev": [float, None],
                     "init_type": [str, 'gaussian'],
                     "replace_rate": [float, None],
                     "mutate_rate": [float, None],
                     "mutate_power": [float, None],
                     "max_value": [float, None],
                     "min_value": [float, None]}

    def clamp(self, value, config):
        min_value = getattr(config, self.min_value_name)
        max_value = getattr(config, self.max_value_name)
        return max(min(value, max_value), min_value)

    def init_value(self, config):
        mean = getattr(config, self.init_mean_name)
        stdev = getattr(config, self.init_stdev_name)
        init_type = getattr(config, self.init_type_name).lower()

        if ('gauss' in init_type) or ('normal' in init_type):
            return self.clamp(gauss(mean, stdev), config)

        if 'uniform' in init_type:
            min_value = max(getattr(config, self.min_value_name),
                            (mean - (2 * stdev)))
            max_value = min(getattr(config, self.max_value_name),
                            (mean + (2 * stdev)))
            return uniform(min_value, max_value)

        raise RuntimeError(f"Unknown init_type {getattr(config, self.init_type_name)!r} for {self.init_type_name!s}")

    def mutate_value(self, value, config, mutation_factor: float = 1.0):
        base_mutate_rate = float(getattr(config, self.mutate_rate_name))
        base_replace_rate = float(getattr(config, self.replace_rate_name))

        base_any = _clamp01(base_mutate_rate + base_replace_rate)
        if base_any <= 0.0:
            return value

        boosted_any = _boost_prob(base_any, mutation_factor)

        if random() >= boosted_any:
            return value

        mutate_share = base_mutate_rate / base_any if base_any > 0 else 0.0

        if random() < mutate_share:
            mutate_power = float(getattr(config, self.mutate_power_name))
            mutate_power *= _power_scale(mutation_factor)
            return self.clamp(value + gauss(0.0, mutate_power), config)

        return self.init_value(config)

    def validate(self, config):
        min_value = getattr(config, self.min_value_name)
        max_value = getattr(config, self.max_value_name)
        if max_value < min_value:
            raise RuntimeError("Invalid min/max configuration for {self.name}")


class IntegerAttribute(BaseAttribute):
    _config_items = {"replace_rate": [float, None],
                     "mutate_rate": [float, None],
                     "mutate_power": [float, None],
                     "max_value": [int, None],
                     "min_value": [int, None]}

    def clamp(self, value, config):
        min_value = getattr(config, self.min_value_name)
        max_value = getattr(config, self.max_value_name)
        return max(min(value, max_value), min_value)

    def init_value(self, config):
        min_value = getattr(config, self.min_value_name)
        max_value = getattr(config, self.max_value_name)
        return randint(min_value, max_value)

    def mutate_value(self, value, config, mutation_factor: float = 1.0):
        base_mutate_rate = float(getattr(config, self.mutate_rate_name))
        base_replace_rate = float(getattr(config, self.replace_rate_name))

        base_any = _clamp01(base_mutate_rate + base_replace_rate)
        if base_any <= 0.0:
            return value

        boosted_any = _boost_prob(base_any, mutation_factor)
        if random() >= boosted_any:
            return value

        mutate_share = base_mutate_rate / base_any if base_any > 0 else 0.0

        if random() < mutate_share:
            mutate_power = float(getattr(config, self.mutate_power_name))
            mutate_power *= _power_scale(mutation_factor)
            return self.clamp(value + int(round(gauss(0.0, mutate_power))), config)

        return self.init_value(config)

    def validate(self, config):
        min_value = getattr(config, self.min_value_name)
        max_value = getattr(config, self.max_value_name)
        if max_value < min_value:
            raise RuntimeError("Invalid min/max configuration for {self.name}")


class BoolAttribute(BaseAttribute):
    _config_items = {"default": [str, None],
                     "mutate_rate": [float, None],
                     "rate_to_true_add": [float, 0.0],
                     "rate_to_false_add": [float, 0.0]}

    def init_value(self, config):
        default = str(getattr(config, self.default_name)).lower()

        if default in ('1', 'on', 'yes', 'true'):
            return True
        elif default in ('0', 'off', 'no', 'false'):
            return False
        elif default in ('random', 'none'):
            return bool(random() < 0.5)

        raise RuntimeError(f"Unknown default value {default!r} for {self.name!s}")

    def mutate_value(self, value, config, mutation_factor: float = 1.0, mutate_rate_override=None):
        base = float(getattr(config, self.mutate_rate_name)) if mutate_rate_override is None else float(mutate_rate_override)
        if value:
            base += float(getattr(config, self.rate_to_false_add_name))
        else:
            base += float(getattr(config, self.rate_to_true_add_name))

        base = _clamp01(base)
        if base <= 0.0:
            return value

        boosted = _boost_prob(base, mutation_factor)
        if random() < boosted:
            return random() < 0.5

        return value

    def validate(self, config):
        default = str(getattr(config, self.default_name)).lower()
        if default not in ('1', 'on', 'yes', 'true', '0', 'off', 'no', 'false', 'random', 'none'):
            raise RuntimeError("Invalid default value for {self.name}")


class StringAttribute(BaseAttribute):
    _config_items = {"default": [str, 'random'],
                     "options": [list, None],
                     "mutate_rate": [float, None]}

    def init_value(self, config):
        default = getattr(config, self.default_name)
        if default.lower() in ('none', 'random'):
            options = getattr(config, self.options_name)
            return choice(options)
        return default

    def mutate_value(self, value, config, mutation_factor: float = 1.0):
        base = _clamp01(float(getattr(config, self.mutate_rate_name)))
        if base <= 0.0:
            return value

        boosted = _boost_prob(base, mutation_factor)
        if random() < boosted:
            options = getattr(config, self.options_name)
            return choice(options)

        return value

    def validate(self, config):
        default = getattr(config, self.default_name)
        if default not in ('none', 'random'):
            options = getattr(config, self.options_name)
            if default not in options:
                raise RuntimeError(f'Invalid initial value {default} for {self.name}')
            assert default in options
