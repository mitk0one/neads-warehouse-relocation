"""Search spaces for the hyperparameters of NEADS (Tables 20.6-20.8)."""
from skopt.space import Categorical, Integer, Real

ACTIVATIONS = [
    "relu", "tanh", "gauss", "cube", "abs", "clamped", "exp", "hat",
    "identity", "inv", "log", "sin", "softplus", "square", "sigmoid"
]

CROSSOVER_METHODS = ["random", "average", "blend", "fitness_weighted"]

def warehouse_space():
    return [
        # Population / progress
        Integer(300, 1400, name="pop_size"),
        Integer(10, 60,    name="max_stagnation"),
        Integer(0, 8,      name="species_elitism"),
        Integer(0, 6,      name="elitism"),
        Real(0.1, 0.5,     name="survival_threshold"),

        # Speciation / compatibility
        Real(2.0, 8.0,     name="compatibility_threshold"),
        Real(0.5, 3.0,     name="compatibility_disjoint_coefficient"),
        Real(0.2, 2.0,     name="compatibility_weight_coefficient"),

        # Structural mutation rates
        Real(0.2, 0.9,     name="conn_add_prob"),
        Real(0.0, 0.6,     name="conn_delete_prob"),
        Real(0.05, 0.8,    name="node_add_prob"),
        Real(0.0, 0.6,     name="node_delete_prob"),

        # Parameter mutation intensities
        Real(0.5, 1.2,     name="weight_mutate_power"),
        Real(0.4, 0.95,    name="weight_mutate_rate"),
        Real(0.3, 0.95,    name="bias_mutate_rate"),
        Real(0.3, 0.95,    name="response_mutate_rate"),

        # Global-elite pressure
        Integer(0, 5,      name="global_elite_k"),

        # Activation & Rejuvenation
        Categorical(ACTIVATIONS, name="activation_default"),
        Categorical([True, False], name="rejuvenation_enabled"),
        Integer(0, 10, name="rejuvenation_generations"),
        Real(1.0, 5.0, name="rejuvenation_mutation_multiplier"),

        # Crossover method
        Categorical(CROSSOVER_METHODS, name="weight_crossover_method"),
    ]

GRID_WAREHOUSE = {
    "pop_size": [500, 900, 1300],
    "max_stagnation": [15, 35, 55],
    "species_elitism": [3, 5, 7],
    "elitism": [1, 3, 5],
    "survival_threshold": [0.15, 0.2, 0.35],
    "compatibility_threshold": [3.0, 5.0, 7.0],
    "compatibility_disjoint_coefficient": [0.8, 1.2, 2.0],
    "compatibility_weight_coefficient": [0.4, 0.8, 1.2],
    "conn_add_prob": [0.3, 0.6, 0.85],
    "conn_delete_prob": [0.0, 0.25, 0.5],
    "node_add_prob": [0.2, 0.5, 0.7],
    "node_delete_prob": [0.1, 0.3, 0.5],
    "weight_mutate_power": [0.7, 0.88, 1.05],
    "weight_mutate_rate": [0.5, 0.8, 0.9],
    "bias_mutate_rate": [0.5, 0.7, 0.9],
    "response_mutate_rate": [0.5, 0.7, 0.9],
    "global_elite_k": [1, 3, 4],
    "activation_default": ["relu", "tanh", "sigmoid"],
    "rejuvenation_enabled": [True, False],
    "rejuvenation_generations": [0, 5, 10],
    "rejuvenation_mutation_multiplier": [1.5, 3.0, 4.5],
    # Crossover method
    "weight_crossover_method": ["random", "average", "blend", "fitness_weighted"],
}


# XOR search space (small but meaningful)
def xor_space():
    return [
        Integer(100, 400, name="pop_size"),
        Integer(10, 50,  name="max_stagnation"),
        Integer(1,  5,   name="elitism"),
        Real(1.5,  6.0,  name="compatibility_threshold"),

        Real(0.1, 0.8, name="conn_add_prob"),
        Real(0.0, 0.4, name="conn_delete_prob"),
        Real(0.1, 0.7, name="node_add_prob"),
        Real(0.0, 0.4, name="node_delete_prob"),

        Real(0.6, 1.2, name="weight_mutate_power"),
        Real(0.5, 0.9, name="weight_mutate_rate"),

        Categorical(["relu","tanh","sigmoid"], name="activation_default"),
        Categorical(["blend","random","average","fitness_weighted"], name="weight_crossover_method"),
    ]

GRID_XOR = {
    "pop_size":                 [150, 250, 350],
    "max_stagnation":           [15, 30, 45],
    "elitism":                  [1, 3, 5],
    "compatibility_threshold":  [2.0, 4.0, 6.0],
    "conn_add_prob":            [0.2, 0.5, 0.8],
    "conn_delete_prob":         [0.0, 0.2, 0.4],
    "node_add_prob":            [0.2, 0.5, 0.7],
    "node_delete_prob":         [0.0, 0.2, 0.4],
    "weight_mutate_power":      [0.7, 0.9, 1.1],
    "weight_mutate_rate":       [0.5, 0.7, 0.9],
    "activation_default":       ["relu","tanh","sigmoid"],
    "weight_crossover_method":  ["blend","random","average"],
}

# CartPole search space (slightly tighter deletion to reduce extinctions)
def cartpole_space():
    return [
        Integer(200, 600, name="pop_size"),
        Integer(15,  80,  name="max_stagnation"),
        Integer(1,   5,   name="elitism"),
        Real(2.0,  6.0,   name="compatibility_threshold"),

        Real(0.1, 0.8, name="conn_add_prob"),
        Real(0.0, 0.3, name="conn_delete_prob"),
        Real(0.1, 0.7, name="node_add_prob"),
        Real(0.0, 0.3, name="node_delete_prob"),

        Real(0.6, 1.1, name="weight_mutate_power"),
        Real(0.5, 0.9, name="weight_mutate_rate"),

        Categorical(["relu","tanh","sigmoid"], name="activation_default"),
        Categorical(["blend","random","average","fitness_weighted"], name="weight_crossover_method"),
    ]

GRID_CARTPOLE = {
    "pop_size":                 [200, 350, 500, 600],
    "max_stagnation":           [20, 50, 80],
    "elitism":                  [1, 3, 5],
    "compatibility_threshold":  [2.5, 4.0, 5.5],
    "conn_add_prob":            [0.2, 0.5, 0.8],
    "conn_delete_prob":         [0.0, 0.15, 0.3],
    "node_add_prob":            [0.2, 0.5, 0.7],
    "node_delete_prob":         [0.0, 0.15, 0.3],
    "weight_mutate_power":      [0.7, 0.9, 1.1],
    "weight_mutate_rate":       [0.5, 0.7, 0.9],
    "activation_default":       ["relu","tanh","sigmoid"],
    "weight_crossover_method":  ["blend","random","average"],
}
