"""A NEAT (NeuroEvolution of Augmenting Topologies) implementation"""
import neat_custom.nn as nn

from neat_custom.config import Config
from neat_custom.population import Population, CompleteExtinctionException
from neat_custom.genome import DefaultGenome
from neat_custom.reproduction import DefaultReproduction
from neat_custom.stagnation import DefaultStagnation
from neat_custom.reporting import StdOutReporter
from neat_custom.species import DefaultSpeciesSet
from neat_custom.statistics import StatisticsReporter
from neat_custom.parallel import ParallelEvaluator
from neat_custom.checkpoint import Checkpointer

from neat_custom.local_optimization import LocalOptimizationConfig
