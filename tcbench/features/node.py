"""Per-node statistics computed from historical edges only."""
import numpy as np
from .temporal import active_years


def degrees(graph):
    return np.array([graph.g.degree(i) for i in range(len(graph.codes))])


def numeric(graph):
    g = graph.g
    strength = [g.degree(i, weight="weight") for i in range(len(g))]
    active = active_years(graph)
    return degrees(graph), np.asarray(strength), np.asarray(active)


def node_features(graph):
    return np.column_stack(numeric(graph))
