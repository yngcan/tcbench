"""Unweighted historical adjacency in local node order."""
import networkx as nx
import numpy as np


def adjacency(graph):
    return nx.to_numpy_array(graph.g, nodelist=range(len(graph.codes)), weight=None,
                             dtype=np.float64)


def transition(a):
    degree = a.sum(axis=1)
    return a / degree.clip(min=1)[:, None]
