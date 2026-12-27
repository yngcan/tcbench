"""Node activity across observed years."""
import numpy as np


def active_years(graph):
    return np.array([len({y for d in graph.g[i].values() for y in d.get("years", ())})
                     for i in range(len(graph.g))])
