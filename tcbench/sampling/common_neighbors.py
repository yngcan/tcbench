"""Common-neighbor hard-negative eligibility."""
import numpy as np
from scipy.sparse import csr_matrix


def common_neighbors(graph, candidates):
    """A historical nonedge is eligible for hard sampling iff CN >= 1."""
    edges = np.array(list(graph.g.edges()), dtype=int).reshape(-1, 2)
    n = len(graph.codes)
    mat = csr_matrix((np.ones(len(edges), dtype=np.int32), tuple(edges.T)), shape=(n, n))
    mat = mat+mat.T
    u, v = candidates.T
    return np.asarray((mat @ mat)[u, v]).ravel() > 0
