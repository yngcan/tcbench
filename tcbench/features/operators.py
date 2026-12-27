"""Symmetric endpoint embedding operators."""
import numpy as np


def combine_embeddings(embeddings, pairs, method="hadamard"):
    i, j = np.asarray(pairs).T
    a, b = embeddings[i], embeddings[j]
    functions = {"hadamard": lambda: a*b, "average": lambda: (a+b)/2,
                 "l1": lambda: np.abs(a-b), "l2": lambda: (a-b)**2}
    return functions[method]()
