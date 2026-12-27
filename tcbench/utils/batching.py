import numpy as np


def normalize_features(train, *other):
    """Fit a scaler on training rows only and transform any additional arrays."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(train)
    return tuple(scaler.transform(x) for x in (train, *other))


def batch_predict(model, graph, pairs, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    return np.concatenate([model.decision_function(graph, pairs[i:i+batch_size])
                           for i in range(0, len(pairs), batch_size)])


def array_batches(fn, pairs, size):
    return np.concatenate([fn(pairs[i:i+size]) for i in range(0, len(pairs), size)])
