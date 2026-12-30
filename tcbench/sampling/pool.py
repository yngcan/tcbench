"""Phase-aware construction of nested negative samples from historical nonedges."""
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from sklearn.base import BaseEstimator

from ..config import load_config
from ..data.graph import get_candidates
from ..data.samples import Samples
from .labels import get_positive_edges, _labels
from .common_neighbors import common_neighbors
from .mixed import mixed
from .random import InsufficientNegatives, positive_sampling, uniform


@dataclass
class CandidatePool:
    graph: object
    pairs: np.ndarray
    labels: np.ndarray
    ties: np.ndarray
    indices: dict
    sources: dict
    sampling: str
    hard_method: str | None
    audit: dict = field(default_factory=dict)

    @cached_property
    def hard(self):
        """Historical common-neighbor flag, independent of actual draw provenance."""
        return common_neighbors(self.graph, self.pairs)

    def samples(self, ratio=1):
        ix = self.indices[ratio]
        return Samples(self.graph, self.pairs[ix], self.labels[ix], self.sources[ratio],
                       self.ties[ix], self.audit.get("window"))

    def full(self):
        return Samples(self.graph, self.pairs, self.labels, ties=self.ties,
                       window=self.audit.get("window"))


def _options(role, sampling, config, overrides):
    if role not in ("train", "validation", "test"):
        raise ValueError("role must be train, validation or test.")
    opts = load_config(config)["sampling"]
    if set(overrides) - opts.keys():
        raise ValueError(f"Unknown sampling options: {set(overrides) - opts.keys()}")
    opts.update(overrides)
    method = opts[role+"_sampling"] if sampling is None else sampling
    if method not in ("random", "mixed") or opts["replacement"]:
        raise ValueError("Choose random or mixed sampling without replacement.")
    if not 0 <= opts["hard_ratio"] <= 1:
        raise ValueError("hard_ratio must be in [0,1].")
    return opts, method


def candidate_pool(graph, future_edges, ratios=None, *, role="test", sampling=None,
                   random_state=None, config=None, **overrides):
    """Generate labels once. Source 0 is positive, 1 uniform, 2 targeted."""
    if random_state is not None:
        if "seed" in overrides:
            raise ValueError("Specify only one of random_state and seed.")
        overrides["seed"] = random_state
    opts, method = _options(role, sampling, config, overrides)
    if ratios is None:
        ratios = opts["test_ratios"] if role == "test" else [opts["negative_ratio"]]
    if not ratios or any(type(k) is not int or k < 1 for k in ratios):
        raise ValueError("Supply positive integer negative-to-positive ratios.")
    ratios = sorted(set(ratios))
    pairs = get_candidates(graph)
    positives = get_positive_edges(graph, future_edges)
    labels = _labels(graph, pairs, positives)
    if not labels.any() or labels.sum() != len(positives):
        raise ValueError("No eligible positives or invalid graph.")
    pos_seed, neg_seed = np.random.SeedSequence([opts["seed"], graph.year]).spawn(2)
    chosen = positive_sampling(np.flatnonzero(labels), opts["positive_ratio"], pos_seed)
    if not len(chosen):
        raise ValueError("The selected fraction produces no positives.")
    keep = np.zeros(len(labels), dtype=bool)
    keep[chosen] = True
    sizes = [len(chosen)*k for k in ratios]
    if sizes[-1] > (~labels).sum():
        raise InsufficientNegatives("Insufficient eligible negatives for this ratio.")
    audit = {"role": role, "start_year": int(graph.year), "seed": opts["seed"],
             "tie_seed": opts["tie_seed"], "sampling": method, "ratios": ratios,
             "positive_ratio": opts["positive_ratio"], "fallback": None,
             "draw_method": "uniform"}
    if method == "random":
        draws = uniform(~labels, sizes, neg_seed)
    else:
        reference = opts["distance_reference_ratios"] if role == "test" else []
        if any(type(k) is not int or k < 1 for k in reference):
            raise ValueError("Invalid distance_reference_ratios.")
        audit.update(hard_method=opts["hard_method"], hard_ratio=opts["hard_ratio"],
                     distance_reference_ratios=list(reference))
        draws = mixed(graph, pairs, ~labels, sizes, opts["hard_ratio"], opts["hard_method"],
                      neg_seed, [len(chosen)*k for k in reference], audit=audit)
    indices, sources = {}, {}
    for k, source in zip(ratios, draws):
        ix = np.flatnonzero(keep | (source > 0))
        indices[k], sources[k] = ix, source[ix]
    ties = np.random.default_rng(opts["tie_seed"] + graph.year).permutation(len(pairs))
    return CandidatePool(graph, pairs, labels.astype(np.int8), ties, indices, sources,
                         method, opts["hard_method"] if method == "mixed" else None, audit)


def create_samples(graph, future_edges, positive_ratio=None, negative_ratio=None,
                   hard_ratio=None, seed=None, *, role="test", sampling=None,
                   random_state=None, config=None, **overrides):
    """Draw one set. Passing an explicit hard quota requests mixed sampling."""
    if seed is not None:
        overrides["seed"] = seed
    if positive_ratio is not None:
        overrides["positive_ratio"] = positive_ratio
    if hard_ratio is not None:
        overrides["hard_ratio"] = hard_ratio
        if sampling is None:
            sampling = "mixed" if hard_ratio else "random"
    if negative_ratio is None:
        opts = load_config(config)["sampling"]
        negative_ratio = opts["test_ratios"][0] if role == "test" else opts["negative_ratio"]
    pool = candidate_pool(graph, future_edges, [negative_ratio], config=config, role=role,
                          sampling=sampling, random_state=random_state, **overrides)
    return pool.samples(negative_ratio)


class RandomSampler(BaseEstimator):
    """Uniform negatives without replacement."""

    def __init__(self, negative_ratio=1, random_state=None):
        self.negative_ratio = negative_ratio
        self.random_state = random_state

    def sample(self, graph, future_edges):
        return create_samples(graph, future_edges, sampling="random", **self.get_params())


class MixedSampler(BaseEstimator):
    """A uniform block plus a targeted hard-negative quota."""

    def __init__(self, negative_ratio=1, hard_ratio=0.1, hard_method="distance", random_state=None):
        self.negative_ratio = negative_ratio
        self.hard_ratio = hard_ratio
        self.hard_method = hard_method
        self.random_state = random_state

    def sample(self, graph, future_edges):
        return create_samples(graph, future_edges, sampling="mixed", **self.get_params())


def negative_sampling(graph, excluded_edges, num_samples, hard_ratio=0., seed=None,
                      *, hard_method="distance"):
    """Low-level sampler. Exclude every true positive, including omitted positives."""
    opts = load_config()["sampling"]
    pairs = get_candidates(graph)
    eligible = ~_labels(graph, pairs, excluded_edges)
    if not 0 <= hard_ratio <= 1 or not 0 <= num_samples <= eligible.sum():
        raise ValueError("Invalid hard ratio or negative count.")
    seed = opts["seed"] if seed is None else seed
    if hard_ratio:
        draws = mixed(graph, pairs, eligible, [num_samples], hard_ratio, hard_method, seed)
    else:
        draws = uniform(eligible, [num_samples], seed)
    return pairs[next(draws) > 0]


def random_negative_sampling(graph, excluded_edges, num_samples, seed=None):
    return negative_sampling(graph, excluded_edges, num_samples, 0., seed)


def hard_negative_sampling(graph, excluded_edges, num_samples, seed=None, *, hard_method="distance"):
    return negative_sampling(graph, excluded_edges, num_samples, 1., seed, hard_method=hard_method)
