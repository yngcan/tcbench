"""Stage-specific sampling for the version 0.5 evaluation protocol."""
from dataclasses import dataclass
from numbers import Real

from ..config import load_config
from .pool import candidate_pool
from .random import InsufficientNegatives


TEST_RATIOS = (1, 3, 7)


@dataclass(frozen=True)
class StageSampling:
    """Immutable per-stage overrides. Unspecified values inherit the published defaults."""
    sampling: str | None = None
    ratios: tuple[int, ...] | None = None
    seed: int | None = None
    hard_ratio: float | None = None
    hard_method: str | None = None
    positive_ratio: float | None = None
    tie_seed: int | None = None

    def __post_init__(self):
        if self.sampling not in (None, "random", "mixed"):
            raise ValueError("Choose random or mixed sampling.")
        if self.hard_method not in (None, "distance", "common_neighbors"):
            raise ValueError("Choose distance or common_neighbors.")
        if self.ratios is not None:
            ratios = tuple(self.ratios)
            if not ratios or any(type(k) is not int or k < 1 for k in ratios):
                raise ValueError("Ratios must be positive integers.")
            object.__setattr__(self, "ratios", tuple(sorted(set(ratios))))
        for value in (self.seed, self.tie_seed):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Seeds must be nonnegative integers.")
        for value in (self.hard_ratio, self.positive_ratio):
            if value is not None and (not isinstance(value, Real) or isinstance(value, bool)
                                      or not 0 <= value <= 1):
                raise ValueError("Sampling fractions must be between zero and one.")
        if self.positive_ratio == 0:
            raise ValueError("The positive fraction must be greater than zero.")

    def resolve(self, role):
        """Return a fully specified stage without modifying the caller's settings."""
        if role not in ("train", "validation", "test"):
            raise ValueError("Unknown stage.")
        defaults = load_config()["sampling"]
        ratios = self.ratios
        if ratios is None:
            ratios = defaults["test_ratios"] if role == "test" else (defaults["negative_ratio"],)
        if role == "test" and not set(ratios).issubset(TEST_RATIOS):
            raise ValueError("Protocol test ratios must be selected from 1, 3, 7.")
        if role != "test" and len(ratios) != 1:
            raise ValueError("Each training or validation stage requires exactly one ratio.")

        def option(key):
            value = getattr(self, key)
            return defaults[key] if value is None else value

        return StageSampling(sampling=self.sampling or defaults[role + "_sampling"],
                             ratios=tuple(ratios), seed=option("seed"),
                             hard_method=option("hard_method"), hard_ratio=option("hard_ratio"),
                             positive_ratio=option("positive_ratio"), tie_seed=option("tie_seed"))


@dataclass(frozen=True)
class SamplingProtocol:
    """Independent training, validation and test settings with a common default calendar."""
    train: StageSampling = StageSampling()
    validation: StageSampling = StageSampling()
    test: StageSampling = StageSampling()

    def __post_init__(self):
        for role in ("train", "validation", "test"):
            stage = getattr(self, role)
            if not isinstance(stage, StageSampling):
                raise TypeError(f"Expected StageSampling for {role}.")
            object.__setattr__(self, role, stage.resolve(role))


def stage_pool(graph, future_edges, stage=None, *, role="test", window=None):
    """Sample one stage. Requesting fewer ratios only changes the visible test subsets."""
    if stage is None:
        stage = StageSampling()
    if not isinstance(stage, StageSampling):
        raise TypeError("Expected a StageSampling configuration.")
    settings = stage.resolve(role)
    if window is not None:
        start, end = window
        if start != graph.year or end < start or (
                len(future_edges) and future_edges.rows[:, 2].max() > end):
            raise ValueError("Feature cutoff or labels outside the requested window.")
    requested = settings.ratios
    # Uniform and common-neighbor draws are sequential. Include all earlier draws.
    # Distance mode also reserves its legacy paired reference when possible.
    ratios = [k for k in TEST_RATIOS if k <= max(requested)] if role == "test" else list(requested)
    # The direct distance fallback draws the maximum quota before taking prefixes.
    # Always start with the largest registered panel and shrink only if infeasible.
    if role == "test" and settings.sampling == "mixed" and settings.hard_method == "distance":
        ratios = list(TEST_RATIOS)
    while True:
        try:
            pool = candidate_pool(graph, future_edges, ratios, role=role, sampling=settings.sampling,
                                  seed=settings.seed, tie_seed=settings.tie_seed,
                                  hard_method=settings.hard_method, hard_ratio=settings.hard_ratio,
                                  positive_ratio=settings.positive_ratio,
                                  distance_reference_ratios=list(TEST_RATIOS))
        except InsufficientNegatives:
            if ratios[-1] <= max(requested):
                raise
            ratios.pop()
        else:
            break
    pool.audit.update(window=list(window) if window else None, draw_ratios=ratios,
                      ratios=list(requested))
    pool.indices = {k: pool.indices[k] for k in requested}
    pool.sources = {k: pool.sources[k] for k in requested}
    return pool
