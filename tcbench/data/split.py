"""Time-aware sample preparation independent of estimator selection."""
from dataclasses import dataclass
from .samples import Samples
from .graph import get_edges


@dataclass(frozen=True)
class Split:
    train: tuple[Samples, ...]
    validation: Samples | None
    test: Samples
    pool: object
    validation_pool: object | None = None
    audit: dict | None = None

    def __iter__(self):
        return iter((self.train, self.validation, self.test))


def _legacy_protocol(train_sampling, validation_sampling, test_sampling, test_ratios,
                     hard_method, hard_ratio, random_state, config):
    """Translate pre-0.5 keywords once, retaining custom test panels when needed."""
    from ..config import load_config
    from ..sampling.protocol import SamplingProtocol, StageSampling, TEST_RATIOS

    opts = load_config(config)["sampling"]
    if opts["replacement"]:
        raise ValueError("Sampling with replacement is not supported.")
    if random_state is not None:
        opts["seed"] = random_state
    if hard_method is not None:
        opts["hard_method"] = hard_method
    if hard_ratio is not None:
        opts["hard_ratio"] = hard_ratio
    shared = {k: opts[k] for k in ("seed", "tie_seed", "hard_method", "hard_ratio", "positive_ratio")}

    def historical(role, method):
        # create_samples historically inferred the method from an explicit quota.
        if method is None:
            method = opts[role + "_sampling"]
            if hard_ratio is not None:
                method = "mixed" if hard_ratio else "random"
        return StageSampling(sampling=method, ratios=(opts["negative_ratio"],), **shared)

    test = StageSampling(sampling=opts["test_sampling"] if test_sampling is None else test_sampling,
                         ratios=opts["test_ratios"] if test_ratios is None else test_ratios, **shared)
    reference = tuple(opts["distance_reference_ratios"])
    custom = None
    if test.ratios != TEST_RATIOS[:len(test.ratios)] or reference != TEST_RATIOS:
        # v0.4 permitted arbitrary ratios and drew isolated panels from scratch.
        # SamplingProtocol requires canonical nested panels. Keep custom draws
        # local to the test pool without changing the training/validation path.
        custom = dict(sampling=test.sampling, ratios=test.ratios, **shared,
                      distance_reference_ratios=reference)
        test = StageSampling()
    protocol = SamplingProtocol(train=historical("train", train_sampling),
                                validation=historical("validation", validation_sampling), test=test)
    return protocol, custom


def prepare(dataset, *, test_sampling=None, validation="last", windows=None,
            train_sampling=None, validation_sampling=None, test_ratios=None,
            hard_method=None, hard_ratio=None, random_state=None, config=None, protocol=None):
    """Prepare one audited split, with independent sampling settings for each stage."""
    from ..sampling import SamplingProtocol, candidate_pool

    options = (train_sampling, validation_sampling, test_sampling, test_ratios,
               hard_method, hard_ratio, random_state, config)
    custom = None
    if any(x is not None for x in options):
        if protocol is not None:
            raise ValueError("Use either a SamplingProtocol or legacy sampling arguments.")
        protocol, custom = _legacy_protocol(*options)
    elif protocol is None:
        protocol = SamplingProtocol()

    history = prepare_history(dataset, protocol=protocol, validation=validation, windows=windows)
    if custom is None:
        pool = dataset.test_pool(protocol.test)
    else:
        pool = candidate_pool(dataset.test_graph, dataset.test, role="test", **custom)
        pool.audit.update(window=list(dataset.test_window), draw_ratios=list(pool.indices),
                          legacy_test_draw=True)
    return Split(history.train, history.validation, pool.samples(min(pool.indices)), pool,
                 history.validation_pool, {**history.audit, "test": pool.audit})


def _calendar(dataset, windows, validation):
    calendar = dataset.windows if windows is None else windows
    if not calendar:
        raise ValueError("Pass a nonempty sequence of training (start, end) windows.")
    if dataset.is_official and [list(w) for w in calendar] != dataset._official["train_windows"]:
        raise ValueError("Use a custom Dataset to change the official training calendar.")
    previous = int(dataset.train.rows[:, 2].min())
    for start, end in calendar:
        if not previous < start <= end < dataset.test_window[0]:
            raise ValueError("Windows must be historical, chronological and disjoint.")
        previous = end
    if validation in ("none", None, False):
        stop = len(calendar)
    elif validation == "last":
        stop = len(calendar)-1
    else:
        stop = [int(s) for s, _ in calendar].index(int(validation))
    if not stop:
        raise ValueError("Keep a training period before validation.")
    return calendar, stop


@dataclass(frozen=True)
class History:
    """Training and validation only, with no held-out test candidates."""
    train: tuple[Samples, ...]
    validation: Samples | None
    validation_pool: object | None
    audit: dict


def prepare_history(dataset, *, protocol=None, validation="last", windows=None):
    """Prepare chronological training blocks and an optional full validation pool."""
    from ..sampling import SamplingProtocol, stage_pool

    if protocol is None:
        protocol = SamplingProtocol()
    if not isinstance(protocol, SamplingProtocol):
        raise TypeError("Expected a SamplingProtocol.")
    calendar, stop = _calendar(dataset, windows, validation)
    train, valid, validation_pool = [], None, None
    audit = {"dataset": dataset.name, "official": dataset.is_official, "train": [],
             "validation": None}
    for i, (start, end) in enumerate(calendar[:stop+1]):
        role = "train" if i < stop else "validation"
        graph = dataset.snapshot(start)
        future = get_edges(dataset.train, start, end)
        pool = stage_pool(graph, future, getattr(protocol, role), role=role, window=(start, end))
        sample = pool.samples(min(pool.indices))
        if role == "train":
            train.append(sample)
            audit["train"].append(pool.audit)
        else:
            valid = sample
            validation_pool = pool
            audit["validation"] = pool.audit
    return History(tuple(train), valid, validation_pool, audit)
