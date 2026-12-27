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

    def __iter__(self):
        return iter((self.train, self.validation, self.test))


def prepare(dataset, *, test_sampling=None, validation="last", windows=None,
            train_sampling=None, validation_sampling=None, test_ratios=None,
            hard_method=None, hard_ratio=None, random_state=None, config=None):
    """Keep the published test cutoff fixed. Only the test sampling mode changes by default."""
    from ..sampling import candidate_pool, create_samples

    calendar = dataset.windows if windows is None else windows
    if not calendar:
        raise ValueError("Pass a nonempty sequence of training (start, end) windows.")
    previous = int(dataset.train.rows[:, 2].min())
    for start, end in calendar:
        if not previous < start <= end < dataset.test_graph.year:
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

    opts = dict(config=config, random_state=random_state)
    if hard_method is not None:
        opts["hard_method"] = hard_method
    if hard_ratio is not None:
        opts["hard_ratio"] = hard_ratio
    train, valid = [], None
    for i, (start, end) in enumerate(calendar[:stop+1]):
        graph = dataset.snapshot(start)
        future = get_edges(dataset.train, start, end)
        if i < stop:
            train.append(create_samples(graph, future, role="train",
                         sampling=train_sampling, **opts))
        else:
            valid = create_samples(graph, future, role="validation",
                                   sampling=validation_sampling, **opts)
    pool = candidate_pool(dataset.test_graph, dataset.test, test_ratios, role="test",
                          sampling=test_sampling, **opts)
    return Split(tuple(train), valid, pool.samples(min(pool.indices)), pool)
