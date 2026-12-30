"""A first-link forecast on a deterministic, entirely fictional graph."""
import numpy as np
import tcbench as tc


def make_data():
    codes = tuple(f"T{i // 8:02d}A{i + 1}/00" for i in range(32))
    # A path in 2020 makes all 32 nodes visible before the first forecast.
    rows = [(i, i + 1, 2020, 1) for i in range(31)]
    for start, year in enumerate((2021, 2022, 2023)):
        rows.extend((i, i + 2, year, 1) for i in range(start, 30, 3))
        rows.extend((i, i + 7, year, 1) for i in range(start, 25, 4))

    table = np.asarray(rows, dtype=np.int64)
    history = tc.EdgeTable(codes, table[table[:, 2] < 2023])
    future = tc.EdgeTable(codes, table[table[:, 2] == 2023])
    return tc.Dataset(history, future, windows=[(2021, 2021), (2022, 2022)])


def main():
    split = make_data().prepare(random_state=42)
    model = tc.LR().fit(split.train, validation_data=split.validation)
    test = split.pool.full()
    print(f"tcbench {tc.__version__} | {len(tc.list_models())} models")
    print(f"Full pool: {len(test)} candidates, {int(test.y.sum())} new links")
    print(f"Average precision: {model.score(test):.4f}")


if __name__ == "__main__":
    main()
