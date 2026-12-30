<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/tcbench-dark.svg">
    <img src="assets/tcbench.svg" width="320" alt="tcbench">
  </picture>
</h1>

<p align="center"><strong>Predicting technology convergence from patent networks</strong></p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://yngcan.github.io/tcbench/tutorial/">Interactive tutorial</a> ·
  <a href="https://yngcan.github.io/tcbench/tutorial/#ranking">Five-domain benchmark</a> ·
  <a href="https://github.com/yngcan/tcbench/releases/tag/v0.85">v0.85 release</a>
</p>

![A dotted line connects a molecular network and a circuit network, illustrating a possible first link between two technologies.](assets/convergence.jpg)

## Which technologies will appear together on a patent for the first time?

Imagine a biosensing technique and a chip design that have each appeared in patents for medical devices, but never together. Could their shared connections help predict whether they will appear together in the next two years?

**tcbench** is a Python library for studying technology convergence. It turns historical patent classifications into a network and ranks pairs of technologies that could first appear together in the next time window. Researchers can use the rankings to choose combinations for expert review, then check how many appeared in later patent grants.

### What counts as convergence?

Each node represents a Cooperative Patent Classification (CPC) group. Two groups share an undirected edge when a patent carries both codes. The dotted line above represents a candidate edge.

1. **Build the history.** At the start of each forecast window, use only earlier grants to construct the network.
2. **Rank the candidates.** Consider pairs of groups that have both appeared before but have never shared an edge in that history.
3. **Check the forecast.** A pair counts as a positive if it appears together at least once during the forecast window.

A first co-classification is a measurable signal of convergence within the chosen domain and time span. Establishing whether the underlying technologies have genuinely integrated requires examining the patents themselves.

## Quickstart

From a fresh Python 3.10 environment, run the self-contained CPU example.

```bash
git clone --branch v0.85 --depth 1 https://github.com/yngcan/tcbench.git
cd tcbench
python -m pip install .
python examples/synthetic.py
```

The synthetic network has 32 nodes. Of the 432 eligible pairs, 16 form new links. To see which pairs the model ranks highest, run the following from the repository root.

```python
import tcbench as tc
from examples.synthetic import make_data

split = make_data().prepare(random_state=42)
model = tc.LR().fit(split.train, validation_data=split.validation)
test = split.pool.full()
scores = model.decision_function(test.X)

for i in scores.argsort()[::-1][:5]:
    u, v = test.pairs[i]
    print(test.graph.codes[u], test.graph.codes[v], round(float(scores[i]), 3))
```

## Compare predictors

Choose from **29 predictors**, including common neighbors, Katz, logistic regression, node2vec, GraphSAGE, SEAL and graph transformers. Use `tc.list_models()` to see the full list. Install optional model dependencies with `python -m pip install ".[all]"`.

Keep the time windows and candidate pairs fixed when comparing models. Random and mixed negative sampling make smaller experiments possible. For a discovery task, use `split.pool.full()` to see how a model ranks new links among **all eligible pairs**. Average precision can change substantially with the proportion of positives.

The [interactive tutorial](https://yngcan.github.io/tcbench/tutorial/) includes a downloadable bioinformatics example and [results across five domains](https://yngcan.github.io/tcbench/tutorial/#ranking). The tutorial and its experiments use **v0.84**. Version **0.85** updates the visual identity and documentation while preserving the predictors and evaluation protocol.

## Bring your own data

Use `tc.Dataset` with two in-memory edge tables as shown in [the example](examples/synthetic.py), or supply a directory containing the following files.

| File | Columns | Contents |
| --- | --- | --- |
| `nodes.csv` | `node_id,cpc` | Unique codes with consecutive IDs starting at zero |
| `train.csv` | `source,target,year,weight` | Historical observations, including validation years |
| `test.csv` | `source,target,year,weight` | Observations after the last historical year |

Store each unordered pair once per year with `source < target` and a positive integer weight. Specify the forecast windows within the historical period when constructing the dataset. The last historical window serves as validation by default.

The package ships with a synthetic example. Patent records, reference splits, abstract embeddings and experimental results are separate research resources.

## Acknowledgments

The GCN and GraphSAGE training code adapts the [OGB collaboration example](https://github.com/snap-stanford/ogb/tree/master/examples/linkproppred/collab) to temporal technology graphs. The corresponding [OGB license](tcbench/nn/LICENSE-OGB) is included.
