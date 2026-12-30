# tcbench

**tcbench 0.84** is a Python library for predicting technology convergence from historical patent co-classification networks. **Which two known technologies will appear together for the first time in the next observation window?**

A node represents a Cooperative Patent Classification (CPC) group. An undirected edge records two groups assigned to the same patent. Each forecast considers pairs of previously observed nodes with no earlier edge in the supplied history. A first observation is relative to that history and its domain.

## What is included

- **29 predictors** ranging from common neighbors, resource allocation, Katz and logistic regression to node embeddings, graph neural networks, subgraph methods and graph transformers.
- **Temporal evaluation** with separate training, validation and test windows, random or mixed negative sampling, and scoring over all eligible pairs.
- **A synthetic example** that runs locally on a CPU. The public release contains code only. Patent datasets, reference splits, abstract embeddings and research results are excluded.

## Install and run

Use Python 3.10 in a fresh environment.

```bash
git clone https://github.com/yngcan/tcbench.git
cd tcbench
python -m pip install .
python examples/synthetic.py
```

The example builds a fictional 32-node graph, fits logistic regression and evaluates all 432 eligible pairs, including 16 new links. Its score is a software check on synthetic data.

For all optional model dependencies, run `python -m pip install ".[all]"`. To list registered predictors, run `python -c "import tcbench as tc; print(tc.list_models())"`.

## Bring your own data

Use `tcbench.Dataset` with two in-memory edge tables as shown in [the example](examples/synthetic.py), or supply a directory containing these CSV files.

| File | Columns | Contents |
| --- | --- | --- |
| `nodes.csv` | `node_id,cpc` | Unique codes with consecutive IDs starting at zero |
| `train.csv` | `source,target,year,weight` | Historical observations, including validation years |
| `test.csv` | `source,target,year,weight` | Observations after the last historical year |

Store each unordered pair once per year with `source < target` and a positive integer weight. Specify the forecast windows within the historical period when constructing the dataset. The reference loader and abstract-based profiles require separate, matching research resources.

## Acknowledgments

The GCN and GraphSAGE training code adapts the [OGB collaboration example](https://github.com/snap-stanford/ogb/tree/master/examples/linkproppred/collab) to temporal technology graphs. The corresponding [OGB license](tcbench/nn/LICENSE-OGB) is included.
