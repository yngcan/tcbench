"""Historical node attributes and shared edge classification routines."""
import numpy as np
from sklearn.feature_extraction import FeatureHasher
import torch
from torch import nn
from torch_geometric.data import Data
from torch.nn import functional as F

from ..features import numeric
from ..features.reduction import TextReducer
from .text import adapt, adapted_width, attach_text
from .neural import edge_index, optimize, update
from .pair import PairTransform, readout


def node_features(train, params):
    reducer = TextReducer(train, params)

    def terms(code):
        return [code[:i] for i in (1, 3, 4)]

    vocab = sorted({key for w in train for code in w.graph.codes for key in terms(code)})
    positions = {k: i for i, k in enumerate(vocab)}

    def transform(graph):
        prefixes = [terms(c) for c in graph.codes]
        if params["features"] == "hash":
            hasher = FeatureHasher(n_features=params["hash_dim"], input_type="string",
                                   alternate_sign=False)
            tax = hasher.transform(prefixes).toarray()
        elif params["features"] == "onehot":
            tax = np.zeros((len(prefixes), len(positions)), dtype=np.float32)
            for i, keys in enumerate(prefixes):
                for k in keys:
                    if k in positions:
                        tax[i, positions[k]] = 1
        else:
            raise ValueError("features must be hash or onehot")
        columns = [np.log1p(v) for v in numeric(graph)] + [tax]
        extra = reducer(graph)
        if extra is not None:
            columns.append(extra)
        return np.column_stack(columns)

    return transform


class EdgeEncoder(nn.Module):
    def __init__(self, first, second, d, cfg):
        super().__init__()
        self.first = first
        self.second = second
        self.head = nn.Sequential(nn.Linear(d, cfg["head_width"]), nn.ReLU(),
                                  nn.Linear(cfg["head_width"], 1))
        self.dropout = cfg["dropout"]

    def encode(self, x, edges):
        h = self.first(x, edges).relu()
        return self.second(F.dropout(h, p=self.dropout, training=self.training), edges)

    def forward(self, x, edge_index, edge_label_index=None):
        """Return node representations or logits for PyG-style [2, N] targets."""
        z = self.encode(x, edge_index)
        if edge_label_index is None:
            return z
        return self.score(z, edge_label_index.t())

    def score(self, z, pairs):
        i, j = pairs.T
        return self.head(z[i] * z[j]).flatten()


def train_encoder(train, validation, cfg, make_net, *, joint_loss=False, augment=None, estimator=None):
    features = node_features(train, cfg)
    extra = PairTransform(train, cfg)

    def prepare(graph):
        x = torch.tensor(features(graph), dtype=torch.float32)
        edges = edge_index(graph)
        return (augment(x, edges, cfg) if augment else x), edges

    def as_data(sample):
        x, edges = prepare(sample.graph)
        return Data(x=x, edge_index=edges,
                    edge_label_index=torch.tensor(sample.pairs.T, dtype=torch.long),
                    edge_label=torch.tensor(sample.labels, dtype=torch.float32),
                    explicit=extra(sample.graph, sample.pairs))

    blocks = [as_data(w) for w in train]
    labels = torch.cat([b.edge_label for b in blocks])
    if validation is not None:
        valid = as_data(validation)
    torch.manual_seed(cfg["seed"])
    net = make_net(adapted_width(blocks[0].num_node_features, cfg), cfg)
    attach_text(net, cfg, suffix=getattr(net,"suffix",0))
    extra.attach(net, net.head)

    def score(z, pairs, explicit):
        if explicit is None:
            return net.score(z, pairs)
        u, v = pairs.T
        return readout(net, net.head, z[u]*z[v], explicit)

    def forward(block):
        return score(net.encode(adapt(net, block.x), block.edge_index), block.edge_label_index.t(),
                     getattr(block, "explicit", None))

    def step(opt):
        preds = [forward(b) for b in blocks]
        if joint_loss:
            update(opt, torch.cat(preds), labels)
        else:
            opt.zero_grad()
            losses = [F.binary_cross_entropy_with_logits(z, b.edge_label, reduction="sum")
                      for z, b in zip(preds, blocks)]
            loss = sum(losses) / len(labels)
            loss.backward()
            opt.step()

    def valid_score():
        v = forward(valid)
        return (v.sigmoid() if joint_loss else v).numpy()

    from .holdout import select
    epoch = select(estimator, net, cfg, step, validation, valid_score)

    @torch.no_grad()
    def predict(graph, pairs):
        x, edges = prepare(graph)
        z = net.encode(adapt(net, x), edges)
        return extra.batches(graph, pairs, cfg["predict_batch"],
                             lambda p, a: score(z, torch.as_tensor(p), a))

    predict.network = net
    return predict, epoch
