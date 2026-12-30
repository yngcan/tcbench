"""Independent transductive GAT heads and a symmetric tcbench link decoder."""
from copy import deepcopy
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax, add_remaining_self_loops
from ..base import BaseGNN
from ..selection import ValidationChoice
from ...nn.encoder import EdgeEncoder, node_features
from ...nn.neural import edge_index, optimizer, update
from ...nn.text import adapt, adapted_width, attach_text
from ...nn.pair import PairTransform, readout


class Attention(nn.Module):
    """Each head has its own input and value masks, additive logits and output bias."""

    def __init__(self, width, out, heads, cfg):
        super().__init__()
        self.dropout = cfg["dropout"]
        self.coef_dropout = cfg["attention_dropout"]
        self.weight = nn.Parameter(torch.empty(heads, width, out))
        self.left = nn.Parameter(torch.empty(heads, out))
        self.right = nn.Parameter(torch.empty(heads, out))
        self.shift = nn.Parameter(torch.zeros(2, heads))
        self.bias = nn.Parameter(torch.zeros(heads, out))
        for w in self.weight.unbind():
            nn.init.xavier_uniform_(w)
        for a in (self.left, self.right):
            nn.init.uniform_(a, -(6/(out+1))**.5, (6/(out+1))**.5)

    def forward(self, x, edges):
        n = len(x)
        src, dst = add_remaining_self_loops(edges, num_nodes=n)[0]
        copies = x.unsqueeze(0).expand(len(self.weight), -1, -1)
        z = torch.bmm(F.dropout(copies, self.dropout, self.training), self.weight).transpose(0, 1)
        center = (z*self.left).sum(-1) + self.shift[0]
        neighbor = (z*self.right).sum(-1) + self.shift[1]
        logits = F.leaky_relu(center.index_select(0, dst)+neighbor.index_select(0, src), .2)
        alpha = softmax(logits, dst, num_nodes=n)
        alpha = F.dropout(alpha, self.coef_dropout, self.training)
        values = F.dropout(z, self.dropout, self.training)
        msg = alpha.unsqueeze(-1)*values.index_select(0, src)
        out = z.new_zeros(z.shape).index_add_(0, dst, msg)
        return (out+self.bias).flatten(1)


class GATNetwork(EdgeEncoder):
    def __init__(self, d, cfg):
        heads, hidden, out = cfg["heads"], cfg["hidden_per_head"], cfg["output_dim"]
        first = Attention(d, hidden, heads, cfg)
        second = Attention(heads*hidden, out, 1, cfg)
        super().__init__(first, second, out, cfg)

    def encode(self, x, edges):
        return self.second(F.elu(self.first(x, edges)), edges)


class GAT(BaseGNN):
    name = "GAT"
    build_encoder = staticmethod(GATNetwork)
    joint_loss = True

    def _fit(self, train, validation, params):
        choice = ValidationChoice(self, validation, params)
        features = node_features(train, params)
        explicit = PairTransform(train, params)
        scaler = None
        if params["normalize_numeric"]:
            scaler = StandardScaler().fit(np.vstack([features(w.graph)[:, :3] for w in train]))

        def inputs(graph):
            x = features(graph)
            if scaler is not None:
                x[:, :3] = scaler.transform(x[:, :3])
            return torch.as_tensor(x, dtype=torch.float32), edge_index(graph)

        def block(w):
            return (*inputs(w.graph), torch.as_tensor(w.pairs.copy()), explicit(w.graph, w.pairs))

        blocks = [block(w) for w in train]
        labels = torch.tensor(np.concatenate([w.labels for w in train]), dtype=torch.float32)
        valid = None if validation is None else block(validation)
        torch.manual_seed(params["seed"])
        net = self.build_encoder(adapted_width(blocks[0][0].shape[1], params), params)
        attach_text(net, params)
        explicit.attach(net, net.head)
        opt = optimizer(net.parameters(), params)

        def score(x, edges, pairs, extra):
            z = net.encode(adapt(net, x), edges)
            u, v = pairs.T
            return readout(net, net.head, z[u]*z[v], extra)

        for epoch in range(1, params["epochs"]+1):
            net.train()
            update(opt, torch.cat([score(*b) for b in blocks]), labels)
            net.eval()
            if valid is not None:
                with torch.no_grad():
                    pred = score(*valid).sigmoid().numpy()
                if choice.consider(epoch, pred, {"epoch": epoch}):
                    best = deepcopy(net.state_dict())
                if choice.stop(epoch):
                    break
        if valid is not None:
            net.load_state_dict(best)
        self.network_ = net

        @torch.no_grad()
        def predict(graph, pairs):
            x, edges = inputs(graph)
            z = net.encode(adapt(net, x), edges)

            def decode(p, a):
                u, v = torch.as_tensor(p.copy()).T
                return readout(net, net.head, z[u]*z[v], a)
            return explicit.batches(graph, pairs, params["predict_batch"], decode)

        return predict, choice.finish(epoch, {"epoch": epoch})
