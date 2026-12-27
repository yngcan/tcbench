"""Train PyG graph autoencoders on the released temporal targets and explicit negatives."""
import torch
from .encoder import node_features
from .neural import batch, edge_index, optimize


def train_autoencoder(train, validation, cfg, build, variational=False):
    features = node_features(train, cfg)

    def inputs(graph):
        return torch.as_tensor(features(graph), dtype=torch.float), edge_index(graph)

    def targets(s):
        pos = torch.tensor(s.pairs[s.labels == 1].T, dtype=torch.long)
        neg = torch.tensor(s.pairs[s.labels == 0].T, dtype=torch.long)
        if not (pos.numel() and neg.numel()):
            raise ValueError("Reconstruction requires both positive and negative pairs.")
        return (*inputs(s.graph), pos, neg, len(s.pairs))

    blocks = [targets(s) for s in train]
    count = sum(block[-1] for block in blocks)
    if validation is not None:
        valid = inputs(validation.graph)
        pairs = torch.tensor(validation.pairs.T, dtype=torch.long)
    torch.manual_seed(cfg["seed"])
    net = build(blocks[0][0].shape[1], cfg)

    def step(opt):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for x, edges, pos, neg, n in blocks:
            # The encoder sees strictly historical edges. Targets never enter message passing.
            z = net.encode(x, edges)
            loss = net.recon_loss(z, pos, neg)
            if variational:
                loss = loss + cfg["kl_weight"] * net.kl_loss() / len(x)
            total = total + n * loss / count
        total.backward()
        opt.step()

    def valid_score():
        return net.decode(net.encode(*valid), pairs).numpy()

    epoch = optimize(net, cfg, step, validation, valid_score)

    @torch.no_grad()
    def predict(graph, pairs):
        z = net.encode(*inputs(graph))
        return batch(lambda p: net.decode(z, torch.tensor(p.T)).numpy(),
                     pairs, cfg["predict_batch"])

    return predict, epoch
