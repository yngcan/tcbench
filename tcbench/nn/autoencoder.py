"""Train PyG graph autoencoders on the released temporal targets and explicit negatives."""
import torch
from .encoder import node_features
from .text import adapt, adapted_width, attach_text
from .neural import edge_index, optimize
from .pair import PairTransform


def reconstruction(positive, negative):
    """Balanced mean over the two supplied temporal classes, stable at large logits."""
    return 0.5 * (torch.nn.functional.softplus(-positive).mean() +
                  torch.nn.functional.softplus(negative).mean())


def train_autoencoder(train, validation, cfg, build, variational=False, estimator=None):
    features = node_features(train, cfg)
    extra = PairTransform(train, cfg)

    def inputs(graph):
        return torch.as_tensor(features(graph), dtype=torch.float), edge_index(graph)

    def targets(s):
        pos = torch.tensor(s.pairs[s.labels == 1].T, dtype=torch.long)
        neg = torch.tensor(s.pairs[s.labels == 0].T, dtype=torch.long)
        if not (pos.numel() and neg.numel()):
            raise ValueError("Reconstruction requires both positive and negative pairs.")
        explicit = extra(s.graph, s.pairs)
        xp = xn = None
        if explicit is not None:
            xp, xn = explicit[s.labels == 1], explicit[s.labels == 0]
        return (*inputs(s.graph), pos, neg, xp, xn, len(s.pairs))

    blocks = [targets(s) for s in train]
    count = sum(block[-1] for block in blocks)
    if validation is not None:
        valid = inputs(validation.graph)
        pairs = torch.tensor(validation.pairs.T, dtype=torch.long)
        valid_extra = extra(validation.graph, validation.pairs)
    torch.manual_seed(cfg["seed"])
    net = build(adapted_width(blocks[0][0].shape[1], cfg), cfg)
    attach_text(net, cfg)

    def encode(x, edges):
        return net.encode(adapt(net, x), edges)

    if extra.scaler is not None:
        net.pair_weight = torch.nn.Parameter(torch.zeros(extra.scaler.n_features_in_))

    def decode(z, pairs, explicit):
        logits = net.decode(z, pairs, sigmoid=False)
        return logits if explicit is None else logits + explicit @ net.pair_weight

    def step(opt):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for x, edges, pos, neg, xp, xn, n in blocks:
            # The encoder sees strictly historical edges. Targets never enter message passing.
            z = encode(x, edges)
            loss = reconstruction(decode(z, pos, xp), decode(z, neg, xn))
            if variational:
                loss = loss + cfg["kl_weight"] * net.kl_loss() / len(x)
            total = total + n * loss / count
        total.backward()
        opt.step()

    def valid_score():
        return decode(encode(*valid), pairs, valid_extra).sigmoid().numpy()

    from .holdout import select
    epoch = select(estimator, net, cfg, step, validation, valid_score)

    @torch.no_grad()
    def predict(graph, pairs):
        z = encode(*inputs(graph))
        return extra.batches(graph, pairs, cfg["predict_batch"],
                             lambda p, e: decode(z, torch.tensor(p.T), e))

    predict.network = net
    return predict, epoch
