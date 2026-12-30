"""MinHash and HLL++ on closed balls. Memory is linear in the number of nodes."""
from functools import lru_cache
import numpy as np
import torch
from scipy.sparse import eye
from datasketch import HyperLogLogPlusPlus, hyperloglog_const
from pandas.util import hash_array

REVERSE = {1: [0, 2, 1], 2: [0, 2, 1, 3, 5, 4, 7, 6]}


@lru_cache(maxsize=13)
def constants(p):
    lookup = hyperloglog_const
    return (HyperLogLogPlusPlus(p=p).alpha, lookup._thresholds[p-4],
            torch.tensor(lookup._raw_estimate[p-4], dtype=torch.float32),
            torch.tensor(lookup._bias[p-4], dtype=torch.float32))


def count(reg):
    m = reg.shape[1]
    alpha, threshold, grid, bias = constants(m.bit_length()-1)
    zeros = m - torch.count_nonzero(reg, dim=1)
    estimate = m * torch.log(m / zeros)
    large = estimate > threshold
    if large.any():
        raw = (alpha * m**2) / torch.sum(2.0 ** (-reg[large]), dim=1)
        small = raw <= 5*m
        if small.any():
            nearest = (raw[small, None] - grid).square().argsort(dim=1)[:, :6]
            raw[small] -= bias[nearest].mean(1)
        estimate[large] = raw
    return estimate


class Sketch:
    def __init__(self, a, cfg):
        self.cfg = cfg
        n, m = a.shape[0], cfg["hll_registers"]
        prime = np.uint64((1 << 61) - 1)
        rng = np.random.RandomState(1)
        slope, offset = np.array([(rng.randint(1, prime, dtype=np.uint64),
                                   rng.randint(0, prime, dtype=np.uint64))
                                  for _ in range(cfg["minhash"])]).T
        hv = hash_array(np.arange(1, n + 1, dtype=np.int64))
        mh = ((hv[:, None] * slope + offset) % prime).astype(np.uint32)
        p = m.bit_length()-1
        reg = np.zeros((n, m), dtype=np.int8)
        reg[np.arange(n), hv & (m-1)] = 65 - p - np.ceil(np.log2((hv >> p)+1))
        graph = (a + eye(n, format="csr")).tocsr()
        neighborhoods = np.split(graph.indices, graph.indptr[1:-1])
        self.tables = []
        for _ in range(cfg["hops"]):
            mh = np.stack([mh[ix].min(0) for ix in neighborhoods])
            reg = np.stack([reg[ix].max(0) for ix in neighborhoods])
            hll = torch.from_numpy(reg)
            self.tables.append((torch.from_numpy(mh.view(np.int32)), hll, count(hll)))

    def features(self, pairs, *, upstream=False):
        if len(pairs) > 4096:
            return torch.cat([self.features(pairs[i:i+4096], upstream=upstream)
                              for i in range(0, len(pairs), 4096)])
        u, v = torch.as_tensor(np.ascontiguousarray(pairs), dtype=torch.long).T

        def intersection(i, j):
            left, right = self.tables[i], self.tables[j]
            jac = (left[0][u] == right[0][v]).float().mean(1)
            return (jac * count(torch.maximum(left[1][u], right[1][v]))).double()

        c11 = intersection(0, 0)
        one = self.tables[0][2].double()
        if upstream and len(self.tables) == 2:
            # Preserve float32 reduction order from the pinned release.
            f = torch.zeros((len(u), 8), dtype=torch.float32)
            one = one.float()
            two = self.tables[1][2]
            f[:, 0] = c11.float()
            f[:, 1] = intersection(1, 0).float() - f[:, 0]
            f[:, 2] = intersection(0, 1).float() - f[:, 0]
            f[:, 3] = intersection(1, 1).float() - f[:, 0] - f[:, 1] - f[:, 2]
            f[:, 4] = one[v] - f[:, :2].sum(1)
            f[:, 5] = one[u] - f[:, 0] - f[:, 2]
            f[:, 6] = two[v] - f[:, :5].sum(1)
            f[:, 7] = two[u] - f[:, 0] - f[:, :4].sum(1) - f[:, 5]
            if not self.cfg["use_zero_one"]:
                f[:, 4:6] = 0
            return f.clamp_min(0) if self.cfg["floor_sf"] else f
        if len(self.tables) == 1:
            cols = [c11, one[v]-c11, one[u]-c11]
        else:
            c21, c12, c22 = intersection(1, 0), intersection(0, 1), intersection(1, 1)
            two = self.tables[1][2].double()
            a, b = c21-c11, c12-c11
            right, left = one[v]-c21, one[u]-c12
            last = two[u]-c22-left
            cols = [c11, a, b, c22-c11-a-b, right, left, two[v]-c22-right, last]
        out = torch.stack(cols, 1).float()
        if out.size(1) == 8 and not self.cfg["use_zero_one"]:
            out[:, 4:6] = 0
        return out.clamp_min(0) if self.cfg["floor_sf"] else out
