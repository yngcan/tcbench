"""Single-snapshot graph Transformers. Legacy and paper-based encoders."""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GCNConv, GPSConv
from scipy.linalg import eigh


def landing(n, edges, steps):
    p = torch.zeros(n, n, device=edges.device)
    p[edges[0], edges[1]] = 1.
    p = p / p.sum(dim=1, keepdim=True).clamp(min=1.)
    power = p
    columns = []
    for _ in range(2, steps+1):
        power = power @ p
        columns.append(power.diagonal().clone())
    return torch.stack(columns, dim=1)


def laplacian(n, edges, k):
    """Skip null modes on disconnected graphs, pad small graphs, orient signs."""
    a = np.zeros((n,n),dtype=np.float64)
    a[tuple(edges.detach().cpu().numpy())] = 1
    deg = a.sum(1)
    inv = np.maximum(deg,1.)**(-.5)
    lap = np.diag((deg > 0).astype(float)) - inv[:,None]*a*inv[None,:]
    values, vectors = eigh(lap,driver="evd")
    vec = vectors[:,values > 1e-9][:,:k]
    pivots = np.abs(vec).argmax(0)
    vec = vec*np.sign(vec[pivots, np.arange(vec.shape[1])])
    return torch.tensor(np.pad(vec, ((0,0),(0,k-vec.shape[1]))),
                        dtype=torch.float32,device=edges.device)


def augment(x, edges, cfg):
    if cfg["variant"] == "dwivedi":
        pe = laplacian(len(x), edges, cfg['lap_dim'])
    else:
        pe = landing(len(x), edges, cfg["rw_steps"])
        if cfg["variant"] == "legacy_083":
            pe = torch.log1p(cfg["rw_scale"] * pe)
    return torch.cat([x, pe], 1)


class NeighborhoodAttention(nn.Module):
    """Dwivedi–Bresson edge-masked attention, no edge features or self edges."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(d,d,bias=False)
        self.key = nn.Linear(d,d,bias=False)
        self.value = nn.Linear(d,d,bias=False)
        self.projection = nn.Linear(d,d)
        self.norm1 = nn.BatchNorm1d(d)
        self.ff = nn.Sequential(nn.Linear(d,d*2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2*d,d))
        self.norm2 = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        src,dst = edge_index
        n,d = x.shape
        h = self.heads
        q,k,v = [layer(x).view(n,h,d//h) for layer in (self.query,self.key,self.value)]
        scores = (k[src]*q[dst]).sum(-1)/((d//h)**.5)
        weights = scores.clamp(-5,5).exp()
        den = x.new_zeros((n,h)).index_add_(0,dst,weights)
        num = torch.zeros_like(v).index_add_(0,dst,v[src]*weights.unsqueeze(-1))
        # Missing incoming edges contribute zero. Do not alter positive normalizers.
        msg = num / den.masked_fill(den==0,1).unsqueeze(-1)
        y = self.norm1(x+self.projection(self.drop(msg.reshape(n,d))))
        return self.norm2(y+self.ff(y))


class AttentionEncoder(nn.Module):
    """Position/structure encoding, attention stack, symmetric link readout."""
    def __init__(self, in_dim, cfg, *, local):
        super().__init__()
        d = cfg["width"]
        self.variant = cfg["variant"]
        self.suffix = cfg['lap_dim'] if self.variant=='dwivedi' else cfg['rw_steps'] - 1
        self.blocks = nn.ModuleList()
        if self.variant == 'dwivedi':
            self.proj = nn.Linear(in_dim-self.suffix,d)
            self.pe = nn.Linear(self.suffix,d)
        elif self.variant == 'gps':
            self.proj = nn.Linear(in_dim-self.suffix,d-cfg['pe_dim'])
            self.pe = nn.Linear(self.suffix,cfg['pe_dim'])
        else:
            self.proj = nn.Linear(in_dim,d)
        for _ in range(cfg["layers"]):
            if self.variant == 'dwivedi':
                layer = NeighborhoodAttention(d,cfg['heads'],cfg['dropout'])
            else:
                conv = GCNConv(d,d) if local else None
                layer = GPSConv(d,conv,heads=cfg["heads"],dropout=cfg["dropout"],
                                norm=None,attn_type="multihead")
                policy = cfg.get("normalization","auto")
                batch = self.variant == 'gps' if policy == 'auto' else policy == 'batch'
                norm = nn.BatchNorm1d if batch else nn.LayerNorm
                layer.norm1 = norm(d) if local else None
                layer.norm2, layer.norm3 = norm(d), norm(d)
            self.blocks.append(layer)
        self.head = nn.Sequential(nn.Linear(d, cfg["head_width"]), nn.ReLU(),
                                  nn.Linear(cfg["head_width"], 1))

    def embed(self, x):
        if self.variant == 'legacy_083':
            return self.proj(x)
        node = self.proj(x[:,:-self.suffix])
        pos = x[:,-self.suffix:]
        if self.variant == 'dwivedi':
            if self.training:
                signs = torch.randint(0,2,(self.suffix,),device=x.device)*2-1
                pos = pos*signs
            return node + self.pe(pos)
        return torch.cat([node,self.pe(pos)],1)

    def encode(self, x, edges):
        z = self.embed(x)
        for layer in self.blocks:
            z = layer(z, edges)
        return z

    def forward(self, x, edge_index, edge_label_index=None):
        z = self.encode(x, edge_index)
        if edge_label_index is None:
            return z
        return self.score(z, edge_label_index.t())

    def score(self, z, pairs):
        i, j = pairs.T
        return self.head(z[i] * z[j]).flatten()
