"""Single source of truth for comparable pair and historical node inputs."""
from types import MappingProxyType
from ..registry import GROUPS
from .semantic import get_abstracts

FUSIONS = MappingProxyType({
    "native": ("native", False),
    "standard14": ("standard14", False),
    "semantic15": ("semantic15", False),
    "semantic15_node": ("semantic15", True),
    "native_node": ("native", True),
    "standard14_node": ("standard14", True),
})
MAIN_FUSIONS = tuple(FUSIONS)[:4]
GRAPH_FAMILIES = frozenset({"gnn", "subgraph", "autoencoder", "transformer"})


def supported_fusions(name):
    """List comparable presets. Auxiliary node contrasts follow the primary four."""
    name = "node2vec" if name == "Node2Vec" else name
    if name not in GROUPS:
        raise ValueError(f"Unknown model {name}")
    family = GROUPS[name]
    if family == "similarity":
        return ("native",)
    return tuple(FUSIONS) if family in GRAPH_FAMILIES else MAIN_FUSIONS[:3]


def fusion_options(name, fusion):
    """Translate a named preset to explicit estimator parameters."""
    if not isinstance(fusion, str) or fusion not in supported_fusions(name):
        raise ValueError(f"Unsupported fusion {fusion!r} for {name}. Choose from {supported_fusions(name)}.")
    pair, node = FUSIONS[fusion]
    opts = {}
    if "standard14" in supported_fusions(name):
        opts["pair_features"] = pair
    if "native_node" in supported_fusions(name):
        opts["node_text"] = node
    return opts


def expand_preset(name, params):
    if "fusion" not in params:
        return params
    if "pair_features" in params or "node_text" in params:
        raise ValueError("Choose either a fusion preset or explicit pair_features and node_text options.")
    params = dict(params)
    params.update(fusion_options(name, params.pop("fusion")))
    return params


def node_inputs(graph, cfg):
    """Return historical text or caller-supplied aligned columns, never both."""
    extra = graph.node_attributes
    if cfg.get("node_text", False):
        if extra is not None:
            raise ValueError("Choose either node_text or external node attributes.")
        return get_abstracts(graph)
    return extra
