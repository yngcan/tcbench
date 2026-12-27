"""Public temporal data API."""
from .graph import Snapshot, get_edges, build_graph, get_candidates
from .samples import Samples, PairInput
from .dataset import Dataset, EdgeTable, load_data
from .split import Split
from .converters import to_sparse, to_pyg, from_pyg

GraphData = Snapshot
PairData = Samples
load_dataset = load_data
