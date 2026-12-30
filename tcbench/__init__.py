"""First-link prediction for historical technology graphs."""
__version__ = "0.84"

from .base import BasePredictor, Estimator, fit
from .registry import GROUPS, get_model, list_models, model_class as __getattr__
from .config import get_config, load_config, update_config
from .data import (Dataset, Snapshot, Samples, PairInput, EdgeTable, Split, GraphData, PairData,
                   load_data, load_dataset, get_edges, build_graph, get_candidates, to_pyg,
                   from_pyg, to_sparse)
from .sampling import (RandomSampler, MixedSampler, create_samples, candidate_pool,
                       get_positive_edges, positive_sampling, negative_sampling,
                       hard_negative_sampling, random_negative_sampling)
from .metrics import (evaluate, cutoff, find_threshold, roc_auc, average_precision,
                      hits_at_k, precision_at_k, recall_at_k)
from .persistence import load
from .data import History, load_official, verify_dataset
from .sampling import SamplingProtocol, StageSampling, stage_pool
from .metrics import PRIMARY_METRICS, evaluate_protocol, top_k_count
from .features import pair_features, pair_feature_names, PAIR_PROFILES
from .features import get_abstracts, pair_cosine, load_nodes
from .features.fusion import MAIN_FUSIONS, FUSIONS, fusion_options, supported_fusions

from .features.reduction import DIMENSIONS, MECHANISMS, TextReducer
