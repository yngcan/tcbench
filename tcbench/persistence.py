"""Local model persistence. Load only trusted files with matching dependencies."""
from pathlib import Path
from joblib.externals import cloudpickle


def save(model, path):
    from . import __version__
    payload = cloudpickle.dumps((__version__, model))
    with Path(path).open("xb") as handle:
        handle.write(payload)


def load(path):
    """Loading a pickle can execute code. Use only local files from a trusted source."""
    from . import __version__, BasePredictor
    version, model = cloudpickle.loads(Path(path).read_bytes())
    if version != __version__ or not isinstance(model, BasePredictor):
        raise ValueError("Incompatible model or tcbench version.")
    return model
