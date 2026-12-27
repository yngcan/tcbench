"""Import a single registered class without loading unrelated dependencies."""
from ..registry import model_class as __getattr__
