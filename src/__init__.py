# MA-GRL Traffic Routing Package
__version__ = "0.1.0"

from . import models
from . import utils

# Lazy imports for optional dependencies
try:
    from . import envs
except ImportError:
    envs = None

try:
    from . import baselines
except ImportError:
    baselines = None

__all__ = ["models", "envs", "utils", "baselines"]
