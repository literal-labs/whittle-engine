"""Where Whittle's tools keep models and work files.

WHITTLE_MODELS  the model files (default ~/models/whittle)
WHITTLE_HOME    work files: Python environments, results, pinned tools such as macmon, cloned sources
                (default ~/.whittle)
"""

import os
from pathlib import Path


def _legacy():
    """An older setup's single folder, which held work files and models/ together."""
    return os.environ.get("WB") or os.environ.get("WHITTLE_BENCH_DIR")


def home():
    """WHITTLE_HOME: venv-mlx/, results/, bin/, src/."""
    v = os.environ.get("WHITTLE_HOME") or _legacy()
    return Path(v).expanduser() if v else Path.home() / ".whittle"


def models():
    """WHITTLE_MODELS: the folder the tools look in for model files."""
    v = os.environ.get("WHITTLE_MODELS")
    if v:
        return Path(v).expanduser()
    old = _legacy()
    return Path(old).expanduser() / "models" if old else Path.home() / "models" / "whittle"
