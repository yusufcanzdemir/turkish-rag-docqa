"""Loading YAML experiment configs."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file.

    Args:
        path: Path to the config file.

    Returns:
        The config as a nested dictionary.
    """
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
