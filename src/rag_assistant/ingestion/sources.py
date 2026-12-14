"""Document metadata kept by hand in data/sources.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SourceInfo:
    """Metadata of one source document.

    Attributes:
        title: Document title shown in citations.
        year: Publication year.
        url: Download link.
        sha256: Hash of the exact file version the evaluation set refers to.
    """

    title: str
    year: int | None = None
    url: str | None = None
    sha256: str | None = None


def load_sources(path: Path) -> dict[str, SourceInfo]:
    """Load the file-name -> metadata mapping.

    Args:
        path: Path to the YAML file.

    Returns:
        Mapping from PDF file name to its metadata.
    """
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {name: SourceInfo(**info) for name, info in data.items()}
