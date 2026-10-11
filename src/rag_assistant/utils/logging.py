"""Logging setup shared by scripts and the app."""

import logging


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with a compact, timestamped format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
