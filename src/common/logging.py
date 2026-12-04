"""Process-wide logging setup."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger. Call once at process entry point.

    Args:
        level: standard logging level name, e.g. "INFO", "DEBUG".
    """
    logging.basicConfig(level=level.upper(), format=_FORMAT, force=True)
