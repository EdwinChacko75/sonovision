"""Logging helpers.

All modules obtain loggers through :func:`get_logger` so that the format and level are
configured in one place (``configure_logging``), typically from the CLI entry points.
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: int | str | None = None, *, force: bool = False) -> None:
    """Configure the root ``sonovision`` logger once.

    Args:
        level: Logging level name or number. Defaults to ``$SONOVISION_LOG_LEVEL`` or INFO.
        force: Re-apply the configuration even if it was already applied.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    if level is None:
        level = os.environ.get("SONOVISION_LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    logger = logging.getLogger("sonovision")
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the ``sonovision`` namespace."""
    configure_logging()
    if not name.startswith("sonovision"):
        name = f"sonovision.{name}"
    return logging.getLogger(name)
