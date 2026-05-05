"""Tiny logging helper used by optional backends."""

from __future__ import annotations

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a console logger with a consistent format."""

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    return logging.getLogger(name)
