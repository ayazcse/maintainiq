"""Consistent logging configuration for every pipeline stage."""
from __future__ import annotations

import logging
import sys

import sys as _sys
from pathlib import Path

_sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import LOG_LEVEL  # noqa: E402


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
        logger.propagate = False
    return logger
