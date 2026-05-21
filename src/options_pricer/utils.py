"""Utility helpers: logging configuration and small numerical conveniences."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a module-level logger with a consistent format.

    Using a single helper keeps logging behaviour identical across modules and
    avoids attaching duplicate handlers when notebooks re-import the package.

    Parameters
    ----------
    name:
        Logger name, conventionally ``__name__`` of the calling module.
    level:
        Logging level (default :data:`logging.INFO`).
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def standard_error(samples: np.ndarray) -> float:
    """Monte Carlo standard error of the mean for a 1-D sample array."""
    samples = np.asarray(samples, dtype=float)
    n = samples.size
    if n < 2:
        return float("nan")
    return float(samples.std(ddof=1) / np.sqrt(n))


def discount_factor(rate: float, maturity: float) -> float:
    """Continuously-compounded discount factor ``exp(-r * T)``."""
    return float(np.exp(-rate * maturity))


def set_global_seed(seed: Optional[int]) -> np.random.Generator:
    """Return a NumPy :class:`Generator`, seeded for reproducibility if asked."""
    return np.random.default_rng(seed)
