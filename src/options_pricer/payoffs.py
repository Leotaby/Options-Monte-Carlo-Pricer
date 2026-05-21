"""Path-dependent and vanilla payoff functions for the Monte Carlo engine.

Each payoff takes a simulated price-path array of shape ``(n_paths, n_steps + 1)``
(including the initial spot at column 0) and returns an undiscounted terminal
payoff per path of shape ``(n_paths,)``.  Separating payoffs from the
simulation engine means a single set of GBM paths can price an arbitrary book
of exotics in one pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .black_scholes import OptionType


class BarrierType(str, Enum):
    """Knock-in / knock-out barrier flavours."""

    UP_AND_OUT = "up_and_out"
    DOWN_AND_OUT = "down_and_out"
    UP_AND_IN = "up_and_in"
    DOWN_AND_IN = "down_and_in"


@dataclass(frozen=True)
class EuropeanPayoff:
    """Standard European call/put on the terminal price."""

    strike: float
    option_type: OptionType = OptionType.CALL

    def __call__(self, paths: np.ndarray) -> np.ndarray:
        terminal = paths[:, -1]
        if self.option_type == OptionType.CALL:
            return np.maximum(terminal - self.strike, 0.0)
        return np.maximum(self.strike - terminal, 0.0)


@dataclass(frozen=True)
class AsianPayoff:
    """Arithmetic-average-rate Asian option.

    The payoff references the arithmetic mean of the path (excluding the
    initial spot) rather than the terminal value, which dampens terminal
    manipulation risk and lowers the option's effective volatility.
    """

    strike: float
    option_type: OptionType = OptionType.CALL

    def __call__(self, paths: np.ndarray) -> np.ndarray:
        average = paths[:, 1:].mean(axis=1)
        if self.option_type == OptionType.CALL:
            return np.maximum(average - self.strike, 0.0)
        return np.maximum(self.strike - average, 0.0)


@dataclass(frozen=True)
class BarrierPayoff:
    """Single-barrier knock-in / knock-out option (discretely monitored)."""

    strike: float
    barrier: float
    barrier_type: BarrierType
    option_type: OptionType = OptionType.CALL

    def __call__(self, paths: np.ndarray) -> np.ndarray:
        terminal = paths[:, -1]
        path_max = paths.max(axis=1)
        path_min = paths.min(axis=1)

        if self.option_type == OptionType.CALL:
            vanilla = np.maximum(terminal - self.strike, 0.0)
        else:
            vanilla = np.maximum(self.strike - terminal, 0.0)

        if self.barrier_type == BarrierType.UP_AND_OUT:
            alive = path_max < self.barrier
        elif self.barrier_type == BarrierType.DOWN_AND_OUT:
            alive = path_min > self.barrier
        elif self.barrier_type == BarrierType.UP_AND_IN:
            alive = path_max >= self.barrier
        else:  # DOWN_AND_IN
            alive = path_min <= self.barrier

        return vanilla * alive.astype(float)


@dataclass(frozen=True)
class DigitalPayoff:
    """Cash-or-nothing digital (binary) option.

    Pays a fixed ``cash`` amount if the terminal price finishes in the money.
    """

    strike: float
    cash: float = 1.0
    option_type: OptionType = OptionType.CALL

    def __call__(self, paths: np.ndarray) -> np.ndarray:
        terminal = paths[:, -1]
        if self.option_type == OptionType.CALL:
            in_money = terminal > self.strike
        else:
            in_money = terminal < self.strike
        return self.cash * in_money.astype(float)
