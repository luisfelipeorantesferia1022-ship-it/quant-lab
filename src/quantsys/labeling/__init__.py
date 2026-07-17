"""Module 2 — Event sampling, volatility targeting, triple-barrier labeling."""

from quantsys.labeling.volatility import ewma_volatility, garch_volatility
from quantsys.labeling.filters import cusum_filter
from quantsys.labeling.triple_barrier import (
    add_vertical_barrier,
    get_events,
    get_bins,
)

__all__ = [
    "ewma_volatility",
    "garch_volatility",
    "cusum_filter",
    "add_vertical_barrier",
    "get_events",
    "get_bins",
]
