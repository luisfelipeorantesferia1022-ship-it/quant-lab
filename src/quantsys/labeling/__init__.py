"""Module 2 — Event sampling, volatility targeting, triple-barrier labeling."""

from quantsys.labeling.volatility import ewma_volatility, garch_volatility
from quantsys.labeling.filters import cusum_filter
from quantsys.labeling.triple_barrier import (
    add_vertical_barrier,
    get_events,
    get_bins,
)
from quantsys.labeling.uniqueness import (
    num_concurrent_events,
    average_uniqueness,
    effective_sample_size,
    time_decay_weights,
    sample_weights,
)

__all__ = [
    "ewma_volatility",
    "garch_volatility",
    "cusum_filter",
    "add_vertical_barrier",
    "get_events",
    "get_bins",
    "num_concurrent_events",
    "average_uniqueness",
    "effective_sample_size",
    "time_decay_weights",
    "sample_weights",
]
