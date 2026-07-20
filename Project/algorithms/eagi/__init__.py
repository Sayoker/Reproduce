from __future__ import annotations

from .coverage_alns import (
    EagiCellNeighborhoodAlnsScheduler,
    EagiCellPriorityAlnsScheduler,
    EagiCoverageAlnsScheduler,
)
from .coverage_greedy import EagiCoverageGreedyScheduler, GeometryFullGreedyScheduler
from .grid_greedy import EagiGreedyScheduler

EAGI_SCHEDULERS = [
    EagiGreedyScheduler,
    EagiCoverageGreedyScheduler,
    EagiCoverageAlnsScheduler,
    EagiCellPriorityAlnsScheduler,
    EagiCellNeighborhoodAlnsScheduler,
    GeometryFullGreedyScheduler,
]

__all__ = [
    "EAGI_SCHEDULERS",
    "EagiCellNeighborhoodAlnsScheduler",
    "EagiCellPriorityAlnsScheduler",
    "EagiCoverageAlnsScheduler",
    "EagiCoverageGreedyScheduler",
    "EagiGreedyScheduler",
    "GeometryFullGreedyScheduler",
]
