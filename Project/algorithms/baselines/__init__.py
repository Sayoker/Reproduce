from __future__ import annotations

from .greedy import GreedyScheduler

BASELINE_SCHEDULERS = [GreedyScheduler]

__all__ = ["BASELINE_SCHEDULERS", "GreedyScheduler"]
