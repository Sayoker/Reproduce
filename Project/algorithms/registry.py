from __future__ import annotations

from .baselines import BASELINE_SCHEDULERS
from .eagi import EAGI_SCHEDULERS
from .metaheuristics import METAHEURISTIC_SCHEDULERS

SCHEDULER_GROUPS: dict[str, list[type]] = {
    "baselines": BASELINE_SCHEDULERS,
    "eagi": EAGI_SCHEDULERS,
    "metaheuristics": METAHEURISTIC_SCHEDULERS,
}

SCHEDULERS: dict[str, type] = {
    scheduler.name: scheduler
    for scheduler in [
        *BASELINE_SCHEDULERS,
        *EAGI_SCHEDULERS,
        *METAHEURISTIC_SCHEDULERS,
    ]
}

RECOMMENDED_SCHEDULERS: dict[str, type] = {
    name: SCHEDULERS[name]
    for name in [
        "greedy",
        "alns",
        "eagi_greedy",
        "eagi_coverage_greedy",
        "eagi_coverage_alns",
    ]
}

__all__ = ["RECOMMENDED_SCHEDULERS", "SCHEDULER_GROUPS", "SCHEDULERS"]
