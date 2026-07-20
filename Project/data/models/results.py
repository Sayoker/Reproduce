from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schedules import Schedule


@dataclass(frozen=True)
class RuntimeBreakdown:
    total_s: float = 0.0
    fulfillment_generation_s: float = 0.0
    scheduler_search_s: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "total_s": self.total_s,
            "fulfillment_generation_s": self.fulfillment_generation_s,
            "scheduler_search_s": self.scheduler_search_s,
        }


@dataclass(frozen=True)
class SchedulerResult:
    schedule: Schedule
    stats: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    runtime: RuntimeBreakdown = RuntimeBreakdown()
