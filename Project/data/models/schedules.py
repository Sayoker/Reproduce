from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScheduledObservation:
    satellite_id: int
    task_id: int
    start: int
    end: int
    transition_time: float
    off_nadir_angle_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "satellite_id": self.satellite_id,
            "task_id": self.task_id,
            "start": self.start,
            "end": self.end,
            "transition_time": self.transition_time,
            "off_nadir_angle_deg": self.off_nadir_angle_deg,
        }


Schedule = dict[int, list[ScheduledObservation]]
