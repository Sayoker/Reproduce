from __future__ import annotations

from typing import Any, Protocol

from data.models import Constellation, TaskSet

from .fulfillments import GridFulfillment


class CandidateSource(Protocol):
    def build(self, constellation: Constellation, taskset: TaskSet) -> "CandidateSource":
        ...

    def candidates_for_task(self, task_id: int) -> list[GridFulfillment]:
        ...

    @property
    def stats(self) -> dict[str, Any]:
        ...
