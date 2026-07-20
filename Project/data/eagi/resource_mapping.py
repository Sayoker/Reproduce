from __future__ import annotations

from dataclasses import dataclass

from data.models import SensorType
from data.services import Fulfillment

from .grid import GridId


@dataclass(frozen=True)
class GridResourceMode:
    satellite_id: int
    grid_id: GridId
    start: int
    end: int
    sensor_type: SensorType
    transition_time: float
    off_nadir_angle_deg: float
    memory_cost: float
    success_probability: float = 1.0


def map_fulfillment_to_resource_mode(
    fulfillment: Fulfillment,
    grid_id: GridId,
) -> GridResourceMode:
    return GridResourceMode(
        satellite_id=fulfillment.satellite.id_,
        grid_id=grid_id,
        start=fulfillment.start,
        end=fulfillment.end,
        sensor_type=fulfillment.satellite.sensor.type_,
        transition_time=fulfillment.transition_time,
        off_nadir_angle_deg=fulfillment.off_nadir_angle_deg,
        memory_cost=fulfillment.task.memory_required,
    )
