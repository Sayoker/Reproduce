from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from data.models import Coordinate
from data.models.constellations import Satellite
from data.services.geometry import EARTH_ROTATION_RATE_RAD_S, satellite_position_eci
from data.services.orbit_state import OrbitStateProvider

from .grid import GridId


@dataclass(frozen=True)
class SubpointSample:
    satellite_id: int
    time_s: int
    coordinate: Coordinate
    grid_id: GridId
    altitude_m: float | None = None


def satellite_subpoint(
    satellite: Satellite,
    time_s: int,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> Coordinate:
    if orbit_state_provider is None:
        eci = satellite_position_eci(satellite, time_s)
        ecef = _eci_to_ecef(eci, time_s)
        lon = math.degrees(math.atan2(float(ecef[1]), float(ecef[0])))
        lat = math.degrees(
            math.atan2(float(ecef[2]), math.hypot(float(ecef[0]), float(ecef[1])))
        )
    else:
        state = orbit_state_provider.state_at(satellite, time_s)
        lat = float(state.subpoint_latitude_deg)
        lon = float(state.subpoint_longitude_deg)
    return Coordinate(lat, lon)


def build_subpoint_track(
    satellite: Satellite,
    grid,
    horizon_s: int,
    step_s: int,
    orbit_state_provider: OrbitStateProvider | None = None,
) -> list[SubpointSample]:
    samples: list[SubpointSample] = []
    for time_s in range(0, horizon_s + 1, step_s):
        coordinate = satellite_subpoint(satellite, time_s, orbit_state_provider)
        altitude_m = (
            None
            if orbit_state_provider is None
            else float(orbit_state_provider.state_at(satellite, time_s).altitude_m)
        )
        samples.append(
            SubpointSample(
                satellite_id=satellite.id_,
                time_s=time_s,
                coordinate=coordinate,
                grid_id=grid.cell_id(coordinate),
                altitude_m=altitude_m,
            ),
        )
    return samples


def _eci_to_ecef(vector_eci: np.ndarray, time_s: float) -> np.ndarray:
    theta = EARTH_ROTATION_RATE_RAD_S * time_s
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rotation = np.array(
        [
            [cos_t, sin_t, 0.0],
            [-sin_t, cos_t, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    return vector_eci @ rotation
