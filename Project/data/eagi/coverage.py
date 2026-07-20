from __future__ import annotations

import math
from dataclasses import dataclass

from data.models.constants import RADIUS_EARTH
from data.models.constellations import Satellite

from .grid import GridId
from .trajectory import SubpointSample


@dataclass(frozen=True)
class GridCoverageSample:
    satellite_id: int
    time_s: int
    subpoint_grid_id: GridId
    covered_grid_ids: frozenset[GridId]


def sensor_earth_central_angle_deg(
    satellite: Satellite,
    altitude_m: float | None = None,
) -> float:
    altitude_m = max(
        0.0,
        satellite.orbit.semi_major_axis - RADIUS_EARTH
        if altitude_m is None
        else altitude_m,
    )
    half_fov_rad = satellite.sensor.half_field_of_view
    horizon_rad = math.acos(RADIUS_EARTH / (RADIUS_EARTH + altitude_m))
    return math.degrees(min(half_fov_rad, horizon_rad))


def off_nadir_earth_central_angle_deg(
    satellite: Satellite,
    max_off_nadir_deg: float,
    altitude_m: float | None = None,
) -> float:
    satellite_radius = (
        satellite.orbit.semi_major_axis
        if altitude_m is None
        else RADIUS_EARTH + max(0.0, altitude_m)
    )
    if satellite_radius <= RADIUS_EARTH:
        return 0.0
    horizon_off_nadir_rad = math.asin(RADIUS_EARTH / satellite_radius)
    off_nadir_rad = min(math.radians(max_off_nadir_deg), horizon_off_nadir_rad)
    ratio = (satellite_radius / RADIUS_EARTH) * math.sin(off_nadir_rad)
    return math.degrees(math.asin(min(1.0, ratio)) - off_nadir_rad)


def build_coverage_samples(
    satellite: Satellite,
    grid,
    track: list[SubpointSample],
    *,
    max_off_nadir_deg: float,
) -> list[GridCoverageSample]:
    samples: list[GridCoverageSample] = []
    for point in track:
        radius_deg = max(
            sensor_earth_central_angle_deg(satellite, point.altitude_m),
            off_nadir_earth_central_angle_deg(
                satellite,
                max_off_nadir_deg,
                point.altitude_m,
            ),
        )
        covered = frozenset(
            cell.id_ for cell in grid.cells_within_radius(point.coordinate, radius_deg)
        )
        samples.append(
            GridCoverageSample(
                satellite_id=satellite.id_,
                time_s=point.time_s,
                subpoint_grid_id=point.grid_id,
                covered_grid_ids=covered,
            ),
        )
    return samples
