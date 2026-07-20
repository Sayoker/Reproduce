from __future__ import annotations

import math

import h3

from data.models import Coordinate
from data.models.constants import RADIUS_EARTH

from .grid import GridCell, GridId


class H3GridSystem:
    name = "h3"

    def __init__(self, resolution: int, coverage_ring_extra: int = 1) -> None:
        if resolution < 0:
            raise ValueError("h3 resolution must be non-negative")
        if coverage_ring_extra < 0:
            raise ValueError("coverage_ring_extra must be non-negative")
        self.resolution = resolution
        self.coverage_ring_extra = coverage_ring_extra

    def cell_id(self, coordinate: Coordinate) -> GridId:
        return h3.latlng_to_cell(coordinate.x, coordinate.y, self.resolution)

    def cell(self, coordinate: Coordinate) -> GridCell:
        return self.cell_from_id(self.cell_id(coordinate))

    def cell_from_id(self, grid_id: GridId) -> GridCell:
        return GridCell(
            id_=grid_id,
            level=self.resolution,
            lat_index=0,
            lon_index=0,
            lat_min=0.0,
            lat_max=0.0,
            lon_min=0.0,
            lon_max=0.0,
        )

    def cells_within_radius(
        self,
        center: Coordinate,
        radius_deg: float,
    ) -> set[GridCell]:
        center_id = self.cell_id(center)
        radius_km = math.radians(max(0.0, radius_deg)) * RADIUS_EARTH / 1000.0
        edge_km = h3.average_hexagon_edge_length(self.resolution, unit="km")
        ring_radius = max(
            0,
            math.ceil(radius_km / edge_km) + self.coverage_ring_extra,
        )
        return {
            self.cell_from_id(grid_id)
            for grid_id in h3.grid_disk(center_id, ring_radius)
        }

    def neighbor_cell_ids(self, grid_id: GridId, radius: int) -> set[GridId]:
        if radius <= 0:
            return {grid_id}
        return set(h3.grid_disk(grid_id, radius))
