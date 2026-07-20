from __future__ import annotations

import math

from data.models import Coordinate

from .grid import GridCell, GridId


class SimpleGridSystem:
    name = "simple"

    def __init__(self, resolution_deg: float) -> None:
        if resolution_deg <= 0.0:
            raise ValueError("resolution_deg must be positive")
        self.resolution_deg = resolution_deg
        self.level = int(round(1.0 / resolution_deg)) if resolution_deg <= 1.0 else 0

    def cell_id(self, coordinate: Coordinate) -> GridId:
        cell = self.cell(coordinate)
        return cell.id_

    def cell(self, coordinate: Coordinate) -> GridCell:
        lat = max(-90.0, min(90.0, coordinate.x))
        lon = ((coordinate.y + 180.0) % 360.0) - 180.0
        lat_index = min(
            self._lat_count() - 1,
            max(0, math.floor((lat + 90.0) / self.resolution_deg)),
        )
        lon_index = min(
            self._lon_count() - 1,
            max(0, math.floor((lon + 180.0) / self.resolution_deg)),
        )
        return self.cell_from_indices(lat_index, lon_index)

    def cell_from_indices(self, lat_index: int, lon_index: int) -> GridCell:
        lat_count = self._lat_count()
        lon_count = self._lon_count()
        bounded_lat_index = min(lat_count - 1, max(0, lat_index))
        wrapped_lon_index = lon_index % lon_count
        lat_min = -90.0 + bounded_lat_index * self.resolution_deg
        lon_min = -180.0 + wrapped_lon_index * self.resolution_deg
        return GridCell(
            id_=f"simple:{self.resolution_deg:g}:{bounded_lat_index}:{wrapped_lon_index}",
            level=self.level,
            lat_index=bounded_lat_index,
            lon_index=wrapped_lon_index,
            lat_min=lat_min,
            lat_max=min(90.0, lat_min + self.resolution_deg),
            lon_min=lon_min,
            lon_max=min(180.0, lon_min + self.resolution_deg),
        )

    def cells_within_radius(
        self,
        center: Coordinate,
        radius_deg: float,
    ) -> set[GridCell]:
        center_cell = self.cell(center)
        lat_steps = max(0, math.ceil(radius_deg / self.resolution_deg))
        cos_lat = max(0.1, math.cos(math.radians(center.x)))
        lon_steps = max(0, math.ceil(radius_deg / (self.resolution_deg * cos_lat)))
        cells: set[GridCell] = set()
        for lat_index in range(
            center_cell.lat_index - lat_steps,
            center_cell.lat_index + lat_steps + 1,
        ):
            if lat_index < 0 or lat_index >= self._lat_count():
                continue
            for lon_index in range(
                center_cell.lon_index - lon_steps,
                center_cell.lon_index + lon_steps + 1,
            ):
                cell = self.cell_from_indices(lat_index, lon_index)
                if self._cell_center_distance_deg(center, cell) <= (
                    radius_deg + self.resolution_deg
                ):
                    cells.add(cell)
        return cells

    def neighbor_cell_ids(self, grid_id: GridId, radius: int) -> set[GridId]:
        if radius <= 0:
            return {grid_id}
        lat_index, lon_index = self._indices_from_cell_id(grid_id)
        ids: set[GridId] = set()
        for neighbor_lat in range(lat_index - radius, lat_index + radius + 1):
            if neighbor_lat < 0 or neighbor_lat >= self._lat_count():
                continue
            for neighbor_lon in range(lon_index - radius, lon_index + radius + 1):
                ids.add(self.cell_from_indices(neighbor_lat, neighbor_lon).id_)
        return ids

    def _indices_from_cell_id(self, grid_id: GridId) -> tuple[int, int]:
        prefix, resolution, lat_index, lon_index = grid_id.split(":")
        if prefix != self.name or float(resolution) != self.resolution_deg:
            raise ValueError(f"cell id does not belong to this grid: {grid_id}")
        return int(lat_index), int(lon_index)

    def _lat_count(self) -> int:
        return int(math.ceil(180.0 / self.resolution_deg))

    def _lon_count(self) -> int:
        return int(math.ceil(360.0 / self.resolution_deg))

    @staticmethod
    def _cell_center_distance_deg(center: Coordinate, cell: GridCell) -> float:
        lat = (cell.lat_min + cell.lat_max) / 2.0
        lon = (cell.lon_min + cell.lon_max) / 2.0
        return _great_circle_distance_deg(center.x, center.y, lat, lon)


def _great_circle_distance_deg(
    lat_a: float,
    lon_a: float,
    lat_b: float,
    lon_b: float,
) -> float:
    lat_a_rad = math.radians(lat_a)
    lat_b_rad = math.radians(lat_b)
    delta_lat = lat_b_rad - lat_a_rad
    delta_lon = math.radians(lon_b - lon_a)
    hav = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat_a_rad)
        * math.cos(lat_b_rad)
        * math.sin(delta_lon / 2.0) ** 2
    )
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(hav))))
