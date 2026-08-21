from dataclasses import dataclass
from typing import Dict, Optional, Tuple


Point = Tuple[float, float]


@dataclass
class Zone:
    zone_id: str
    name: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    area_m2: float

    def contains(self, point: Point) -> bool:
        x, y = point

        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
        )


class ZoneManager:

    def __init__(self, zones: list[Zone]):
        self.zones = zones

    def get_zone(self, point: Point) -> Optional[Zone]:

        for zone in self.zones:

            if zone.contains(point):
                return zone

        return None

    def get_zone_id(self, point: Point) -> Optional[str]:

        zone = self.get_zone(point)

        if zone is None:
            return None

        return zone.zone_id

    def get_zone_map(self) -> Dict[str, Zone]:

        return {
            zone.zone_id: zone
            for zone in self.zones
        }