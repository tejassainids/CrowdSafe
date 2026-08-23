from collections import deque
from typing import Dict, List, Optional


class ZoneHistory:
    """
    Stores recent density and movement readings for every zone.
    """

    def __init__(self, max_length: int = 20):
        self.max_length = max_length
        self.history: Dict[str, deque] = {}

    def add_reading(
        self,
        zone_id: str,
        density: float,
        average_speed: float,
        timestamp=None,
    ):
        if zone_id not in self.history:
            self.history[zone_id] = deque(
                maxlen=self.max_length
            )

        self.history[zone_id].append(
            {
                "density": float(density),
                "average_speed": float(average_speed),
                "timestamp": timestamp,
            }
        )

    def get_history(self, zone_id: str) -> List[dict]:
        return list(
            self.history.get(zone_id, [])
        )

    def latest(self, zone_id: str) -> Optional[dict]:
        readings = self.get_history(zone_id)

        if not readings:
            return None

        return readings[-1]

    def previous(self, zone_id: str) -> Optional[dict]:
        readings = self.get_history(zone_id)

        if len(readings) < 2:
            return None

        return readings[-2]

    def density_trend(self, zone_id: str) -> float:
        readings = self.get_history(zone_id)

        if len(readings) < 2:
            return 0.0

        first = readings[0]["density"]
        last = readings[-1]["density"]

        if first == 0:
            return 100.0 if last > 0 else 0.0

        return round(
            ((last - first) / first) * 100,
            2,
        )

    def speed_trend(self, zone_id: str) -> float:
        readings = self.get_history(zone_id)

        if len(readings) < 2:
            return 0.0

        first = readings[0]["average_speed"]
        last = readings[-1]["average_speed"]

        if first == 0:
            return 0.0

        return round(
            ((last - first) / first) * 100,
            2,
        )


def calculate_percentage_change(
    previous: float,
    current: float,
) -> float:
    """
    Generic percentage change helper.
    """

    if previous == 0:
        if current > 0:
            return 100.0
        return 0.0

    return round(
        ((current - previous) / previous) * 100,
        2,
    )


def calculate_zone_density_change(
    previous_zones: Dict[str, float],
    current_zones: Dict[str, dict],
) -> Dict[str, float]:
    """
    Calculate percentage density change for every zone.

    current_zones may contain:
        {"density": value}

    or directly:
        value
    """

    changes = {}

    for zone_id, current_data in current_zones.items():

        previous_density = float(
            previous_zones.get(zone_id, 0.0)
        )

        if isinstance(current_data, dict):
            current_density = float(
                current_data.get("density", 0.0)
            )
        else:
            current_density = float(current_data)

        changes[zone_id] = calculate_percentage_change(
            previous_density,
            current_density,
        )

    return changes


def calculate_zone_speed_change(
    previous_speeds: Dict[str, float],
    current_movements: Dict[str, dict],
) -> Dict[str, float]:
    """
    Calculate percentage movement-speed change.
    """

    changes = {}

    for zone_id, movement in current_movements.items():

        previous_speed = float(
            previous_speeds.get(zone_id, 0.0)
        )

        current_speed = float(
            movement.get("average_speed", 0.0)
        )

        changes[zone_id] = calculate_percentage_change(
            previous_speed,
            current_speed,
        )

    return changes