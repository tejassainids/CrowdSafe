{
    "id": 1,
    "x": 100,
    "y": 200,
}

import math
from typing import Dict, List


def calculate_distance(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
) -> float:

    return math.sqrt(
        (point_b[0] - point_a[0]) ** 2
        + (point_b[1] - point_a[1]) ** 2
    )


def calculate_average_speed(
    current_people: List[dict],
    previous_people: Dict[int, dict],
    time_interval: float = 1.0,
) -> float:

    if time_interval <= 0:
        raise ValueError("Time interval must be greater than zero.")

    speeds = []

    for person in current_people:

        person_id = person["id"]

        if person_id not in previous_people:
            continue

        previous = previous_people[person_id]

        current_point = (
            person["x"],
            person["y"],
        )

        previous_point = (
            previous["x"],
            previous["y"],
        )

        distance = calculate_distance(
            previous_point,
            current_point,
        )

        speed = distance / time_interval

        speeds.append(speed)

    if not speeds:
        return 0.0

    return round(sum(speeds) / len(speeds), 2)


def calculate_zone_movement(
    current_people: List[dict],
    previous_people: Dict[int, dict],
    time_interval: float = 1.0,
) -> Dict[str, dict]:

    zone_data = {}

    for person in current_people:

        person_id = person["id"]
        zone_id = person.get("zone_id")

        if zone_id is None:
            continue

        if person_id not in previous_people:
            continue

        previous = previous_people[person_id]

        distance = calculate_distance(
            (previous["x"], previous["y"]),
            (person["x"], person["y"]),
        )

        speed = distance / time_interval

        if zone_id not in zone_data:
            zone_data[zone_id] = {
                "speeds": [],
                "people_moving": 0,
            }

        zone_data[zone_id]["speeds"].append(speed)

        if speed > 0:
            zone_data[zone_id]["people_moving"] += 1

    results = {}

    for zone_id, data in zone_data.items():

        speeds = data["speeds"]

        results[zone_id] = {
            "average_speed": round(
                sum(speeds) / len(speeds),
                2,
            ),
            "people_moving": data["people_moving"],
        }

    return results