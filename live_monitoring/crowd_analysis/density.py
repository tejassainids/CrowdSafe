from typing import Dict, List

from .zones import Zone


def count_people_by_zone(
    people: List[dict],
    zones: List[Zone],
) -> Dict[str, int]:

    counts = {
        zone.zone_id: 0
        for zone in zones
    }

    for person in people:

        zone_id = person.get("zone_id")

        if zone_id in counts:
            counts[zone_id] += 1

    return counts


def calculate_density(
    people_count: int,
    area_m2: float,
) -> float:

    if area_m2 <= 0:
        raise ValueError("Zone area must be greater than zero.")

    return round(people_count / area_m2, 2)


def calculate_zone_densities(
    people: List[dict],
    zones: List[Zone],
) -> Dict[str, dict]:

    results = {}

    counts = count_people_by_zone(people, zones)

    for zone in zones:

        count = counts[zone.zone_id]

        density = calculate_density(
            count,
            zone.area_m2,
        )

        results[zone.zone_id] = {
            "people": count,
            "density": density,
            "area_m2": zone.area_m2,
        }

    return results