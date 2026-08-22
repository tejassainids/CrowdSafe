import random


SCENARIO_COUNTS = {
    "normal": {
        "zone_a": 100,
        "zone_b": 120,
        "zone_c": 80,
    },

    "buildup": {
        "zone_a": 220,
        "zone_b": 300,
        "zone_c": 140,
    },

    "congestion": {
        "zone_a": 350,
        "zone_b": 500,
        "zone_c": 180,
    },

    "critical": {
        "zone_a": 500,
        "zone_b": 850,
        "zone_c": 200,
    },
}


# These zones match the live CCTV layout:
#
# ┌──────────┬──────────┬──────────┐
# │  Zone A  │  Zone B  │  Zone C  │
# │          │          │          │
# └──────────┴──────────┴──────────┘
#
# Coordinates use a 1000 x 1000 reference space.
#
# Small gaps are intentional. They keep generated people away from
# zone boundaries so the demo's synthetic previous-frame movement
# does not create artificial zone crossings.

ZONE_BOUNDARIES = {
    "zone_a": (0, 0, 330, 1000),
    "zone_b": (340, 0, 660, 1000),
    "zone_c": (670, 0, 1000, 1000),
}


def generate_people(
    zone_id,
    count,
    x_min,
    y_min,
    x_max,
    y_max,
    seed=42,
):
    random.seed(seed)

    people = []

    for person_id in range(count):
        people.append({
            "id": person_id,
            "x": round(
                random.uniform(
                    x_min,
                    x_max,
                ),
                2,
            ),
            "y": round(
                random.uniform(
                    y_min,
                    y_max,
                ),
                2,
            ),
            "zone_id": zone_id,
        })

    return people


def generate_scenario(
    scenario="normal",
):
    scenario = scenario.lower()

    if scenario not in SCENARIO_COUNTS:
        raise ValueError(
            "Unknown scenario. Choose: "
            "normal, buildup, congestion, critical"
        )

    counts = SCENARIO_COUNTS[scenario]

    people = []

    next_id = 1

    for zone_id, count in counts.items():

        x_min, y_min, x_max, y_max = (
            ZONE_BOUNDARIES[zone_id]
        )

        zone_people = generate_people(
            zone_id=zone_id,
            count=count,
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            seed=42 + next_id,
        )

        for person in zone_people:
            person["id"] = next_id
            next_id += 1

        people.extend(zone_people)

    return people


def scenario_summary(
    scenario: str,
) -> dict:

    scenario = scenario.lower()

    if scenario not in SCENARIO_COUNTS:
        raise ValueError(
            "Unknown scenario. Choose: "
            "normal, buildup, congestion, critical"
        )

    counts = SCENARIO_COUNTS[scenario]

    return {
        "scenario": scenario,
        "zone_counts": counts,
        "total_people": sum(
            counts.values()
        ),
    }