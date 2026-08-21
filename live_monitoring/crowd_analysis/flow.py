from typing import Dict, List


def calculate_flow_metrics(
    current_people: List[Dict],
    previous_people: Dict,
    zone,
    time_interval_minutes: float = 1.0,
):
    """
    Calculate crowd flow metrics for a zone.
    """

    if time_interval_minutes <= 0:
        time_interval_minutes = 1.0

    current_ids = {
        person["id"]
        for person in current_people
    }

    previous_ids = set(
        previous_people.keys()
    )

    entered_ids = current_ids - previous_ids
    exited_ids = previous_ids - current_ids

    entry_rate = (
        len(entered_ids)
        / time_interval_minutes
    )

    exit_rate = (
        len(exited_ids)
        / time_interval_minutes
    )

    net_flow = entry_rate - exit_rate

    # -----------------------------------------
    # MOVEMENT DIRECTIONS
    # -----------------------------------------

    directions = []

    for person in current_people:

        person_id = person["id"]

        if person_id not in previous_people:
            continue

        previous = previous_people[person_id]

        dx = (
            person["x"] -
            previous["x"]
        )

        dy = (
            person["y"] -
            previous["y"]
        )

        if abs(dx) < 1 and abs(dy) < 1:
            continue

        if abs(dx) >= abs(dy):
            direction = (
                "RIGHT"
                if dx > 0
                else "LEFT"
            )
        else:
            direction = (
                "DOWN"
                if dy > 0
                else "UP"
            )

        directions.append(direction)

    # -----------------------------------------
    # OPPOSING FLOW
    # -----------------------------------------

    horizontal_opposing = (
        "LEFT" in directions
        and "RIGHT" in directions
    )

    vertical_opposing = (
        "UP" in directions
        and "DOWN" in directions
    )

    opposing_flow = (
        horizontal_opposing
        or vertical_opposing
    )

    # -----------------------------------------
    # CONVERGING FLOW
    # -----------------------------------------

    center_x = (
        zone.x_min + zone.x_max
    ) / 2

    center_y = (
        zone.y_min + zone.y_max
    ) / 2

    toward_center = 0
    away_from_center = 0

    for person in current_people:

        person_id = person["id"]

        if person_id not in previous_people:
            continue

        previous = previous_people[
            person_id
        ]

        old_distance = (
            (
                previous["x"] - center_x
            ) ** 2
            +
            (
                previous["y"] - center_y
            ) ** 2
        ) ** 0.5

        new_distance = (
            (
                person["x"] - center_x
            ) ** 2
            +
            (
                person["y"] - center_y
            ) ** 2
        ) ** 0.5

        if new_distance < old_distance:
            toward_center += 1

        elif new_distance > old_distance:
            away_from_center += 1

    converging_flow = (
        toward_center >= 3
        and toward_center > away_from_center
    )

    # -----------------------------------------
    # BOTTLENECK
    # -----------------------------------------

    crowd_size = len(current_people)

    bottleneck = (
        crowd_size >= 20
        and net_flow > 0
        and entry_rate > exit_rate
    )

    # -----------------------------------------
    # FLOW INTENSITY
    # -----------------------------------------

    absolute_flow = (
        entry_rate + exit_rate
    )

    if absolute_flow >= 100:
        flow_intensity = "HIGH"

    elif absolute_flow >= 30:
        flow_intensity = "MEDIUM"

    else:
        flow_intensity = "LOW"

    return {
        "entry_rate": round(
            entry_rate,
            2,
        ),
        "exit_rate": round(
            exit_rate,
            2,
        ),
        "net_flow": round(
            net_flow,
            2,
        ),
        "flow_intensity": flow_intensity,
        "opposing_flow": opposing_flow,
        "converging_flow": converging_flow,
        "bottleneck": bottleneck,
        "entered_count": len(entered_ids),
        "exited_count": len(exited_ids),
    }