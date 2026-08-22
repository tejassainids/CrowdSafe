from typing import Dict, List


def calculate_flow_metrics(
    current_people: List[Dict],
    previous_people: Dict[int, dict],
    zone,
    time_interval_minutes: float = 1.0,
):
    """
    Calculate crowd-flow metrics for one zone.

    Important behavior:
    - Only compares people who belonged to this zone in the previous frame.
    - New people are counted as entries only when appropriate.
    - Missing people are counted as exits only when their previous position
      belongs to this zone.
    - A single new person does not create a bottleneck.
    - Bottlenecks require meaningful crowd accumulation and sustained inflow.
    """

    if time_interval_minutes <= 0:
        time_interval_minutes = 1.0

    # ---------------------------------------------------------
    # CURRENT / PREVIOUS IDS
    # ---------------------------------------------------------

    current_ids = {
        int(person["id"])
        for person in current_people
    }

    previous_ids = {
        int(person_id)
        for person_id in previous_people
    }

    # ---------------------------------------------------------
    # ENTRY / EXIT
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # MOVEMENT DIRECTIONS
    # ---------------------------------------------------------

    directions = []

    for person in current_people:

        person_id = int(
            person["id"]
        )

        if person_id not in previous_people:
            continue

        previous = previous_people[
            person_id
        ]

        dx = (
            float(person["x"])
            - float(previous["x"])
        )

        dy = (
            float(person["y"])
            - float(previous["y"])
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

    # ---------------------------------------------------------
    # OPPOSING FLOW
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # CONVERGING FLOW
    # ---------------------------------------------------------

    center_x = (
        float(zone.x_min)
        + float(zone.x_max)
    ) / 2.0

    center_y = (
        float(zone.y_min)
        + float(zone.y_max)
    ) / 2.0

    toward_center = 0
    away_from_center = 0

    for person in current_people:

        person_id = int(
            person["id"]
        )

        if person_id not in previous_people:
            continue

        previous = previous_people[
            person_id
        ]

        old_distance = (
            (
                float(previous["x"])
                - center_x
            ) ** 2
            +
            (
                float(previous["y"])
                - center_y
            ) ** 2
        ) ** 0.5

        new_distance = (
            (
                float(person["x"])
                - center_x
            ) ** 2
            +
            (
                float(person["y"])
                - center_y
            ) ** 2
        ) ** 0.5

        if new_distance < old_distance:
            toward_center += 1

        elif new_distance > old_distance:
            away_from_center += 1

    # Require enough people moving toward the center.
    converging_flow = (
        toward_center >= 5
        and toward_center > away_from_center
        and toward_center >= 0.60
        * max(
            toward_center + away_from_center,
            1,
        )
    )

    # ---------------------------------------------------------
    # BOTTLENECK
    # ---------------------------------------------------------

    crowd_size = len(
        current_people
    )

    # A bottleneck should indicate sustained accumulation,
    # not simply "there are many people".
    minimum_crowd_size = 25
    minimum_entry_rate = 5.0
    minimum_net_flow = 5.0

    bottleneck = (
        crowd_size >= minimum_crowd_size
        and entry_rate >= minimum_entry_rate
        and net_flow >= minimum_net_flow
        and entry_rate > exit_rate
        and (
            converging_flow
            or opposing_flow
        )
    )

    # ---------------------------------------------------------
    # FLOW INTENSITY
    # ---------------------------------------------------------

    absolute_flow = (
        entry_rate
        + exit_rate
    )

    if absolute_flow >= 100:
        flow_intensity = "HIGH"

    elif absolute_flow >= 30:
        flow_intensity = "MEDIUM"

    else:
        flow_intensity = "LOW"

    # ---------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------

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

        "entered_count": len(
            entered_ids
        ),

        "exited_count": len(
            exited_ids
        ),

        "toward_center_count": toward_center,

        "away_from_center_count": away_from_center,
    }