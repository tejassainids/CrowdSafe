from typing import Dict


def density_risk(
    density: float,
) -> str:

    if density < 2.0:
        return "LOW"

    if density < 4.0:
        return "MEDIUM"

    if density < 6.0:
        return "HIGH"

    return "CRITICAL"


def movement_risk(
    average_speed: float,
    density: float,
) -> str:

    if density >= 4.0 and average_speed < 1.0:
        return "HIGH"

    if density >= 3.0 and average_speed < 2.0:
        return "MEDIUM"

    return "LOW"


def calculate_zone_risk(
    density: float,
    average_speed: float,
    density_change: float = 0.0,
    speed_change: float = 0.0,
    opposing_flow: bool = False,
    converging_flow: bool = False,
    bottleneck: bool = False,
    entry_rate: float = 0.0,
    exit_rate: float = 0.0,
    exit_capacity: float = 100.0,
    gate_open: bool = True,
    restricted_zone: bool = False,
    emergency_route_available: bool = True,
) -> Dict:

    score = 0
    reasons = []

    # -----------------------------------------
    # DENSITY
    # -----------------------------------------

    density_level = density_risk(
        density
    )

    density_scores = {
        "LOW": 0,
        "MEDIUM": 1,
        "HIGH": 2,
        "CRITICAL": 4,
    }

    score += density_scores[
        density_level
    ]

    if density >= 4.0:
        reasons.append(
            "High crowd density"
        )

    if density >= 6.0:
        reasons.append(
            "Critical crowd density"
        )

    # -----------------------------------------
    # MOVEMENT
    # -----------------------------------------

    movement_level = movement_risk(
        average_speed,
        density,
    )

    if movement_level == "MEDIUM":
        score += 1

    elif movement_level == "HIGH":
        score += 2

        reasons.append(
            "Low movement with high density"
        )

    # -----------------------------------------
    # DENSITY TREND
    # -----------------------------------------

    if density_change >= 50:
        score += 2

        reasons.append(
            "Rapid crowd accumulation"
        )

    elif density_change >= 20:
        score += 1

        reasons.append(
            "Increasing crowd density"
        )

    # -----------------------------------------
    # SPEED TREND
    # -----------------------------------------

    if speed_change <= -30:

        score += 2

        reasons.append(
            "Movement speed decreasing rapidly"
        )

    elif speed_change <= -10:

        score += 1

        reasons.append(
            "Movement speed decreasing"
        )

    # -----------------------------------------
    # OPPOSING FLOW
    # -----------------------------------------

    if opposing_flow:

        score += 2

        reasons.append(
            "Opposing pedestrian flows detected"
        )

    # -----------------------------------------
    # CONVERGING FLOW
    # -----------------------------------------

    if converging_flow:

        score += 2

        reasons.append(
            "Multiple pedestrian flows converging"
        )

    # -----------------------------------------
    # BOTTLENECK
    # -----------------------------------------

    if bottleneck:

        score += 2

        reasons.append(
            "Bottleneck detected"
        )

    # -----------------------------------------
    # NET FLOW
    # -----------------------------------------

    net_flow = (
        entry_rate - exit_rate
    )

    if net_flow > 50:

        score += 2

        reasons.append(
            "Entry rate significantly exceeds exit rate"
        )

    elif net_flow > 20:

        score += 1

        reasons.append(
            "Crowd inflow exceeds outflow"
        )

    # -----------------------------------------
    # EXIT CAPACITY
    # -----------------------------------------

    if exit_capacity < 30:

        score += 2

        reasons.append(
            "Low exit capacity"
        )

    elif exit_capacity < 50:

        score += 1

        reasons.append(
            "Reduced exit capacity"
        )

    # -----------------------------------------
    # GATE
    # -----------------------------------------

    if not gate_open:

        score += 2

        reasons.append(
            "Gate is closed or restricted"
        )

    # -----------------------------------------
    # RESTRICTED ZONE
    # -----------------------------------------

    if restricted_zone:

        score += 1

        reasons.append(
            "Restricted zone detected"
        )

    # -----------------------------------------
    # EMERGENCY ROUTE
    # -----------------------------------------

    if not emergency_route_available:

        score += 3

        reasons.append(
            "Emergency route unavailable"
        )

    # -----------------------------------------
    # FINAL LEVEL
    # -----------------------------------------

    if score >= 10:

        final_risk = "CRITICAL"

    elif score >= 6:

        final_risk = "HIGH"

    elif score >= 3:

        final_risk = "MEDIUM"

    else:

        final_risk = "LOW"

    return {
        "risk": final_risk,
        "score": score,
        "reasons": reasons,
    }


def calculate_overall_risk(
    zone_risks: Dict[str, Dict],
) -> str:

    priority = {
        "LOW": 0,
        "MEDIUM": 1,
        "HIGH": 2,
        "CRITICAL": 3,
    }

    if not zone_risks:
        return "LOW"

    highest = max(
        zone_risks.values(),
        key=lambda item:
        priority[item["risk"]],
    )

    return highest["risk"]