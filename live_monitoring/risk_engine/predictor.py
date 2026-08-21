"""
Predictive Risk Engine

Estimates how quickly a zone may reach critical crowd conditions
based on current density and recent trends.
"""


CRITICAL_DENSITY = 6.0


def generate_prediction(
    density: float,
    density_change: float,
    average_speed: float,
    speed_change: float,
):
    """
    Generate a predictive warning for a crowd zone.

    Parameters
    ----------
    density : float
        Current crowd density.

    density_change : float
        Percentage change in density.

    average_speed : float
        Current average movement speed.

    speed_change : float
        Percentage change in movement speed.
    """

    # Already critical
    if density >= CRITICAL_DENSITY:
        return {
            "prediction": "CRITICAL CONDITIONS REACHED",
            "time_to_critical_minutes": 0,
            "trend": "CRITICAL",
            "warning_level": "CRITICAL",
        }

    # No increasing trend
    if density_change <= 0:
        return {
            "prediction": (
                "Crowd conditions are currently stable. "
                "No immediate critical trend detected."
            ),
            "time_to_critical_minutes": None,
            "trend": "STABLE",
            "warning_level": "LOW",
        }

    # Determine trend severity
    if density_change >= 50:
        trend = "RAPIDLY_INCREASING"
    elif density_change >= 20:
        trend = "INCREASING"
    else:
        trend = "SLOWLY_INCREASING"

    # Movement deterioration
    movement_slowing = speed_change < -10

    # Estimate time to critical.
    #
    # This is a prototype projection, not a guaranteed prediction.
    remaining_density = CRITICAL_DENSITY - density

    # Approximate density increase per minute.
    estimated_increase_per_minute = (
        density * (density_change / 100)
    )

    if estimated_increase_per_minute <= 0:
        minutes = None
    else:
        minutes = round(
            remaining_density / estimated_increase_per_minute
        )

        # Keep the demo readable.
        minutes = max(1, minutes)

    # Build explanation
    reasons = []

    if density_change >= 20:
        reasons.append("rapid density growth")
    elif density_change > 0:
        reasons.append("increasing density")

    if movement_slowing:
        reasons.append("slowing movement")

    if average_speed < 1.0:
        reasons.append("very low movement speed")

    if minutes is None:
        prediction = (
            "The zone is showing an increasing crowd trend, "
            "but insufficient data is available to estimate "
            "time to critical conditions."
        )
    else:
        reason_text = ", ".join(reasons)

        prediction = (
            f"Zone is predicted to reach critical crowd "
            f"conditions in approximately {minutes} minutes "
            f"if the current trend continues"
        )

        if reason_text:
            prediction += f" due to {reason_text}"

        prediction += "."

    # Warning level
    if minutes is not None and minutes <= 2:
        warning_level = "HIGH"
    elif minutes is not None and minutes <= 5:
        warning_level = "MEDIUM"
    elif trend == "RAPIDLY_INCREASING":
        warning_level = "MEDIUM"
    else:
        warning_level = "LOW"

    return {
        "prediction": prediction,
        "time_to_critical_minutes": minutes,
        "trend": trend,
        "warning_level": warning_level,
    }