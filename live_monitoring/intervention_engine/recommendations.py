from typing import Dict, List


def recommend_interventions(
    risk_level: str,
    density: float,
    density_change: float,
    average_speed: float,
) -> List[Dict]:

    recommendations = []

    if risk_level == "LOW":

        recommendations.append({
            "action": "Continue normal monitoring",
            "priority": "LOW",
            "reason": "Crowd conditions are currently stable.",
        })

    elif risk_level == "MEDIUM":

        recommendations.extend([
            {
                "action": "Increase monitoring frequency",
                "priority": "MEDIUM",
                "reason": "Crowd conditions are becoming elevated.",
            },
            {
                "action": "Prepare crowd redirection",
                "priority": "MEDIUM",
                "reason": "Early intervention can prevent further accumulation.",
            },
        ])

    elif risk_level == "HIGH":

        recommendations.extend([
            {
                "action": "Redirect incoming crowd",
                "priority": "HIGH",
                "reason": "High crowd density detected.",
            },
            {
                "action": "Open an alternate exit if available",
                "priority": "HIGH",
                "reason": "Additional flow capacity may reduce congestion.",
            },
            {
                "action": "Deploy additional crowd-control personnel",
                "priority": "HIGH",
                "reason": "Direct crowd management is recommended.",
            },
        ])

    elif risk_level == "CRITICAL":

        recommendations.extend([
            {
                "action": "Restrict further crowd entry into the affected zone",
                "priority": "CRITICAL",
                "reason": "Critical crowd conditions detected.",
            },
            {
                "action": "Activate emergency crowd-routing procedure",
                "priority": "CRITICAL",
                "reason": "Immediate intervention is recommended.",
            },
            {
                "action": "Open designated emergency exits",
                "priority": "CRITICAL",
                "reason": "Increase available evacuation capacity.",
            },
            {
                "action": "Deploy emergency response personnel",
                "priority": "CRITICAL",
                "reason": "Immediate on-ground response may be required.",
            },
        ])

    if density_change >= 20:

        recommendations.append({
            "action": "Redirect incoming flow away from the affected zone",
            "priority": "HIGH",
            "reason": "Crowd density is increasing rapidly.",
        })

    if density >= 5.0 and average_speed < 0.5:

        recommendations.append({
            "action": "Investigate congestion near exits or narrow passages",
            "priority": "HIGH",
            "reason": "High density combined with low movement suggests congestion.",
        })

    return recommendations