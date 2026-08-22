from typing import Dict, Optional


DEFAULT_WEIGHTS = {
    "cctv": 0.60,
    "cellular": 0.25,
    "wifi_ble": 0.15,
}


def fuse_estimates(
    cctv: Optional[float],
    cellular: Optional[float],
    wifi_ble: Optional[float],
) -> Dict[str, float]:
    """
    Fuse crowd estimates from CCTV, cellular and Wi-Fi/BLE sources.

    All three inputs must represent an estimated number of people
    (or a calibrated people-equivalent estimate).

    Missing sources are ignored and the remaining weights are normalized.
    """

    estimates = {
        "cctv": cctv,
        "cellular": cellular,
        "wifi_ble": wifi_ble,
    }

    weighted_sum = 0.0
    total_weight = 0.0

    source_contributions = {}

    for source, value in estimates.items():

        if value is None:
            continue

        if value < 0:
            raise ValueError(f"{source} estimate cannot be negative.")

        weight = DEFAULT_WEIGHTS[source]

        weighted_sum += value * weight
        total_weight += weight

        source_contributions[source] = {
            "estimate": round(value, 2),
            "weight": weight,
        }

    if total_weight == 0:
        return {
            "fused_people": 0.0,
            "confidence": 0.0,
            "sources_used": 0,
        }

    fused_people = weighted_sum / total_weight

    # Prototype confidence:
    # confidence increases when more independent sources are available.
    confidence = min(total_weight, 1.0)

    return {
        "fused_people": round(fused_people, 2),
        "confidence": round(confidence, 2),
        "sources_used": len(source_contributions),
        "source_contributions": source_contributions,
    }


def fuse_zone_estimates(
    zone_estimates: Dict[str, Dict[str, Optional[float]]]
) -> Dict[str, Dict[str, float]]:
    """
    Fuse crowd estimates independently for every zone.

    Example input:

    {
        "zone_a": {
            "cctv": 100,
            "cellular": 120,
            "wifi_ble": 110
        }
    }
    """

    results = {}

    for zone_id, sources in zone_estimates.items():

        result = fuse_estimates(
            cctv=sources.get("cctv"),
            cellular=sources.get("cellular"),
            wifi_ble=sources.get("wifi_ble"),
        )

        results[zone_id] = result

    return results