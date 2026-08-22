"""Simulated Wi-Fi/BLE crowd-estimate source for CrowdSafe.

The real system would receive crowd estimates from Wi-Fi/BLE sensing.
For the prototype, this module simulates that source around a reference
crowd count with small measurement variation.

It does not perform fusion, risk calculation, or prediction.
"""

from __future__ import annotations

import random
import time
from typing import Dict


def generate_wifi_ble_estimates(
    reference_counts: Dict[str, int | float],
    *,
    variation: float = 0.10,
    seed: int | None = None,
) -> Dict[str, float]:
    """Generate plausible Wi-Fi/BLE estimates around a reference count.

    ``variation=0.10`` means the simulated estimate may vary by up to
    ±10% from the reference count.
    """
    if variation < 0:
        raise ValueError("variation cannot be negative.")

    rng = random.Random(seed)
    estimates: Dict[str, float] = {}

    for zone_id, reference in reference_counts.items():

        if reference < 0:
            raise ValueError(
                f"Reference count for {zone_id} cannot be negative."
            )

        factor = 1.0 + rng.uniform(-variation, variation)

        estimate = max(
            0.0,
            float(reference) * factor,
        )

        estimates[zone_id] = round(
            estimate,
            2,
        )

    return estimates


def wifi_ble_snapshot(
    reference_counts: Dict[str, int | float],
    *,
    variation: float = 0.10,
    seed: int | None = None,
) -> dict:
    """Return the standardized Wi-Fi/BLE source payload."""
    return {
        "source": "wifi_ble",
        "timestamp": time.time(),
        "zones": generate_wifi_ble_estimates(
            reference_counts,
            variation=variation,
            seed=seed,
        ),
    }
