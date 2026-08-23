"""Simulated cellular crowd-estimate source for CrowdSafe.

The real system would receive crowd estimates from a cellular/network
provider. For the prototype, this module simulates that source around
a reference crowd count with small measurement variation.

It does not perform fusion, risk calculation, or prediction.
"""

from __future__ import annotations

import random
import time
from typing import Dict


def generate_cellular_estimates(
    reference_counts: Dict[str, int | float],
    *,
    variation: float = 0.08,
    seed: int | None = None,
) -> Dict[str, float]:
    """Generate plausible cellular estimates around a reference count.

    ``variation=0.08`` means the simulated cellular estimate may vary
    by up to ±8% from the reference count.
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

        # Simulate normal measurement disagreement.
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


def cellular_snapshot(
    reference_counts: Dict[str, int | float],
    *,
    variation: float = 0.08,
    seed: int | None = None,
) -> dict:
    """Return the standardized cellular source payload."""
    return {
        "source": "cellular",
        "timestamp": time.time(),
        "zones": generate_cellular_estimates(
            reference_counts,
            variation=variation,
            seed=seed,
        ),
    }
