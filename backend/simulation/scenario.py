"""
Default scenario for the MVP simulation.
40m x 30m venue, Gate A + Gate B converging on a narrow bottleneck,
draining to a single exit. Matches the demo scenario in the specs:
baseline spawn rate 0-60s, surge (exceeds bottleneck throughput) from 60s on.

Gate C (redirect target) and the alternate exit are NOT in this MVP scenario yet
— they're only needed once the Prevention Engine is being built. This file is the
single source of truth for venue layout; extend it here, not by hardcoding
elsewhere.
"""
from .models import Gate, Zone, Venue

NOMINAL_BOTTLENECK_CAPACITY = 3.0  # persons/s; documented 2 m gap throughput estimate


def build_default_scenario() -> Venue:
    gates = {
        "gate_a": Gate(
            id="gate_a",
            position=(5.0, 25.0),
            spawn_rate_schedule=[(0.0, 2.0), (60.0, 3.0)],  # 2/sec baseline -> 3/sec surge at t=60s
        ),
        "gate_b": Gate(
            id="gate_b",
            position=(35.0, 25.0),
            spawn_rate_schedule=[(0.0, 2.0), (60.0, 3.0)],
        ),
        "gate_c": Gate(
            id="gate_c",
            position=(35.0, 5.0),
            spawn_rate_schedule=[(0.0, 0.0)],  # dormant redirect waypoint in the baseline
        ),
    }

    zones = {
        "bottleneck": Zone(id="bottleneck", bounds=(18.0, 13.0, 22.0, 17.0), is_bottleneck=True),  # 4m x 4m = 16 m2
        "main_area": Zone(id="main_area", bounds=(2.0, 4.0, 38.0, 12.0)),
    }

    return Venue(
        bounds=(0.0, 0.0, 40.0, 30.0),
        gates=gates,
        zones=zones,
        bottleneck_waypoint=(20.0, 15.0),
        exit_point=(20.0, 3.0),
        alternate_exit_point=(37.0, 3.0),
    )
