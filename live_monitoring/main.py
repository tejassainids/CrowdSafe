import argparse
import json

from live_monitoring.data_fusion.fusion import fuse_zone_estimates

from live_monitoring.data_sources.cellular import (
    generate_cellular_estimates,
)

from live_monitoring.data_sources.wifi_ble import (
    generate_wifi_ble_estimates,
)

from live_monitoring.crowd_analysis.analyzer import CrowdAnalyzer
from live_monitoring.crowd_analysis.zones import Zone

from live_monitoring.crowd_analysis.temporal import (
    calculate_zone_density_change,
    calculate_zone_speed_change,
)

from live_monitoring.risk_engine.risk import (
    calculate_overall_risk,
    calculate_zone_risk,
)

from live_monitoring.risk_engine.predictor import generate_prediction

from live_monitoring.intervention_engine.recommendations import (
    recommend_interventions,
)

from live_monitoring.demo.scenario_generator import (
    generate_scenario,
    scenario_summary,
)


# ============================================================
# ZONES
# ============================================================

def create_zones(
    frame_width: int = 1000,
    frame_height: int = 1000,
):
    """
    Create the same three vertical zones used by the CCTV system.

    ┌──────────────┬──────────────┬──────────────┐
    │    Zone A    │    Zone B    │    Zone C    │
    │              │              │              │
    └──────────────┴──────────────┴──────────────┘
    """

    third = frame_width / 3.0

    return [
        Zone(
            zone_id="zone_a",
            name="Zone A",
            x_min=0,
            y_min=0,
            x_max=third,
            y_max=frame_height,
            area_m2=150,
        ),
        Zone(
            zone_id="zone_b",
            name="Zone B",
            x_min=third,
            y_min=0,
            x_max=2 * third,
            y_max=frame_height,
            area_m2=150,
        ),
        Zone(
            zone_id="zone_c",
            name="Zone C",
            x_min=2 * third,
            y_min=0,
            x_max=frame_width,
            y_max=frame_height,
            area_m2=150,
        ),
    ]


# ============================================================
# SCENARIO / TEMPORAL HELPERS
# ============================================================

def create_previous_people(
    people,
    scenario=None,
):
    """
    Create a synthetic previous frame for scenario mode.

    X is kept unchanged so people do not accidentally cross a
    vertical zone boundary between synthetic frames.

    Y is moved slightly backward to provide movement information.
    """

    previous_people = {}

    for person in people:
        previous_people[person["id"]] = {
            "id": person["id"],
            "x": person["x"],
            "y": person["y"] - 5,
        }

    return previous_people


def create_previous_baseline(
    scenario,
):
    """
    Create scenario-consistent previous density values.

    These values correspond to the same zone areas used by
    create_zones(). They prevent arbitrary density changes from
    distorting the scenario demo.
    """

    baselines = {
        # Approximately the same state → stable.
        "normal": {
            "zone_a": 0.67,
            "zone_b": 0.80,
            "zone_c": 0.53,
        },

        # Previous crowd was smaller → buildup.
        "buildup": {
            "zone_a": 1.20,
            "zone_b": 1.70,
            "zone_c": 0.70,
        },

        # Previous crowd was smaller → congestion increasing.
        "congestion": {
            "zone_a": 2.00,
            "zone_b": 2.70,
            "zone_c": 1.00,
        },

        # Strong increase toward critical conditions.
        "critical": {
            "zone_a": 2.30,
            "zone_b": 4.00,
            "zone_c": 1.00,
        },
    }

    return baselines.get(
        scenario,
        baselines["normal"],
    )


def create_previous_speeds(
    scenario,
):
    """
    Scenario-specific previous speeds.

    Lower current speed relative to previous speed can represent
    crowd movement slowing as congestion develops.
    """

    speeds = {
        "normal": {
            "zone_a": 5.0,
            "zone_b": 5.0,
            "zone_c": 5.0,
        },

        "buildup": {
            "zone_a": 6.0,
            "zone_b": 6.0,
            "zone_c": 6.0,
        },

        "congestion": {
            "zone_a": 4.5,
            "zone_b": 4.5,
            "zone_c": 4.5,
        },

        "critical": {
            "zone_a": 3.5,
            "zone_b": 3.5,
            "zone_c": 3.5,
        },
    }

    return speeds.get(
        scenario,
        speeds["normal"],
    )


# ============================================================
# SOURCE FUSION
# ============================================================

def extract_cctv_zone_counts(
    crowd_data,
):
    """
    Extract CCTV counts from the existing CrowdAnalyzer schema.

    crowd_data["zones"][zone_id] looks like:

    {
        "people": ...,
        "density": ...,
        "area_m2": ...
    }
    """

    return {
        zone_id: int(data["people"])
        for zone_id, data
        in crowd_data["zones"].items()
    }


def create_external_estimates(
    cctv_counts,
):
    """
    Generate separate Cellular and Wi-Fi/BLE estimates around
    the current CCTV measurements.

    These are simulations for the prototype.

    CCTV       = 60%
    Cellular   = 25%
    Wi-Fi/BLE  = 15%

    The actual weighting is handled by fusion.py.
    """

    cellular = generate_cellular_estimates(
        cctv_counts,
        variation=0.08,
    )

    wifi_ble = generate_wifi_ble_estimates(
        cctv_counts,
        variation=0.10,
    )

    return {
        zone_id: {
            "cctv": float(cctv_counts[zone_id]),
            "cellular": float(cellular[zone_id]),
            "wifi_ble": float(wifi_ble[zone_id]),
        }
        for zone_id in cctv_counts
    }


# ============================================================
# RISK / PREDICTION / INTERVENTION
# ============================================================

def calculate_risk_outputs(
    crowd_data,
    density_changes,
    speed_changes,
    fused_data,
):
    """
    Calculate zone-level risk, prediction and intervention inputs.
    """

    zone_risks = {}

    for zone_id, data in crowd_data["zones"].items():

        density = data["density"]

        movement = crowd_data[
            "zone_movement"
        ].get(
            zone_id,
            {},
        )

        flow = crowd_data[
            "zone_flow"
        ].get(
            zone_id,
            {},
        )

        average_speed = movement.get(
            "average_speed",
            0.0,
        )

        density_change = density_changes.get(
            zone_id,
            0.0,
        )

        speed_change = speed_changes.get(
            zone_id,
            0.0,
        )

        # -------------------------------------
        # FLOW FACTORS
        # -------------------------------------

        opposing_flow = flow.get(
            "opposing_flow",
            False,
        )

        converging_flow = flow.get(
            "converging_flow",
            False,
        )

        bottleneck = flow.get(
            "bottleneck",
            False,
        )

        entry_rate = flow.get(
            "entry_rate",
            0.0,
        )

        exit_rate = flow.get(
            "exit_rate",
            0.0,
        )

        # -------------------------------------
        # ENVIRONMENT
        # -------------------------------------

        exit_capacity = 100.0
        gate_open = True
        restricted_zone = False
        emergency_route_available = True

        # -------------------------------------
        # RISK
        # -------------------------------------

        risk = calculate_zone_risk(
            density=density,
            average_speed=average_speed,
            density_change=density_change,
            speed_change=speed_change,
            opposing_flow=opposing_flow,
            converging_flow=converging_flow,
            bottleneck=bottleneck,
            entry_rate=entry_rate,
            exit_rate=exit_rate,
            exit_capacity=exit_capacity,
            gate_open=gate_open,
            restricted_zone=restricted_zone,
            emergency_route_available=(
                emergency_route_available
            ),
        )

        # -------------------------------------
        # PREDICTION
        # -------------------------------------

        prediction = generate_prediction(
            density=density,
            density_change=density_change,
            average_speed=average_speed,
            speed_change=speed_change,
        )

        # -------------------------------------
        # PREVENTION INPUT
        # -------------------------------------

        prevention_input = {
            "zone_id": zone_id,
            "risk": risk["risk"],
            "risk_score": risk["score"],
            "density": density,
            "density_change": density_change,
            "average_speed": average_speed,
            "speed_change": speed_change,
            "flow": flow,
            "prediction": prediction,
            "environment": {
                "exit_capacity": exit_capacity,
                "gate_open": gate_open,
                "restricted_zone": restricted_zone,
                "emergency_route_available": (
                    emergency_route_available
                ),
            },
        }

        zone_risks[zone_id] = {
            **risk,

            "cctv_people": int(
                data["people"]
            ),

            "density": density,
            "density_change": density_change,

            "average_speed": average_speed,
            "speed_change": speed_change,

            "prediction": prediction[
                "prediction"
            ],

            "time_to_critical_minutes": (
                prediction[
                    "time_to_critical_minutes"
                ]
            ),

            "trend": prediction[
                "trend"
            ],

            "warning_level": prediction[
                "warning_level"
            ],

            "fused_people": fused_data[
                zone_id
            ][
                "fused_people"
            ],

            "fusion_confidence": fused_data[
                zone_id
            ][
                "confidence"
            ],

            "flow": flow,

            "prevention_input": prevention_input,

            "risk_inputs": {
                "opposing_flow": opposing_flow,
                "converging_flow": converging_flow,
                "bottleneck": bottleneck,
                "entry_rate": entry_rate,
                "exit_rate": exit_rate,
                "exit_capacity": exit_capacity,
                "gate_open": gate_open,
                "restricted_zone": restricted_zone,
                "emergency_route_available": (
                    emergency_route_available
                ),
            },
        }

    return zone_risks


def create_interventions(
    zone_risks,
):
    """
    Generate intervention recommendations for each zone.
    """

    all_interventions = []

    for zone_id, risk_data in zone_risks.items():

        interventions = recommend_interventions(
            risk_level=risk_data["risk"],
            density=risk_data["density"],
            density_change=risk_data["density_change"],
            average_speed=risk_data["average_speed"],
        )

        for intervention in interventions:

            all_interventions.append({
                "zone": zone_id,
                **intervention,
            })

    return all_interventions


# ============================================================
# SCENARIO MODE
# ============================================================

def run_live_monitoring(
    scenario,
):
    """
    Run the existing scenario/demo monitoring pipeline.

    Scenario people act as the CCTV-derived people data.
    Cellular and Wi-Fi/BLE provide independent simulated estimates.
    """

    scenario = scenario.lower()

    zones = create_zones()

    people = generate_scenario(
        scenario
    )

    previous_people = create_previous_people(
        people,
        scenario,
    )

    previous_zones = create_previous_baseline(
        scenario
    )

    previous_speeds = create_previous_speeds(
        scenario
    )

    # -----------------------------------------
    # CROWD ANALYSIS
    # -----------------------------------------

    analyzer = CrowdAnalyzer(
        zones
    )

    crowd_data = analyzer.analyze(
        people=people,
        previous_people=previous_people,
        time_interval=1.0,
    )

    # -----------------------------------------
    # TEMPORAL ANALYSIS
    # -----------------------------------------

    density_changes = calculate_zone_density_change(
        previous_zones,
        crowd_data["zones"],
    )

    speed_changes = calculate_zone_speed_change(
        previous_speeds,
        crowd_data["zone_movement"],
    )

    # -----------------------------------------
    # SOURCE COUNTS
    # -----------------------------------------

    cctv_counts = extract_cctv_zone_counts(
        crowd_data
    )

    # -----------------------------------------
    # MULTI-SOURCE DATA
    # -----------------------------------------

    source_inputs = create_external_estimates(
        cctv_counts
    )

    # -----------------------------------------
    # FUSION
    # -----------------------------------------

    fused_data = fuse_zone_estimates(
        source_inputs
    )

    # -----------------------------------------
    # RISK + PREDICTION
    # -----------------------------------------

    zone_risks = calculate_risk_outputs(
        crowd_data=crowd_data,
        density_changes=density_changes,
        speed_changes=speed_changes,
        fused_data=fused_data,
    )

    # -----------------------------------------
    # OVERALL RISK
    # -----------------------------------------

    overall_risk = calculate_overall_risk(
        zone_risks
    )

    # -----------------------------------------
    # INTERVENTIONS
    # -----------------------------------------

    all_interventions = create_interventions(
        zone_risks
    )

    # -----------------------------------------
    # PREVENTION API
    # -----------------------------------------

    prevention_api = {
        "overall_risk": overall_risk,

        "zones": {
            zone_id: data[
                "prevention_input"
            ]
            for zone_id, data
            in zone_risks.items()
        },

        "recommended_actions":
            all_interventions,
    }

    # -----------------------------------------
    # FINAL OUTPUT
    # -----------------------------------------

    return {
        "mode": "live_monitoring",

        "scenario": scenario,

        "scenario_summary":
            scenario_summary(
                scenario
            ),

        "overall": {
            "total_people":
                crowd_data[
                    "total_people"
                ],

            "average_speed":
                crowd_data[
                    "average_speed"
                ],

            "risk":
                overall_risk,
        },

        "zones": zone_risks,

        "source_inputs":
            source_inputs,

        "fused_sources":
            fused_data,

        "interventions":
            all_interventions,

        "prevention_api":
            prevention_api,
    }


# ============================================================
# REAL CCTV BRIDGE
# ============================================================

def run_live_monitoring_from_cctv_payload(
    payload,
):
    """
    Bridge between the CV pipeline and live-monitoring.

    Input:
        standardized payload from
        cv.backend_adapter.frame_result_to_backend()

    This currently performs:

        CCTV
          ↓
        zone counts
          ↓
        Cellular + Wi-Fi/BLE
          ↓
        three-source fusion

    Persistent temporal risk is intentionally handled separately
    because it requires state across multiple CCTV frames.
    """

    people = payload.get(
        "people",
        [],
    )

    frame = payload.get(
        "frame",
        {},
    )

    frame_width = int(
        frame.get(
            "width",
            1000,
        )
        or 1000
    )

    frame_height = int(
        frame.get(
            "height",
            1000,
        )
        or 1000
    )

    zones = create_zones(
        frame_width=frame_width,
        frame_height=frame_height,
    )

    # -----------------------------------------
    # FIRST FRAME
    # -----------------------------------------

    previous_people = {}

    analyzer = CrowdAnalyzer(
        zones
    )

    crowd_data = analyzer.analyze(
        people=people,
        previous_people=previous_people,
        time_interval=1.0,
    )

    # -----------------------------------------
    # CCTV ZONE COUNTS
    # -----------------------------------------

    cctv_counts = extract_cctv_zone_counts(
        crowd_data
    )

    # -----------------------------------------
    # EXTERNAL SOURCES
    # -----------------------------------------

    source_inputs = create_external_estimates(
        cctv_counts
    )

    # -----------------------------------------
    # FUSION
    # -----------------------------------------

    fused_data = fuse_zone_estimates(
        source_inputs
    )

    return {
        "mode": "cctv_live",

        "frame_id": payload.get(
            "frame_id"
        ),

        "timestamp": payload.get(
            "timestamp"
        ),

        "source": "cctv",

        "cctv": {
            "people_count": len(
                people
            ),

            "zone_counts":
                cctv_counts,
        },

        "source_inputs":
            source_inputs,

        "fused_sources":
            fused_data,
    }


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="CrowdSafe Live Monitoring"
    )

    parser.add_argument(
        "--scenario",
        choices=[
            "normal",
            "buildup",
            "congestion",
            "critical",
        ],
        default="normal",
    )

    args = parser.parse_args()

    result = run_live_monitoring(
        args.scenario
    )

    print(
        json.dumps(
            result,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()