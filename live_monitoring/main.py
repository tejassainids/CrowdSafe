import argparse
import json

from live_monitoring.data_fusion.fusion import (
    fuse_zone_estimates,
)

from live_monitoring.crowd_analysis.analyzer import (
    CrowdAnalyzer,
)

from live_monitoring.crowd_analysis.zones import Zone

from live_monitoring.crowd_analysis.temporal import (
    calculate_zone_density_change,
    calculate_zone_speed_change,
)

from live_monitoring.risk_engine.risk import (
    calculate_overall_risk,
    calculate_zone_risk,
)

from live_monitoring.risk_engine.predictor import (
    generate_prediction,
)

from live_monitoring.intervention_engine.recommendations import (
    recommend_interventions,
)

from live_monitoring.demo.scenario_generator import (
    generate_scenario,
    scenario_summary,
)


def create_zones():

    return [
        Zone(
            zone_id="zone_a",
            name="Gate A",
            x_min=0,
            y_min=0,
            x_max=500,
            y_max=500,
            area_m2=150,
        ),

        Zone(
            zone_id="zone_b",
            name="Central Area",
            x_min=500,
            y_min=0,
            x_max=1000,
            y_max=500,
            area_m2=120,
        ),

        Zone(
            zone_id="zone_c",
            name="Gate C",
            x_min=0,
            y_min=500,
            x_max=500,
            y_max=1000,
            area_m2=200,
        ),
    ]


def create_previous_people(
    people,
    scenario,
):

    previous_people = {}

    for person in people:

        # Slight backward movement gives
        # the movement engine a previous frame.

        previous_people[
            person["id"]
        ] = {
            "id": person["id"],
            "x": person["x"] - 5,
            "y": person["y"],
        }

    return previous_people


def create_previous_baseline(
    scenario,
):

    baselines = {

        "normal": {
            "zone_a": 0.8,
            "zone_b": 1.0,
            "zone_c": 0.3,
        },

        "buildup": {
            "zone_a": 1.5,
            "zone_b": 2.0,
            "zone_c": 0.8,
        },

        "congestion": {
            "zone_a": 2.5,
            "zone_b": 4.0,
            "zone_c": 1.2,
        },

        "critical": {
            "zone_a": 0.8,
            "zone_b": 1.0,
            "zone_c": 0.3,
        },
    }

    return baselines.get(
        scenario,
        baselines["normal"],
    )


def create_previous_speeds():

    return {
        "zone_a": 6.0,
        "zone_b": 6.0,
        "zone_c": 6.0,
    }


def create_external_estimates(
    people,
):

    zone_counts = {
        "zone_a": 0,
        "zone_b": 0,
        "zone_c": 0,
    }

    for person in people:

        zone_id = person.get(
            "zone_id"
        )

        if zone_id in zone_counts:

            zone_counts[
                zone_id
            ] += 1

    estimates = {}

    for zone_id, cctv_count in (
        zone_counts.items()
    ):

        cellular = round(
            cctv_count * 1.08
        )

        wifi_ble = round(
            cctv_count * 0.95
        )

        estimates[zone_id] = {
            "cctv": cctv_count,
            "cellular": cellular,
            "wifi_ble": wifi_ble,
        }

    return estimates


def run_live_monitoring(
    scenario,
):

    scenario = scenario.lower()

    zones = create_zones()

    people = generate_scenario(
        scenario
    )

    previous_people = (
        create_previous_people(
            people,
            scenario,
        )
    )

    previous_zones = (
        create_previous_baseline(
            scenario
        )
    )

    previous_speeds = (
        create_previous_speeds()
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

    density_changes = (
        calculate_zone_density_change(
            previous_zones,
            crowd_data["zones"],
        )
    )

    speed_changes = (
        calculate_zone_speed_change(
            previous_speeds,
            crowd_data[
                "zone_movement"
            ],
        )
    )

    # -----------------------------------------
    # DATA FUSION
    # -----------------------------------------

    external_estimates = (
        create_external_estimates(
            crowd_data["people"]
        )
    )

    fused_data = (
        fuse_zone_estimates(
            external_estimates
        )
    )

    # -----------------------------------------
    # RISK + PREDICTION
    # -----------------------------------------

    zone_risks = {}

    for zone_id, data in (
        crowd_data["zones"].items()
    ):

        density = data[
            "density"
        ]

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

        density_change = (
            density_changes.get(
                zone_id,
                0.0,
            )
        )

        speed_change = (
            speed_changes.get(
                zone_id,
                0.0,
            )
        )

        # -------------------------------------
        # DYNAMIC FLOW FACTORS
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
        # DEMO ENVIRONMENT FACTORS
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
        # PREVENTION ENGINE INPUT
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
                "restricted_zone": (
                    restricted_zone
                ),
                "emergency_route_available": (
                    emergency_route_available
                ),
            },
        }

        zone_risks[zone_id] = {
            **risk,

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

            "prevention_input": (
                prevention_input
            ),

            "risk_inputs": {
                "opposing_flow": (
                    opposing_flow
                ),
                "converging_flow": (
                    converging_flow
                ),
                "bottleneck": bottleneck,
                "entry_rate": entry_rate,
                "exit_rate": exit_rate,
                "exit_capacity": (
                    exit_capacity
                ),
                "gate_open": gate_open,
                "restricted_zone": (
                    restricted_zone
                ),
                "emergency_route_available": (
                    emergency_route_available
                ),
            },
        }

    # -----------------------------------------
    # OVERALL RISK
    # -----------------------------------------

    overall_risk = (
        calculate_overall_risk(
            zone_risks
        )
    )

    # -----------------------------------------
    # PREVENTION RECOMMENDATIONS
    # -----------------------------------------

    all_interventions = []

    for zone_id, risk_data in (
        zone_risks.items()
    ):

        interventions = (
            recommend_interventions(
                risk_level=risk_data[
                    "risk"
                ],

                density=risk_data[
                    "density"
                ],

                density_change=risk_data[
                    "density_change"
                ],

                average_speed=risk_data[
                    "average_speed"
                ],
            )
        )

        for intervention in (
            interventions
        ):

            all_interventions.append({
                "zone": zone_id,
                **intervention,
            })

    # -----------------------------------------
    # CLEAN PREVENTION API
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

        "fused_sources":
            fused_data,

        "interventions":
            all_interventions,

        "prevention_api":
            prevention_api,
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "CrowdSafe Live Monitoring"
        )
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