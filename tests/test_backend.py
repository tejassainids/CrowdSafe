from live_monitoring.demo.scenario_generator import (
    generate_scenario,
)

from live_monitoring.crowd_analysis.temporal import (
    calculate_percentage_change,
)

from live_monitoring.crowd_analysis.flow import (
    calculate_flow_metrics,
)

from live_monitoring.crowd_analysis.zones import (
    Zone,
)

from live_monitoring.risk_engine.risk import (
    calculate_zone_risk,
)


def test_percentage_change():

    assert (
        calculate_percentage_change(
            100,
            150,
        )
        == 50.0
    )


def test_scenarios():

    for scenario in [
        "normal",
        "buildup",
        "congestion",
        "critical",
    ]:

        people = generate_scenario(
            scenario
        )

        assert len(people) > 0


def test_flow():

    zone = Zone(
        zone_id="zone_a",
        name="Gate A",
        x_min=0,
        y_min=0,
        x_max=500,
        y_max=500,
        area_m2=150,
    )

    previous = {
        1: {
            "id": 1,
            "x": 10,
            "y": 10,
        }
    }

    current = [
        {
            "id": 1,
            "x": 20,
            "y": 10,
        },
        {
            "id": 2,
            "x": 30,
            "y": 30,
        },
    ]

    result = calculate_flow_metrics(
        current_people=current,
        previous_people=previous,
        zone=zone,
    )

    assert result["entry_rate"] == 1.0
    assert result["exit_rate"] == 0.0
    assert result["net_flow"] == 1.0


def test_risk_engine():

    result = calculate_zone_risk(
        density=7.0,
        average_speed=1.0,
        density_change=60.0,
        speed_change=-20.0,
        opposing_flow=True,
        converging_flow=True,
        bottleneck=True,
        entry_rate=80,
        exit_rate=10,
    )

    assert result["risk"] in [
        "HIGH",
        "CRITICAL",
    ]

    assert result["score"] > 0