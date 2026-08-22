from __future__ import annotations

from typing import Any

from live_monitoring.alerts.state import (
    AlertStateManager,
)

from live_monitoring.crowd_analysis.analyzer import (
    CrowdAnalyzer,
)

from live_monitoring.crowd_analysis.temporal import (
    calculate_zone_density_change,
)

from live_monitoring.data_fusion.fusion import (
    fuse_zone_estimates,
)

from live_monitoring.data_sources.cellular import (
    generate_cellular_estimates,
)

from live_monitoring.data_sources.wifi_ble import (
    generate_wifi_ble_estimates,
)

from live_monitoring.intervention_engine.recommendations import (
    recommend_interventions,
)

from live_monitoring.risk_engine.predictor import (
    generate_prediction,
)

from live_monitoring.risk_engine.risk import (
    calculate_overall_risk,
    calculate_zone_risk,
)

from live_monitoring.main import create_zones


class StatefulCCTVMonitor:
    """
    Stateful bridge between the CV pipeline and live monitoring.

    Each call to process_frame() represents a new CCTV frame.
    """

    def __init__(self) -> None:

        self.previous_people: dict[
            int,
            dict[str, float | int],
        ] = {}

        self.previous_zones: dict[
            str,
            float,
        ] = {}

        self.previous_speeds: dict[
            str,
            float,
        ] = {}

        self.frame_width = 1000
        self.frame_height = 1000

        self.analyzer: CrowdAnalyzer | None = None

        # Persistent readable alert state.
        self.alert_manager = (
            AlertStateManager(
                display_seconds=5.0
            )
        )

    def reset(self) -> None:

        self.previous_people = {}
        self.previous_zones = {}
        self.previous_speeds = {}

        self.analyzer = None

        self.alert_manager.clear()

    def _ensure_analyzer(
        self,
        width: int,
        height: int,
    ) -> None:

        if (
            self.analyzer is None
            or width != self.frame_width
            or height != self.frame_height
        ):

            self.frame_width = width
            self.frame_height = height

            self.analyzer = CrowdAnalyzer(
                create_zones(
                    frame_width=width,
                    frame_height=height,
                )
            )

    @staticmethod
    def _extract_zone_counts(
        crowd_data: dict[str, Any],
    ) -> dict[str, int]:

        return {
            zone_id: int(
                data["people"]
            )
            for zone_id, data
            in crowd_data["zones"].items()
        }

    @staticmethod
    def _extract_zone_densities(
        crowd_data: dict[str, Any],
    ) -> dict[str, float]:

        return {
            zone_id: float(
                data["density"]
            )
            for zone_id, data
            in crowd_data["zones"].items()
        }

    @staticmethod
    def _extract_zone_speeds(
        crowd_data: dict[str, Any],
    ) -> dict[str, float]:

        speeds: dict[
            str,
            float,
        ] = {}

        for zone_id, movement in (
            crowd_data.get(
                "zone_movement",
                {},
            ).items()
        ):

            speeds[zone_id] = float(
                movement.get(
                    "average_speed",
                    0.0,
                )
            )

        return speeds

    @staticmethod
    def _calculate_speed_changes(
        previous_speeds: dict[str, float],
        current_speeds: dict[str, float],
    ) -> dict[str, float]:

        changes: dict[
            str,
            float,
        ] = {}

        for zone_id, current_speed in (
            current_speeds.items()
        ):

            previous_speed = (
                previous_speeds.get(
                    zone_id,
                    current_speed,
                )
            )

            if previous_speed == 0:
                changes[zone_id] = 0.0
                continue

            change = (
                (
                    current_speed
                    - previous_speed
                )
                / previous_speed
            ) * 100.0

            changes[zone_id] = round(
                change,
                2,
            )

        return changes

    @staticmethod
    def _generate_source_inputs(
        cctv_counts: dict[str, int],
    ) -> dict[str, dict[str, float]]:

        cellular = (
            generate_cellular_estimates(
                cctv_counts,
                variation=0.08,
            )
        )

        wifi_ble = (
            generate_wifi_ble_estimates(
                cctv_counts,
                variation=0.10,
            )
        )

        return {
            zone_id: {
                "cctv": float(
                    cctv_counts[
                        zone_id
                    ]
                ),

                "cellular": float(
                    cellular[
                        zone_id
                    ]
                ),

                "wifi_ble": float(
                    wifi_ble[
                        zone_id
                    ]
                ),
            }
            for zone_id in cctv_counts
        }

    def process_frame(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:

        frame = (
            payload.get("frame")
            or {}
        )

        width = int(
            frame.get(
                "width",
                1000,
            )
            or 1000
        )

        height = int(
            frame.get(
                "height",
                1000,
            )
            or 1000
        )

        self._ensure_analyzer(
            width,
            height,
        )

        if self.analyzer is None:
            raise RuntimeError(
                "CrowdAnalyzer could not be initialized."
            )

        people = list(
            payload.get(
                "people",
                [],
            )
            or []
        )

        first_frame = not bool(
            self.previous_people
        )

        # --------------------------------------------------
        # CROWD ANALYSIS
        # --------------------------------------------------

        crowd_data = self.analyzer.analyze(
            people=people,
            previous_people=self.previous_people,
            time_interval=1.0,
        )

        # --------------------------------------------------
        # CURRENT STATE
        # --------------------------------------------------

        current_densities = (
            self._extract_zone_densities(
                crowd_data
            )
        )

        current_speeds = (
            self._extract_zone_speeds(
                crowd_data
            )
        )

        # --------------------------------------------------
        # TEMPORAL ANALYSIS
        # --------------------------------------------------

        if (
            first_frame
            or not self.previous_zones
        ):

            density_changes = {
                zone_id: 0.0
                for zone_id
                in current_densities
            }

        else:

            density_changes = (
                calculate_zone_density_change(
                    self.previous_zones,
                    current_densities,
                )
            )

        if (
            first_frame
            or not self.previous_speeds
        ):

            speed_changes = {
                zone_id: 0.0
                for zone_id
                in current_speeds
            }

        else:

            speed_changes = (
                self._calculate_speed_changes(
                    self.previous_speeds,
                    current_speeds,
                )
            )

        # --------------------------------------------------
        # CCTV COUNTS
        # --------------------------------------------------

        cctv_counts = (
            self._extract_zone_counts(
                crowd_data
            )
        )

        # --------------------------------------------------
        # THREE-SOURCE FUSION
        # --------------------------------------------------

        source_inputs = (
            self._generate_source_inputs(
                cctv_counts
            )
        )

        fused_data = (
            fuse_zone_estimates(
                source_inputs
            )
        )

        # --------------------------------------------------
        # RISK / PREDICTION / INTERVENTION
        # --------------------------------------------------

        zone_risks: dict[
            str,
            dict[str, Any],
        ] = {}

        for zone_id, zone_data in (
            crowd_data[
                "zones"
            ].items()
        ):

            movement = (
                crowd_data[
                    "zone_movement"
                ].get(
                    zone_id,
                    {},
                )
            )

            flow = (
                crowd_data[
                    "zone_flow"
                ].get(
                    zone_id,
                    {},
                )
            )

            density = float(
                zone_data[
                    "density"
                ]
            )

            average_speed = float(
                movement.get(
                    "average_speed",
                    0.0,
                )
            )

            density_change = float(
                density_changes.get(
                    zone_id,
                    0.0,
                )
            )

            speed_change = float(
                speed_changes.get(
                    zone_id,
                    0.0,
                )
            )

            # ----------------------------------------------
            # RISK
            # ----------------------------------------------

            risk = calculate_zone_risk(
                density=density,
                average_speed=average_speed,
                density_change=density_change,
                speed_change=speed_change,
                opposing_flow=flow.get(
                    "opposing_flow",
                    False,
                ),
                converging_flow=flow.get(
                    "converging_flow",
                    False,
                ),
                bottleneck=flow.get(
                    "bottleneck",
                    False,
                ),
                entry_rate=flow.get(
                    "entry_rate",
                    0.0,
                ),
                exit_rate=flow.get(
                    "exit_rate",
                    0.0,
                ),
                exit_capacity=100.0,
                gate_open=True,
                restricted_zone=False,
                emergency_route_available=True,
            )

            # ----------------------------------------------
            # PREDICTION
            # ----------------------------------------------

            prediction = (
                generate_prediction(
                    density=density,
                    density_change=density_change,
                    average_speed=average_speed,
                    speed_change=speed_change,
                )
            )

            # ----------------------------------------------
            # INTERVENTION
            # ----------------------------------------------

            interventions = (
                recommend_interventions(
                    risk_level=risk["risk"],
                    density=density,
                    density_change=density_change,
                    average_speed=average_speed,
                )
            )

            zone_risks[zone_id] = {
                **risk,

                "cctv_people": int(
                    zone_data[
                        "people"
                    ]
                ),

                "density": density,

                "density_change":
                    density_change,

                "average_speed":
                    average_speed,

                "speed_change":
                    speed_change,

                "prediction":
                    prediction[
                        "prediction"
                    ],

                "time_to_critical_minutes":
                    prediction[
                        "time_to_critical_minutes"
                    ],

                "trend":
                    prediction[
                        "trend"
                    ],

                "warning_level":
                    prediction[
                        "warning_level"
                    ],

                "fused_people":
                    fused_data[
                        zone_id
                    ][
                        "fused_people"
                    ],

                "fusion_confidence":
                    fused_data[
                        zone_id
                    ][
                        "confidence"
                    ],

                "flow":
                    flow,

                "interventions":
                    interventions,
            }

            # ----------------------------------------------
            # UPDATE ALERT STATE
            # ----------------------------------------------

            self.alert_manager.update(
                zone_id=zone_id,
                risk_level=risk[
                    "risk"
                ],
                warning_level=prediction[
                    "warning_level"
                ],
                interventions=[
                    {
                        "zone": zone_id,
                        **intervention,
                    }
                    for intervention
                    in interventions
                ],
            )

        # --------------------------------------------------
        # OVERALL RISK
        # --------------------------------------------------

        overall_risk = (
            calculate_overall_risk(
                zone_risks
            )
        )

        # --------------------------------------------------
        # ALL INTERVENTIONS
        # --------------------------------------------------

        all_interventions = []

        for zone_id, zone_data in (
            zone_risks.items()
        ):

            for intervention in (
                zone_data[
                    "interventions"
                ]
            ):

                all_interventions.append({
                    "zone": zone_id,
                    **intervention,
                })

        # --------------------------------------------------
        # CURRENT ALERT
        # --------------------------------------------------

        alert = (
            self.alert_manager.get()
        )

        # --------------------------------------------------
        # SAVE STATE
        # --------------------------------------------------

        self.previous_people = {
            int(person["id"]): {
                "id": int(
                    person["id"]
                ),
                "x": float(
                    person["x"]
                ),
                "y": float(
                    person["y"]
                ),
            }
            for person in people
        }

        self.previous_zones = {
            zone_id: float(
                data["density"]
            )
            for zone_id, data
            in crowd_data[
                "zones"
            ].items()
        }

        self.previous_speeds = {
            zone_id: float(
                speed
            )
            for zone_id, speed
            in current_speeds.items()
        }

        # --------------------------------------------------
        # OUTPUT
        # --------------------------------------------------

        return {
            "mode": "cctv_live",

            "frame_id": payload.get(
                "frame_id"
            ),

            "timestamp": payload.get(
                "timestamp"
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

            "cctv": {
                "people_count":
                    len(people),

                "zone_counts":
                    cctv_counts,
            },

            "source_inputs":
                source_inputs,

            "fused_sources":
                fused_data,

            "zones":
                zone_risks,

            "interventions":
                all_interventions,

            "alert":
                alert,

            "state": {
                "first_frame":
                    first_frame,

                "tracked_people":
                    len(
                        self.previous_people
                    ),
            },
        }