from typing import Dict, List

from .density import calculate_zone_densities

from .movement import (
    calculate_average_speed,
    calculate_zone_movement,
)

from .zones import Zone, ZoneManager

from .flow import calculate_flow_metrics


class CrowdAnalyzer:

    def __init__(
        self,
        zones: List[Zone],
    ):
        self.zones = zones
        self.zone_manager = ZoneManager(zones)

    def assign_zones(
        self,
        people: List[dict],
    ) -> List[dict]:

        assigned_people = []

        for person in people:

            zone_id = (
                self.zone_manager.get_zone_id(
                    (
                        person["x"],
                        person["y"],
                    )
                )
            )

            person_copy = person.copy()
            person_copy["zone_id"] = zone_id

            assigned_people.append(
                person_copy
            )

        return assigned_people

    def analyze(
        self,
        people: List[dict],
        previous_people: Dict[int, dict],
        time_interval: float = 1.0,
    ) -> dict:

        assigned_people = self.assign_zones(
            people
        )

        previous_people_with_zones = (
            self.assign_zones(
                list(previous_people.values())
            )
        )

        previous_people_by_id = {
            person["id"]: person
            for person
            in previous_people_with_zones
        }

        # -----------------------------------------
        # CROWD DENSITY
        # -----------------------------------------

        zone_density = (
            calculate_zone_densities(
                assigned_people,
                self.zones,
            )
        )

        # -----------------------------------------
        # MOVEMENT
        # -----------------------------------------

        average_speed = (
            calculate_average_speed(
                assigned_people,
                previous_people,
                time_interval,
            )
        )

        zone_movement = (
            calculate_zone_movement(
                assigned_people,
                previous_people,
                time_interval,
            )
        )

        # -----------------------------------------
        # FLOW ANALYSIS
        # -----------------------------------------

        zone_flow = {}

        for zone in self.zones:

            current_zone_people = [
                person
                for person in assigned_people
                if person.get("zone_id")
                == zone.zone_id
            ]

            previous_zone_people = {
                person_id: person
                for person_id, person
                in previous_people_by_id.items()
                if person.get("zone_id")
                == zone.zone_id
            }

            zone_flow[
                zone.zone_id
            ] = calculate_flow_metrics(
                current_people=current_zone_people,
                previous_people=previous_zone_people,
                zone=zone,
                time_interval_minutes=time_interval,
            )

        return {
            "total_people": len(
                assigned_people
            ),
            "average_speed": average_speed,
            "zones": zone_density,
            "zone_movement": zone_movement,
            "zone_flow": zone_flow,
            "people": assigned_people,
        }