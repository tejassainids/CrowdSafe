"""Tests for the Pre-Event Simulation configuration and venue layout."""
import unittest

from backend.simulation.engine import run_simulation
from backend.simulation.pre_event_config import (
    ArrivalPattern,
    GateConfig,
    PreEventConfig,
    build_venue_from_config,
    validate_config,
    venue_layout_svg,
)
from backend.simulation.venue_elements import (
    BarricadeElement,
    BottleneckElement,
    EmergencyCorridorElement,
    MedicalCenterElement,
    RestrictedAreaElement,
    RouteElement,
    VenueLayout,
    ZoneElement,
)


def _base_config(**overrides):
    defaults = dict(
        expected_attendance=500,
        entry_gates=[GateConfig("Entry A", 3.0, "entry")],
        exit_gates=[GateConfig("Exit 1", 4.0, "exit")],
        arrival_pattern=ArrivalPattern.UNIFORM,
        event_duration_s=3600.0,
    )
    defaults.update(overrides)
    return PreEventConfig(**defaults)


class TestValidation(unittest.TestCase):

    def test_valid_config_passes(self):
        self.assertEqual(validate_config(_base_config()), [])

    def test_negative_attendance(self):
        cfg = _base_config(expected_attendance=-1)
        errs = validate_config(cfg)
        self.assertTrue(any("attendance" in e.lower() for e in errs))

    def test_no_entry_gates(self):
        cfg = _base_config(entry_gates=[])
        errs = validate_config(cfg)
        self.assertTrue(any("entry gate" in e.lower() for e in errs))

    def test_no_exit_gates(self):
        cfg = _base_config(exit_gates=[])
        errs = validate_config(cfg)
        self.assertTrue(any("exit gate" in e.lower() for e in errs))

    def test_zero_capacity_gate(self):
        cfg = _base_config(entry_gates=[GateConfig("Bad", 0.0, "entry")])
        errs = validate_config(cfg)
        self.assertTrue(any("capacity" in e.lower() for e in errs))

    def test_negative_duration(self):
        cfg = _base_config(event_duration_s=-10)
        errs = validate_config(cfg)
        self.assertTrue(any("duration" in e.lower() for e in errs))

    def test_custom_without_schedule(self):
        cfg = _base_config(arrival_pattern=ArrivalPattern.CUSTOM, custom_schedule=None)
        errs = validate_config(cfg)
        self.assertTrue(any("custom" in e.lower() for e in errs))


class TestZoneValidation(unittest.TestCase):

    def test_invalid_bounds(self):
        layout = VenueLayout(zones=[ZoneElement("Bad", (10, 10, 5, 5))])
        cfg = _base_config(venue_layout=layout)
        errs = validate_config(cfg)
        self.assertTrue(any("bounds" in e.lower() for e in errs))

    def test_valid_zone(self):
        layout = VenueLayout(zones=[ZoneElement("OK", (0, 0, 10, 10))])
        cfg = _base_config(venue_layout=layout)
        errs = validate_config(cfg)
        zone_errs = [e for e in errs if "zone" in e.lower() or "bounds" in e.lower()]
        self.assertEqual(zone_errs, [])


class TestBottleneckValidation(unittest.TestCase):

    def test_zero_width(self):
        bn = BottleneckElement("BN", (10, 10), 0.0, 4.0, 3.0)
        cfg = _base_config(venue_layout=VenueLayout(bottlenecks=[bn]))
        errs = validate_config(cfg)
        self.assertTrue(any("dimensions" in e.lower() for e in errs))

    def test_zero_capacity(self):
        bn = BottleneckElement("BN", (10, 10), 4.0, 4.0, 0.0)
        cfg = _base_config(venue_layout=VenueLayout(bottlenecks=[bn]))
        errs = validate_config(cfg)
        self.assertTrue(any("capacity" in e.lower() for e in errs))

    def test_valid_bottleneck(self):
        bn = BottleneckElement("BN", (10, 10), 4.0, 4.0, 3.0)
        cfg = _base_config(venue_layout=VenueLayout(bottlenecks=[bn]))
        errs = validate_config(cfg)
        self.assertEqual([e for e in errs if "bottleneck" in e.lower()], [])


class TestRouteValidation(unittest.TestCase):

    def test_too_few_waypoints(self):
        cfg = _base_config(venue_layout=VenueLayout(routes=[RouteElement("R", [(0, 0)])]))
        errs = validate_config(cfg)
        self.assertTrue(any("waypoints" in e.lower() for e in errs))

    def test_valid_route(self):
        cfg = _base_config(venue_layout=VenueLayout(routes=[RouteElement("R", [(0, 0), (10, 10), (20, 5)])]))
        errs = validate_config(cfg)
        self.assertEqual([e for e in errs if "route" in e.lower()], [])


class TestBarricadeValidation(unittest.TestCase):

    def test_invalid_bounds(self):
        cfg = _base_config(venue_layout=VenueLayout(barricades=[BarricadeElement("B", (10, 10, 5, 5))]))
        errs = validate_config(cfg)
        self.assertTrue(any("barricade" in e.lower() for e in errs))


class TestEmergencyCorridorValidation(unittest.TestCase):

    def test_too_few_waypoints(self):
        cfg = _base_config(venue_layout=VenueLayout(emergency_corridors=[EmergencyCorridorElement("EC", [(0, 0)])]))
        errs = validate_config(cfg)
        self.assertTrue(any("corridor" in e.lower() and "waypoint" in e.lower() for e in errs))

    def test_zero_width(self):
        cfg = _base_config(venue_layout=VenueLayout(
            emergency_corridors=[EmergencyCorridorElement("EC", [(0, 0), (10, 10)], width=0.0)]))
        errs = validate_config(cfg)
        self.assertTrue(any("corridor" in e.lower() and "width" in e.lower() for e in errs))


class TestMedicalCenterValidation(unittest.TestCase):

    def test_zero_radius(self):
        cfg = _base_config(venue_layout=VenueLayout(medical_centers=[MedicalCenterElement("MC", (5, 5), radius=0.0)]))
        errs = validate_config(cfg)
        self.assertTrue(any("medical" in e.lower() and "radius" in e.lower() for e in errs))


class TestRestrictedAreaValidation(unittest.TestCase):

    def test_invalid_bounds(self):
        cfg = _base_config(venue_layout=VenueLayout(restricted_areas=[RestrictedAreaElement("RA", (10, 10, 5, 5))]))
        errs = validate_config(cfg)
        self.assertTrue(any("restricted" in e.lower() for e in errs))


class TestBuildVenue(unittest.TestCase):

    def test_basic_venue(self):
        venue = build_venue_from_config(_base_config())
        self.assertGreater(len(venue.zones), 0)
        self.assertGreater(len(venue.gates), 0)

    def test_venue_has_entry_and_exit_gates(self):
        venue = build_venue_from_config(_base_config())
        entry_gates = [g for g in venue.gates.values() if any(s[1] > 0 for s in g.spawn_rate_schedule)]
        exit_gates = [g for g in venue.gates.values() if all(s[1] == 0 for s in g.spawn_rate_schedule)]
        self.assertGreaterEqual(len(entry_gates), 1)
        self.assertGreaterEqual(len(exit_gates), 1)

    def test_operator_zones_appear_in_venue(self):
        layout = VenueLayout(zones=[ZoneElement("Stage", (5, 5, 15, 15))])
        venue = build_venue_from_config(_base_config(venue_layout=layout))
        self.assertTrue(any("Stage" in zid for zid in venue.zones))

    def test_operator_bottleneck_is_bottleneck_zone(self):
        bn = BottleneckElement("Gate", (20, 15), 4.0, 4.0, 2.5)
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(bottlenecks=[bn])))
        bn_zones = [z for z in venue.zones.values() if z.is_bottleneck]
        self.assertGreaterEqual(len(bn_zones), 1)

    def test_operator_route_appears(self):
        rt = RouteElement("Main Path", [(5, 25), (20, 15), (35, 5)])
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(routes=[rt])))
        self.assertTrue(any("route_" in zid for zid in venue.zones))

    def test_operator_barricade_appears(self):
        bd = BarricadeElement("Wall", (10, 10, 12, 12))
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(barricades=[bd])))
        self.assertTrue(any("barricade_" in zid for zid in venue.zones))

    def test_operator_restricted_area_appears(self):
        ra = RestrictedAreaElement("VIP", (0, 0, 5, 5))
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(restricted_areas=[ra])))
        self.assertTrue(any("restricted_" in zid for zid in venue.zones))

    def test_operator_medical_center_appears(self):
        mc = MedicalCenterElement("First Aid", (5, 5), radius=3.0)
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(medical_centers=[mc])))
        self.assertTrue(any("medical_" in zid for zid in venue.zones))

    def test_operator_emergency_corridor_appears(self):
        ec = EmergencyCorridorElement("Evac", [(20, 15), (20, 3)], width=3.0)
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(emergency_corridors=[ec])))
        self.assertTrue(any("corridor_" in zid for zid in venue.zones))


class TestVenueRunsSimulation(unittest.TestCase):

    def test_simulation_runs_with_default_config(self):
        venue = build_venue_from_config(_base_config())
        history, population = run_simulation(venue, duration_s=60.0)
        self.assertGreater(len(history), 0)
        self.assertGreater(population.n_spawned, 0)

    def test_simulation_runs_with_custom_layout(self):
        layout = VenueLayout(
            zones=[ZoneElement("Gathering", (5, 5, 25, 25))],
            bottlenecks=[BottleneckElement("Gate", (20, 15), 4.0, 4.0, 2.0)],
            routes=[RouteElement("Path", [(5, 25), (20, 15), (35, 5)])],
        )
        venue = build_venue_from_config(_base_config(venue_layout=layout))
        history, population = run_simulation(venue, duration_s=60.0)
        self.assertGreater(len(history), 0)
        self.assertGreater(population.n_spawned, 0)

    def test_venue_zones_appear_in_history(self):
        layout = VenueLayout(zones=[ZoneElement("Stage", (5, 5, 15, 15))])
        venue = build_venue_from_config(_base_config(venue_layout=layout))
        history, _ = run_simulation(venue, duration_s=30.0)
        self.assertIn("zone_Stage", history[0].zone_counts)

    def test_bottleneck_zone_tracked_in_history(self):
        bn = BottleneckElement("Choke", (20, 15), 4.0, 4.0, 3.0)
        venue = build_venue_from_config(_base_config(venue_layout=VenueLayout(bottlenecks=[bn])))
        history, _ = run_simulation(venue, duration_s=60.0)
        self.assertIn("bn_Choke", history[0].zone_counts)


class TestSVGVisualization(unittest.TestCase):

    def test_svg_renders(self):
        svg = venue_layout_svg(_base_config())
        self.assertIn("<svg", svg)
        self.assertIn("viewBox", svg)

    def test_svg_with_layout_elements(self):
        layout = VenueLayout(
            zones=[ZoneElement("A", (0, 0, 10, 10))],
            bottlenecks=[BottleneckElement("B", (20, 15), 4, 4, 3)],
            routes=[RouteElement("R", [(0, 0), (10, 10)])],
            barricades=[BarricadeElement("W", (5, 5, 7, 7))],
            restricted_areas=[RestrictedAreaElement("X", (0, 0, 3, 3))],
            medical_centers=[MedicalCenterElement("M", (8, 8))],
        )
        svg = venue_layout_svg(_base_config(venue_layout=layout))
        self.assertIn("RESTRICTED", svg)
        self.assertIn("BARRICADE", svg)
        self.assertIn("ROUTE", svg)
        self.assertIn("BOTTLENECK", svg)
        self.assertIn("MED:", svg)


class TestArrivalPatterns(unittest.TestCase):

    def test_uniform_single_phase(self):
        cfg = _base_config(arrival_pattern=ArrivalPattern.UNIFORM, event_duration_s=1200)
        venue = build_venue_from_config(cfg)
        for g in venue.gates.values():
            if any(s[1] > 0 for s in g.spawn_rate_schedule):
                self.assertEqual(len(g.spawn_rate_schedule), 1)

    def test_early_peak_two_phases(self):
        cfg = _base_config(arrival_pattern=ArrivalPattern.EARLY_PEAK, event_duration_s=1200)
        venue = build_venue_from_config(cfg)
        for g in venue.gates.values():
            if any(s[1] > 0 for s in g.spawn_rate_schedule):
                self.assertEqual(len(g.spawn_rate_schedule), 2)
                self.assertGreater(g.spawn_rate_schedule[0][1], g.spawn_rate_schedule[1][1])

    def test_late_peak_two_phases(self):
        cfg = _base_config(arrival_pattern=ArrivalPattern.LATE_PEAK, event_duration_s=1200)
        venue = build_venue_from_config(cfg)
        for g in venue.gates.values():
            if any(s[1] > 0 for s in g.spawn_rate_schedule):
                self.assertEqual(len(g.spawn_rate_schedule), 2)
                self.assertLess(g.spawn_rate_schedule[0][1], g.spawn_rate_schedule[1][1])

    def test_custom_schedule(self):
        schedule = [(0, 1.0), (60, 5.0), (120, 2.0)]
        cfg = _base_config(arrival_pattern=ArrivalPattern.CUSTOM, custom_schedule=schedule)
        venue = build_venue_from_config(cfg)
        for g in venue.gates.values():
            if any(s[1] > 0 for s in g.spawn_rate_schedule):
                self.assertEqual(g.spawn_rate_schedule, schedule)


class TestBottleneckElementBounds(unittest.TestCase):

    def test_bounds_from_center(self):
        bn = BottleneckElement("Test", (10, 10), width=4.0, height=6.0, capacity=3.0)
        self.assertEqual(bn.bounds, (8.0, 7.0, 12.0, 13.0))


class TestVenueLayoutCounts(unittest.TestCase):

    def test_element_counts(self):
        layout = VenueLayout(
            zones=[ZoneElement("A", (0, 0, 5, 5))],
            bottlenecks=[BottleneckElement("B", (10, 10), 2, 2, 3)],
            routes=[RouteElement("R", [(0, 0), (5, 5)])],
        )
        counts = layout.element_counts()
        self.assertEqual(counts["zones"], 1)
        self.assertEqual(counts["bottlenecks"], 1)
        self.assertEqual(counts["routes"], 1)
        self.assertEqual(counts["barricades"], 0)
        self.assertTrue(layout.has_elements())

    def test_empty_layout(self):
        layout = VenueLayout()
        self.assertFalse(layout.has_elements())
        self.assertEqual(sum(layout.element_counts().values()), 0)


class TestComplexLayout(unittest.TestCase):

    def test_all_element_types_combined(self):
        layout = VenueLayout(
            zones=[ZoneElement("Main", (0, 0, 40, 30)), ZoneElement("VIP", (0, 0, 10, 10))],
            bottlenecks=[BottleneckElement("N Gate", (20, 25), 6.0, 3.0, 4.0)],
            routes=[RouteElement("Main Path", [(20, 25), (20, 15), (20, 5)], "primary")],
            barricades=[BarricadeElement("Wall", (0, 28, 40, 30), "block")],
            emergency_corridors=[EmergencyCorridorElement("Evac", [(20, 15), (20, 0)], 4.0, 8.0)],
            medical_centers=[MedicalCenterElement("First Aid", (5, 5), 3.0, 10)],
            restricted_areas=[RestrictedAreaElement("Stage", (15, 10, 25, 20), "staff_only")],
        )
        cfg = _base_config(venue_layout=layout)
        errors = validate_config(cfg)
        self.assertEqual(errors, [])

        venue = build_venue_from_config(cfg)
        self.assertGreater(len(venue.zones), 5)
        self.assertGreater(len(venue.gates), 0)

        history, population = run_simulation(venue, duration_s=60.0)
        self.assertGreater(len(history), 0)
        self.assertGreater(population.n_spawned, 0)

        svg = venue_layout_svg(cfg)
        self.assertIn("<svg", svg)


if __name__ == "__main__":
    unittest.main()
