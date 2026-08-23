"""
Venue layout element dataclasses for Pre-Event Simulation.

These are configuration-layer models that the operator defines. They are NOT
used directly by the simulation engine. The build_venue_from_config() function
in pre_event_config.py converts them into the engine's Zone/Gate models.

Each element maps to:
  - Engine Zone  → zone tracking (density, velocity, count)
  - Visual layer → SVG rendering
  - Metadata     → operator-facing info (capacity, thresholds, etc.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


# Type alias for rectangular bounds: (xmin, ymin, xmax, ymax)
Bounds = tuple[float, float, float, float]

# Type alias for a 2D point: (x, y)
Point = tuple[float, float]


@dataclass
class ZoneElement:
    """A general-purpose rectangular zone for crowd tracking."""
    name: str
    bounds: Bounds
    zone_type: Literal["general", "gathering", "corridor", "staging"] = "general"
    capacity: float | None = None       # max expected persons (soft limit)
    risk_threshold: float | None = None  # density threshold for alerting (p/m²)


@dataclass
class BottleneckElement:
    """A narrow passage or choke point with throughput capacity."""
    name: str
    center: Point
    width: float          # meters — perpendicular to flow
    height: float         # meters — along flow direction
    capacity: float       # persons per second throughput
    density_threshold: float = 4.0  # persons/m² — alert when exceeded

    @property
    def bounds(self) -> Bounds:
        """Derived rectangular bounds from center + dimensions."""
        hx = self.width / 2
        hy = self.height / 2
        return (self.center[0] - hx, self.center[1] - hy,
                self.center[0] + hx, self.center[1] + hy)


@dataclass
class RouteElement:
    """A pedestrian route / flow path defined by waypoints."""
    name: str
    waypoints: list[Point]
    route_type: Literal["primary", "secondary", "emergency"] = "primary"
    width: float | None = None  # meters — visual width, informational


@dataclass
class BarricadeElement:
    """A physical barrier that blocks or restricts crowd movement."""
    name: str
    bounds: Bounds
    behavior: Literal["block", "slow", "filter"] = "block"


@dataclass
class EmergencyCorridorElement:
    """An emergency evacuation corridor."""
    name: str
    waypoints: list[Point]
    width: float = 3.0    # meters
    capacity: float | None = None  # persons per second, informational


@dataclass
class MedicalCenterElement:
    """A first-aid / medical station."""
    name: str
    center: Point
    radius: float = 3.0   # meters — service area radius
    capacity: int | None = None  # max patients served simultaneously


@dataclass
class RestrictedAreaElement:
    """An area that crowd routing should avoid."""
    name: str
    bounds: Bounds
    restriction_type: Literal["no_entry", "staff_only", "emergency_only"] = "no_entry"


@dataclass
class VenueLayout:
    """Container for all venue layout elements configured by the operator."""
    zones: list[ZoneElement] = field(default_factory=list)
    bottlenecks: list[BottleneckElement] = field(default_factory=list)
    routes: list[RouteElement] = field(default_factory=list)
    barricades: list[BarricadeElement] = field(default_factory=list)
    emergency_corridors: list[EmergencyCorridorElement] = field(default_factory=list)
    medical_centers: list[MedicalCenterElement] = field(default_factory=list)
    restricted_areas: list[RestrictedAreaElement] = field(default_factory=list)

    def element_counts(self) -> dict[str, int]:
        """Return a summary of how many of each element type are configured."""
        return {
            "zones": len(self.zones),
            "bottlenecks": len(self.bottlenecks),
            "routes": len(self.routes),
            "barricades": len(self.barricades),
            "emergency_corridors": len(self.emergency_corridors),
            "medical_centers": len(self.medical_centers),
            "restricted_areas": len(self.restricted_areas),
        }

    def has_elements(self) -> bool:
        """Return True if any venue elements are configured."""
        return any(v > 0 for v in self.element_counts().values())
