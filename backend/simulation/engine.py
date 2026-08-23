"""
Simulation engine. Implementation Specification, Section 3.

Agents are stored as a structure-of-arrays (Population) rather than a list of
objects, so the force calculations vectorize cleanly with NumPy — this is
what keeps a 6000-step run fast enough to precompute in a few seconds rather
than minutes.

MVP scope: 2 waypoints per agent (bottleneck funnel point -> exit). Gate C /
alternate exit / intervention hooks are NOT wired in yet — that's the
Prevention Engine's job, built on top of this once it's solid.
"""
from dataclasses import dataclass
import copy
import numpy as np

from .forces import goal_force, repulsion_force, clamp_speed
from .models import Venue

DT = 0.1
WAYPOINT_THRESHOLD = 0.6   # meters — how close counts as "reached"
MAX_AGENTS = 500             # preallocated capacity; raise if a scenario needs more


@dataclass
class CrowdState:
    """Ground truth. Consumed only by sensors/synthetic.py and prevention/engine.py —
    never directly by risk/prediction (see Implementation Spec Section 2's governing rule)."""
    timestamp: float
    zone_densities: dict     # zone_id -> persons/m2
    zone_velocities: dict     # zone_id -> avg speed (m/s), 0.0 if zone empty
    zone_counts: dict          # zone_id -> int
    zone_inflow: dict          # zone_id -> persons/s over the recorded interval
    zone_outflow: dict         # zone_id -> persons/s over the recorded interval


class Population:
    """Structure-of-arrays storage for all agents, active and inactive."""

    def __init__(self, max_agents: int = MAX_AGENTS):
        self.positions = np.zeros((max_agents, 2))
        self.velocities = np.zeros((max_agents, 2))
        self.desired_speed = np.zeros(max_agents)
        self.waypoints = np.zeros((max_agents, 2, 2))   # 2 waypoints per agent: [bottleneck, exit]
        self.route_index = np.zeros(max_agents, dtype=int)
        self.active = np.zeros(max_agents, dtype=bool)
        self.n_spawned = 0
        self.n_exited = 0

    def spawn(self, position, waypoints, desired_speed: float):
        free = np.where(~self.active)[0]
        if free.size == 0:
            raise RuntimeError(
                f"Population capacity ({len(self.active)}) exceeded — "
                f"raise max_agents or check for an exit-handling bug."
            )
        idx = free[0]
        self.positions[idx] = position
        self.velocities[idx] = (0.0, 0.0)
        self.desired_speed[idx] = desired_speed
        self.waypoints[idx, 0] = waypoints[0]
        self.waypoints[idx, 1] = waypoints[1]
        self.route_index[idx] = 0
        self.active[idx] = True
        self.n_spawned += 1

    def clone(self) -> "Population":
        """Return an independent copy suitable for a prevention-engine branch."""
        clone = Population(max_agents=len(self.active))
        clone.positions = self.positions.copy()
        clone.velocities = self.velocities.copy()
        clone.desired_speed = self.desired_speed.copy()
        clone.waypoints = self.waypoints.copy()
        clone.route_index = self.route_index.copy()
        clone.active = self.active.copy()
        clone.n_spawned = self.n_spawned
        clone.n_exited = self.n_exited
        return clone

    def _current_targets(self) -> np.ndarray:
        idx = np.arange(len(self.route_index))
        clipped = np.clip(self.route_index, 0, 1)
        return self.waypoints[idx, clipped]

    def step(self, dt: float = DT):
        act = self.active
        if not act.any():
            return

        positions_active = self.positions[act]
        velocities_active = self.velocities[act]
        targets_active = self._current_targets()[act]
        speed_active = self.desired_speed[act]

        g = goal_force(positions_active, velocities_active, targets_active, speed_active)
        r = repulsion_force(positions_active)
        new_v = clamp_speed(velocities_active + (g + r) * dt)
        new_p = positions_active + new_v * dt

        self.velocities[act] = new_v
        self.positions[act] = new_p

        dist_to_target = np.linalg.norm(new_p - targets_active, axis=1)
        reached = dist_to_target < WAYPOINT_THRESHOLD
        active_indices = np.where(act)[0]
        reached_indices = active_indices[reached]

        self.route_index[reached_indices] += 1
        finished = reached_indices[self.route_index[reached_indices] >= 2]
        self.active[finished] = False
        self.n_exited += len(finished)


def compute_crowd_state(pop: Population, venue: Venue, t: float,
                        zone_inflow: dict | None = None,
                        zone_outflow: dict | None = None) -> CrowdState:
    densities, velocities, counts = {}, {}, {}
    active_positions = pop.positions[pop.active]
    active_velocities = pop.velocities[pop.active]

    for zid, zone in venue.zones.items():
        mask = zone.contains(active_positions)
        count = int(mask.sum())
        counts[zid] = count
        densities[zid] = count / zone.area_m2
        velocities[zid] = float(np.linalg.norm(active_velocities[mask], axis=1).mean()) if count > 0 else 0.0

    zero_flows = {zid: 0.0 for zid in venue.zones}
    return CrowdState(
        timestamp=t,
        zone_densities=densities,
        zone_velocities=velocities,
        zone_counts=counts,
        zone_inflow=zero_flows if zone_inflow is None else zone_inflow,
        zone_outflow=zero_flows if zone_outflow is None else zone_outflow,
    )


def compute_zone_transitions(positions_before: np.ndarray, positions_after: np.ndarray,
                             active_before: np.ndarray, venue: Venue) -> tuple[dict, dict]:
    """Count active agents entering and leaving each zone in one simulation step."""
    inflow = {zid: 0 for zid in venue.zones}
    outflow = {zid: 0 for zid in venue.zones}
    if not active_before.any():
        return inflow, outflow

    for zid, zone in venue.zones.items():
        before = zone.contains(positions_before[active_before])
        after = zone.contains(positions_after[active_before])
        inflow[zid] = int((~before & after).sum())
        outflow[zid] = int((before & ~after).sum())
    return inflow, outflow


@dataclass
class SimulationSnapshot:
    """All mutable simulation state needed to resume an identical future branch."""
    timestamp: float
    population: Population
    venue: Venue
    spawn_acc: dict
    rng_state: dict

    def clone(self) -> "SimulationSnapshot":
        return SimulationSnapshot(
            timestamp=self.timestamp,
            population=self.population.clone(),
            venue=copy.deepcopy(self.venue),
            spawn_acc=self.spawn_acc.copy(),
            rng_state=copy.deepcopy(self.rng_state),
        )


def _validate_initial_attendance(initial_attendance: int) -> int:
    if isinstance(initial_attendance, bool) or not isinstance(initial_attendance, (int, np.integer)):
        raise TypeError("initial_attendance must be a non-negative integer.")
    if initial_attendance < 0:
        raise ValueError("initial_attendance must be a non-negative integer.")
    return int(initial_attendance)


def create_initial_snapshot(venue: Venue, seed: int = 0,
                            max_agents: int | None = None,
                            initial_attendance: int = 0) -> SimulationSnapshot:
    """Create a deterministic initial state.

    ``initial_attendance`` is an already-present population at ``t=0``. It is
    staged evenly around ingress gates active at ``t=0`` and follows the normal
    route and movement physics. Gate schedules continue to represent later
    boundary inflow.

    With zero attendance, the RNG state and capacity are exactly the legacy
    values. A non-zero initial population receives extra storage so it cannot
    consume the baseline's active-agent capacity.
    """
    initial_attendance = _validate_initial_attendance(initial_attendance)
    rng = np.random.default_rng(seed)
    if max_agents is None:
        max_agents = MAX_AGENTS + initial_attendance
    if max_agents < initial_attendance:
        raise ValueError(
            "max_agents must be at least initial_attendance so all initial agents fit."
        )
    snapshot = SimulationSnapshot(
        timestamp=0.0,
        population=Population(max_agents=max_agents),
        venue=copy.deepcopy(venue),
        spawn_acc={gid: 0.0 for gid in venue.gates},
        rng_state=copy.deepcopy(rng.bit_generator.state),
    )
    if initial_attendance == 0:
        return snapshot

    active_gates = [
        gate for _, gate in sorted(snapshot.venue.gates.items())
        if gate.current_rate(0.0) > 0.0
    ]
    if not active_gates:
        raise ValueError("Cannot place initial attendance: no gates are active at t=0.")

    # Keep initial placement independent from future spawn jitter/speed draws.
    initial_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    for index in range(initial_attendance):
        gate = active_gates[index % len(active_gates)]
        position = np.asarray(gate.position, dtype=float) + initial_rng.normal(0, 0.3, size=2)
        desired_speed = float(initial_rng.normal(1.3, 0.2))
        snapshot.population.spawn(
            position,
            snapshot.venue.route_for_gate(gate.id),
            desired_speed,
        )
    return snapshot


def simulate_from_snapshot(snapshot: SimulationSnapshot, duration_s: float,
                           dt: float = DT,
                           waypoint_overrides: list[tuple[float, float, tuple]] | None = None,
                           ) -> tuple[list[CrowdState], SimulationSnapshot]:
    """Advance a snapshot, optionally retargeting first-waypoint agents for time windows.

    ``waypoint_overrides`` contains ``(start_time, end_time, target)`` tuples in
    absolute simulation seconds. It is opt-in: omitted or empty overrides leave
    the existing simulation path unchanged. On a window ending, agents still
    travelling to their first waypoint are restored to the original bottleneck.
    """
    working = snapshot.clone()
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(working.rng_state)
    # Route splitting must not consume the physics/spawn RNG stream: otherwise
    # an intervention would alter later spawn jitter and speed by implementation
    # artifact rather than by its routing effect.
    exit_assignment_rng = np.random.default_rng()
    exit_assignment_rng.bit_generator.state = copy.deepcopy(working.rng_state)
    history = []
    flow_entries = {zid: 0 for zid in working.venue.zones}
    flow_exits = {zid: 0 for zid in working.venue.zones}
    elapsed_since_record = 0.0
    n_steps = int(duration_s / dt)
    original_bottleneck = tuple(working.venue.bottleneck_waypoint)
    override_active = False

    for step_i in range(n_steps):
        t = working.timestamp + step_i * dt

        if waypoint_overrides:
            active_override = next(
                (target for start, end, target in waypoint_overrides if start <= t < end),
                None,
            )
            if active_override is not None and not override_active:
                target = np.asarray(active_override, dtype=float)
                first_leg = working.population.active & (working.population.route_index == 0)
                working.population.waypoints[first_leg, 0] = target
                working.venue.bottleneck_waypoint = tuple(target)
                override_active = True
            elif active_override is None and override_active:
                first_leg = working.population.active & (working.population.route_index == 0)
                working.population.waypoints[first_leg, 0] = original_bottleneck
                working.venue.bottleneck_waypoint = original_bottleneck
                override_active = False

        for gid, gate in working.venue.gates.items():
            rate = gate.current_rate(t)
            working.spawn_acc[gid] += rate * dt
            while working.spawn_acc[gid] >= 1.0:
                jitter = rng.normal(0, 0.3, size=2)
                pos = np.array(gate.position) + jitter
                speed = float(rng.normal(1.3, 0.2))
                working.population.spawn(
                    pos,
                    working.venue.route_for_gate(gid, exit_assignment_rng),
                    speed,
                )
                working.spawn_acc[gid] -= 1.0

        positions_before = working.population.positions.copy()
        active_before = working.population.active.copy()
        working.population.step(dt)
        entered, exited = compute_zone_transitions(
            positions_before, working.population.positions, active_before, working.venue
        )
        for zid in working.venue.zones:
            flow_entries[zid] += entered[zid]
            flow_exits[zid] += exited[zid]
        elapsed_since_record += dt

        # Record after each completed simulated second. This makes history timestamps
        # physical post-step times and includes the final state for whole-second horizons.
        if (step_i + 1) % 10 == 0:
            record_time = working.timestamp + (step_i + 1) * dt
            inflow = {zid: flow_entries[zid] / elapsed_since_record for zid in working.venue.zones}
            outflow = {zid: flow_exits[zid] / elapsed_since_record for zid in working.venue.zones}
            history.append(compute_crowd_state(working.population, working.venue, record_time, inflow, outflow))
            flow_entries = {zid: 0 for zid in working.venue.zones}
            flow_exits = {zid: 0 for zid in working.venue.zones}
            elapsed_since_record = 0.0

    final_time = working.timestamp + n_steps * dt
    # Preserve an exact terminal state for horizons that are not an integer number
    # of recording intervals, so downstream forecast metrics cover the full horizon.
    if not history or not np.isclose(history[-1].timestamp, final_time):
        inflow = {zid: flow_entries[zid] / elapsed_since_record for zid in working.venue.zones}
        outflow = {zid: flow_exits[zid] / elapsed_since_record for zid in working.venue.zones}
        history.append(compute_crowd_state(working.population, working.venue, final_time, inflow, outflow))

    if override_active:
        first_leg = working.population.active & (working.population.route_index == 0)
        working.population.waypoints[first_leg, 0] = original_bottleneck
        working.venue.bottleneck_waypoint = original_bottleneck

    working.timestamp = final_time
    working.rng_state = copy.deepcopy(rng.bit_generator.state)
    return history, working


def run_simulation(venue: Venue, duration_s: float = 200.0, dt: float = DT,
                   seed: int = 0, initial_attendance: int = 0):
    """Returns (history: list[CrowdState], final_population: Population)."""
    history, final_snapshot = simulate_from_snapshot(
        create_initial_snapshot(venue, seed, initial_attendance=initial_attendance), duration_s, dt
    )
    return history, final_snapshot.population
