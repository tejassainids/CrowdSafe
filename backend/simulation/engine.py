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
        n_active = int(act.sum())
        if n_active == 0:
            return

        positions_active = self.positions[act]
        velocities_active = self.velocities[act]
        speed_active = self.desired_speed[act]

        # Inline _current_targets to avoid redundant index array creation
        idx = np.arange(n_active)
        clipped = np.clip(self.route_index[act], 0, 1)
        targets_active = self.waypoints[act][idx, clipped]

        g = goal_force(positions_active, velocities_active, targets_active, speed_active)
        r = repulsion_force(positions_active)
        new_v = clamp_speed(velocities_active + (g + r) * dt)
        new_p = positions_active + new_v * dt

        self.velocities[act] = new_v
        self.positions[act] = new_p

        dist_sq = ((new_p - targets_active) ** 2).sum(axis=1)
        reached = dist_sq < 0.36  # WAYPOINT_THRESHOLD ** 2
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
    n_act = active_positions.shape[0]

    for zid, zone in venue.zones.items():
        xmin, ymin, xmax, ymax = zone.bounds
        mask = ((active_positions[:, 0] >= xmin) & (active_positions[:, 0] <= xmax) &
                (active_positions[:, 1] >= ymin) & (active_positions[:, 1] <= ymax))
        count = int(mask.sum())
        counts[zid] = count
        densities[zid] = count / zone.area_m2
        if count > 0:
            velocities[zid] = float(np.linalg.norm(active_velocities[mask], axis=1).mean())
        else:
            velocities[zid] = 0.0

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
                             active_before: np.ndarray, venue: Venue,
                             _zone_bounds_cache: dict | None = None) -> tuple[dict, dict]:
    """Count active agents entering and leaving each zone in one simulation step."""
    inflow = {zid: 0 for zid in venue.zones}
    outflow = {zid: 0 for zid in venue.zones}
    if not active_before.any():
        return inflow, outflow

    act_pos_before = positions_before[active_before]
    act_pos_after = positions_after[active_before]

    # Use precomputed bounds if available, else compute and cache
    if _zone_bounds_cache is None:
        _zone_bounds_cache = {}
        for zid, zone in venue.zones.items():
            _zone_bounds_cache[zid] = zone.bounds

    for zid, (xmin, ymin, xmax, ymax) in _zone_bounds_cache.items():
        before = ((act_pos_before[:, 0] >= xmin) & (act_pos_before[:, 0] <= xmax) &
                  (act_pos_before[:, 1] >= ymin) & (act_pos_before[:, 1] <= ymax))
        after = ((act_pos_after[:, 0] >= xmin) & (act_pos_after[:, 0] <= xmax) &
                 (act_pos_after[:, 1] >= ymin) & (act_pos_after[:, 1] <= ymax))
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


def create_initial_snapshot(venue: Venue, seed: int = 0,
                           max_agents: int = MAX_AGENTS) -> SimulationSnapshot:
    rng = np.random.default_rng(seed)
    return SimulationSnapshot(
        timestamp=0.0,
        population=Population(max_agents=max_agents),
        venue=copy.deepcopy(venue),
        spawn_acc={gid: 0.0 for gid in venue.gates},
        rng_state=copy.deepcopy(rng.bit_generator.state),
    )


def simulate_from_snapshot(snapshot: SimulationSnapshot, duration_s: float,
                           dt: float = DT,
                           waypoint_overrides: list | None = None,
                           ) -> tuple[list[CrowdState], SimulationSnapshot]:
    """Advance an independent snapshot using its stored RNG state and return its successor.

    Parameters
    ----------
    waypoint_overrides:
        Optional list of ``(start_time, end_time, target_position)`` tuples.
        When active, existing agents are redirected toward *target_position*
        and new agents spawn heading there too.  Agents restore their original
        bottleneck target once the override window ends.
    """
    working = snapshot.clone()
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(working.rng_state)
    history = []
    venue = working.venue
    pop = working.population
    zones = venue.zones
    zone_ids = list(zones.keys())

    # Precompute zone bounds for fast containment checks
    zone_bounds = {}
    for zid, zone in zones.items():
        zone_bounds[zid] = zone.bounds

    flow_entries = {zid: 0 for zid in zone_ids}
    flow_exits = {zid: 0 for zid in zone_ids}
    elapsed_since_record = 0.0
    n_steps = int(duration_s / dt)

    original_bottleneck = tuple(venue.bottleneck_waypoint)
    override_active = False

    for step_i in range(n_steps):
        t = working.timestamp + step_i * dt

        # --- waypoint override logic ----------------------------------------
        if waypoint_overrides:
            current_override = False
            current_target = None
            for o_start, o_end, o_target in waypoint_overrides:
                if o_start <= t < o_end:
                    current_override = True
                    current_target = np.asarray(o_target, dtype=float)
                    break

            if current_override and not override_active:
                active_mask = pop.active
                pop.waypoints[active_mask, 0] = current_target
                venue.bottleneck_waypoint = tuple(current_target)
                override_active = True
            elif not current_override and override_active:
                active_mask = pop.active
                pop.waypoints[active_mask, 0] = original_bottleneck
                venue.bottleneck_waypoint = original_bottleneck
                override_active = False

        # --- spawning -------------------------------------------------------
        for gid, gate in venue.gates.items():
            rate = gate.current_rate(t)
            working.spawn_acc[gid] += rate * dt
            while working.spawn_acc[gid] >= 1.0:
                jitter = rng.normal(0, 0.3, size=2)
                pos = np.array(gate.position) + jitter
                speed = float(rng.normal(1.3, 0.2))
                pop.spawn(pos, venue.route_for_gate(gid), speed)
                working.spawn_acc[gid] -= 1.0

        # --- physics step ---------------------------------------------------
        positions_before = pop.positions.copy()
        active_before = pop.active.copy()
        pop.step(dt)
        entered, exited = compute_zone_transitions(
            positions_before, pop.positions, active_before, venue, zone_bounds
        )
        for zid in zone_ids:
            flow_entries[zid] += entered[zid]
            flow_exits[zid] += exited[zid]
        elapsed_since_record += dt

        # Record after each completed simulated second.
        if (step_i + 1) % 10 == 0:
            record_time = working.timestamp + (step_i + 1) * dt
            # Inline compute_crowd_state for speed
            densities, velocities, counts = {}, {}, {}
            active_positions = pop.positions[pop.active]
            active_velocities = pop.velocities[pop.active]
            n_act = active_positions.shape[0]
            for zid, (xmin, ymin, xmax, ymax) in zone_bounds.items():
                mask = ((active_positions[:, 0] >= xmin) & (active_positions[:, 0] <= xmax) &
                        (active_positions[:, 1] >= ymin) & (active_positions[:, 1] <= ymax))
                count = int(mask.sum())
                counts[zid] = count
                zone_area = (xmax - xmin) * (ymax - ymin)
                densities[zid] = count / zone_area if zone_area > 0 else 0.0
                if count > 0:
                    velocities[zid] = float(np.linalg.norm(active_velocities[mask], axis=1).mean())
                else:
                    velocities[zid] = 0.0
            zero_flows = {zid: 0.0 for zid in zone_ids}
            history.append(CrowdState(
                timestamp=record_time,
                zone_densities=densities,
                zone_velocities=velocities,
                zone_counts=counts,
                zone_inflow={zid: flow_entries[zid] / elapsed_since_record for zid in zone_ids},
                zone_outflow={zid: flow_exits[zid] / elapsed_since_record for zid in zone_ids},
            ))
            flow_entries = {zid: 0 for zid in zone_ids}
            flow_exits = {zid: 0 for zid in zone_ids}
            elapsed_since_record = 0.0

    # Restore original bottleneck if we ended mid-override.
    if override_active:
        venue.bottleneck_waypoint = original_bottleneck

    final_time = working.timestamp + n_steps * dt
    if not history or not np.isclose(history[-1].timestamp, final_time):
        # Inline final crowd state
        densities, velocities, counts = {}, {}, {}
        active_positions = pop.positions[pop.active]
        active_velocities = pop.velocities[pop.active]
        for zid, (xmin, ymin, xmax, ymax) in zone_bounds.items():
            mask = ((active_positions[:, 0] >= xmin) & (active_positions[:, 0] <= xmax) &
                    (active_positions[:, 1] >= ymin) & (active_positions[:, 1] <= ymax))
            count = int(mask.sum())
            counts[zid] = count
            zone_area = (xmax - xmin) * (ymax - ymin)
            densities[zid] = count / zone_area if zone_area > 0 else 0.0
            if count > 0:
                velocities[zid] = float(np.linalg.norm(active_velocities[mask], axis=1).mean())
            else:
                velocities[zid] = 0.0
        zero_flows = {zid: 0.0 for zid in zone_ids}
        esr = max(elapsed_since_record, 1e-12)
        history.append(CrowdState(
            timestamp=final_time,
            zone_densities=densities,
            zone_velocities=velocities,
            zone_counts=counts,
            zone_inflow={zid: flow_entries[zid] / esr for zid in zone_ids},
            zone_outflow={zid: flow_exits[zid] / esr for zid in zone_ids},
        ))

    working.timestamp = final_time
    working.rng_state = copy.deepcopy(rng.bit_generator.state)
    return history, working


def run_simulation(venue: Venue, duration_s: float = 200.0, dt: float = DT, seed: int = 0,
                   max_agents: int = MAX_AGENTS,
                   waypoint_overrides: list | None = None):
    """Returns (history: list[CrowdState], final_population: Population)."""
    history, final_snapshot = simulate_from_snapshot(
        create_initial_snapshot(venue, seed, max_agents), duration_s, dt,
        waypoint_overrides=waypoint_overrides,
    )
    return history, final_snapshot.population
