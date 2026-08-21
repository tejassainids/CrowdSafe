"""
Simplified social-force model. Two force terms only (goal-seeking + agent
repulsion) — deliberately reduced from a full Helbing model for stability
and build speed. See Technical Specification, Section 1, for the justification.
Wall force is deferred (Section 15 cut list note: not needed for MVP —
convergence-point funneling + repulsion is enough to produce a bottleneck
queue without literal wall collision geometry).
"""
import numpy as np

GOAL_K = 2.0           # relaxation constant for goal-seeking force
REPULSION_A = 2.0       # repulsion magnitude constant (arbitrary units, not literal newtons)
REPULSION_B = 0.3        # repulsion decay length (m)
REPULSION_RADIUS = 2.0    # neighbor interaction cutoff (m) — keeps this O(n^2) but cheap for n<500
AGENT_DIAMETER = 0.6        # combined "personal space" distance (m)
MAX_SPEED = 1.8               # hard velocity clamp — the stability safeguard


def goal_force(positions: np.ndarray, velocities: np.ndarray,
               targets: np.ndarray, desired_speed: np.ndarray) -> np.ndarray:
    direction = targets - positions
    dist = np.linalg.norm(direction, axis=1, keepdims=True)
    dist_safe = np.where(dist < 1e-6, 1e-6, dist)
    desired_velocity = (direction / dist_safe) * desired_speed[:, None]
    return GOAL_K * (desired_velocity - velocities)


def repulsion_force(positions: np.ndarray) -> np.ndarray:
    n = positions.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    diff = positions[:, None, :] - positions[None, :, :]          # (n, n, 2)
    dist = np.linalg.norm(diff, axis=2)                             # (n, n)
    np.fill_diagonal(dist, np.inf)
    within = dist < REPULSION_RADIUS
    dist_safe = np.where(dist < 1e-6, 1e-6, dist)
    magnitude = REPULSION_A * np.exp((AGENT_DIAMETER - dist_safe) / REPULSION_B)
    magnitude = np.where(within, magnitude, 0.0)
    direction = diff / dist_safe[..., None]
    return (direction * magnitude[..., None]).sum(axis=1)


def clamp_speed(velocities: np.ndarray, max_speed: float = MAX_SPEED) -> np.ndarray:
    speed = np.linalg.norm(velocities, axis=1, keepdims=True)
    speed_safe = np.where(speed < 1e-6, 1e-6, speed)
    scale = np.minimum(1.0, max_speed / speed_safe)
    return velocities * scale
