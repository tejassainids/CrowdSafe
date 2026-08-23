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
REPULSION_RADIUS_SQ = REPULSION_RADIUS * REPULSION_RADIUS
AGENT_DIAMETER = 0.6        # combined "personal space" distance (m)
MAX_SPEED = 1.8               # hard velocity clamp — the stability safeguard


def goal_force(positions: np.ndarray, velocities: np.ndarray,
               targets: np.ndarray, desired_speed: np.ndarray) -> np.ndarray:
    direction = targets - positions
    dist_sq = (direction * direction).sum(axis=1, keepdims=True)
    dist_safe = np.where(dist_sq < 1e-12, 1e-12, dist_sq)
    dist = np.sqrt(dist_safe)
    desired_velocity = (direction / dist) * desired_speed[:, None]
    return GOAL_K * (desired_velocity - velocities)


def repulsion_force(positions: np.ndarray) -> np.ndarray:
    n = positions.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    diff = positions[:, None, :] - positions[None, :, :]
    dist_sq = (diff * diff).sum(axis=2)
    np.fill_diagonal(dist_sq, np.inf)
    mask = dist_sq < REPULSION_RADIUS_SQ
    if not mask.any():
        return np.zeros((n, 2), dtype=positions.dtype)
    dist = np.sqrt(np.where(dist_sq < 1e-12, 1e-12, dist_sq))
    magnitude = np.zeros_like(dist)
    magnitude[mask] = REPULSION_A * np.exp((AGENT_DIAMETER - dist[mask]) / REPULSION_B)
    direction = diff / dist[..., None]
    return (direction * magnitude[..., None]).sum(axis=1)


def clamp_speed(velocities: np.ndarray, max_speed: float = MAX_SPEED) -> np.ndarray:
    speed_sq = (velocities * velocities).sum(axis=1, keepdims=True)
    speed_safe = np.where(speed_sq < 1e-12, 1e-12, speed_sq)
    scale_sq = np.minimum(1.0, (max_speed * max_speed) / speed_safe)
    return velocities * np.sqrt(scale_sq)
