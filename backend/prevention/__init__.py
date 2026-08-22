"""Counterfactual prevention planning on top of the CrowdSafe simulation."""

from .engine import build_dangerous_snapshot, recommend_intervention

__all__ = ["build_dangerous_snapshot", "recommend_intervention"]
