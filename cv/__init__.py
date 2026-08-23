"""CrowdSafe computer-vision module: person detection, tracking, and analytics."""

from cv.bottleneck import BottleneckAnalyzer, BottleneckSnapshot
from cv.config import CVConfig
from cv.pipeline import CrowdSafePipeline
from cv.schemas import FrameResult, TrackResult
from cv.tracking_analytics import AnalyticsSnapshot, TrackingAnalytics
from cv.zones import Zone, ZoneAnalyzer, ZoneSnapshot

__all__ = [
    "AnalyticsSnapshot",
    "BottleneckAnalyzer",
    "BottleneckSnapshot",
    "CVConfig",
    "CrowdSafePipeline",
    "FrameResult",
    "TrackResult",
    "TrackingAnalytics",
    "Zone",
    "ZoneAnalyzer",
    "ZoneSnapshot",
]
