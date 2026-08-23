from __future__ import annotations

from typing import Any

from cv.schemas import FrameResult


def frame_result_to_backend(
    result: FrameResult,
) -> dict[str, Any]:
    """
    Convert the CV pipeline's FrameResult into the
    standardized payload consumed by live_monitoring.
    """

    people = []

    analytics = result.analytics
    analytics_dict = (
        analytics.to_dict()
        if analytics is not None
        and hasattr(analytics, "to_dict")
        else {}
    )

    # -----------------------------------------
    # PERSON-LEVEL OUTPUT
    # -----------------------------------------

    track_lookup = {}

    for track in result.tracks:

        track_id = int(track.track_id)

        x1, y1, x2, y2 = track.bbox

        x = (float(x1) + float(x2)) / 2.0
        y = (float(y1) + float(y2)) / 2.0

        track_lookup[track_id] = track

    analytics_tracks = analytics_dict.get(
        "tracks",
        [],
    )

    for track_data in analytics_tracks:

        track_id = int(
            track_data["track_id"]
        )

        people.append({
            "id": track_id,

            "x": float(
                track_data["center"][0]
            ),

            "y": float(
                track_data["center"][1]
            ),

            "confidence": float(
                track_data["confidence"]
            ),

            "zone_id": (
                track_data["zone_ids"][0]
                if track_data.get("zone_ids")
                else None
            ),

            "speed_px_per_frame": float(
                track_data.get(
                    "speed_px_per_frame",
                    0.0,
                )
            ),

            "direction": str(
                track_data.get(
                    "direction",
                    "STATIONARY",
                )
            ),

            "active": bool(
                track_data.get(
                    "active",
                    True,
                )
            ),
        })

    # Fallback when analytics is disabled.
    if not people:

        for track_id, track in (
            track_lookup.items()
        ):

            x1, y1, x2, y2 = track.bbox

            people.append({
                "id": track_id,

                "x": (
                    float(x1) +
                    float(x2)
                ) / 2.0,

                "y": (
                    float(y1) +
                    float(y2)
                ) / 2.0,

                "confidence": float(
                    track.confidence
                ),

                "zone_id": None,

                "speed_px_per_frame": 0.0,

                "direction": "STATIONARY",

                "active": True,
            })

    # -----------------------------------------
    # ZONE-LEVEL OUTPUT
    # -----------------------------------------

    zones = {}

    for zone in analytics_dict.get(
        "zones",
        [],
    ):

        zone_id = str(
            zone["zone_id"]
        )

        zones[zone_id] = {
            "cctv_count": int(
                zone.get(
                    "people_count",
                    0,
                )
            ),

            "average_speed": float(
                zone.get(
                    "average_speed_px_per_frame",
                    0.0,
                )
            ),

            "dominant_direction": str(
                zone.get(
                    "dominant_direction",
                    "STATIONARY",
                )
            ),

            "relative_density": float(
                zone.get(
                    "relative_density",
                    0.0,
                )
            ),

            "occupancy": str(
                zone.get(
                    "occupancy",
                    "LOW",
                )
            ),

            "track_ids": [
                int(track_id)
                for track_id in zone.get(
                    "track_ids",
                    [],
                )
            ],

            "capacity": zone.get(
                "capacity"
            ),
        }

    # -----------------------------------------
    # BOTTLENECK OUTPUT
    # -----------------------------------------

    bottlenecks = {}

    for item in analytics_dict.get(
        "bottlenecks",
        [],
    ):

        if isinstance(item, dict):

            zone_id = item.get(
                "zone_id"
            )

            if zone_id is not None:

                bottlenecks[
                    str(zone_id)
                ] = item

    for zone_id in zones:

        zones[zone_id][
            "bottleneck"
        ] = bool(
            zone_id in bottlenecks
        )

    # -----------------------------------------
    # FINAL STANDARDIZED PAYLOAD
    # -----------------------------------------

    return {
        "timestamp": (
            None
            if result.timestamp is None
            else float(result.timestamp)
        ),

        "frame_id": int(
            result.frame_id
        ),

        "source": "cctv",

        "frame": {
            "width": result.frame_width,
            "height": result.frame_height,
        },

        "people": people,

        "zones": zones,

        "cctv_summary": {
            "person_count": int(
                result.person_count
            ),

            "crowd_density": float(
                result.crowd_density
            ),

            "occupancy": str(
                result.occupancy_status
            ).upper(),

            "entries": int(
                analytics_dict.get(
                    "entries",
                    0,
                )
            ),

            "exits": int(
                analytics_dict.get(
                    "exits",
                    0,
                )
            ),

            "crowd_trend": str(
                analytics_dict.get(
                    "crowd_trend",
                    "STABLE",
                )
            ).upper(),

            "unique_tracks": int(
                analytics_dict.get(
                    "unique_tracks",
                    0,
                )
            ),
        },
    }