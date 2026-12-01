"""Which method `distance_method="strict"` and `"adaptive"` measure a geometry with,
as described under `distance_method` on the Common arguments page.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from polars.exceptions import ComputeError

if TYPE_CHECKING:
    from geopolars._typing import DistanceMethod
    from geopolars.datatypes import GeoArrowType

Measuring = Literal["lengths", "areas"]
Region = tuple[float, float, float, float]


def _resolve_distance_method(
    geometry: GeoArrowType, distance_method: DistanceMethod, measuring: Measuring
) -> tuple[DistanceMethod, Region | None]:
    """The method the kernel measures `geometry` with, and the region it checks against.
    `"strict"` and `"adaptive"` only stay, with a region, in a projected CRS that has one.
    """
    if distance_method in ("planar", "geodesic"):
        return distance_method, None
    if not geometry._declares_crs():
        return "planar", None
    kind, region = geometry._low_distortion_region(measuring)
    if kind == "within":
        return distance_method, region
    if kind == "unbounded":
        return "planar", None
    if kind == "not_projected" or distance_method == "adaptive":
        return "geodesic", None
    if kind == "no_area_of_use":
        reason = (
            "PROJ knows no area of use for its CRS, to check the coordinates against"
        )
    else:
        reason = f"its CRS distorts {measuring} by more than 0.5% everywhere in its area of use"
    msg = (
        f'`distance_method="strict"` cannot measure {geometry!r} on the plane, as {reason};'
        ' pass `distance_method="adaptive"` or `"geodesic"` to measure along the ellipsoid,'
        ' or `"planar"` to measure on the plane anyway'
    )
    raise ComputeError(msg)
