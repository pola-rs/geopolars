"""Which method `distance_method="strict"` measures a geometry with,
as described under `distance_method` on the Common arguments page.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from polars.exceptions import ComputeError

if TYPE_CHECKING:
    from geopolars._typing import DistanceMethod
    from geopolars.datatypes import GeoArrowType

Measuring = Literal["lengths", "distances", "areas"]
Bounds = list[float]


def _resolve_distance_method(
    geometry: GeoArrowType, distance_method: DistanceMethod, measuring: Measuring
) -> tuple[DistanceMethod, Bounds | None]:
    """The method the kernel measures `geometry` with, and the region it checks against.
    `"strict"` only stays, with a region, in a projected CRS that has one.
    Decided in Rust, which also words the error for a CRS `"strict"` cannot measure in.
    """
    method, region, refused = geometry._resolve_distance_method(
        distance_method, measuring
    )
    if refused is not None:
        raise ComputeError(refused)
    return method, region
