"""Where `distance_method` measures a geometry, and what `distortion` checks there,
as described under `distance_method` and `distortion` on the Common arguments page.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from polars.exceptions import ComputeError

if TYPE_CHECKING:
    from geopolars._typing import DistanceMethod, Distortion
    from geopolars.datatypes import GeoArrowType

Measuring = Literal["lengths", "distances", "areas"]
MeasureOn = Literal["planar", "geodesic"]
Bounds = list[float]


def _resolve_distance_method(
    geometry: GeoArrowType,
    distance_method: DistanceMethod,
    distortion: Distortion,
    measuring: Measuring,
) -> tuple[MeasureOn, Bounds | None]:
    """Where the kernel measures `geometry`, and the region it checks against, if it checks.
    Decided in Rust, which also words the error for a CRS `distortion="check"` refuses.
    """
    method, region, refused = geometry._resolve_distance_method(
        distance_method, distortion, measuring
    )
    if refused is not None:
        raise ComputeError(refused)
    return method, region
