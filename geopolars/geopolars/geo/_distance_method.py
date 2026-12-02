"""Where `distance_method` measures a geometry, and what `distortion` checks there,
as described under `distance_method` and `distortion` on the Common arguments page.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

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
    Decided in Rust.
    """
    return geometry._resolve_distance_method(distance_method, distortion, measuring)
