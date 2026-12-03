"""Where `distance_method` measures a geometry, and what `distortion` checks there,
as described under `distance_method` and `distortion` on the Common arguments page.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from geopolars._typing import OnDistorted
from geopolars._utils import validate_one_of

if TYPE_CHECKING:
    from geopolars._typing import DistanceMethod
    from geopolars.datatypes import GeoArrowType

Measuring = Literal["lengths", "areas"]
MeasureOn = Literal["planar", "geodesic"]
Bounds = list[float]


@dataclass(frozen=True, kw_only=True)
class DistortionCheck:
    """How far a measurement on the plane of a projected CRS may deviate from the ellipsoid,
    and what happens to a row where it may deviate further.
    See :ref:`distortion <arg-distortion>` on the Common arguments page for both fields.
    """

    # UTM zones stay below 0.1%, but wide conformal grids come close (SWEREF99 TM reaches 0.38%, NZTM 0.42%).
    max_distortion: float = 0.005
    on_distorted: OnDistorted = "error"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_distortion) and self.max_distortion > 0):
            msg = f"`max_distortion` must be finite and above 0, got {self.max_distortion!r}"
            raise ValueError(msg)
        validate_one_of("on_distorted", self.on_distorted, OnDistorted)


def validate_distortion(distortion: object) -> None:
    if distortion is not None and not isinstance(distortion, DistortionCheck):
        msg = f"`distortion` must be a `DistortionCheck` or None, got {distortion!r}"
        raise TypeError(msg)


def _resolve_distance_method(
    geometry: GeoArrowType,
    distance_method: DistanceMethod,
    distortion: DistortionCheck | None,
    measuring: Measuring,
) -> tuple[MeasureOn, Bounds | None]:
    """See `GeoArrowType._resolve_distance_method`."""
    return geometry._resolve_distance_method(distance_method, distortion, measuring)


def _measure_on_kwarg(
    measure_on: MeasureOn, region: Bounds | None, distortion: DistortionCheck | None
) -> MeasureOn | dict[str, dict[str, Any]]:
    """The `measure_on` kwarg of the kernels, see `MeasureOn` in `src/expr/distance.rs`.
    There is only a region to check against with a `DistortionCheck`.
    """
    if region is None or distortion is None:
        return measure_on
    return {
        "checked": {
            "region": region,
            "on_outside": distortion.on_distorted,
            "max_distortion": distortion.max_distortion,
        }
    }
