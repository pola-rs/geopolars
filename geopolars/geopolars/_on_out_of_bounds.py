"""`on_out_of_bounds` and `crs_bounds`, as `area`, `distance`, and `length` share them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from geopolars._typing import OnOutOfBounds
from geopolars._utils import validate_one_of
from geopolars.fix_out_of_bounds import CrsBounds, _bounds

if TYPE_CHECKING:
    from geopolars.datatypes import GeoArrowType


def _validate(on_out_of_bounds: OnOutOfBounds, crs_bounds: CrsBounds) -> None:
    validate_one_of("on_out_of_bounds", on_out_of_bounds, OnOutOfBounds)
    validate_one_of("crs_bounds", crs_bounds, CrsBounds)


def _kwargs(
    geometry: GeoArrowType,
    *,
    distance_method: Literal["planar", "geodesic"],
    on_out_of_bounds: OnOutOfBounds,
    crs_bounds: CrsBounds,
) -> dict[str, object]:
    """The plugin kwargs `bounds` and `on_out_of_bounds`, with `"auto"` resolved."""
    if on_out_of_bounds == "auto":
        on_out_of_bounds = "ignore" if distance_method == "planar" else "error"
    # PROJ is only asked for the bounds when they are checked.
    bounds = None if on_out_of_bounds == "ignore" else _bounds(geometry, crs_bounds)
    return {"bounds": bounds, "on_out_of_bounds": on_out_of_bounds}
