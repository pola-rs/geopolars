"""A chunk of only nulls, which skips the kernel, in between ordinary chunks."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_series_equal

from geopolars import geo
from geopolars.datatypes import MultiPolygonXY

_XY_RINGS = pl.List(pl.List(pl.Struct({"x": pl.Float64, "y": pl.Float64})))
_SQUARE = [{"x": x, "y": y} for x, y in [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]]


def _multipolygons(*multis: list | None) -> pl.Series:
    storage = pl.Series("multi", list(multis), dtype=pl.List(_XY_RINGS))
    return storage.ext.to(MultiPolygonXY())


@pytest.mark.parametrize(
    "expression",
    [
        geo.area,
        geo.is_empty,
        geo.count_coordinates,
        geo.reverse,
        geo.exterior,
        geo.bounds,
    ],
)
def test_matches_the_rechunked_column(
    expression: Callable[[str], pl.Expr],
) -> None:
    chunks = [
        _multipolygons([[_SQUARE]], None),
        _multipolygons(None, None),
        _multipolygons([], [[_SQUARE], [_SQUARE]]),
    ]
    df = pl.DataFrame(pl.concat(chunks, rechunk=False))
    assert df.n_chunks() == 3

    got = df.select(expression("multi")).to_series()

    expected = df.rechunk().select(expression("multi")).to_series()
    assert_series_equal(got, expected)
    assert got.is_null().to_list() == [False, True, True, True, False, False]
