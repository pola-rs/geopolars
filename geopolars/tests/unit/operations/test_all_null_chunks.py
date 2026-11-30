"""A chunk of only nulls, which skips the kernel, in between ordinary chunks."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
import pytest
from polars.testing import assert_series_equal

from geopolars import geo
from geopolars.datatypes import MultiPolygonXY, PointXY

_XY_RINGS = pl.List(pl.List(pl.Struct({"x": pl.Float64, "y": pl.Float64})))
_SQUARE = [{"x": x, "y": y} for x, y in [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]]


def _multipolygons(*multis: list | None, name: str = "multi") -> pl.Series:
    storage = pl.Series(name, list(multis), dtype=pl.List(_XY_RINGS))
    return storage.ext.to(MultiPolygonXY())


def _points(name: str, *points: tuple[float, float] | None) -> pl.Series:
    rows = [None if p is None else {"x": p[0], "y": p[1]} for p in points]
    dtype = pl.Struct({"x": pl.Float64, "y": pl.Float64})
    return pl.Series(name, rows, dtype=dtype).ext.to(PointXY())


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


def _distance_pairs() -> pl.DataFrame:
    chunks = [_points("a", (0, 0), None), _points("a", None, None), _points("a", (1, 1), (2, 2))]
    b = _points("b", (3, 4), (0, 0), (0, 0), (0, 0), (1, 1), (2, 2))
    return pl.DataFrame([pl.concat(chunks, rechunk=False), b])


def _intersection_pairs() -> pl.DataFrame:
    chunks = [
        _multipolygons([[_SQUARE]], None, name="a"),
        _multipolygons(None, None, name="a"),
        _multipolygons([], [[_SQUARE], [_SQUARE]], name="a"),
    ]
    b = _multipolygons(*[None] * 6, name="b")
    return pl.DataFrame([pl.concat(chunks, rechunk=False), b])


@pytest.mark.parametrize(
    ("expression", "pairs", "nulls"),
    [
        (geo.distance, _distance_pairs, [False, True, True, True, False, False]),
        (geo.intersection, _intersection_pairs, [True] * 6),
    ],
)
def test_pairs_match_the_rechunked_columns(
    expression: Callable[[str, str], pl.Expr],
    pairs: Callable[[], pl.DataFrame],
    nulls: list[bool],
) -> None:
    df = pairs()
    assert df["a"].n_chunks() == 3

    got = df.select(expression("a", "b")).to_series()

    expected = df.rechunk().select(expression("a", "b")).to_series()
    assert_series_equal(got, expected)
    assert got.is_null().to_list() == nulls
