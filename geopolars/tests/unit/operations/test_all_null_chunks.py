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


def _chunked_multipolygons(name: str) -> pl.Series:
    chunks = [
        _multipolygons([[_SQUARE]], None, name=name),
        _multipolygons(None, None, name=name),
        _multipolygons([], [[_SQUARE], [_SQUARE]], name=name),
    ]
    return pl.concat(chunks, rechunk=False)


def _chunked_points(name: str) -> pl.Series:
    chunks = [
        _points(name, (0, 0), None),
        _points(name, None, None),
        _points(name, (1, 1), (2, 2)),
    ]
    return pl.concat(chunks, rechunk=False)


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
    df = pl.DataFrame(_chunked_multipolygons("multi"))
    assert df.n_chunks() == 3

    got = df.select(expression("multi")).to_series()

    expected = df.rechunk().select(expression("multi")).to_series()
    assert_series_equal(got, expected)
    assert got.is_null().to_list() == [False, True, True, True, False, False]


def test_pairs_match_the_rechunked_columns() -> None:
    b = _points("b", (3, 4), (0, 0), (0, 0), (0, 0), (1, 1), (2, 2))
    df = pl.DataFrame([_chunked_points("a"), b])
    assert df["a"].n_chunks() == 3

    got = df.select(geo.distance("a", "b")).to_series()

    expected = df.rechunk().select(geo.distance("a", "b")).to_series()
    assert_series_equal(got, expected)
    assert got.is_null().to_list() == [False, True, True, True, False, False]


@pytest.mark.parametrize("single_first", [True, False])
@pytest.mark.parametrize(
    ("expression", "chunked", "single"),
    [
        (geo.distance, _chunked_points, _points("single", (3, 4))),
        *(
            (
                expression,
                _chunked_multipolygons,
                _multipolygons([[_SQUARE]], name="single"),
            )
            for expression in [
                geo.intersection,
                geo.relate,
                geo.shortest_line_between,
                geo.is_topologically_equal,
                geo.hausdorff_line_between,
            ]
        ),
    ],
    ids=[
        "distance",
        "intersection",
        "relate",
        "shortest_line_between",
        "is_topologically_equal",
        "hausdorff_line_between",
    ],
)
def test_a_single_geometry_matches_the_rechunked_column(
    expression: Callable[[pl.Series | pl.Expr, pl.Series | pl.Expr], pl.Expr],
    chunked: Callable[[str], pl.Series],
    single: pl.Series,
    single_first: bool,
) -> None:
    df = pl.DataFrame(chunked("many"))
    assert df.n_chunks() == 3
    args = (single, pl.col("many")) if single_first else (pl.col("many"), single)

    got = df.select(expression(*args)).to_series()

    expected = df.rechunk().select(expression(*args)).to_series()
    assert_series_equal(got, expected)
    assert got.is_null().to_list() == [False, True, True, True, False, False]
