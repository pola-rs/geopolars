"""Trajectory distances between linestrings (DTW first slice)."""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import polars as pl
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_series_equal

import geopolars as geo
from geopolars.datatypes import PointXY
from tests.unit.conftest import DIMENSIONS

WGS84 = "EPSG:4326"
NAD83 = "EPSG:4269"
GRADS = "EPSG:4807"
WEB_MERCATOR = "EPSG:3857"
MIXED_AXIS_WKT = (
    'GEOGCRS["Mixed",DATUM["World Geodetic System 1984",'
    'ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],'
    'PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],'
    'CS[ellipsoidal,2],AXIS["longitude",east,ORDER[1],'
    'ANGLEUNIT["degree",0.0174532925199433]],'
    'AXIS["latitude",north,ORDER[2],ANGLEUNIT["grad",0.015707963267948967]],'
    'USAGE[SCOPE["unknown"],AREA["World"],BBOX[-90,-180,90,180]]]'
)
# Haversine distance between (1, 0) and (0, 1) on a sphere of radius 6,378,137 m.
DEGREE_DIAGONAL_METRES = 157_425.537_108_412
ONE_DEGREE_METRES = 6_378_137.0 * math.pi / 180.0
TO_CRS = 'to_crs("EPSG:4326")'
SET_CRS = 'set_crs("EPSG:4326")'
SET_CRS_FORCE = 'set_crs("EPSG:4326", force=True)'
EUCLIDEAN = 'distance_type="euclidean"'
NAN = float("nan")
INF = float("inf")

_DIMENSIONS = {"".join(dim.coords): dim for dim in DIMENSIONS}


def _line_strings(
    name: str,
    rows: list[list[tuple[float, ...]] | None],
    axes: str = "xy",
    crs: str | None = None,
) -> pl.Series:
    dim = _DIMENSIONS[axes]
    coords = [
        None
        if row is None
        else [dict(zip(dim.coords, vertex, strict=True)) for vertex in row]
        for row in rows
    ]
    series = pl.Series(
        name, coords, dtype=pl.List(pl.Struct(dict.fromkeys(dim.coords, pl.Float64)))
    )
    return series.ext.to(dim.linestring_dtype(crs=crs))


def _with_metadata(series: pl.Series, metadata: str) -> pl.Series:
    dtype = series.dtype
    other = dtype.ext_from_params(
        dtype._extension_name,
        dtype._geo_storage,
        metadata,  # type: ignore[attr-defined]
    )
    return series.ext.storage().ext.to(other)


def _frame(a: pl.Series, b: pl.Series) -> pl.DataFrame:
    return pl.DataFrame([a, b])


def _pair_values(
    a: pl.Series,
    b: pl.Series,
    *,
    distance_type: str = "euclidean",
    **kwargs: Any,
) -> list[float | None]:
    df = _frame(a, b)
    return (
        df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type=distance_type, **kwargs
            )
        )
        .to_series()
        .to_list()
    )


def _assert_values(actual: list[float | None], expected: list[float | None]) -> None:
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        if want is None:
            assert got is None
        else:
            assert got == pytest.approx(want)


# --- API surface, known values and output shape ---


def test_function_and_method_are_available() -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]])
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]])
    df = _frame(a, b)

    functional = df.select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="euclidean")
    )
    method = df.select(
        pl.col("a").geo.trajectory_distance(
            "b", algorithm="dtw", distance_type="euclidean"
        )
    )

    assert_series_equal(functional.to_series(), method.to_series())
    assert functional.to_series().name == "a"
    assert functional.schema["a"] == pl.Float64


def test_output_is_named_after_the_first_input() -> None:
    df = _frame(
        _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]]),
        _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]]),
    )

    out = df.select(
        geo.trajectory_distance(
            pl.col("a").alias("route"),
            pl.col("b"),
            algorithm="dtw",
            distance_type="euclidean",
        )
    )
    assert out.columns == ["route"]
    assert out.schema["route"] == pl.Float64

    out = df.select(
        pl.col("a")
        .alias("route")
        .geo.trajectory_distance(
            pl.col("b"), algorithm="dtw", distance_type="euclidean"
        )
    )
    assert out.columns == ["route"]


def test_known_euclidean_and_spherical_dtw_values() -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]])
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]])

    assert _pair_values(a, b) == [pytest.approx(math.sqrt(2.0))]

    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=WGS84)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=WGS84)
    assert _pair_values(a, b, distance_type="spherical") == [
        pytest.approx(DEGREE_DIAGONAL_METRES, abs=1e-6)
    ]


def test_one_point_dtw_is_finite() -> None:
    a = _line_strings("a", [[(0.0, 0.0)]])
    b = _line_strings("b", [[(3.0, 4.0)]])
    assert _pair_values(a, b) == [pytest.approx(5.0)]

    a = _line_strings("a", [[(0.0, 0.0)]], crs=WGS84)
    b = _line_strings("b", [[(0.0, 1.0)]], crs=WGS84)
    assert _pair_values(a, b, distance_type="spherical") == [
        pytest.approx(ONE_DEGREE_METRES, abs=1e-6)
    ]


def test_unequal_non_singleton_lengths_are_rejected() -> None:
    a = _line_strings("a", [[(0.0, 0.0)], [(1.0, 0.0)]])
    b = _line_strings("b", [[(0.0, 0.0)], [(0.0, 1.0)], [(1.0, 1.0)]])
    df = pl.DataFrame(a)

    with pytest.raises(ComputeError, match="cannot pair 2 geometries with 3"):
        df.select(
            geo.trajectory_distance("a", b, algorithm="dtw", distance_type="euclidean")
        )


# --- Pairwise and broadcasts ---


def test_pairwise_and_both_broadcast_directions() -> None:
    many = _line_strings(
        "many",
        [
            [(0.0, 0.0), (1.0, 0.0)],
            [(1.0, 0.0), (2.0, 0.0)],
            [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        ],
    )
    one = _line_strings("one", [[(0.0, 0.0)]])
    df = pl.DataFrame(many)
    # One point (0, 0) against each row: DTW sums the vertices' distances.
    expected = [1.0, 3.0, 3.0]

    pairwise = pl.DataFrame(
        {
            "a": many,
            "b": _line_strings(
                "b",
                [
                    [(0.0, 0.0)],
                    [(0.0, 0.0)],
                    [(0.0, 0.0)],
                ],
            ),
        }
    ).select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="euclidean")
    )
    assert pairwise.to_series().to_list() == expected

    left = df.select(
        geo.trajectory_distance("many", one, algorithm="dtw", distance_type="euclidean")
    )
    right = df.select(
        geo.trajectory_distance(one, "many", algorithm="dtw", distance_type="euclidean")
    )
    assert left.to_series().to_list() == expected
    assert right.to_series().to_list() == expected
    assert left.to_series().name == "many"
    assert right.to_series().name == "one"


def test_broadcast_errors_preserve_original_input_side() -> None:
    many_rows = [[(0.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (2.0, 0.0)]]
    invalid_one = _line_strings("one", [[]])
    # At least two rows on the many side ensure a real broadcast, not a pairwise call.
    many = _line_strings("many", many_rows)
    df = pl.DataFrame(many)

    with pytest.raises(ComputeError, match="SecondInput"):
        df.select(
            geo.trajectory_distance(
                "many", invalid_one, algorithm="dtw", distance_type="euclidean"
            )
        ).collect()

    invalid_many = _line_strings("many", [[], [(0.0, 0.0), (1.0, 0.0)]])
    valid_one = _line_strings("one", [[(0.0, 0.0)]])
    df = pl.DataFrame(invalid_many)
    with pytest.raises(ComputeError, match="FirstInput"):
        df.select(
            geo.trajectory_distance(
                "many", valid_one, algorithm="dtw", distance_type="euclidean"
            )
        ).collect()

    # Left-hand broadcast: the many side is the second input.
    many_second = _line_strings("many", [[], [(0.0, 0.0), (1.0, 0.0)]])
    valid_first = _line_strings("one", [[(0.0, 0.0)]])
    df = pl.DataFrame(many_second)
    with pytest.raises(ComputeError, match="SecondInput"):
        df.select(
            geo.trajectory_distance(
                valid_first, "many", algorithm="dtw", distance_type="euclidean"
            )
        ).collect()

    # Left-hand broadcast: the single side is the first input.
    many = _line_strings("many", many_rows)
    df = pl.DataFrame(many)
    with pytest.raises(ComputeError, match="FirstInput"):
        df.select(
            geo.trajectory_distance(
                invalid_one, "many", algorithm="dtw", distance_type="euclidean"
            )
        ).collect()


# --- Plan-time vs collect-time errors ---


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"algorithm": "sspd", "distance_type": "euclidean"},
            r"`algorithm` must be one of \['dtw'\], got 'sspd'",
        ),
        (
            {"algorithm": "dtw", "distance_type": "geodesic"},
            r"`distance_type` must be one of \['euclidean', 'spherical'\], got 'geodesic'",
        ),
        (
            {"algorithm": "dtw", "distance_type": "euclidean", "on_row_error": "drop"},
            r"`on_row_error` must be one of \['null', 'raise'\], got 'drop'",
        ),
    ],
)
def test_invalid_literals_are_rejected(kwargs: dict[str, str], match: str) -> None:
    df = _frame(
        _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]]),
        _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]]),
    )
    lf = df.lazy()

    with pytest.raises(ValueError, match=match):
        lf.select(geo.trajectory_distance("a", "b", **kwargs)).collect_schema()


def test_non_linestring_is_rejected_at_plan_time() -> None:
    point = pl.Series(
        "point",
        [{"x": 0.0, "y": 0.0}],
        dtype=pl.Struct({"x": pl.Float64, "y": pl.Float64}),
    ).ext.to(PointXY())
    line = _line_strings("line", [[(0.0, 0.0), (1.0, 0.0)]])
    df = pl.DataFrame([point, line])

    with pytest.raises(TypeError, match="linestring"):
        df.lazy().select(
            geo.trajectory_distance(
                "point", "line", algorithm="dtw", distance_type="euclidean"
            )
        ).collect_schema()

    with pytest.raises(TypeError, match="linestring"):
        df.lazy().select(
            geo.trajectory_distance(
                "line", "point", algorithm="dtw", distance_type="euclidean"
            )
        ).collect_schema()


def test_crs_declaration_equality_is_checked_at_plan_time() -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=WGS84)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=NAD83)
    df = _frame(a, b)
    with pytest.raises(ValueError, match="different CRSs"):
        df.lazy().select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect_schema()

    # Only one side declares a CRS.
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]])
    df = _frame(a, b)
    with pytest.raises(ValueError, match="only one"):
        df.lazy().select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect_schema()

    # EPSG:4326 and its PROJJSON spelling are equivalent to PROJ but not by declaration.
    projjson_dtype = pl.DataFrame({"a": a}).select(geo.crs_to_projjson("a"))["a"].dtype
    projjson_metadata = projjson_dtype.ext_metadata()
    assert projjson_metadata is not None
    b = _with_metadata(
        _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]]), projjson_metadata
    )
    df = _frame(a, b)
    with pytest.raises(ValueError, match="different CRSs"):
        df.lazy().select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect_schema()


def test_per_row_failures_happen_at_collect_not_plan_time() -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)], []])
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)], [(0.0, 0.0), (0.0, 1.0)]])
    lf = (
        _frame(a, b)
        .lazy()
        .select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        )
    )

    assert lf.collect_schema() == pl.Schema({"a": pl.Float64})
    with pytest.raises(
        ComputeError, match=r"row \d+ within the output chunk.*FirstInput: Empty"
    ):
        lf.collect()


def test_error_in_later_chunk_reports_chunk_local_row() -> None:
    a = pl.concat(
        [
            _line_strings(
                "a",
                [
                    [(0.0, 0.0), (1.0, 0.0)],
                    [(1.0, 0.0), (2.0, 0.0)],
                ],
            ),
            _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)], []]),
        ],
        rechunk=False,
    )
    b = _line_strings("b", [[(0.0, 0.0)]] * 4)
    assert a.n_chunks() == 2
    df = pl.DataFrame({"a": a, "b": b})

    with pytest.raises(ComputeError) as exc_info:
        df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect()
    message = str(exc_info.value)
    # Row 1 of the second output chunk, not the global row 3.
    assert "row 1 within the output chunk" in message, message
    assert "row 3" not in message, message
    assert "FirstInput: Empty" in message, message


# --- Nulls and per-row error handling ---


def test_null_propagation_on_either_side() -> None:
    a = _line_strings("a", [None, [(0.0, 0.0), (1.0, 0.0)], None])
    b = _line_strings(
        "b",
        [
            [(0.0, 0.0)],
            None,
            [(1.0, 0.0)],
        ],
    )
    assert _pair_values(a, b) == [None, None, None]


def test_null_partner_masks_an_invalid_non_null_row() -> None:
    # Row 0: null `a`, invalid (empty) `b`; row 1: invalid (NaN) `a`, null `b`.
    a = _line_strings("a", [None, [(NAN, 0.0), (1.0, 0.0)]])
    b = _line_strings("b", [[], None])
    assert _pair_values(a, b) == [None, None]

    a = _line_strings("a", [None, [(0.0, 0.0), (1.0, 0.0)]])
    b = _line_strings("b", [[], [(0.0, 0.0)]])
    assert _pair_values(a, b) == [None, 1.0]


def test_null_single_geometry_nulls_every_row() -> None:
    many = _line_strings("many", [[(0.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (2.0, 0.0)]])
    one = _line_strings("one", [None])
    df = pl.DataFrame(many)

    for expr in [
        geo.trajectory_distance(
            "many", one, algorithm="dtw", distance_type="euclidean"
        ),
        geo.trajectory_distance(
            one, "many", algorithm="dtw", distance_type="euclidean"
        ),
    ]:
        out = df.select(expr).to_series()
        assert out.to_list() == [None, None]
        assert out.dtype == pl.Float64


def test_null_single_geometry_masks_invalid_rows_of_many() -> None:
    many = _line_strings("many", [[], [(0.0, 0.0), (1.0, 0.0)]])
    one = _line_strings("one", [None])
    df = pl.DataFrame(many)

    out = df.select(
        geo.trajectory_distance("many", one, algorithm="dtw", distance_type="euclidean")
    )
    assert out.to_series().to_list() == [None, None]


def test_on_row_error_null_masks_only_failing_rows() -> None:
    a = _line_strings(
        "a",
        [
            [(0.0, 0.0), (1.0, 0.0)],
            [],
            [(1.0, 0.0), (2.0, 0.0)],
        ],
    )
    b = _line_strings(
        "b",
        [
            [(0.0, 0.0)],
            [(0.0, 0.0)],
            [(0.0, 0.0)],
        ],
    )
    df = _frame(a, b)

    out = df.select(
        geo.trajectory_distance(
            "a", "b", algorithm="dtw", distance_type="euclidean", on_row_error="null"
        )
    ).to_series()
    _assert_values(out.to_list(), [1.0, None, 3.0])

    out = df.select(
        geo.trajectory_distance(
            "b", "a", algorithm="dtw", distance_type="euclidean", on_row_error="null"
        )
    ).to_series()
    _assert_values(out.to_list(), [1.0, None, 3.0])

    # The same masking in the right-hand broadcast direction.
    one = _line_strings("one", [[(0.0, 0.0)]])
    out = (
        pl.DataFrame(a)
        .select(
            geo.trajectory_distance(
                "a",
                one,
                algorithm="dtw",
                distance_type="euclidean",
                on_row_error="null",
            )
        )
        .to_series()
    )
    _assert_values(out.to_list(), [1.0, None, 3.0])


def test_on_row_error_default_is_raise() -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)], []])
    b = _line_strings("b", [[(0.0, 0.0)], [(0.0, 0.0)]])
    df = _frame(a, b)

    with pytest.raises(
        ComputeError, match=r"row \d+ within the output chunk.*FirstInput: Empty"
    ):
        df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect()

    out = df.select(
        geo.trajectory_distance(
            "a", "b", algorithm="dtw", distance_type="euclidean", on_row_error="null"
        )
    ).to_series()
    assert out.to_list() == [1.0, None]


@pytest.mark.parametrize(
    ("row", "issue"),
    [
        ([], "Empty"),
        ([(NAN, 0.0), (1.0, 0.0)], "NonFiniteCoordinate"),
        ([(0.0, 0.0), (INF, 0.0)], "NonFiniteCoordinate"),
    ],
)
def test_invalid_row_values_are_structured_errors(
    row: list[tuple[float, float]], issue: str
) -> None:
    a = _line_strings("a", [row])
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]])
    df = _frame(a, b)

    with pytest.raises(ComputeError, match=issue):
        df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect()
    out = df.select(
        geo.trajectory_distance(
            "a", "b", algorithm="dtw", distance_type="euclidean", on_row_error="null"
        )
    ).to_series()
    assert out.to_list() == [None]


def test_spherical_latitude_out_of_range_is_structured_error() -> None:
    a = _line_strings("a", [[(0.0, 0.0), (0.0, 91.0)]], crs=WGS84)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=WGS84)
    df = _frame(a, b)

    with pytest.raises(ComputeError, match="LatitudeOutOfRange"):
        df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="spherical"
            )
        ).collect()
    out = df.select(
        geo.trajectory_distance(
            "a",
            "b",
            algorithm="dtw",
            distance_type="spherical",
            on_row_error="null",
        )
    ).to_series()
    assert out.to_list() == [None]

    # The same latitude is fine in Euclidean mode, where y is just a coordinate.
    assert _pair_values(a, b) == [pytest.approx(math.hypot(0.0, 90.0))]


def test_extreme_finite_coordinates_overflow_to_non_finite_error() -> None:
    max_f64 = sys.float_info.max
    a = _line_strings("a", [[(max_f64, 0.0)]])
    b = _line_strings("b", [[(-max_f64, 0.0)]])
    df = _frame(a, b)

    with pytest.raises(ComputeError, match="Non-finite distance result"):
        df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        ).collect()
    out = df.select(
        geo.trajectory_distance(
            "a", "b", algorithm="dtw", distance_type="euclidean", on_row_error="null"
        )
    ).to_series()
    assert out.to_list() == [None]


# --- CRS rules ---


@pytest.mark.parametrize(
    "crs",
    [None, WGS84, WEB_MERCATOR, GRADS],
    ids=["none", "geographic", "projected", "grads"],
)
def test_euclidean_accepts_any_crs_or_none(crs: str | None) -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=crs)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=crs)
    assert _pair_values(a, b) == [pytest.approx(math.sqrt(2.0))]


@pytest.mark.parametrize("crs", [WGS84, NAD83, "EPSG:4326+5773"])
def test_spherical_accepts_geographic_degree_crs(crs: str) -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=crs)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=crs)
    # The spherical model ignores the datum; all of these are the same Haversine.
    assert _pair_values(a, b, distance_type="spherical") == [
        pytest.approx(DEGREE_DIAGONAL_METRES, abs=1e-6)
    ]


@pytest.mark.parametrize(
    ("crs", "expected", "unexpected"),
    [
        (
            None,
            [TO_CRS, SET_CRS, EUCLIDEAN, "known source CRS"],
            [SET_CRS_FORCE],
        ),
        (GRADS, [TO_CRS, EUCLIDEAN], [SET_CRS, SET_CRS_FORCE]),
        (WEB_MERCATOR, [TO_CRS, EUCLIDEAN], [SET_CRS, SET_CRS_FORCE]),
        (
            "not a crs",
            [TO_CRS, SET_CRS_FORCE, EUCLIDEAN, "known source CRS"],
            [SET_CRS],
        ),
    ],
    ids=["no-crs", "grads", "projected", "unreadable"],
)
def test_spherical_rejects_bad_crs_at_plan_time(
    crs: str | None, expected: list[str], unexpected: list[str]
) -> None:
    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=crs)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=crs)
    lf = (
        _frame(a, b)
        .lazy()
        .select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="spherical"
            )
        )
    )

    with pytest.raises(ComputeError) as exc_info:
        lf.collect_schema()
    message = str(exc_info.value)
    for hint in expected:
        assert hint in message, message
    for hint in unexpected:
        assert hint not in message, message


def test_spherical_rejects_opaque_srid_and_mixed_axis_units() -> None:
    opaque = json.dumps({"crs": "4326", "crs_type": "srid"})
    a = _with_metadata(_line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]]), opaque)
    b = _with_metadata(_line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]]), opaque)
    df = _frame(a, b)
    with pytest.raises(ComputeError, match="opaque SRID") as exc_info:
        df.lazy().select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="spherical"
            )
        ).collect_schema()
    message = str(exc_info.value)
    for hint in (TO_CRS, SET_CRS_FORCE, EUCLIDEAN, "known source CRS"):
        assert hint in message, message
    assert SET_CRS not in message, message

    a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=MIXED_AXIS_WKT)
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=MIXED_AXIS_WKT)
    df = _frame(a, b)
    with pytest.raises(ComputeError) as exc_info:
        df.lazy().select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="spherical"
            )
        ).collect_schema()
    message = str(exc_info.value)
    for hint in (TO_CRS, EUCLIDEAN):
        assert hint in message, message
    assert SET_CRS not in message, message
    assert SET_CRS_FORCE not in message, message


def test_set_crs_labels_without_converting_and_to_crs_converts() -> None:
    raw_a = _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]])
    raw_b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]])
    df = _frame(raw_a, raw_b)

    labeled = df.with_columns(
        geo.set_crs("a", WGS84),
        geo.set_crs("b", WGS84),
    )
    assert labeled["a"].ext.storage().to_list() == raw_a.ext.storage().to_list()
    assert labeled["b"].ext.storage().to_list() == raw_b.ext.storage().to_list()
    assert labeled.select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="spherical")
    ).item() == pytest.approx(DEGREE_DIAGONAL_METRES, abs=1e-6)

    # `to_crs` changes the stored coordinates instead of only labelling them.
    labeled_both = pl.DataFrame(
        {
            "a": _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], crs=WGS84),
            "b": _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]], crs=WGS84),
        }
    )
    projected = labeled_both.select(
        geo.to_crs("a", WEB_MERCATOR), geo.to_crs("b", WEB_MERCATOR)
    )
    assert (
        projected["a"].ext.storage().to_list()
        != labeled_both["a"].ext.storage().to_list()
    )
    converted_back = projected.select(geo.to_crs("a", WGS84), geo.to_crs("b", WGS84))
    assert (
        converted_back["a"].ext.storage().to_list()
        != projected["a"].ext.storage().to_list()
    )
    assert converted_back.select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="spherical")
    ).item() == pytest.approx(DEGREE_DIAGONAL_METRES, rel=1e-6)


# --- Dimensions, chunks and alignment ---


@pytest.mark.parametrize(
    ("axes", "vertices"),
    [
        ("xyz", [(0.0, 0.0, 100.0), (1.0, 0.0, -50.0)]),
        ("xym", [(0.0, 0.0, 7.0), (1.0, 0.0, 8.0)]),
        ("xyzm", [(0.0, 0.0, NAN, 9.0), (1.0, 0.0, 99.0, 10.0)]),
    ],
)
def test_z_and_m_are_ignored(axes: str, vertices: list[tuple[float, ...]]) -> None:
    xy = [(vertex[0], vertex[1]) for vertex in vertices]
    a = _line_strings("a", [xy])
    b = _line_strings("b", [[(0.0, 0.0), (0.0, 1.0)]])
    a_dim = _line_strings("a", [vertices], axes=axes)
    b_dim = _line_strings(
        "b",
        [
            [
                (0.0, 0.0) + tuple(float(i) for i in range(len(vertices[0]) - 2)),
                (0.0, 1.0) + tuple(float(i) for i in range(len(vertices[0]) - 2)),
            ]
        ],
        axes=axes,
    )
    assert _pair_values(a_dim, b, distance_type="euclidean") == _pair_values(
        a, b, distance_type="euclidean"
    )
    assert _pair_values(a, b_dim) == _pair_values(a, b)
    assert _pair_values(a_dim, b_dim) == _pair_values(a, b)


def test_cross_dimension_pairs_are_accepted() -> None:
    cases = [
        ("xy", "xyz", [(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0, 5.0), (0.0, 1.0, 6.0)]),
        (
            "xym",
            "xyzm",
            [(0.0, 0.0, 1.0), (1.0, 0.0, 2.0)],
            [(0.0, 0.0, 3.0, 4.0), (0.0, 1.0, 5.0, 6.0)],
        ),
        (
            "xyz",
            "xyzm",
            [(0.0, 0.0, 1.0), (1.0, 0.0, 2.0)],
            [(0.0, 0.0, 3.0, 4.0), (0.0, 1.0, 5.0, 6.0)],
        ),
    ]
    for axes_a, axes_b, row_a, row_b in cases:
        a = _line_strings("a", [row_a], axes=axes_a)
        b = _line_strings("b", [row_b], axes=axes_b)
        assert _pair_values(a, b) == [pytest.approx(math.sqrt(2.0))]


def test_misaligned_chunks_match_rechunked() -> None:
    rows = [
        [(0.0, 0.0), (1.0, 0.0)],
        [(0.0, 0.0), (0.0, 1.0)],
        [(1.0, 0.0), (2.0, 0.0)],
        [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        [(2.0, 2.0)],
    ]
    other_rows = [[(0.0, 0.0)]] * 5
    a = pl.concat(
        [
            _line_strings("a", rows[:2]),
            _line_strings("a", rows[2:3]),
            _line_strings("a", rows[3:]),
        ],
        rechunk=False,
    )
    b = pl.concat(
        [
            _line_strings("b", other_rows[:1]),
            _line_strings("b", other_rows[1:]),
        ],
        rechunk=False,
    )
    assert a.n_chunks() == 3
    assert b.n_chunks() == 2
    df = pl.DataFrame({"a": a, "b": b})

    got = df.select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="euclidean")
    ).to_series()
    expected = (
        df.rechunk()
        .select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        )
        .to_series()
    )
    assert_series_equal(got, expected)
    # DTW against the one-point origin: sums the vertices' distances to it.
    _assert_values(got.to_list(), [1.0, 1.0, 3.0, 3.0, math.hypot(2.0, 2.0)])


def test_cross_dimension_misaligned_chunks_match_rechunked() -> None:
    a = pl.concat(
        [
            _line_strings("a", [[(0.0, 0.0), (1.0, 0.0)]], axes="xy"),
            _line_strings("a", [[(0.0, 0.0), (0.0, 2.0)]], axes="xy"),
        ],
        rechunk=False,
    )
    b = _line_strings(
        "b",
        [[(0.0, 0.0, 5.0, 6.0)], [(0.0, 1.0, 7.0, 8.0)]],
        axes="xyzm",
    )
    assert a.n_chunks() == 2
    df = pl.DataFrame({"a": a, "b": b})

    got = df.select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="euclidean")
    ).to_series()
    expected = (
        df.rechunk()
        .select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        )
        .to_series()
    )
    assert_series_equal(got, expected)
    # Row 0: [(0, 0), (1, 0)] against (0, 0) sums to 1.0.
    # Row 1: [(0, 0), (0, 2)] against (0, 1) sums to 2.0, with z/m ignored.
    _assert_values(got.to_list(), [1.0, 2.0])


def test_all_null_chunks_and_all_null_broadcast_side() -> None:
    rows = [
        [(0.0, 0.0), (1.0, 0.0)],
        [(0.0, 0.0), (0.0, 1.0)],
    ]
    a = pl.concat(
        [
            _line_strings("a", rows),
            _line_strings("a", [None, None]),
            _line_strings("a", rows),
        ],
        rechunk=False,
    )
    b = _line_strings("b", [[(0.0, 0.0)]] * 6)
    assert a.n_chunks() == 3
    df = pl.DataFrame({"a": a, "b": b})

    got = df.select(
        geo.trajectory_distance("a", "b", algorithm="dtw", distance_type="euclidean")
    ).to_series()
    expected = (
        df.rechunk()
        .select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type="euclidean"
            )
        )
        .to_series()
    )
    assert_series_equal(got, expected)
    _assert_values(got.to_list(), [1.0, 1.0, None, None, 1.0, 1.0])

    # All-null chunks on the many side against a single geometry.
    many = pl.concat(
        [
            _line_strings("many", rows),
            _line_strings("many", [None, None]),
        ],
        rechunk=False,
    )
    one = _line_strings("one", [[(0.0, 0.0)]])
    out = pl.DataFrame(many).select(
        geo.trajectory_distance("many", one, algorithm="dtw", distance_type="euclidean")
    )
    _assert_values(out.to_series().to_list(), [1.0, 1.0, None, None])

    # The single geometry itself is null: every row is null.
    null_one = _line_strings("one", [None])
    out = pl.DataFrame(_line_strings("many", rows)).select(
        geo.trajectory_distance(
            "many", null_one, algorithm="dtw", distance_type="euclidean"
        )
    )
    assert out.to_series().to_list() == [None, None]
