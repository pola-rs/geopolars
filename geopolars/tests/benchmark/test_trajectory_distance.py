"""Benchmarks for end-to-end `geo.trajectory_distance` queries.

Run explicitly with `../.venv/bin/pytest tests/benchmark/test_trajectory_distance.py -m benchmark -s -q`.
Override iteration counts with `GEOPOLARS_BENCH_REPEATS` (integer >= 1, default 5)
and `GEOPOLARS_BENCH_WARMUP` (integer >= 0, default 2).
"""

from __future__ import annotations

import os
import statistics
import time
from collections.abc import Callable

import polars as pl
import pytest

import geopolars as geo
from geopolars.datatypes import LineStringXY

pytestmark = pytest.mark.benchmark()

_CRS = "EPSG:4326"
_MAIN_ROWS = 1000
_POINT_COUNTS = (16, 64)
_STREAMING_ROWS = 5000


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be an integer >= {minimum}, got {raw!r}"
        ) from exc
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}")
    return value


def _trajectory_frame(rows: int, points: int) -> pl.DataFrame:
    """Build deterministic lon/lat `LineStringXY` trajectories `a` and `b`."""
    total = rows * points
    index = pl.int_range(total, eager=True)
    row = index // points
    point = index % points

    lon0 = (row % 340).cast(pl.Float64) - 170.0
    lat0 = (row % 140).cast(pl.Float64) - 70.0
    step = point.cast(pl.Float64)

    vertices = pl.DataFrame(
        {
            "row": row,
            "ax": lon0 + 0.010 * step,
            "ay": lat0 + 0.005 * step,
            "bx": lon0 + 0.050 + 0.009 * step,
            "by": lat0 + 0.030 + 0.006 * step,
        }
    )
    lines = vertices.group_by("row", maintain_order=True).agg(
        pl.struct(pl.col("ax").alias("x"), pl.col("ay").alias("y")).alias("a"),
        pl.struct(pl.col("bx").alias("x"), pl.col("by").alias("y")).alias("b"),
    )
    a = lines.get_column("a").ext.to(LineStringXY(crs=_CRS))
    b = lines.get_column("b").ext.to(LineStringXY(crs=_CRS))
    return pl.DataFrame({"a": a, "b": b})


def _validate_result(result: pl.DataFrame, rows: int) -> None:
    assert result.height == rows
    assert result.width == 1
    series = result.to_series()
    assert series.dtype == pl.Float64
    assert series.null_count() == 0
    assert bool(series.is_finite().all())
    assert float(series.min()) >= 0.0
    assert float(series.max()) > 0.0


def _benchmark_query(
    label: str,
    rows: int,
    query: Callable[[], pl.DataFrame],
) -> None:
    repeats = _env_int("GEOPOLARS_BENCH_REPEATS", 5, 1)
    warmup_runs = _env_int("GEOPOLARS_BENCH_WARMUP", 2, 0)

    result: pl.DataFrame | None = None
    for _ in range(warmup_runs):
        result = query()
    if result is not None:
        _validate_result(result, rows)

    timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = query()
        timings.append(time.perf_counter() - start)
    assert result is not None
    _validate_result(result, rows)

    median_ms = statistics.median(timings) * 1000.0
    rows_per_second = rows / (median_ms / 1000.0)
    print(
        f"[benchmark] {label}: median {median_ms:.3f} ms, "
        f"{rows_per_second:,.1f} rows/s "
        f"(min {min(timings) * 1000.0:.3f} ms, max {max(timings) * 1000.0:.3f} ms; "
        f"{repeats} repeats after {warmup_runs} warmup)"
    )


@pytest.mark.parametrize("distance_type", ["euclidean", "spherical"])
@pytest.mark.parametrize(
    ("rows", "points"),
    [(_MAIN_ROWS, points) for points in _POINT_COUNTS],
    ids=["1000x16", "1000x64"],
)
def test_trajectory_distance_dtw_benchmark(
    distance_type: str,
    rows: int,
    points: int,
) -> None:
    df = _trajectory_frame(rows, points)

    def query() -> pl.DataFrame:
        return df.select(
            geo.trajectory_distance(
                "a", "b", algorithm="dtw", distance_type=distance_type
            )
        )

    _benchmark_query(f"dtw {distance_type} {rows} rows x {points} points", rows, query)


@pytest.mark.may_fail_lazy_schema
@pytest.mark.parametrize("distance_type", ["euclidean", "spherical"])
@pytest.mark.parametrize("mode", ["eager", "streaming"])
def test_trajectory_distance_streaming_vs_eager_benchmark(
    mode: str,
    distance_type: str,
) -> None:
    df = _trajectory_frame(_STREAMING_ROWS, 16)

    if mode == "eager":

        def query() -> pl.DataFrame:
            return df.select(
                geo.trajectory_distance(
                    "a", "b", algorithm="dtw", distance_type=distance_type
                )
            )
    else:

        def query() -> pl.DataFrame:
            return (
                df.lazy()
                .select(
                    geo.trajectory_distance(
                        "a", "b", algorithm="dtw", distance_type=distance_type
                    )
                )
                .collect(engine="streaming")
            )

    _benchmark_query(
        f"dtw {distance_type} {_STREAMING_ROWS} rows x 16 points ({mode})",
        _STREAMING_ROWS,
        query,
    )
