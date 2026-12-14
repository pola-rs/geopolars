<h1 align="center">
  <img src="https://raw.githubusercontent.com/pola-rs/geopolars/main/static/geopolars-logo-transparent.svg" alt="GeoPolars logo" width="600"/>
</h1>

<div align="center">
  <a href="https://pypi.org/project/geopolars/">
    <img src="https://img.shields.io/pypi/v/geopolars.svg" alt="PyPI Latest Release"/>
  </a>
  <a href="https://github.com/pola-rs/geopolars/actions/workflows/test-python.yml">
    <img src="https://github.com/pola-rs/geopolars/actions/workflows/test-python.yml/badge.svg" alt="Python tests"/>
  </a>
  <a href="https://github.com/pola-rs/geopolars/actions/workflows/test-rust.yml">
    <img src="https://github.com/pola-rs/geopolars/actions/workflows/test-rust.yml/badge.svg" alt="Rust tests"/>
  </a>
  <a href="https://github.com/pola-rs/geopolars/blob/main/LICENSE">
    <img src="https://img.shields.io/pypi/l/geopolars.svg" alt="License"/>
  </a>
</div>

<p align="center">
  <b>Documentation</b>:
  <a href="https://github.com/pola-rs/geopolars/tree/main/geopolars/docs/source/reference">Python</a>
  |
  <a href="https://github.com/pola-rs/geopolars/tree/main/docs/source/geo">User guide</a>
</p>

## GeoPolars: geospatial data types and operations for Polars

GeoPolars adds first-class geospatial data types to Polars. On top of being compatible with many
existing Polars functionality, these data types also come with a suite of geo-specific expressions.
They are regular Polars expressions, so they work in lazy queries and the streaming engine like any
other.

- **Native geometry types**: points, line strings, polygons and their multi forms, in 2D, with `z`
  and with `m`, stored as [GeoArrow](https://geoarrow.org/).
- **Checked at plan time**: a mismatched type or an unsupported operation is refused while the query
  is built, not halfway through running it.
- **CRS-aware**: every geometry column carries its CRS. Reprojection is backed by PROJ, and area and
  distance are measured on their ellipsoid for longitude/latitude.
- **GeoParquet**: read and write it with Polars' own Parquet readers and writers.

To learn more, read the
[user guide](https://github.com/pola-rs/geopolars/tree/main/docs/source/geo).

## GeoPolars in action

To get a feel for how GeoPolars works. This should be pretty familiar for anyone who's worked with
Polars before!

### Native geometry types

Points, line strings, polygons and their multi forms live in the same columnar memory as the rest of
your data, and carry their CRS in their type:

```python
import polars as pl

import geopolars as geo

cities = pl.DataFrame({
    "city": ["Amsterdam", "Paris", "Berlin"],
    "lon": [4.90, 2.35, 13.40],
    "lat": [52.37, 48.86, 52.52],
}).with_columns(
    location=geo.point("lon", "lat", crs="EPSG:4326"),
)
print(cities)
```

```text
shape: (3, 4)
┌───────────┬──────┬───────┬──────────────────────────┐
│ city      ┆ lon  ┆ lat   ┆ location                 │
│ ---       ┆ ---  ┆ ---   ┆ ---                      │
│ str       ┆ f64  ┆ f64   ┆ ext[point[xy] EPSG:4326] │
╞═══════════╪══════╪═══════╪══════════════════════════╡
│ Amsterdam ┆ 4.9  ┆ 52.37 ┆ {4.9,52.37}              │
│ Paris     ┆ 2.35 ┆ 48.86 ┆ {2.35,48.86}             │
│ Berlin    ┆ 13.4 ┆ 52.52 ┆ {13.4,52.52}             │
└───────────┴──────┴───────┴──────────────────────────┘
```

### CRS-aware by default

Measure on the ellipsoid or on the plane, and reproject with PROJ. Mixing two coordinate systems is
refused:

```python
trip = pl.DataFrame({
    "from_lon": [4.90], "from_lat": [52.37],  # Amsterdam
    "to_lon": [2.35], "to_lat": [48.86],      # Paris
}).select(
    start=geo.point("from_lon", "from_lat", crs="EPSG:4326"),
    end=geo.point("to_lon", "to_lat", crs="EPSG:4326"),
)

trip.select(
    meters=pl.col("start").geo.distance("end"),  # on the ellipsoid
    degrees=pl.col("start").geo.distance("end", distance_method="planar"),
)
# meters: 430081.43, degrees: 4.34

trip.select(pl.col("start").geo.to_crs("EPSG:28992").geo.distance("end"))
# ValueError: the points declare different CRSs, EPSG:28992 and EPSG:4326;
# use `to_crs` to bring one onto the other first
```

### Fast, and streaming

Simple operations run natively on the Arrow data, the more nuanced ones on GEOS. They are regular
Polars expressions, so they also run on the streaming engine:

```python
amsterdam = geo.point(pl.lit(4.90), pl.lit(52.37), crs="EPSG:4326")

nearby = (
    pl.scan_parquet("pings.parquet")
    .with_columns(location=geo.point("lon", "lat", crs="EPSG:4326"))
    .filter(pl.col("location").geo.distance(amsterdam) < 50_000)  # meters
    .collect(engine="streaming")
)
```

### Checked at plan time

A mismatched type or an unsupported operation is rejected while the query is built, before a single
row is read:

```python
query = (
    pl.scan_parquet("pings.parquet")
    .with_columns(location=geo.point("lon", "lat", crs="EPSG:4326"))
    .with_columns(area=pl.col("location").geo.area())  # a point has no area
)

query.collect_schema()
# TypeError: area does not accept a `geoarrow.point` column, got:
# PointXY(meta={"crs":"EPSG:4326"}); pass `allow_non_polygons=True`
# to give it an area of 0.0
```

### GeoParquet

Read and write it with Polars' own Parquet readers and writers:

```python
import os
os.environ["POLARS_GEOPARQUET_WRITE"] = "1.1"  # writing GeoParquet is opt-in

# GeoParquet stores the CRS as PROJJSON
cities.with_columns(geo.crs_to_projjson("location")).write_parquet("cities.parquet")

pl.scan_parquet("cities.parquet").filter(pl.col("city") != "Paris").collect()
```

## Installation

Install the latest GeoPolars version with:

```sh
pip install polars[geo]
```

GeoPolars is before 1.0: expect breaking changes between releases. See
[installation](https://github.com/pola-rs/geopolars/blob/main/docs/source/geo/installation.md) in
the user guide for what it requires and comes with.

<details>
<summary><b>Compile GeoPolars from source</b></summary>

1. Install the latest [Rust compiler](https://www.rust-lang.org/tools/install) and
   [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Install a toolchain for the bundled PROJ and GEOS:
   - a C++ compiler and CMake, for both.
   - SQLite, both the library and the `sqlite3` binary, for PROJ only. On Debian or Ubuntu:
     `sudo apt-get install build-essential cmake sqlite3 libsqlite3-dev`.
3. From the root of the repository, choose one of the following:
   - `make install`, an unoptimised build, with fast compile times.
   - `make install-release`, an optimised build, with long compile times.

Both set up a virtual environment in `.venv` with GeoPolars installed. Run `make help` to see the
other targets.

</details>

## Contributing

Want to contribute? Read our
[contributing guide](https://github.com/pola-rs/geopolars/blob/main/docs/source/geo/development/contributing/index.md)
and check the [issue tracker](https://github.com/pola-rs/geopolars/issues).

## License

GeoPolars is licensed under the
[MIT License](https://github.com/pola-rs/geopolars/blob/main/LICENSE) (SPDX: `MIT`).
