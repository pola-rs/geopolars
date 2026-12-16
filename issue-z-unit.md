# `include_z` ignores the vertical unit of a compound CRS

## Problem

When a measurement includes `z` (`include_z=True`, the default), the height difference is added to
the horizontal distance as-is: `sqrt(along² + dz²)`. `z` is assumed to be in the horizontal unit
(metres for a geographic CRS, the x/y unit for a projected one). A compound CRS can declare a
different vertical unit, e.g. `EPSG:2263+5703`: NY state plane in US survey feet, NAVD88 height in
metres. That unit is never read, so the result is silently wrong, for both `distance_method`s.

## MRE

```python
import polars as pl
import geopolars as geo

# Two points 10,000 US ft apart horizontally and 1,000 apart vertically,
# on the New York state plane (x/y in US survey feet).
df = pl.DataFrame({"x": [980_000.0, 990_000.0], "y": [200_000.0, 200_000.0], "z": [0.0, 1_000.0]})

for crs in ["EPSG:2263+6360", "EPSG:2263+5703"]:  # NAVD88 height in US ft / in metres
    pts = df.select(p=geo.point("x", "y", z="z", crs=crs))
    pair = pl.DataFrame({"a": pts["p"][0:1], "b": pts["p"][1:2]})
    for method in ["geodesic", "planar"]:
        d = pair.select(geo.distance("a", "b", distance_method=method)).item()
        print(f"{crs:<15} {method:<9} {d:.1f}")
```

Output:

```
EPSG:2263+6360  geodesic  10049.9
EPSG:2263+6360  planar    10049.9
EPSG:2263+5703  geodesic  10049.9
EPSG:2263+5703  planar    10049.9
```

Expected for `EPSG:2263+5703`: 1,000 m = 3,280.8 US ft, so `sqrt(10000² + 3280.8²) ≈ 10524.4`
(in US ft, the unit of x/y).

## Cause

- Geodesic: `GeodeticCrs::of` (`geopolars/src/proj/mod.rs`) only reads
  `meters_per_horizontal_unit`, and `GeodesicMetric::segment` (`geopolars-compute/src/metric.rs`)
  adds the raw `dz`.
- Planar: `Planar::segment` (`geopolars-compute/src/native/distance.rs`) adds raw `dx`, `dy`, `dz`.
  Fine when the CRS has no unit to read, but a compound CRS does say what `z` is in.

Every caller of `segment::<true>` is affected: `distance`, `length`
(`geopolars-compute/src/native/length.rs`), and centroid's 3D weighing
(`geopolars-compute/src/native/centroid.rs`).

## Proposed fix

Read the vertical unit of a compound CRS (from its vertical sub-CRS) next to the horizontal one,
and scale `dz` into the horizontal unit before combining. When the CRS declares no `z` (2D), keep
today's behaviour, assuming `z` is in the horizontal unit, and document it under `include_z`.
