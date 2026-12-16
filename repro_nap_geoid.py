"""`to_crs` silently drops the geoid correction when PROJ lacks the geoid grid.

EPSG:7415 is Amersfoort / RD New + NAP height (orthometric, on the geoid).
EPSG:4979 is WGS 84 3D (ellipsoidal height).
Around Amersfoort, NAP 0 m lies roughly 40+ m above the ellipsoid, so the z should change by that much.
PROJ needs nl_nsgi_nlgeo2018.tif for that. Without it, PROJ falls back to a "ballpark vertical
transformation" that keeps z as it is, and GeoPolars passes that on without an error.
"""

import polars as pl

import geopolars as geo

df = pl.DataFrame({"x": [155_000.0], "y": [463_000.0], "z": [0.0]})  # Amersfoort, 0 m NAP
nap = df.select(g=geo.point("x", "y", z="z", crs="EPSG:7415"))

out = nap.select(geo.to_crs("g", "EPSG:4979")).item()
print("GeoPolars EPSG:7415 -> EPSG:4979:", out)

# Cross-check: PROJ (through pyproj) lists the operations it would rather use, and their missing grids.
try:
    from pyproj.transformer import TransformerGroup
except ImportError:
    pass
else:
    group = TransformerGroup("EPSG:7415", "EPSG:4979", always_xy=True)
    print("PROJ picks:      ", group.transformers[0].description)
    for op in group.unavailable_operations:
        print("needs, missing:  ", [grid.short_name for grid in op.grids], "for", op.name)

# Expected: an error saying the grid is missing, or z of roughly 40+ m.
assert out["z"] != 0.0, "BUG: z stayed 0.0, the NAP -> ellipsoid correction was silently skipped"
