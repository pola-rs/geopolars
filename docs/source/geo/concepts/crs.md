# Coordinate reference systems

Coordinates on their own are just numbers. A **coordinate reference system (CRS)** says what they
actually represent. They could be degrees of longitude and latitude, distance in metres away from
some datum point on a national grid, or feet on a state plane.

In GeoPolars, every geometry _column_ carries its CRS in its data type. This means that the CRS is
the same for every row in that column. This makes it possible for GeoPolars to check it, and pick
the right way to measure before your query runs.

## Declaring a CRS

Most constructors and decoders take a `crs`. It can be anything [PROJ](https://proj.org/) accepts:
an `AUTH:CODE` such as `"EPSG:4326"`, WKT, or PROJJSON. The CRS shows up in the data type of the
column:

{{code_block('geo/concepts/crs','declare',['geo.point'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:declare"
```

A column that has no CRS yet can get one with `set_crs`:

{{code_block('geo/concepts/crs','set_crs',['geo.set_crs'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:set_crs"
```

Setting a CRS like this only applies a label. It trusts that the data you give it is correct, and
does not check or move any coordinate. To this end, `set_crs` refuses a column that already declares
a CRS, as overwriting it would silently imply moving the geometry. Use `force=True` if the label
really is wrong.

So, what do you do if you _do_ actually want to represent a location in another CRS? That's where
_reprojecting_ comes in.

## Reprojecting

`to_crs` moves every coordinate from the column's CRS into another one, using PROJ. The result
declares the new CRS:

{{code_block('geo/concepts/crs','to_crs',['geo.to_crs'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:to_crs"
```

### Accuracy modes

PROJ has multiple ways to move between datums. GeoPolars always uses the most accurate one. The
difference between them can be tens of metres, so if it cannot use the most accurate one, it fails
loudly. To fall back to a less accurate method instead, pass `accuracy="any"` (which is what
GeoPandas does silently).

### Missing grids

Sometimes, this requires a _grid_ (a file of shifts, such as a geoid model between heights above sea
level and above the ellipsoid).

_Getting_ such grids is a little pedantic. We're still figuring this out, as we can't ship large
collections of binary files or download them on the go yet (see
[#371](https://github.com/pola-rs/geopolars/issues/371)).

You can manually do some of this by putting the grid in a directory on `PROJ_DATA`. It has to be in
its older format under its old name, such as `rdtrans2018.gsb` for `nl_nsgi_rdtrans2018.tif`, as
GeoPolars can't read the GeoTIFFs PROJ now publishes yet.

## Geographic and projected

A CRS is either _geographic_ or _projected_.

- A **geographic** CRS, such as EPSG:4326, has longitude and latitude in degrees. Such CRSes can be
  identified with `is_geographic`.
- A **projected** CRS, such as EPSG:28992, lies flat on a plane, usually in metres.

The difference matters when you measure distances between two points. Because the earth is
(approximately) an ellipsoid, a degree east is generally not as long as a degree north. How far away
that is depends on your location! Because of this, measuring degrees as if they lie on a plane gives
numbers that mean very little. A geometry in a geographic CRS is therefore measured _geodesically_
by default, along the ellipsoid of its CRS, which gives metres. A geometry in a projected CRS, or
without one, is measured on the plane, in whatever unit its coordinates have. That is close for a
CRS made for measuring, such as a UTM zone or a national grid, but not for Web Mercator (EPSG:3857),
which stretches distances away from the equator. It's probably better to pass
`distance_method="geodesic"` there!

For example, these are the _planar_ (in degrees) and _geodesic_ (in metres, on the ellipsoid)
distances between Amsterdam and Utrecht:

{{code_block('geo/concepts/crs','measure',['geo.distance'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:measure"
```

Amsterdam and Utrecht are 34 kilometres apart, or 0.35 degrees planar.

So why would you use a planar method in a projected CRS at all? Why not just always use the geodesic
method? You guessed it, the answer is speed. The geodesic method is significantly more expensive!
That is why operations like `area`, `length`, and `distance` allow you to choose which distance
metric to use.

Doing the same for these two cities that are very far north shows that this ratio changes. TODO:
Give an example comparing the distance in degrees and km somewhere very far up north.

Measuring an area works on a similar basis. Being length-conserving does not imply being
area-conserving though- that's a separate property!

### Axis order

Conventionally, CRSes list longitude before latitude. Some do it the other way around, such as the
ubiquitous `"EPSG:4326"`. The order of a CRS _does not matter_ for geopolars. Following
[GeoArrow](https://geoarrow.org/extension-types.html), `x` is always the longitude (or easting), and
`y` the latitude (or northing). You never have to swap your coordinates to match a CRS.

## Combining columns

An operation on two geometry columns, such as `distance` or `intersection`, needs both to declare
the same CRS, or neither to declare one. Otherwise it is refused while the plan is built, before any
data is read:

{{code_block('geo/concepts/crs','mismatch',['geo.distance'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:mismatch"
```

Reproject one of them with `to_crs` first.

!!! warning "CRSs are compared by how they are written"

    `"EPSG:4326"` and `"epsg:4326"` are the same CRS to PROJ,
    but GeoPolars compares the label as written, so they count as different.
    Write every CRS the same way, for example always as `"EPSG:<code>"`.

## CRS of expressions

Operations that return geometries keep the CRS of their input. Results that are plain numbers, such
as `area`, or `x` and `y`, have no CRS. Their units might still be implied though!

Using [user-defined functions](../udfs.md), you must be careful to persist or adapt the CRS as
required!

## Crossing the antimeridian

The antimeridian is where longitude jumps from 180° to -180°. A geometry that crosses it can be
written in two ways:

- with longitudes past the edge, such as a line from 178° to 182°, or
- with longitudes in range, such as a line from 178° to -178°. Many tools read this as a line that
  goes the long way round the globe.

`wrap_longitude` brings longitudes that went past the edge back into range. Each vertex moves on its
own, so a geometry that crosses the edge gets torn apart. With `skip_crossing=True`, such a geometry
is left as it is, and only geometries that lie entirely past the edge are moved:

{{code_block('geo/concepts/crs','antimeridian',['geo.wrap_longitude'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:antimeridian"
```

!!! tip "Data from 0° to 360°"

    Some data, such as many climate and ocean grids, runs from 0° to 360° instead.
    EPSG:4326 covers both conventions, so the CRS cannot tell you which one data uses.
    Pass `start=0` to wrap into `[0, 360]` instead.

A bounding box that crosses the antimeridian has `xmin > xmax`. `bounds` gives such a box for
geometries that go past the edge:

{{code_block('geo/concepts/crs','bounds',['geo.bounds'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:bounds"
```

## Coordinates outside the CRS

A CRS also has bounds: a latitude has to lie between -90° and 90°. PROJ cannot transform a place
that does not exist.

`is_valid_geoarrow` and `is_valid_ogc` check the bounds when you pass `out_of_bounds` (see
[validity](validity.md)). `fix_out_of_bounds` drops or clamps the coordinates that lie outside them.

## GeoParquet

How a GeoParquet file stores the CRS of each geometry column, and what that means when you write or
read one, is described under [CRS](../io.md#crs) on the reading and writing page.

## Heights

Like `x` and `y`, a `z` value could means anything on its own. It could be a height above the
ellipsoid, a height above sea level (as given by a geoid), or a depth. The unit is up for grabs too.
It could be in metres or in feet. The CRS clarifies what this value means, its unit, and its datum
is.

- A 3D CRS, such as `"EPSG:4979"`, has heights above the ellipsoid.
- A compound CRS adds a vertical CRS to a horizontal one. `"EPSG:7415"` combines the Dutch national
  grid with heights above NAP (the Dutch sea level).

Data that has a vertical component, but uses a A plain 2D CRS like `"EPSG:4326"` is treated as being
unknown. Instead of assuming anything, GeoPolars returns an error when an operation needs to know
what `z` means. If you know what your heights are, declare a CRS that says so with `set_crs` (with
`force=True` if needed).

{{code_block('geo/concepts/crs','heights',['geo.set_crs','geo.distance'])}}

```python exec="on" result="text" session="geo/concepts/crs"
--8<-- "python/geo/concepts/crs.py:heights"
```

Operations that ignore `z`, such as `area` or `intersection`, work with any CRS.

### Measuring with heights

Some operations measure height together with horizontal distance, such as the length of a line. They
can only do so with `z` in the same unit as `x` and `y`. Some CRSs measure height in another unit
than the horizontal position, such as `"EPSG:2263+5703"` (feet across, metres up). GeoPolars always
answers in the unit of `x` and `y`, so it first converts `z` to that unit.

These operations again requires a CRS that defines a z-axis to get the unit from. You can rectify
this by setting a CRS as mentioned before, or you can measure without the heights by passing
`include_z=False`.

Planar measurement with `z` also fails when `x` and `y` are longitude and latitude, as metres can't
be added to degrees. Use `distance_method="geodesic"` instead, or pass `include_z=False`.

Without a CRS, GeoPolars assumes that `z` is in the same unit as `x` and `y`.

### Reprojecting heights

`to_crs` can reproject `z` to another vertical datum. This requires both CRSes to be height-aware.
When either one is _not_ height aware (2D CRS), it does not know what units and datum your data
uses, so `to_crs` fails. You can either explicitly declare what your heights are, or keep z
unchanged.

- `allow_projection_with_unscaled_z=True` when the target CRS has no `z`.
- `assume_z_in_target_crs=True` when only the target CRS has `z`, and your heights already match it.
