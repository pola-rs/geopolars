# Tier per operation

Here is an overview of whcih which tier each operation uses, per geometry type. All dimensions of a
geometry share a column.

- `A`: a native kernel. Kernels that call PROJ count as native.
- `B`: forwarded to an external library: GEOS, unless a footnote names another.
- `C`: composed of Polars expressions, or of other operations.
- `R`: returns the input unchanged.
- `M`: returns a fixed value, given in a footnote.
- `-`: refuses that geometry type.

A cell with a slash, e.g. `A/B`, switches tier on a parameter, the CRS or the dtype, decided at plan
time. Footnotes clarify which condition gives which tier. A footnote on the operation name indicates
it applies to the whole row.

| Operation                            | Point           | LineString      | Polygon         | MultiPoint  | MultiLineString | MultiPolygon    |
| ------------------------------------ | --------------- | --------------- | --------------- | ----------- | --------------- | --------------- |
| `area`[^1]                           | -/M[^2]         | -/M[^2]         | A/B[^3][^4][^5] | -/M[^2]     | -/M[^2]         | A/B[^3][^4][^5] |
| `length`[^1]                         | -/M[^6]         | A/B[^7][^4][^5] | -/M[^6]         | -/M[^6]     | A/B[^7][^4][^5] | -/M[^6]         |
| `centroid`[^1]                       | R               | A/-[^8]         | A/-[^8]         | C/-[^9][^8] | A/-[^8]         | A/-[^8]         |
| `exterior`                           | -               | -               | A               | -           | -               | A               |
| `interior`                           | -               | -               | A               | -           | -               | A               |
| `add_holes`                          | -               | -               | A               | -           | -               | -               |
| `add_parts`                          | A               | A               | A               | A           | A               | A               |
| `boundary`                           | -               | C               | C               | -           | C               | C               |
| `parts`                              | -               | -               | -               | C           | C               | C               |
| `join_line_strings`                  | -               | -               | -               | -           | A               | -               |
| `convex_hull`                        | -               | B               | B               | B           | B               | B               |
| `buffer`                             | B               | B               | B               | B           | B               | B               |
| `offset_curve`                       | -               | B               | -               | -           | B               | -               |
| `line_interpolate_point`             | -               | B               | -               | -           | B               | -               |
| `reverse`                            | -               | A               | A               | A           | A               | A               |
| `sort_parts`                         | R               | A/R[^10]        | A               | A           | A               | A               |
| `simplify`                           | R               | B               | B               | R           | B               | B               |
| `is_ring`                            | -               | A               | -               | -           | A               | -               |
| `is_simple`                          | M[^11]          | B               | B               | A           | B               | B               |
| `rings_overlap`                      | -               | B               | -               | -           | -               | -               |
| `is_ccw`                             | -               | A               | A               | -           | A               | A               |
| `to_ccw`                             | -               | A               | A               | -           | A               | A               |
| `to_cw`[^12]                         | -               | C               | C               | -           | C               | C               |
| `close_rings`                        | -               | A               | A               | -           | A               | A               |
| `is_equal`                           | A               | A               | A               | A           | A               | A               |
| `is_topologically_equal`             | B               | B               | B               | B           | B               | B               |
| `shortest_line_between`[^13]         | B/C             | B/C             | B/C             | B/C         | B/C             | B/C             |
| `intersection`                       | B               | B               | B               | B           | B               | B               |
| `relate`                             | B               | B               | B               | B           | B               | B               |
| `difference`                         | B               | B               | B               | B           | B               | B               |
| `hausdorff_line_between`             | A               | A               | A               | A           | A               | A               |
| `is_valid_geoarrow`[^1]              | A/M[^14]        | A/M[^14]        | A               | A/M[^14]    | A/M[^14]        | A               |
| `null_out_invalid_geoarrow`[^15][^1] | A/R[^14]        | A/R[^14]        | A               | A/R[^14]    | A/R[^14]        | A               |
| `is_valid_ogc`[^1]                   | A               | A               | A/B[^16]        | A           | A               | A/B[^16]        |
| `null_out_invalid_ogc`[^15][^1]      | A               | A               | A/B[^16]        | A           | A               | A/B[^16]        |
| `has_repeats_in_succession`          | M[^17]          | A               | A               | A           | A               | A               |
| `remove_repeats_in_succession`       | R               | A               | A               | A           | A               | A               |
| `filter_coordinates`[^18]            | A/R             | A/R             | A/R             | A/R         | A/R             | A/R             |
| `fix_out_of_bounds`[^19][^1]         | A/R             | A/R             | A/R             | A/R         | A/R             | A/R             |
| `distance`[^1]                       | A/B[^7][^4][^5] | -               | -               | -           | -               | -               |
| `trajectory_distance`                | -               | B[^26]          | -               | -           | -               | -               |
| `mean_coordinate`                    | R               | C               | C               | C           | C               | C               |
| `translate`                          | A               | A               | A               | A           | A               | A               |
| `rotate`                             | A               | A               | A               | A           | A               | A               |
| `rotate_about_centroid`[^20]         | -               | C               | C               | -           | -               | -               |
| `skew`                               | A               | A               | A               | A           | A               | A               |
| `skew_about_centroid`[^20]           | -               | C               | C               | -           | -               | -               |
| `scale`                              | A               | A               | A               | A           | A               | A               |
| `scale_about_centroid`[^20]          | -               | C               | C               | -           | -               | -               |
| `affine_transform`                   | A               | A               | A               | A           | A               | A               |
| `snap_to_grid`                       | A               | A               | A               | A           | A               | A               |
| `bounds`[^1]                         | A               | A               | A               | A           | A               | A               |
| `total_bounds`[^1]                   | A               | A               | A               | A           | A               | A               |
| `set_crs`                            | C               | C               | C               | C           | C               | C               |
| `crs_to_projjson`[^21][^1]           | C/R             | C/R             | C/R             | C/R         | C/R             | C/R             |
| `to_crs`[^5][^1]                     | A               | A               | A               | A           | A               | A               |
| `is_geographic`[^22][^1]             | M               | M               | M               | M           | M               | M               |
| `x`                                  | C               | C               | C               | C           | C               | C               |
| `y`                                  | C               | C               | C               | C           | C               | C               |
| `z`[^23]                             | C/-             | C/-             | C/-             | C/-         | C/-             | C/-             |
| `m`[^23]                             | C/-             | C/-             | C/-             | C/-         | C/-             | C/-             |
| `force_2d`[^24]                      | C/R             | C/R             | C/R             | C/R         | C/R             | C/R             |
| `force_3d`[^24]                      | C/R             | C/R             | C/R             | C/R         | C/R             | C/R             |
| `without_m`[^24]                     | C/R             | C/R             | C/R             | C/R         | C/R             | C/R             |
| `force_m`[^24]                       | C/R             | C/R             | C/R             | C/R         | C/R             | C/R             |
| `count_coordinates`                  | A               | A               | A               | A           | A               | A               |
| `is_empty`                           | A               | A               | A               | A           | A               | A               |
| `wrap_longitude`[^1]                 | C               | C               | C               | C           | C               | C               |
| `to_wkb`[^25]                        | B               | B               | B               | B           | B               | B               |
| `from_wkb`[^25]                      | B               | B               | B               | B           | B               | B               |
| `to_wkt`[^25]                        | B               | B               | B               | B           | B               | B               |
| `from_wkt`[^25]                      | B               | B               | B               | B           | B               | B               |

`is_valid_geoarrow` and `null_out_invalid_geoarrow` also take a `geoarrow.box`: A.

[^1]: May use PROJ at plan time.

[^2]: `-`, unless `allow_non_polygons` is set; then `M`: `0.0` (null stays null).

[^3]: `distance_method`: `"planar"` gives A, `"geodesic"` gives B. `"auto"` gives A without a CRS or
with an equal-area CRS, and B otherwise, a projected CRS included.

[^4]: The geodesic B is `geographiclib-rs`, a Rust library.

[^5]: Uses PROJ per row.

[^6]: `-`, unless `allow_non_lines` is set; then `M`: `0.0` (null stays null).

[^7]: `distance_method`: `"planar"` gives A, `"geodesic"` gives B. `"auto"` gives A without a CRS or
with a projected CRS, and B otherwise.

[^8]: `-` when `distance_method` resolves to geodesic, as it would for `area` (polygons) or `length`
(the rest).

[^9]: Forwards to `mean_coordinate`.

[^10]: `rings="rotate"` gives A, `rings="keep"` gives R.

[^11]: Always `True`.

[^12]: `to_ccw`, then `reverse`.

[^13]: B. With `in_crs`, C: both sides are first reprojected with `to_crs`.

[^14]: `M` (`True`) for `is_valid_geoarrow` and R for `null_out_invalid_geoarrow` when
`check_null_coordinates=False`, `check_finite_coordinates=False` and no `out_of_bounds` applies; A
otherwise.

[^15]: Keeps the rows that `is_valid_geoarrow` / `is_valid_ogc` accept.

[^16]: B when any of `check_ring_self_intersect`, `check_polygon_self_overlap` or
`check_multi_polygon_self_overlap` is set (the default), A otherwise.

[^17]: Always `False`.

[^18]: R when `action="set_empty"` and `select_non_finite=False`, A otherwise.

[^19]: R when the CRS gives no bounds (e.g. without a CRS), A otherwise.

[^20]: `centroid`, then an affine transform about that point.

[^21]: R without a CRS or when the CRS already is PROJJSON, C otherwise.

[^22]: Whether the CRS is geographic; `False` without a CRS.

[^23]: `-` when the geometry has no such axis.

[^24]: R when the geometry already has the target dimension, C otherwise.

[^25]: The `wkb` / `wkt` crates, Rust libraries.

[^26]: Forwarded to `traj-dist-rs`, a Rust library.
