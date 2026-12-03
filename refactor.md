# Refactor: `distance_method` and `distortion`

This plan brings the code in line with the docs as edited in b17166d ("how i want docs to work"),
and with the decisions that followed from grilling those docs.
Each stage is meant to be done in its own pass, and leaves the test suite passing.
Stage 1 changes only the docs, so that they can be checked before any code follows them.

## Decisions

- `distance_method="auto"` is a switch on the type of CRS alone:
  - `"planar"` for a geometry without a CRS, or with a projected CRS (Web Mercator included).
  - `"geodesic"` for a geographic CRS.
  - A CRS that is neither, such as a geocentric one, raises at plan time.
    `distance_method="planar"` still measures it on its plane.
  - `distortion` never affects which of the two it picks.
- `MIN_ACCURATE_SHARE` and `Region::Within::accurate_share` go,
  and so does the rule that `"auto"` goes geodesic for a CRS without an area of use.
- `distortion` becomes `DistortionCheck | None`, with default `DistortionCheck()`:

  ```python
  @dataclass(frozen=True)
  class DistortionCheck:
      max_distortion: float = 0.005
      on_distorted: Literal["error", "null"] = "error"
  ```

  - Exported as `geo.DistortionCheck`, like `geo.CloseRings` and `geo.OutOfBounds`.
  - `None` replaces `"ignore"`. Strings are no longer accepted.
  - `__post_init__` raises `ValueError` for a `max_distortion` that is not finite or is not above 0,
    and for an unknown `on_distorted`.
- Every planar measurement is checked, whether `"auto"` or `"planar"` picked it,
  as long as the CRS is projected and `distortion` is not `None`.
  The region is sampled per CRS, per `Measuring`, and per `max_distortion`.
- With a check, these raise at plan time:
  - A projected CRS without an area of use, after it was tried to match one
    (as `crs_bounds="area_of_use"` in `fix_out_of_bounds` does).
    The error says to pass `distortion=None`.
  - A projected CRS whose region is empty, as it is within `max_distortion` nowhere in its area of use
    (e.g. EPSG:3857 at 0.5%).
    This holds for `on_distorted="null"` too.
    The error suggests a larger `max_distortion`, `distortion=None`, or `distance_method="geodesic"`.
- A check has no effect, silently, on:
  - a geometry without a CRS.
  - a geographic CRS measured on the plane.
  - `distance_method="geodesic"`.
  - areas in an equal-area CRS (`Region::Unbounded`).
- The "region of validity given by PROJ" does not exist.
  The region is always sampled, and the sentence that says otherwise goes.
- `centroid` keeps `distance_method="planar"` and `distortion=None` as its defaults.
  A checked planar measurement raises `NotImplementedError`, as geodesic already does.

Out of scope, for a follow-up:

- The interplay of `on_out_of_bounds` and `early_coord_check` (the TODO in `common_arguments.rst`).
- The example far up north in `docs/source/geo/concepts/crs.md`.
- Checked centroids.

## Stage 1: docs (done)

Only prose changes. Afterwards, the docs describe the behaviour under *Decisions*, and the code lags behind.

- `geopolars/docs/source/reference/common_arguments.rst`:
  - `distance_method`: describe `"auto"` as the switch on the type of CRS,
    and remove the FIXME and the line "With `distortion="ignore"`, it picks `"planar"` for every projected CRS".
  - `distortion`: document `DistortionCheck`, its two fields, and `None`.
    Say that it applies to every planar measurement of a projected CRS, and remove the FIXME.
    Drop "Preference is given to a region of validity for this CRS given by PROJ".
    Describe both plan-time errors, and where a check has no effect.
    Replace "In that case, `distance_method="auto"` simply goes back to `distance_method="geodesic"`"
    with the plan-time error.
- `geopolars/geopolars/_docs.py`: rewrite the `distance_method_default` and `distortion` snippets.
  `distance_method_default` no longer mentions the half of the area of use.
  `distortion` no longer limits itself to `"auto"`.
- The docstrings of `distance`, `length`, `area` and `centroid`,
  where they mention `"ignore"`, `distortion="error"`, or what `"auto"` picks.
  For `centroid`, rewrite the paragraph on what is supported (`centroid.py:126`).
- `docs/source/geo/concepts/crs.md`: check that it still agrees,
  for example on Web Mercator now being measured on the plane under `"auto"`.

## Stage 2: tolerance in the region search (done)

Rust only, with no change in behaviour.

- `geopolars/src/proj/low_distortion.rs`:
  - `low_distortion_region` takes the tolerance as an argument,
    with `DISTORTION_TOLERANCE` kept as the default the callers pass.
  - Key `LENGTH_REGIONS` and `AREA_REGIONS` on the CRS and the bits of the tolerance.
  - Move the claim about the two points furthest apart in the region fully into the module doc,
    and drop the pointer to the Common arguments page, which no longer makes the claim.
    Note that it was tried at 0.5%.
- `geopolars/src/expr/distance.rs`: pass `DISTORTION_TOLERANCE` for now.

## Stage 3: `DistortionCheck` in the API (done)

Replace the string with the dataclass, with `None` doing what `"ignore"` does now.
The rules of `resolve_distance_method` stay the same, apart from the tolerance coming from the user.

- Python:
  - Add `DistortionCheck` (see *Decisions*), and export it from `geopolars`.
    List it in `geopolars/docs/source/reference/geo/measurement.rst`, so that it gets its own API page.
  - `geopolars/geopolars/_typing.py`: remove the `Distortion` literal, or point it at `DistortionCheck | None`.
  - Change the signatures of `distance`, `length`, `area` and `centroid`,
    and of their namespace methods in `geopolars/geopolars/expr/geo.py`.
  - `geopolars/geopolars/geo/_distance_method.py`: `_measure_on_kwarg` takes `on_outside` from `on_distorted`.
  - `geopolars/geopolars/datatypes/base.py`: `_resolve_distance_method` passes `on_distorted` and `max_distortion`,
    or `None` for both.
- Rust:
  - `geopolars/src/lib.rs`: `resolve_distance_method` takes `on_distorted: Option<&str>` and `max_distortion: Option<f64>`.
  - `geopolars/src/expr/distance.rs`: replace the `Distortion` enum with `Option<DistortionCheck>`,
    and pass `max_distortion` to `low_distortion_region`.
  - Error texts say `distortion=None` instead of `distortion="ignore"`.
  - `MeasureOn::Checked` gets a `max_distortion`, which `_measure_on_kwarg` sends,
    so that the error in `CheckedMethod` names the tolerance it was given, rather than the constant.
- Tests: rewrite every `distortion="..."` in the tests.
  Add tests for the validation in `DistortionCheck`,
  and one that a larger `max_distortion` lets through a coordinate that 0.5% fails.

## Stage 4: new resolution rules (done)

This is the stage that changes behaviour.
The checked kernels stay the same, but more calls go through them, so run the bench after it.

- `geopolars/src/expr/distance.rs`, `resolve_distance_method`:
  - `"auto"` picks from the type of CRS alone, as under *Decisions*.
  - `"planar"` and `"auto"` both check a projected CRS when there is a `DistortionCheck`.
  - `Region::NoAreaOfUse` and an empty region raise with a check, each with its own error.
  - `Region::NotProjected` with `"planar"` measures unchecked.
  - Make sure a geocentric CRS under `"auto"` is refused,
    rather than sent to geodesic as a CRS that is not projected.
- `geopolars/src/proj/low_distortion.rs`: remove `MIN_ACCURATE_SHARE` and `accurate_share`.
  Decide whether `Region::Distorted` stays as its own variant, or becomes the empty region.
- Tests:
  - `test_planar_checks_nothing_whatever_distortion_says` becomes a test that `"planar"` checks.
  - `"auto"` on EPSG:3857 raises at plan time, for `on_distorted="null"` as well.
  - `"auto"` and `"planar"` with a check on a projected CRS without an area of use (`+proj=merc +lon_0=10`) raise.
  - `"auto"` with `distortion=None` measures EPSG:3857 on the plane.
  - Go through the existing tests that use EPSG:3857, EPSG:3395, or other CRSes that are distorted
    with the default arguments, as these now raise.

## Stage 5: `centroid` (done)

- `geopolars/geopolars/geo/centroid.py`: `_centroid_refuse_unsupported_measuring` no longer returns early for `"planar"`,
  and raises `NotImplementedError` for a checked planar measurement too.
  A point is still its own centroid, however it is measured.
- Tests for the new `NotImplementedError`,
  and that the defaults still measure every projected CRS on the plane.

## Stage 6: checks and loose ends

- Confirm what the docs claim, and add a test where one is missing:
  - A WKT1 or PROJ-string CRS is matched to one with an area of use before the region is sampled.
  - A NaN or infinite `x` or `y` counts as inside the region in the checked kernels.
- Search the docs and docstrings again for `"ignore"` used for `distortion`, `MIN_ACCURATE_SHARE`,
  "half of the bounds", and "accurate share", and remove what is left.
- Delete this file.
