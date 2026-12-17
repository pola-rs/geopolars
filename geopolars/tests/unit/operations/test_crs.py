import json

import polars as pl
import pytest

import geopolars as geo


def _make_df(crs: str | None = None) -> pl.DataFrame:
    df = pl.DataFrame({"geom": ["POINT (0 0)", "POINT (1 1)"]}).select(
        geo.from_wkt("geom", geo.PointXY())
    )
    if crs is not None:
        df = df.with_columns(geo.set_crs("geom", crs))
    return df


@pytest.mark.parametrize("crs_str", ["EPSG:4326", "EPSG:28992"])
def test_crs_with_crs_set(crs_str: str) -> None:
    df = _make_df(crs_str)
    res_short = df.select(geo.crs("geom"))
    res_full = df.select(geo.crs("geom", format="full"))

    assert res_short.schema == {"geom": pl.String}
    assert res_short.height == 1
    assert res_short.item() == crs_str
    assert res_full.item() == crs_str


def test_crs_none_when_unset() -> None:
    df = _make_df()
    res = df.select(geo.crs("geom"))

    assert res.schema == {"geom": pl.String}
    assert res.height == 1
    assert res.item() is None


def test_crs_broadcasts_in_with_columns() -> None:
    df = _make_df("EPSG:4326")
    res = df.with_columns(crs=geo.crs("geom"))

    assert res.schema["crs"] == pl.String
    assert res.height == 2
    assert res["crs"].to_list() == ["EPSG:4326", "EPSG:4326"]


def test_crs_projjson_short_and_full() -> None:
    df = _make_df("EPSG:4326").with_columns(geo.crs_to_projjson("geom"))
    res_short = df.select(geo.crs("geom"))
    res_full = df.select(geo.crs("geom", format="full"))

    assert res_short.schema == {"geom": pl.String}
    assert res_short.item() == "EPSG:4326"

    full_val = res_full.item()
    assert isinstance(full_val, str)
    assert json.loads(full_val)["id"] == {"authority": "EPSG", "code": 4326}


def test_crs_invalid_format_raises() -> None:
    df = _make_df("EPSG:4326")
    with pytest.raises(ValueError, match="expected format to be 'short' or 'full'"):
        df.lazy().select(geo.crs("geom", format="invalid")).collect_schema()


def test_crs_non_geometry_raises() -> None:
    df = pl.DataFrame({"x": [1, 2]})
    with pytest.raises(TypeError):
        df.lazy().select(geo.crs("x")).collect_schema()


def _srid_df(srid: str = "4326") -> pl.DataFrame:
    """Points whose CRS is an opaque SRID, which only its producer can read."""
    dtype = _make_df()["geom"].dtype
    metadata = json.dumps({"crs": srid, "crs_type": "srid"})
    srid_dtype = dtype.ext_from_params(
        dtype._extension_name, dtype._geo_storage, metadata
    )
    return _make_df().select(pl.col("geom").ext.storage().ext.to(srid_dtype))


def test_an_opaque_srid_is_marked_short_and_kept_as_written_full() -> None:
    df = _srid_df()

    assert df.select(geo.crs("geom")).item() == "SRID:4326"
    assert df.select(geo.crs("geom", format="full")).item() == "4326"


def test_columns_with_the_same_opaque_srid_can_be_compared() -> None:
    df = _srid_df().with_columns(other="geom")
    # `"auto"` would ask PROJ whether the CRS is projected.
    distance = geo.distance("geom", "other", distance_method="planar")
    out = df.select(geo.is_equal("geom", "other"), d=distance)

    assert out["geom"].to_list() == [True, True]
    assert out["d"].to_list() == [0.0, 0.0]


@pytest.mark.parametrize(
    ("other", "label"),
    [(_srid_df("28992")["geom"], "SRID:28992"), (_make_df("4326")["geom"], "4326")],
)
def test_an_opaque_srid_differs_from_any_other_crs(
    other: pl.Series, label: str
) -> None:
    df = _srid_df().with_columns(other=other)

    with pytest.raises(ValueError, match=f"different CRSs, SRID:4326 and {label}"):
        df.select(geo.is_equal("geom", "other"))


def test_an_opaque_srid_cannot_be_reprojected() -> None:
    df = _srid_df().with_columns(other="geom")

    with pytest.raises(pl.exceptions.ComputeError, match="opaque SRID"):
        df.select(geo.to_crs("geom", "EPSG:3857"))
    # Reprojecting raises even to a CRS written the same as the SRID.
    with pytest.raises(pl.exceptions.ComputeError, match="opaque SRID"):
        df.select(geo.shortest_line_between("geom", "other", in_crs="4326"))
