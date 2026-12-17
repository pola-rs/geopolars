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
