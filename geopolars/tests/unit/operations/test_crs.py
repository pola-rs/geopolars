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
    res_fn = df.select(geo.crs("geom"))
    res_expr = df.select(pl.col("geom").geo.crs())

    assert res_fn.schema == {"geom": pl.String}
    assert res_expr.schema == {"geom": pl.String}
    assert res_fn.height == 1
    assert res_expr.height == 1
    assert res_fn.item() == crs_str
    assert res_expr.item() == crs_str


def test_crs_none_when_unset() -> None:
    df = _make_df()
    res_fn = df.select(geo.crs("geom"))
    res_expr = df.select(pl.col("geom").geo.crs())

    assert res_fn.schema == {"geom": pl.String}
    assert res_expr.schema == {"geom": pl.String}
    assert res_fn.height == 1
    assert res_expr.height == 1
    assert res_fn.item() is None
    assert res_expr.item() is None


def test_crs_broadcasts_in_with_columns() -> None:
    df = _make_df("EPSG:4326")
    res = df.with_columns(
        crs_fn=geo.crs("geom"),
        crs_expr=pl.col("geom").geo.crs(),
    )
    assert res.height == 2
    assert res["crs_fn"].to_list() == ["EPSG:4326", "EPSG:4326"]
    assert res["crs_expr"].to_list() == ["EPSG:4326", "EPSG:4326"]


def test_crs_after_crs_to_projjson() -> None:
    df = _make_df("EPSG:4326").with_columns(geo.crs_to_projjson("geom"))
    val = df.select(geo.crs("geom")).item()
    assert isinstance(val, str)
    assert len(val) > 0
    assert df.select(pl.col("geom").geo.crs()).item() == val


def test_crs_non_geometry_raises_at_plan_time() -> None:
    lf = pl.LazyFrame({"x": [1, 2]})
    with pytest.raises(TypeError):
        lf.select(geo.crs("x")).collect_schema()
    with pytest.raises(TypeError):
        lf.select(pl.col("x").geo.crs()).collect_schema()
