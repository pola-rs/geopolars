"""Presenting the public API as `polars.geo`, once Polars re-exports this package."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

# Runs in a subprocess, so the relabelled API does not leak into the other tests.
_CHECK_RELABELLED = """
import pickle
import sys

import polars

polars.__path__.append(sys.argv[1])

import geopolars

assert geopolars.area.__module__ == "polars.geo", geopolars.area.__module__
assert geopolars.PointXY.__module__ == "polars.geo", geopolars.PointXY.__module__

dtype = geopolars.PointXY(crs="EPSG:4326")
assert pickle.loads(pickle.dumps(dtype)) == dtype
close = geopolars.CloseRings(snap_z=True)
assert pickle.loads(pickle.dumps(close)) == close
assert pickle.loads(pickle.dumps(geopolars.area)) is geopolars.area
"""


def test_api_is_labelled_polars_geo_when_polars_has_it(tmp_path: Path) -> None:
    (tmp_path / "geo.py").write_text("from geopolars import *\n")
    subprocess.run(
        [sys.executable, "-c", _CHECK_RELABELLED, str(tmp_path)],
        check=True,
    )
