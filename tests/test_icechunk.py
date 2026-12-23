"""Offline tests for reading a dClimate-layout Icechunk store."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
import zarr

icechunk = pytest.importorskip("icechunk")

from geotessera.icechunk import IcechunkStore, TileRegistry
from geotessera.registry import dataset_path, icechunk_dataset
from geotessera.store import NODATA, VALID, GeoTesseraZarr

YEARS = [2024, 2025]
BANDS = 4
PX = 10.0
WEST = 500000.0
# North covers northings 0..80, south 9_999_940..10_000_020 in its own
# CRS, which overlaps north by two rows above the equator.
GROUPS = {
    "31N": {"top": 80.0, "rows": 8, "cols": 6, "west": WEST, "complete": YEARS},
    "31S": {
        "top": 10_000_020.0,
        "rows": 8,
        "cols": 4,
        "west": WEST + 20.0,
        "complete": [2025],
    },
}


def _value(group, t, row, col):
    """Distinct per-pixel content, so misplaced reads are detectable."""
    base = 1 if group.endswith("N") else 51
    return base + 10 * t + row + col


def _write_group(root, name, spec):
    t, h, w = len(YEARS), spec["rows"], spec["cols"]
    g = root.create_group(name)
    g.attrs.update(
        {
            "proj:code": f"EPSG:{(32600 if name[-1] == 'N' else 32700) + 31}",
            "spatial:transform": [PX, 0.0, spec["west"], 0.0, -PX, spec["top"]],
            "spatial:shape": [h, w],
            "years_complete": spec["complete"],
        }
    )
    time = g.create_array("time", shape=(t,), dtype="int64", dimension_names=("time",))
    time[:] = (
        (np.array(YEARS) - 1970)
        .astype("datetime64[Y]")
        .astype("datetime64[ns]")
        .astype("int64")
    )
    time.attrs["units"] = "nanoseconds since 1970-01-01"
    band = g.create_array(
        "band", shape=(BANDS,), dtype="int64", dimension_names=("band",)
    )
    band[:] = np.arange(BANDS)
    emb = g.create_array(
        "embeddings",
        shape=(t, h, w, BANDS),
        chunks=(1, 4, 4, BANDS),
        dtype="int8",
        fill_value=0,
        dimension_names=("time", "northing", "easting", "band"),
    )
    scales = g.create_array(
        "scales",
        shape=(t, h, w),
        chunks=(1, 4, 4),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("time", "northing", "easting"),
    )
    ti, r, c = np.meshgrid(np.arange(t), np.arange(h), np.arange(w), indexing="ij")
    values = _value(name, ti, r, c).astype(np.int8)
    emb[:] = np.repeat(values[..., None], BANDS, axis=3) + np.arange(
        BANDS, dtype=np.int8
    )
    scales[:] = 1.0


@pytest.fixture(scope="module")
def store_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("ice") / "test.icechunk"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    root = zarr.group(session.store)
    root.attrs.update(
        {"geoemb:model": "https://geotessera.org/model/1.1", "geoemb:dimensions": BANDS}
    )
    for name, spec in GROUPS.items():
        _write_group(root, name, spec)
    session.commit("fixture")
    return str(path)


def test_zone_merges_hemispheres(store_path):
    store = IcechunkStore(store_path)
    ds = store.open_zone(31)
    arrays = store.zone_arrays(31)
    assert ds.tessera.crs == "EPSG:32631"
    assert ds.tessera.years == YEARS
    # North keeps all 8 rows (centres 75..5); south drops its 2 rows
    # above the equator and keeps 6 (centres -5..-55).
    assert ds.sizes == {"time": 2, "band": BANDS, "y": 14, "x": 6}
    assert ds["y"].values[7] == 5.0 and ds["y"].values[8] == -5.0
    assert ds.attrs["spatial:transform"] == [PX, 0.0, WEST, 0.0, -PX, 80.0]
    assert ds["embeddings"].dims == ("time", "band", "y", "x")

    emb = arrays["embeddings"][1, :, :, :]
    assert emb.shape == (BANDS, 14, 6)
    # North row 7, column 0; south local row 2 (first kept), local column 0
    # at merged column 2.
    assert emb[0, 7, 0] == _value("31N", 1, 7, 0)
    assert emb[0, 8, 2] == _value("31S", 1, 2, 0)
    assert emb[3, 8, 2] == _value("31S", 1, 2, 0) + 3
    # South is narrower: columns outside it read as fill.
    assert emb[0, 8, 0] == 0 and np.isnan(arrays["scales"][1, 8, 0])

    # 2024 is incomplete in the south, so it reads as fill there.
    assert np.isnan(arrays["scales"][0, 8:, :]).all()
    assert np.isfinite(arrays["scales"][0, :8, :]).all()
    assert ds.attrs["geotessera:years_incomplete"] == {"31S": [2024]}

    # oindex, vindex and xarray windows agree with basic indexing.
    picked = arrays["embeddings"].oindex[1, [2, 0], 6:10, 3]
    assert np.array_equal(picked, emb[[2, 0], 6:10, 3])
    points = arrays["embeddings"].vindex[
        np.array([1, 1]), np.array([1, 1]), np.array([7, 9]), np.array([0, 3])
    ]
    assert points.tolist() == [emb[1, 7, 0], emb[1, 9, 3]]
    window = ds.isel(time=1, y=slice(6, 10), x=slice(1, 4))["embeddings"].values
    assert np.array_equal(window, emb[:, 6:10, 1:4])


def test_geotessera_zarr_reads_icechunk(store_path, tmp_path: Path):
    gt = GeoTesseraZarr(store_path)
    assert gt.years == YEARS and gt.n_bands == BANDS
    assert gt.model_version.endswith("/1.1")

    ds = gt.open_zone(zone=31)
    vec, status = ds.tessera.probe(WEST + 25.0, -15.0, 2025)
    assert status == VALID
    assert vec.tolist() == [_value("31S", 1, 3, 0) + b for b in range(BANDS)]
    # NaN scales are unembedded pixels, never water.
    assert ds.tessera.probe(WEST + 25.0, -15.0, 2024, search_px=0)[1] == NODATA

    lon, lat = 3.0, 0.0003  # on the central meridian, just north of the equator
    X = gt.sample_points([(lon, lat)], 2025, cross_zone=False)
    assert np.isfinite(X).all()

    files = gt.export_geotiffs(
        (2.9999, -0.0004, 3.0005, 0.0006), 2025, tmp_path, bands=[1]
    )
    with rasterio.open(files[0]) as src:
        data = src.read(1)
        assert src.crs.to_epsg() == 32631
    assert np.isfinite(data).any()


def test_exports_are_stamped_and_not_mixed(store_path, tmp_path: Path):
    from geotessera.raster import merge_geotiffs
    from geotessera.registry import find_dataset, recorded_dataset

    bbox = (2.9999, -0.0004, 3.0005, 0.0006)
    gt = GeoTesseraZarr(store_path)
    gt.dataset = find_dataset("1.1", "dclimate")
    dclimate = gt.export_geotiffs(bbox, 2025, tmp_path / "a", bands=[1])
    with rasterio.open(dclimate[0]) as src:
        assert src.tags()["TESSERA_DATASET_VARIANT"] == "dclimate"
    assert recorded_dataset(tmp_path / "a") == ("1.1", "dclimate")

    gt.dataset = find_dataset("1.1", "cambridge")
    with pytest.raises(ValueError, match="cannot be interchanged"):
        gt.export_geotiffs(bbox, 2025, tmp_path / "a", bands=[1])
    cambridge = gt.export_geotiffs(bbox, 2025, tmp_path / "b", bands=[1])
    with pytest.raises(ValueError, match="different datasets"):
        merge_geotiffs(dclimate + cambridge, tmp_path / "mosaic.tif")
    merge_geotiffs(dclimate, tmp_path / "mosaic.tif")


def test_dataset_resolution():
    url, registry = icechunk_dataset("v1.1")
    assert url.endswith("/v1.1/dclimate.icechunk") and registry.endswith("/parts")
    assert icechunk_dataset("v1.1", "cambridge") is None
    assert icechunk_dataset("v1") is None
    assert icechunk_dataset("v2", "2B-L~beta1") is None
    url, registry = icechunk_dataset("v2")
    assert url.endswith("/v2/dclimate.icechunk") and registry.endswith("/master")
    with pytest.raises(ValueError, match="not published as NPY"):
        dataset_path("1.1", "dclimate")


def test_dclimate_runs_are_kept_apart(tmp_path: Path):
    """v1.1 and v2 share the variant name, so every key needs the version."""
    from geotessera import registry
    from geotessera.store import _store_cache_key

    runs = [registry.find_dataset(v, "dclimate") for v in ("1.1", "2.0")]
    urls = [registry.zarr_store_url(ds.version, ds.variant) for ds in runs]
    assert len({_store_cache_key(url) for url in urls}) == 2
    assert [registry.dataset_for_location(url) for url in urls] == runs
    caches = {TileRegistry(ds.tile_registry, cache_dir=tmp_path)._cache for ds in runs}
    assert len(caches) == 2
    registry.write_tessera_metadata(tmp_path, "1.1", "dclimate")
    with pytest.raises(ValueError, match="cannot be interchanged"):
        registry.check_dataset_dir(tmp_path, "2.0", "dclimate")


def test_format_default_stays_within_version():
    from geotessera.registry import default_variant, variant_note

    assert default_variant("2.0", "stream") == "dclimate"
    assert variant_note("2.0", "stream") is None
    assert default_variant("2.0", "npy") == "2B-L~beta1"
    assert "'2B-L~beta1'" in variant_note("2.0", "npy")
    assert default_variant("9.9", "npy") == "vultr"


def test_zarr_copy_keeps_icechunk_registry():
    """dclimate is published in both formats: streamed from Zarr, but its tile
    registry still comes from the Icechunk repository beside it."""
    from geotessera import registry

    ds = registry.find_dataset("1.1", "dclimate")
    assert ds.zarr and ds.icechunk
    assert registry.zarr_store_url("v1.1").endswith("/zarr/v1.1-dclimate")
    assert registry.icechunk_dataset("v1.1") == (ds.icechunk, ds.tile_registry)


def test_tile_registry_keeps_latest_run(tmp_path: Path, monkeypatch):
    registry = TileRegistry("s3://example/parts", cache_dir=tmp_path)
    rows = {
        "a": pd.DataFrame(
            {
                "tile": ["t1", "t2"],
                "assembled_at": ["2026-01-01", "2026-01-01"],
                "embedded": [False, True],
                "bbox_west": [1.0, 179.9],
                "bbox_south": [0.0, 0.0],
                "bbox_east": [1.2, -179.9],
                "bbox_north": [0.2, 0.2],
            }
        ),
        "b": pd.DataFrame(
            {
                "tile": ["t1"],
                "assembled_at": ["2026-02-01"],
                "embedded": [True],
                "bbox_west": [1.0],
                "bbox_south": [0.0],
                "bbox_east": [1.2],
                "bbox_north": [0.2],
            }
        ),
    }
    monkeypatch.setattr(
        registry,
        "parts",
        lambda: [
            ("31", "N", 2025, "a"),
            ("31", "N", 2025, "b"),
            ("01", "N", 2024, "a"),
        ],
    )
    monkeypatch.setattr(registry, "_read", lambda path: rows[path].copy())

    tiles = registry.tiles(year=2025)
    assert tiles.set_index("tile")["embedded"].to_dict() == {"t1": True, "t2": True}
    # A row crossing the antimeridian matches from either side.
    assert registry.tiles(bbox=(-180.0, 0.0, -179.95, 0.1), year=2024)[
        "tile"
    ].tolist() == ["t2"]
    assert registry.tiles(bbox=(1.1, 0.1, 1.15, 0.15), year=2025)["tile"].tolist() == [
        "t1"
    ]


@pytest.mark.parametrize(
    ("west", "east", "expected"),
    [
        (179.5, -179.5, ["west", "crossing", "east"]),
        (180, -180, ["west", "crossing", "east"]),
        (-180, -180, ["west", "crossing", "east"]),
        (180, 180, ["west", "crossing", "east"]),
        (2, 1, ["west", "far", "crossing", "east"]),
        (-180, 180, ["west", "far", "gap", "crossing", "east"]),
    ],
)
def test_tile_registry_antimeridian(tmp_path, monkeypatch, west, east, expected):
    registry = TileRegistry("s3://example/parts", cache_dir=tmp_path)
    parts = {
        "01": [("west", -180, -179.8, 0)],
        "40": [("far", 57, 57.1, 0)],
        "31": [("gap", 1.4, 1.6, 0)],
        "60": [
            ("east", 179.8, 180, 0),
            ("crossing", 179.9, -179.9, 0),
            ("north", 179.9, -179.9, 3),
        ],
    }
    monkeypatch.setattr(
        registry, "parts", lambda: [(z, "N", 2025, z) for z in parts]
    )

    def read(zone):
        df = pd.DataFrame(
            parts[zone], columns=["tile", "bbox_west", "bbox_east", "bbox_south"]
        )
        return df.assign(bbox_north=df["bbox_south"] + 0.1, assembled_at="2026-01-01")

    monkeypatch.setattr(registry, "_read", read)
    assert set(registry.tiles((west, 0, east, 1), 2025)["tile"]) == set(expected)


def test_xarray_point_reads_use_vindex(store_path, monkeypatch):
    from geotessera.icechunk import ZoneArray

    ds = IcechunkStore(store_path).open_zone(31)
    es = WEST + 5.0 + PX * np.array([0, 3, 5, 1])
    ns = np.array([75.0, 5.0, 15.0, 45.0])

    def outer(self, key):
        raise AssertionError("point reads must not read an outer product")

    monkeypatch.setattr(ZoneArray, "_outer", outer)
    X = ds.tessera.sample_points(list(zip(es, ns)), 2025)
    rows = ((80.0 - ns) / PX - 0.5).astype(int)
    cols = ((es - WEST) / PX - 0.5).astype(int)
    expected = [
        [_value("31N", 1, r, c) + b for b in range(BANDS)] for r, c in zip(rows, cols)
    ]
    assert X.tolist() == expected

    # Vectorized keys mixing point arrays with a slice.
    sub = ds["embeddings"].isel(
        time=1,
        y=xr.DataArray(rows, dims="p"),
        x=xr.DataArray(cols, dims="p"),
        band=slice(1, 3),
    )
    assert sub.transpose("p", "band").values.tolist() == [row[1:3] for row in expected]


def test_webmap_reuse_keys_on_resolved_store(tmp_path: Path, monkeypatch):
    from geotessera import workflows

    rendered = []

    def fake_stream_rgb(output, **kwargs):
        rendered.append(kwargs.get("variant"))
        Path(output).write_bytes(b"rgb")
        return Path(output)

    monkeypatch.setattr(workflows, "stream_rgb", fake_stream_rgb)
    output = tmp_path / "rgb.tif"
    region = {"bbox": "0.1,52.1,0.2,52.2", "year": 2024, "version": "v1.1"}
    assert workflows.cached_stream_rgb(output, **region)[1] is False
    assert workflows.cached_stream_rgb(output, **region)[1] is True
    # A default that resolves to another store must not reuse the rendering.
    from geotessera import registry

    monkeypatch.setattr(registry, "zarr_store_url", lambda *a: "s3://other/store")
    assert workflows.cached_stream_rgb(output, **region)[1] is False
    assert rendered == [None, None]


@pytest.fixture(scope="module")
def v2_store_path(tmp_path_factory):
    """One ``utm31`` group spanning the equator, arrays in subgroup ``0``."""
    path = tmp_path_factory.mktemp("ice2") / "v2.icechunk"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    root = zarr.group(session.store)
    root.attrs.update({"geoemb:dimensions": BANDS, "embedding_prefixes": [2, BANDS]})
    years, h, w = [2023, 2024, 2025], 8, 6
    zone = root.create_group("utm31")
    zone.attrs.update(
        {
            "proj:code": "EPSG:32631",
            "spatial:transform": [PX, 0.0, WEST, 0.0, -PX, 40.0],
            "spatial:shape": [h, w],
            "years_complete": [2024, 2025],
        }
    )
    g = zone.create_group("0")
    time = g.create_array("time", shape=(3,), dtype="int64", dimension_names=("time",))
    time[:] = np.array([f"{y}-01-01" for y in years], "datetime64[ns]").astype("int64")
    time.attrs["units"] = "nanoseconds since 1970-01-01"
    emb = g.create_array(
        "embeddings",
        shape=(3, BANDS, h, w),
        chunks=(1, 2, 4, 4),
        dtype="int8",
        dimension_names=("time", "band", "y", "x"),
    )
    t, b, r, c = np.indices(emb.shape)
    emb[:] = (30 * t + 5 * r + c + b).astype("int8")
    scales = g.create_array(
        "scales",
        shape=(3, h, w),
        chunks=(1, 4, 4),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("time", "y", "x"),
    )
    scales[:] = 1.0
    session.commit("fixture")
    return str(path)


def test_v2_layout(v2_store_path):
    store = IcechunkStore(v2_store_path)
    # 2023 is on the time axis but complete in no zone.
    assert store.years == [2024, 2025] and store.zones() == [31]
    assert store.incomplete_years() == {}

    ds = store.open_zone(31)
    assert ds.sizes == {"time": 2, "band": BANDS, "band_d2": 2, "y": 8, "x": 6}
    assert ds["y"].values.tolist() == [35.0 - PX * i for i in range(8)]
    # Merged time 0 is 2024, source index 1.
    emb = store.zone_arrays(31)["embeddings"]
    assert emb[0, 3, 5, 4] == 30 + 25 + 4 + 3
    assert emb.vindex[0, 3, 5, 4] == 30 + 25 + 4 + 3

    gt = GeoTesseraZarr(v2_store_path)
    assert gt.years == [2024, 2025]
    assert gt.depths == {2: "embeddings_d2", BANDS: "embeddings"}
    vec, status = gt.open_zone(zone=31).tessera.probe(WEST + 45.0, -15.0, 2025)
    assert status == VALID and vec.tolist() == [60 + 25 + 4 + b for b in range(BANDS)]
    points = [(3.0, 0.0001), (3.0002, -0.0002)]
    full = gt.sample_points(points, 2025, cross_zone=False)
    prefix = gt.sample_points(points, 2025, cross_zone=False, depth=2)
    assert np.isfinite(full).all() and np.array_equal(prefix, full[:, :2])
    with pytest.raises(ValueError, match="2023 is unavailable"):
        gt.sample_points(points, 2023)


def test_v2_registry_refetches_replaced_parts(tmp_path: Path, monkeypatch):
    import obstore
    from obstore.store import MemoryStore

    memory = MemoryStore()
    path = "zone=utm31/year=2024/part-0.parquet"

    def publish(embedded):
        frame = pd.DataFrame(
            {
                "tile": ["t1"],
                "assembled_at": ["2026-12-01"],
                "embedded": [embedded],
                "bbox_west": [1.0],
                "bbox_south": [-0.1],
                "bbox_east": [1.2],
                "bbox_north": [0.1],
            }
        )
        obstore.put(memory, path, frame.to_parquet())

    def read():
        registry = TileRegistry("s3://example/master", cache_dir=tmp_path)
        monkeypatch.setattr(registry, "_store", lambda: memory)
        return registry.tiles(bbox=(1.0, -0.05, 1.1, 0.05), year=2024)

    publish(False)
    first = read()
    assert first["zone"].tolist() == ["utm31"] and not first["embedded"].any()
    publish(True)
    assert read()["embedded"].tolist() == [True]
    assert len(list(tmp_path.rglob("*.parquet"))) == 1
    # An unchanged part is served from the cache.
    monkeypatch.setattr(obstore, "get", lambda *a: pytest.fail("refetched"))
    assert read()["embedded"].tolist() == [True]
