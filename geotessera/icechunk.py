"""Read the dClimate TESSERA global stores and their tile registries.

Each store is an Icechunk repository. :class:`IcechunkStore` presents
every zone as the ``utm{NN}`` layout the rest of GeoTessera reads: one
grid in the northern CRS, southern northings negative, and embeddings
ordered ``(time, band, y, x)``. Nothing is copied or resampled.

The v2 store holds one group per zone in that layout, with its arrays in
the subgroup ``utm{NN}/0``. The v1.1 store holds one group per zone and
hemisphere (``30N``, ``30S``), each on its own CRS, with arrays ordered
``(time, northing, easting, band)``. Rows at or above the equator come
from the ``N`` group and rows below it from ``S``, since each group
extends past the equator to whole shards.

Zone-years missing from a group's ``years_complete`` read as fill. Years
complete in no group are not listed.

:class:`TileRegistry` reads a store's Parquet registry, one row per
2048-pixel tile per zone and year, in place of the NPY manifests.

See https://github.com/dClimate/tessera-embeddings/blob/main/docs/global-store.md
for v1.1 and
https://github.com/dClimate/tessera-embeddings/blob/main/docs/store-v2.md for v2.
"""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import xarray as xr

from ._typing import ProgressCallback

log = logging.getLogger(__name__)

# Northing of the equator in a southern UTM CRS.
FALSE_NORTHING = 10_000_000.0

# Public buckets opened anonymously, with their regions.
ANONYMOUS_BUCKETS = {"tessera-embeddings": "us-west-2"}

_SPATIAL = {"northing": "y", "easting": "x"}
_COORDS = {"time", "time_bnds", "northing", "easting", "y", "x", "band", "month"}

# Zone groups: ``30N``/``30S`` in v1.1, ``utm30`` in v2.
_GROUP_RE = re.compile(r"\d\d[NS]|utm\d\d")


def is_icechunk_location(location) -> bool:
    """True if *location* names an Icechunk repository (``*.icechunk``)."""
    return isinstance(location, (str, os.PathLike)) and os.fsdecode(location).rstrip(
        "/"
    ).endswith(".icechunk")


def _s3_options(bucket: str) -> dict:
    region = ANONYMOUS_BUCKETS.get(bucket)
    if region is not None:
        return {"region": region, "anonymous": True}
    return {"region": os.environ.get("AWS_REGION"), "from_env": True}


def open_session(location: str, *, branch: str = "main", snapshot_id=None):
    """Open a read-only session on the Icechunk repository at *location*.

    *location* is an ``s3://bucket/prefix`` URL or a local path. The
    public TESSERA bucket opens anonymously; other buckets take
    credentials from the environment. The repository's own reader
    configuration applies unchanged.
    """
    import icechunk

    location = os.fsdecode(location).rstrip("/")
    parsed = urlparse(location)
    if parsed.scheme == "s3":
        storage = icechunk.s3_storage(
            bucket=parsed.netloc,
            prefix=parsed.path.strip("/"),
            **_s3_options(parsed.netloc),
        )
    elif "://" in location:
        raise ValueError(f"Unsupported Icechunk location {location!r}")
    else:
        storage = icechunk.local_filesystem_storage(location)
    repo = icechunk.Repository.open(storage)
    if snapshot_id is not None:
        return repo.readonly_session(snapshot_id=snapshot_id)
    return repo.readonly_session(branch=branch)


def _years(array) -> list[int]:
    values = np.asarray(array[:])
    units = array.attrs.get("units", "")
    if np.issubdtype(values.dtype, np.datetime64):
        return [int(y) + 1970 for y in values.astype("datetime64[Y]").astype(int)]
    if units.startswith("nanoseconds since 1970-01-01"):
        years = values.astype("datetime64[ns]").astype("datetime64[Y]").astype(int)
        return [int(y) + 1970 for y in years]
    if np.issubdtype(values.dtype, np.integer):
        return [int(y) for y in values]
    raise ValueError(f"{array.path}: unsupported time encoding {units!r}")


class _Part:
    """One source group's placement on the merged zone grid."""

    def __init__(self, name, group, row0, local0, rows, col0, cols, times, complete):
        self.name = name
        self.group = group  # holds the arrays
        self.row0 = row0  # merged row of the first kept source row
        self.local0 = local0  # first kept source row
        self.rows = rows
        self.col0 = col0
        self.cols = cols
        self.times = times  # source time index per merged time index
        self.complete = complete  # per merged time index: year is complete

    def rows_of(self, merged):
        inside = (merged >= self.row0) & (merged < self.row0 + self.rows)
        return inside, merged - self.row0 + self.local0

    def cols_of(self, merged):
        inside = (merged >= self.col0) & (merged < self.col0 + self.cols)
        return inside, merged - self.col0


def _as_index(key, n: int):
    """``(indices, dropped)`` for one axis of an outer key."""
    if isinstance(key, slice):
        return np.arange(*key.indices(n)), False
    if np.ndim(key) == 0:
        k = int(key)
        if not -n <= k < n:
            raise IndexError(f"index {k} is out of bounds for axis of size {n}")
        return np.array([k % n]), True
    idx = np.asarray(key, dtype=np.intp).ravel()
    if idx.size and (idx.min() < -n or idx.max() >= n):
        raise IndexError(f"index out of bounds for axis of size {n}")
    return idx % n, False


def _compact(idx: np.ndarray):
    """A slice for a contiguous ascending run, else the index array."""
    if len(idx) and idx[-1] - idx[0] == len(idx) - 1 and np.all(np.diff(idx) == 1):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    return idx


class ZoneArray:
    """One array of a zone, merged across its source groups.

    Supports basic indexing, ``oindex`` and ``vindex`` like a Zarr array,
    in the output axis order: ``(time, band, y, x)`` for embeddings,
    the source order with ``y, x`` in place of ``northing, easting``
    otherwise. *name* is the source array; *shape* may cut its bands to a
    prefix.
    """

    def __init__(self, name, parts, shape, order, dims, dtype, fill_value):
        self.name = name
        self._parts = parts
        self.shape = tuple(shape)
        self._order = order  # output axis i reads source axis order[i]
        self.dims = tuple(dims)
        self.dtype = np.dtype(dtype)
        self.fill_value = fill_value
        self.ndim = len(self.shape)
        self._t = self.dims.index("time")
        self._y = self.dims.index("y")
        self._x = self.dims.index("x")
        self.oindex = _Indexer(self._outer)
        self.vindex = _Indexer(self._vectorized)

    def __getitem__(self, key):
        return self._outer(key)

    def _key(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in key):
            i = next(j for j, k in enumerate(key) if k is Ellipsis)
            key = key[:i] + (slice(None),) * (self.ndim - len(key) + 1) + key[i + 1 :]
        if len(key) > self.ndim:
            raise IndexError(f"too many indices for {self.ndim}-d array")
        return key + (slice(None),) * (self.ndim - len(key))

    def _outer(self, key):
        axes = [_as_index(k, n) for k, n in zip(self._key(key), self.shape)]
        idx = [a for a, _ in axes]
        out = np.full([len(a) for a in idx], self.fill_value, dtype=self.dtype)
        for part in self._parts:
            y_in, y_src = part.rows_of(idx[self._y])
            x_in, x_src = part.cols_of(idx[self._x])
            t_in = part.complete[idx[self._t]]
            if not (y_in.any() and x_in.any() and t_in.any()):
                continue
            where = [np.arange(len(a)) for a in idx]
            src = list(idx)
            for axis, inside, local in (
                (self._y, y_in, y_src),
                (self._x, x_in, x_src),
                (self._t, t_in, part.times[idx[self._t]]),
            ):
                where[axis] = where[axis][inside]
                src[axis] = local[inside]
            source_key = [None] * self.ndim
            for axis, s in enumerate(self._order):
                source_key[s] = _compact(src[axis])
            block = part.group[self.name].oindex[tuple(source_key)]
            out[np.ix_(*where)] = np.transpose(block, self._order)
        dropped = tuple(0 if d else slice(None) for _, d in axes)
        return out[dropped]

    def _vectorized(self, key):
        key = self._key(key)
        if any(isinstance(k, slice) for k in key):
            raise IndexError("vindex takes integer arrays only")
        idx = np.broadcast_arrays(
            *[np.asarray(k, dtype=np.intp) % n for k, n in zip(key, self.shape)]
        )
        out = np.full(idx[0].shape, self.fill_value, dtype=self.dtype)
        for part in self._parts:
            y_in, y_src = part.rows_of(idx[self._y])
            x_in, x_src = part.cols_of(idx[self._x])
            mask = y_in & x_in & part.complete[idx[self._t]]
            if not mask.any():
                continue
            src = list(idx)
            src[self._y], src[self._x] = y_src, x_src
            src[self._t] = part.times[idx[self._t]]
            source_key = [None] * self.ndim
            for axis, s in enumerate(self._order):
                source_key[s] = src[axis][mask]
            out[mask] = part.group[self.name].vindex[tuple(source_key)]
        return out


class _Indexer:
    def __init__(self, read):
        self._read = read

    def __getitem__(self, key):
        return self._read(key)


class _BackendArray(xr.backends.BackendArray):
    """Lazy xarray view of a :class:`ZoneArray`: only indexed windows load."""

    def __init__(self, array: ZoneArray):
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype

    def __getitem__(self, key):
        from xarray.core import indexing

        if isinstance(key, indexing.VectorizedIndexer):
            return self.array._vectorized(_points_key(key.tuple, self.shape))
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.OUTER, self.array._outer
        )


def _points_key(key, shape):
    """Expand slices in an xarray vectorized key into broadcast arrays.

    xarray orders the result as the broadcast array dimensions followed by
    each slice's dimension, which a key of broadcast integer arrays gives.
    """
    arrays = [k for k in key if not isinstance(k, slice)]
    slices = len(key) - len(arrays)
    points = np.broadcast_shapes(*[np.shape(a) for a in arrays]) if arrays else ()
    out, i = [], 0
    for k, n in zip(key, shape):
        if isinstance(k, slice):
            index = np.arange(*k.indices(n))
            out.append(
                index.reshape((1,) * (len(points) + i) + (-1,) + (1,) * (slices - i - 1))
            )
            i += 1
        else:
            out.append(np.reshape(k, np.shape(k) + (1,) * slices))
    return tuple(out)


def _transform(group) -> tuple[float, float, int, int]:
    """``(west, top, rows, cols)`` of a group, validated as a 10 m grid."""
    t = [float(v) for v in group.attrs["spatial:transform"]]
    rows, cols = (int(v) for v in group.attrs["spatial:shape"])
    if t[1] or t[3] or t[0] <= 0 or t[4] != -t[0]:
        raise ValueError(f"{group.path}: expected a north-up square-pixel grid")
    return t[2], t[5], rows, cols


class IcechunkStore:
    """A TESSERA Icechunk repository, read one merged UTM zone at a time.

    Args:
        location: ``s3://bucket/prefix`` URL or local path of the
            repository; see :func:`open_session`.
        branch: Branch to read. The default is ``main``.
        snapshot_id: Read this snapshot instead of the branch head.
    """

    def __init__(self, location, *, branch: str = "main", snapshot_id=None):
        import zarr

        self.url = os.fsdecode(location).rstrip("/")
        self.session = open_session(self.url, branch=branch, snapshot_id=snapshot_id)
        self.root = zarr.open_group(
            self.session.store, mode="r", use_consolidated=False
        )
        self.groups = sorted(
            g for g in self.root.group_keys() if _GROUP_RE.fullmatch(g)
        )
        self._zones: dict[int, tuple[xr.Dataset, dict[str, ZoneArray]]] = {}
        self._complete = {
            name: self.root[name].attrs.get("years_complete") for name in self.groups
        }
        self._axis = _years(self._arrays(self.groups[0])["time"]) if self.groups else []
        self.years = [
            y
            for y in self._axis
            if any(c is None or y in c for c in self._complete.values())
        ]
        bands = int(self.root.attrs.get("geoemb:dimensions", 128))
        prefixes = self.root.attrs.get("embedding_prefixes", [])
        # Array name by embedding depth; prefixes are views of the full array.
        self.depths: dict[int, str] = {
            int(d): f"embeddings_d{d}" for d in prefixes if d < bands
        } | {bands: "embeddings"}

    def __repr__(self) -> str:
        return f"IcechunkStore({self.url!r})"

    def _arrays(self, name: str):
        """The group holding zone group *name*'s arrays."""
        return self.root[f"{name}/0" if name.startswith("utm") else name]

    def zones(self) -> list[int]:
        """UTM zones with at least one group."""
        return sorted({int(g.strip("utmNS")) for g in self.groups})

    def incomplete_years(self) -> dict[str, list[int]]:
        """Years each group holds but does not list in ``years_complete``."""
        out = {}
        for name, complete in self._complete.items():
            if complete is not None:
                missing = [y for y in self.years if y not in complete]
                if missing:
                    out[name] = missing
        return out

    def open_zone(self, zone: int) -> xr.Dataset:
        """Zone *zone* as a lazy Dataset on the ``utm{NN}`` layout.

        Raises:
            KeyError: If the repository does not hold *zone*.
        """
        return self._zone(zone)[0]

    def zone_arrays(self, zone: int) -> dict[str, ZoneArray]:
        """Arrays of zone *zone* by name, indexable like Zarr arrays."""
        return self._zone(zone)[1]

    def _zone(self, zone: int):
        if zone not in self._zones:
            self._zones[zone] = self._build(int(zone))
        return self._zones[zone]

    def _build(self, zone: int):
        # A ``utm`` group covers both hemispheres, so it has no half to trim.
        present = [
            (h, name)
            for h, name in (
                ("", f"utm{zone:02d}"),
                ("N", f"{zone:02d}N"),
                ("S", f"{zone:02d}S"),
            )
            if name in self.groups
        ]
        if not present:
            raise KeyError(f"utm{zone:02d}")
        epsg = 32600 + zone

        # Each group's kept rows and extent in the northern CRS. North
        # keeps rows centred above the equator and south those below.
        spans = []
        px = None
        for h, name in present:
            group = self.root[name]
            west, top, rows, cols = _transform(group)
            step = float(group.attrs["spatial:transform"][0])
            if px is not None and step != px:
                raise ValueError(f"utm{zone:02d}: hemispheres differ in pixel size")
            px = step
            if h == "S":
                top -= FALSE_NORTHING
            if h:
                centres = top - (np.arange(rows) + 0.5) * px
                kept = np.flatnonzero(centres > 0 if h == "N" else centres < 0)
                if not len(kept):
                    continue
                local0, rows = int(kept[0]), len(kept)
            else:
                local0 = 0
            spans.append((name, top - local0 * px, local0, rows, west, cols))
        if not spans:
            raise KeyError(f"utm{zone:02d}")

        top = max(s[1] for s in spans)
        west = min(s[4] for s in spans)
        parts = []
        height = width = 0
        times = np.array([self._axis.index(y) for y in self.years], dtype=np.intp)
        for name, edge, local0, rows, x0, cols in spans:
            row0, col0 = (top - edge) / px, (x0 - west) / px
            if abs(row0 - round(row0)) > 1e-6 or abs(col0 - round(col0)) > 1e-6:
                raise ValueError(f"utm{zone:02d}: hemisphere grids are out of phase")
            row0, col0 = round(row0), round(col0)
            group = self._arrays(name)
            years = _years(group["time"])
            if years != self._axis:
                raise ValueError(f"{name}: years {years} differ from {self._axis}")
            complete = self._complete[name]
            if complete is None:
                complete = years
            parts.append(
                _Part(
                    name,
                    group,
                    row0,
                    local0,
                    rows,
                    col0,
                    cols,
                    times,
                    np.array([y in complete for y in self.years], dtype=bool),
                )
            )
            height = max(height, row0 + rows)
            width = max(width, col0 + cols)

        from xarray.core import indexing

        reference = self._arrays(present[0][1])
        arrays: dict[str, ZoneArray] = {}
        variables = {}
        for name in sorted(reference.array_keys()):
            if name in _COORDS:
                continue
            source = reference[name]
            source_dims = [
                _SPATIAL.get(d, d) for d in source.metadata.dimension_names or ()
            ]
            if "y" not in source_dims or "x" not in source_dims:
                continue
            dims = source_dims
            if name == "embeddings" and "band" in dims:
                dims = ["time", "band", "y", "x"]
            order = [source_dims.index(d) for d in dims]
            attrs = {k: v for k, v in source.attrs.items() if k != "_ARRAY_DIMENSIONS"}
            sizes = {"time": len(self.years), "y": height, "x": width}
            views = [(name, dims, sizes)]
            if name == "embeddings":
                views += [
                    (view, ["time", f"band_d{d}", "y", "x"], sizes | {f"band_d{d}": d})
                    for d, view in self.depths.items()
                    if view != name
                ]
            for view, view_dims, view_sizes in views:
                shape = [
                    view_sizes.get(d, source.shape[s]) for d, s in zip(view_dims, order)
                ]
                array = ZoneArray(
                    name,
                    parts,
                    shape,
                    order,
                    view_dims,
                    source.dtype,
                    source.fill_value,
                )
                arrays[view] = array
                variables[view] = xr.Variable(
                    view_dims, indexing.LazilyIndexedArray(_BackendArray(array)), attrs
                )

        coords = {
            "time": ("time", np.asarray(self.years, dtype=np.int64)),
            "y": ("y", top - (np.arange(height) + 0.5) * px),
            "x": ("x", west + (np.arange(width) + 0.5) * px),
        }
        if "band" in reference:
            coords["band"] = ("band", np.asarray(reference["band"][:]))
        if "month" in reference:
            coords["month"] = ("month", np.asarray(reference["month"][:]))

        root_attrs = dict(self.root.attrs)
        attrs = {
            "proj:code": f"EPSG:{epsg}",
            "spatial:dimensions": ["y", "x"],
            "spatial:transform": [px, 0.0, west, 0.0, -px, top],
            "spatial:shape": [height, width],
            "spatial:registration": "pixel",
            "geoemb:dimensions": root_attrs.get("geoemb:dimensions", 128),
            # NaN scales mark unembedded pixels, not water.
            "geotessera:mask_source": "source_nodata",
            "geotessera:source_groups": [p.name for p in parts],
            "geotessera:years_incomplete": {
                p.name: [y for y, c in zip(self.years, p.complete) if not c]
                for p in parts
                if not p.complete.all()
            },
        }
        ds = xr.Dataset(variables, coords=coords, attrs=attrs)
        log.debug(
            "icechunk: utm%02d from %s, %d x %d",
            zone,
            [p.name for p in parts],
            height,
            width,
        )
        return ds, arrays


# -- Tile registry ------------------------------------------------------------

_PART_RE = re.compile(r"zone=(?:utm)?(\d\d)([NS]?)/year=(\d{4})/[^/]+\.parquet$")


def _zones_for_lons(west: float, east: float) -> list[int]:
    """UTM zones covering ``[west, east]`` plus one either side."""
    first = min(59, math.floor((west + 180.0) / 6.0))
    last = min(59, math.floor((east + 180.0) / 6.0))
    if west > east:
        last += 60
    return sorted({i % 60 + 1 for i in range(first - 1, last + 2)})


class TileRegistry:
    """The Parquet tile registry beside a dClimate Icechunk store.

    One row per 2048-pixel tile per zone and year, with its WGS84 bounds,
    whether it was embedded and how many pixels the depth rule refused.
    In the v1.1 ``parts/``, a refilled zone-year has one part per run, and
    :meth:`tiles` keeps the latest ``assembled_at`` per tile. The v2
    ``master/`` has one part per zone-year.

    Args:
        url: ``s3://`` URL of the ``parts/`` or ``master/`` prefix.
        cache_dir: Keep downloaded parts here. A cached part is refetched
            only when the registry replaces it. The default is the
            GeoTessera cache directory.
    """

    def __init__(self, url: str, cache_dir: str | Path | None = None):
        self.url = url.rstrip("/")
        if cache_dir is None:
            base = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
            cache_dir = base / "geotessera"
        parsed = urlparse(self.url)
        self._bucket, self._prefix = parsed.netloc, parsed.path.strip("/")
        self._cache = Path(cache_dir) / "tile-registry" / self._bucket / self._prefix
        self._parts: list[tuple[str, str, int, str]] | None = None
        self._etags: dict[str, str] = {}

    def _store(self):
        from obstore.store import S3Store

        options = _s3_options(self._bucket)
        config = {"region": options["region"]} if options["region"] else {}
        return S3Store(
            self._bucket,
            prefix=self._prefix,
            skip_signature=options.get("anonymous", False),
            config=config,
        )

    def parts(self) -> list[tuple[str, str, int, str]]:
        """``(zone, hemisphere, year, path)`` for every registry part.

        *hemisphere* is empty where a part covers the whole zone.
        """
        if self._parts is None:
            import obstore

            found = []
            for batch in obstore.list(self._store()):
                for meta in batch:
                    m = _PART_RE.search(meta["path"])
                    if m:
                        self._etags[meta["path"]] = meta["e_tag"] or ""
                        found.append(
                            (m.group(1), m.group(2), int(m.group(3)), meta["path"])
                        )
            self._parts = sorted(found)
        return self._parts

    def years(self) -> list[int]:
        """Years with at least one registry part."""
        return sorted({year for _, _, year, _ in self.parts()})

    def _cached(self, path: str, etag: str | None) -> Path:
        """Cache file for *path*, named by ETag where parts are replaced.

        Parts named by run are immutable; ``part-0.parquet`` is rewritten
        in place.
        """
        local = self._cache / path
        if local.name != "part-0.parquet":
            return local
        tag = re.sub(r"[^\w-]", "", etag or "")
        return local.with_name(f"part-0.{tag}.parquet")

    def _read(self, path: str):
        import pandas as pd

        local = self._cached(path, self._etags.get(path))
        if not local.exists():
            import obstore

            from .remote import atomic_output

            response = obstore.get(self._store(), path)
            # The part may have been replaced since it was listed.
            local = self._cached(path, response.meta["e_tag"])
            data = response.bytes()
            local.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(local, suffix=".parquet") as temporary:
                Path(temporary).write_bytes(bytes(data))
            if local != self._cache / path:
                for old in local.parent.glob("part-0.*.parquet"):
                    if old != local:
                        old.unlink(missing_ok=True)
        return pd.read_parquet(local)

    def tiles(
        self,
        bbox: tuple[float, float, float, float] | None = None,
        year: int | None = None,
        progress_callback: ProgressCallback | None = None,
    ):
        """Registry rows intersecting *bbox* in *year*, latest run only.

        Args:
            bbox: WGS84 ``(west, south, east, north)``. Use ``west > east``
                for a region crossing the antimeridian. The default is the
                whole registry, over 100 MB.
            year: Select one year. The default is every year.
            progress_callback: Call ``callback(done, total, status)``
                after each part is read.

        Returns:
            A DataFrame with the registry columns plus ``zone``
            (``"30N"``, or ``"utm30"`` in v2) and ``year``. A row crossing
            the antimeridian has ``bbox_west > bbox_east``.
        """
        import pandas as pd

        selected = self.parts()
        if year is not None:
            selected = [p for p in selected if p[2] == year]
        if bbox is not None:
            west, south, east, north = bbox
            zones = {f"{z:02d}" for z in _zones_for_lons(west, east)}
            # Southern groups reach past the equator, so keep S near it.
            hemispheres = {
                h for h, keep in (("N", north >= 0), ("S", south < 1)) if keep
            }
            hemispheres.add("")
            selected = [p for p in selected if p[0] in zones and p[1] in hemispheres]

        frames = []
        for i, (zone, hemisphere, part_year, path) in enumerate(selected):
            name = zone + hemisphere if hemisphere else f"utm{zone}"
            frame = self._read(path)
            frame["zone"] = name
            frame["year"] = part_year
            frames.append(frame)
            if progress_callback:
                progress_callback(i + 1, len(selected), f"Reading {name} {part_year}")
        if not frames:
            return pd.DataFrame(columns=["zone", "year", "tile"])
        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values("assembled_at").drop_duplicates(
            ["zone", "year", "tile"], keep="last"
        )
        if bbox is not None:
            wraps = df["bbox_west"] > df["bbox_east"]
            starts_before_east = df["bbox_west"] <= east
            ends_after_west = df["bbox_east"] >= west
            if west > east:
                # Every wrapping row intersects the query at the antimeridian.
                lon_hit = wraps | starts_before_east | ends_after_west
            else:
                lon_hit = np.where(
                    wraps,
                    starts_before_east | ends_after_west,
                    starts_before_east & ends_after_west,
                )
                # Both spellings of the antimeridian denote the same boundary.
                if west == -180:
                    lon_hit |= df["bbox_east"] == 180
                if east == 180:
                    lon_hit |= df["bbox_west"] == -180
            lat_hit = (df["bbox_south"] <= north) & (df["bbox_north"] >= south)
            df = df[lon_hit & lat_hit]
        return df.sort_values(["year", "zone", "tile"]).reset_index(drop=True)
