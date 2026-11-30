"""Gravity/magnetics preprocessing, QC, gridding, profiles, and writing the grids."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from PyHydroGeophysX._internal.utils import noop as _noop, utc_now as _utc_now
from PyHydroGeophysX.data_processing import table_io

LogFn = Callable[[str], None]


def regional_residual(x: np.ndarray, y: np.ndarray, value: np.ndarray,
                       degree: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a polynomial regional trend of ``degree`` (1..3); return (regional, residual)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    v = np.asarray(value, dtype=float)
    # Centre and scale before forming monomials. Projected coordinates run to
    # 7e5 m, so a cubic column reaches ~3e17 beside the column of ones and
    # lstsq's rank cut drops terms: on the Bushveld grid the degree-3 residual
    # was off the true least-squares one by up to 56.6 mGal. An affine change of
    # variables spans the same polynomials, so this is the same trend, well
    # conditioned.
    def _unit(c):
        centred = c - (float(np.mean(c)) if c.size else 0.0)
        half = float(np.max(np.abs(centred))) if c.size else 0.0
        return centred / half if half > 0 else centred
    x, y = _unit(x), _unit(y)
    terms = [np.ones_like(x)]
    for d in range(1, int(degree) + 1):
        for i in range(d + 1):
            terms.append((x ** (d - i)) * (y ** i))
    A = np.column_stack(terms)
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    regional = A @ coef
    return regional, v - regional


def missing_station_message(n_missing: int, n_total: int, what: str) -> str:
    """The sentence a page and a run both use for stations left out as missing."""
    verb = "has" if n_missing == 1 else "have"
    return (f"{n_missing:,} of {n_total:,} stations {verb} a missing coordinate or "
            f"value and {'is' if n_missing == 1 else 'are'} left out of {what}.")


def spatially_balanced_indices(x: np.ndarray, y: np.ndarray, max_stations: int) -> np.ndarray:
    """Return deterministic farthest-point indices for a spatially balanced subset.

    The previous evenly spaced file-row selection could over-sample a survey
    segment when input rows were ordered by flight line or acquisition order.
    Farthest-point selection starts near the survey centroid and repeatedly adds
    the station furthest from the selected set, preserving map coverage without
    a random seed.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = x.size
    cap = max(1, int(max_stations))
    if n <= cap:
        return np.arange(n, dtype=int)
    sx = max(float(np.ptp(x)), 1.0)
    sy = max(float(np.ptp(y)), 1.0)
    xy = np.column_stack(((x - float(x.min())) / sx, (y - float(y.min())) / sy))
    center = np.mean(xy, axis=0)
    first = int(np.argmin(np.sum((xy - center) ** 2, axis=1)))
    selected = np.empty(cap, dtype=int)
    selected[0] = first
    min_dist2 = np.sum((xy - xy[first]) ** 2, axis=1)
    min_dist2[first] = -1.0
    for i in range(1, cap):
        chosen = int(np.argmax(min_dist2))
        selected[i] = chosen
        min_dist2 = np.minimum(min_dist2, np.sum((xy - xy[chosen]) ** 2, axis=1))
        min_dist2[selected[:i + 1]] = -1.0
    return selected


def _station_line(x: np.ndarray, y: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(order, distance)`` when every station lies on one straight line, else ``None``.

    ``order`` sorts the stations along the line and ``distance`` is each one's
    position along it, from the first. A set of stations on one line cannot be
    gridded into a map (the triangulation has no area), so the products of a
    single line are its profile. All stations at one position are a line of
    zero length.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    centred = np.column_stack([x - x.mean(), y - y.mean()])
    _, singular, axes = np.linalg.svd(centred, full_matrices=False)
    if singular[0] > 0.0 and singular[1] > 1e-6 * singular[0]:
        return None
    along = centred @ axes[0]
    order = np.argsort(along, kind="stable")
    return order, along[order] - along[order[0]]


def qc_products(x: np.ndarray, y: np.ndarray, value: np.ndarray, *, detrend: int = 1,
                nx: int = 120, ny: int = 120) -> Dict[str, Any]:
    """Calculate observed, regional and residual products for map/profile QC.

    Stations on one straight line have no map: ``grids`` is then empty, ``line``
    is true and ``profile`` carries the three fields along the line (``distance``,
    ``x``, ``y`` and ``fields``, ordered along it), which is the QC such a survey
    can have. A regional trend of degree ``d`` is then a polynomial of degree
    ``d`` in the distance along the line.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    value = np.asarray(value, dtype=float).ravel()
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(value)
    if int(good.sum()) < 3:
        raise ValueError("Need at least three finite stations for QC products.")
    n_missing = int(good.size - np.count_nonzero(good))
    x, y, value = x[good], y[good], value[good]
    degree = max(0, int(detrend))
    if degree == 0:
        regional = np.zeros_like(value)
        residual = value.copy()
    else:
        regional, residual = regional_residual(x, y, value, degree=degree)
    fields = {"Observed": value, "Regional": regional, "Residual": residual}
    line = _station_line(x, y)
    profile = None
    if line is None:
        grids = {name: grid_data(x, y, values, nx=nx, ny=ny) for name, values in fields.items()}
    else:
        order, distance = line
        grids = {}
        profile = {"distance": distance, "x": x[order], "y": y[order],
                   "fields": {name: values[order] for name, values in fields.items()}}
    stats = {
        name: {"min": float(np.nanmin(values)), "max": float(np.nanmax(values)),
               "mean": float(np.nanmean(values)), "std": float(np.nanstd(values))}
        for name, values in fields.items()
    }
    # ``n_missing``: stations left out for a missing x, y or value, so a
    # caller can say how many the maps do not show.
    return {"x": x, "y": y, "fields": fields, "grids": grids, "stats": stats,
            "detrend": degree, "n_missing": n_missing,
            "line": line is not None, "profile": profile}


def grid_data(x: np.ndarray, y: np.ndarray, value: np.ndarray,
              nx: int = 120, ny: int = 120, method: str = "linear") -> Dict[str, np.ndarray]:
    """Grid scattered station values onto a regular map. Returns xx, yy, zz.

    Raises
    ------
    ValueError
        When the stations lie on one line, which has no area to grid.

    The triangulation of the stations is kept for the next field on the same
    stations and grid (``qc_products`` grids three), with griddata's numbers.
    """
    from PyHydroGeophysX.core.interpolation import _kept_griddata as griddata
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    v = np.asarray(value, dtype=float)
    if x.size and _station_line(x, y) is not None:
        raise ValueError(
            f"The {x.size} stations lie on one straight line, so there is no map to "
            "grid. Use the profile along the line instead.")
    xi = np.linspace(float(x.min()), float(x.max()), int(nx))
    yi = np.linspace(float(y.min()), float(y.max()), int(ny))
    xx, yy = np.meshgrid(xi, yi)
    try:
        zz = griddata((x, y), v, (xx.ravel(), yy.ravel()), method=method).reshape(xx.shape)
    except Exception as exc:  # noqa: BLE001 - Qhull's own message names no cause
        if type(exc).__name__ != "QhullError":
            raise
        raise ValueError(
            f"The {x.size} stations cannot be triangulated into a map: they lie on, or "
            "very nearly on, one line, or repeat a few positions.") from None
    if not np.all(np.isfinite(zz)):
        zz_n = griddata((x, y), v, (xx.ravel(), yy.ravel()), method="nearest").reshape(xx.shape)
        zz = np.where(np.isfinite(zz), zz, zz_n)
    return {"xx": xx, "yy": yy, "zz": zz}


def qc_profile(qc: Dict[str, Any], field: str = "Residual",
               p1: Optional[Sequence[float]] = None, p2: Optional[Sequence[float]] = None,
               n: int = 200) -> Dict[str, np.ndarray]:
    """``field`` of :func:`qc_products`' result along a profile, as
    :func:`extract_profile` returns it: a single line of stations is its own
    profile (``p1`` and ``p2`` are not needed), a map is sampled from ``p1`` to ``p2``."""
    line = qc.get("profile")
    if line is not None:
        return {"distance": line["distance"], "x": line["x"], "y": line["y"],
                "value": line["fields"][field]}
    if p1 is None or p2 is None:
        raise ValueError("A profile across the map needs its two ends, p1 and p2.")
    return extract_profile(qc["grids"][field], p1, p2, n=n)


def extract_profile(grid: Dict[str, np.ndarray], p1: Sequence[float], p2: Sequence[float],
                    n: int = 200) -> Dict[str, np.ndarray]:
    """Sample a gridded field along the line p1 -> p2 (bilinear).

    The ends may run past the grid (those samples are NaN), but a line that
    never touches the map has nothing to sample.

    Raises
    ------
    ValueError
        When no sample along the line falls on the grid.
    """
    from scipy.interpolate import RegularGridInterpolator
    xx, yy, zz = grid["xx"], grid["yy"], grid["zz"]
    xi = xx[0, :]; yi = yy[:, 0]
    interp = RegularGridInterpolator((yi, xi), zz, bounds_error=False, fill_value=np.nan)
    t = np.linspace(0.0, 1.0, int(n))
    px = p1[0] + t * (p2[0] - p1[0])
    py = p1[1] + t * (p2[1] - p1[1])
    vals = interp(np.column_stack([py, px]))
    if not np.isfinite(vals).any():
        raise ValueError(
            f"The profile from ({p1[0]:g}, {p1[1]:g}) to ({p2[0]:g}, {p2[1]:g}) lies outside "
            f"the map, which covers x {xi.min():g} to {xi.max():g} and y {yi.min():g} to "
            f"{yi.max():g}.")
    dist = np.hypot(px - p1[0], py - p1[1])
    return {"distance": dist, "x": px, "y": py, "value": vals}


def save_grid(grid: Dict[str, np.ndarray], out_dir: Path, name: str = "anomaly",
              log: LogFn = _noop) -> List[str]:
    """Save a grid to npy + CSV + VTK (best-effort). Return written paths."""
    out = table_io.ensure_dir(out_dir)
    paths: List[str] = []
    xx, yy, zz = grid["xx"], grid["yy"], grid["zz"]
    np.save(out / f"{name}_grid.npy", np.asarray(zz, float)); paths.append(str(out / f"{name}_grid.npy"))
    rows = list(zip(xx.ravel().tolist(), yy.ravel().tolist(), np.asarray(zz, float).ravel().tolist()))
    table_io.write_csv(out / f"{name}_grid.csv", rows, header=["x", "y", name])
    paths.append(str(out / f"{name}_grid.csv"))
    try:
        import pyvista as pv
        sg = pv.StructuredGrid(np.asarray(xx, float), np.asarray(yy, float),
                               np.zeros_like(np.asarray(xx, float)))
        sg[name] = np.asarray(zz, float).ravel(order="F")
        sg.save(str(out / f"{name}_grid.vtk"))
        paths.append(str(out / f"{name}_grid.vtk"))
    except Exception as exc:  # noqa: BLE001 - VTK is best-effort
        log(f"VTK export skipped: {exc}")
    return paths


def build_gravmag_config(kind: str, settings: Dict[str, Any], bodies: List[Dict[str, Any]],
                         field: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "created_time": _utc_now(),
        "kind": kind,
        "settings": dict(settings),
        "bodies": [dict(b) for b in bodies],
        "field": dict(field) if field else {},
    }


__all__ = [
    "missing_station_message",
    "regional_residual",
    "spatially_balanced_indices",
    "qc_products",
    "grid_data",
    "extract_profile",
    "qc_profile",
    "save_grid",
    "build_gravmag_config",
]
