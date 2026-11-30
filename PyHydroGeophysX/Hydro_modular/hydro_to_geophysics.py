"""Hydro -> multi-geophysics forward pipeline for the desktop studio.

This module is a thin, parameterized re-use of
``examples/Ex_hydro_to_multigeophys.py``. It is deliberately Qt-free so it can run
inside a worker thread (or be unit-tested) without a QApplication.

Two layers:

* ``extract_profile`` / ``build_survey_config`` -- numpy + scipy only. These work
  even when pygimli is not installed, so "Generate profile" and "Export survey
  config" never depend on the heavy backend.
* ``run_hydro_forward`` -- the real forward run. It imports pygimli and the
  ``hydro_to_*`` wrappers lazily; if one is missing or will not load it raises
  ``BackendUnavailable`` so the caller can fall back to config export. Any
  other failure propagates as itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from PyHydroGeophysX.data_processing import table_io as io_utils
from PyHydroGeophysX._internal.optional_dependencies import BackendUnavailable
from PyHydroGeophysX._internal.utils import noop as _noop, utc_now as _utc_now
from PyHydroGeophysX.model_output.hydro_bundle import read_cell_size

LogFn = Callable[[str], None]

HYDRO_FILES = {
    "water_content": "Watercontent.npy",
    "porosity": "Porosity.npy",
    "top": "top.npy",
    "bot": "bot.npy",
}

# Default SRT parameters when the caller does not provide overrides; use the
# three-layer defaults as the reference example.
DEFAULT_VEL_PARAMETERS: Dict[str, Dict[str, float]] = {
    "top": {"bulk_modulus": 30.0, "shear_modulus": 20.0, "mineral_density": 2650, "depth": 1.0},
    "mid": {"bulk_modulus": 50.0, "shear_modulus": 35.0, "mineral_density": 2670, "aspect_ratio": 0.05},
    "bot": {"bulk_modulus": 55.0, "shear_modulus": 50.0, "mineral_density": 2680, "aspect_ratio": 0.03},
}

ALL_METHODS = ["Profile", "ERT", "SRT", "TDEM", "FDEM", "Gravity"]


# ---------------------------------------------------------------------------
# Profile helpers derived from this repository's Ex_hydro_to_multigeophys.py.
# They live in core.hydro_profile, which the Streamlit page imports without
# PyGIMLi; re-exported here under the names this module always had.
# ---------------------------------------------------------------------------
from PyHydroGeophysX.core.hydro_profile import (  # noqa: E402,F401
    assign_three_layer_markers,
    build_profile_mesh,
    fill_profile_nans,
    get_mesh_xy,
    interpolate_profile_to_mesh,
    sample_profile,
)


# ---------------------------------------------------------------------------
# Parameter access helpers
# ---------------------------------------------------------------------------
def _resolve_hydro_dir(context: Dict[str, Any], params: Dict[str, Any]) -> Path:
    """Pick the hydro data directory from params override or bridge context."""
    candidate = params.get("hydro_data_dir") or context.get("hydro_data_dir")
    if not candidate:
        raise ValueError(
            "No hydro data directory available. Select a folder containing "
            "Watercontent.npy, Porosity.npy, top.npy, bot.npy."
        )
    return Path(candidate)


def find_hydro_files(data_dir: Path) -> Dict[str, Optional[Path]]:
    """Return the resolved path for each expected hydro file (or None)."""
    found: Dict[str, Optional[Path]] = {}
    for key, name in HYDRO_FILES.items():
        candidate = Path(data_dir) / name
        found[key] = candidate if candidate.exists() else None
    return found


def _output_root(context: Dict[str, Any], params: Dict[str, Any]) -> Path:
    base = (
        params.get("output_dir")
        or context.get("hydro_output_dir")
        or context.get("output_dir")
        or "."
    )
    return io_utils.ensure_dir(Path(base) / "qt_hydro_forward")


# ---------------------------------------------------------------------------
# Profile extraction (numpy/scipy only -- no pygimli required)
# ---------------------------------------------------------------------------
def extract_profile(
    context: Dict[str, Any],
    params: Dict[str, Any],
    point1: Sequence[float],
    point2: Sequence[float],
    log: LogFn = _noop,
) -> Dict[str, Any]:
    """Extract the 2D hydro profile between two clicked points.

    Returns a dict with ``L_profile``, ``structure`` (layer boundaries),
    ``water_content_profile`` and ``porosity_profile`` plus bookkeeping. This
    only needs numpy + scipy via ``ProfileInterpolator`` and works without
    pygimli.
    """
    data_dir = _resolve_hydro_dir(context, params)
    files = find_hydro_files(data_dir)
    missing = [HYDRO_FILES[k] for k, v in files.items() if v is None]
    if missing:
        raise ValueError(
            f"Missing hydro file(s) in {data_dir}: {', '.join(missing)}."
        )

    log(f"Loading hydro arrays from {data_dir}")
    water_content_4d = np.load(files["water_content"])
    porosity_3d = np.asarray(np.load(files["porosity"]), dtype=float)
    top = np.load(files["top"])
    bot = np.load(files["bot"])

    # Water content may be 4D (time, layer, row, col) or already 3D.
    snapshot_index = int(params.get("snapshot_index", 0))
    if water_content_4d.ndim == 4:
        snapshot_index = max(0, min(snapshot_index, water_content_4d.shape[0] - 1))
        water_content_3d = np.asarray(water_content_4d[snapshot_index], dtype=float)
    else:
        water_content_3d = np.asarray(water_content_4d, dtype=float)

    p1 = [int(round(point1[0])), int(round(point1[1]))]
    p2 = [int(round(point2[0])), int(round(point2[1]))]
    num_points = int(params.get("num_samples", 220))
    log(f"Building profile {p1} -> {p2} with {num_points} samples")

    sampled = sample_profile(water_content_3d, porosity_3d, top, bot, p1, p2, num_points,
                             cell_size=read_cell_size(data_dir))

    return {
        "interpolator": sampled["interpolator"],
        "L_profile": sampled["L_profile"],
        "structure": sampled["structure"],
        "water_content_profile": sampled["water_content_profile"],
        "porosity_profile": sampled["porosity_profile"],
        "snapshot_index": snapshot_index,
        "data_dir": str(data_dir),
        "point1": p1,
        "point2": p2,
    }


def _rho_parameters(params: Dict[str, Any]) -> Dict[str, List[float]]:
    petro = params.get("petro", {})
    return {
        "rho_sat": list(petro.get("rho_sat", [100.0, 500.0, 2400.0])),
        "n": list(petro.get("archie_n", [2.2, 1.8, 2.5])),
        "sigma_s": list(petro.get("sigma_s", [1.0 / 500.0, 0.0, 0.0])),
    }


def build_survey_config(
    context: Dict[str, Any],
    params: Dict[str, Any],
    methods: Sequence[str],
    point1: Sequence[float],
    point2: Sequence[float],
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a complete, JSON-serializable survey configuration.

    If a previously extracted ``profile`` dict is supplied, a downsampled copy of
    the sampled profile is embedded so the config is useful even without a
    forward run.
    """
    ert = params.get("ert", {})
    srt = params.get("srt", {})
    config: Dict[str, Any] = {
        "created_time": _utc_now(),
        "point1": [float(point1[0]), float(point1[1])],
        "point2": [float(point2[0]), float(point2[1])],
        "methods": list(methods),
        "snapshot_index": int(params.get("snapshot_index", 0)),
        "num_samples": int(params.get("num_samples", 220)),
        "hydro_data_dir": str(params.get("hydro_data_dir") or context.get("hydro_data_dir", "")),
        "seed": int(params.get("seed", 7)),
        "mesh_settings": {
            "quality": float(params.get("mesh", {}).get("quality", 32)),
            "area": float(params.get("mesh", {}).get("area", 1.0)),
        },
        "em_stations": int(params.get("em_stations", 24)),
        "ert_settings": {
            "num_electrodes": int(ert.get("num_electrodes", 72)),
            "electrode_spacing": float(ert.get("electrode_spacing", 1.0)),
            "electrode_start": float(ert.get("electrode_start", 0.0)),
            "scheme_name": str(ert.get("scheme_name", "wa")),
            "noise_level": float(ert.get("noise_level", 0.03)),
            "rel_error": float(ert.get("rel_error", 0.03)),
            "abs_error": float(ert.get("abs_error", 0.0)),
        },
        "srt_settings": {
            "num_sensors": int(srt.get("num_sensors", 72)),
            "sensor_spacing": float(srt.get("sensor_spacing", 1.0)),
            "shot_distance": float(srt.get("shot_distance", 5.0)),
            "sensor_start": float(srt.get("sensor_start", 0.0)),
            "noise_level": float(srt.get("noise_level", 0.01)),
            "noise_abs": float(srt.get("noise_abs", 1e-5)),
        },
        "petrophysics": _rho_parameters(params),
        "srt_velocity": params.get("srt_vel", DEFAULT_VEL_PARAMETERS),
        "tdem_settings": params.get("tdem", {}),
        "fdem_settings": params.get("fdem", {}),
        "gravity_settings": params.get("gravity", {}),
    }
    if profile is not None:
        L = np.asarray(profile["L_profile"], dtype=float)
        wc = np.asarray(profile["water_content_profile"], dtype=float)
        # Downsample to keep the JSON small.
        step = max(1, L.size // 60)
        config["profile_preview"] = {
            "distance_m": L[::step].tolist(),
            "n_layers": int(wc.shape[0]),
            "n_profile_points": int(wc.shape[1]),
            "water_content_top_layer": wc[0, ::step].tolist(),
        }
    return config


def spread_problem(count: int, spacing: float, l_max: float, sensors: str) -> str:
    """Why a spread of ``count`` ``sensors`` cannot go on the line, or "" when it fits.

    A spread longer than the line would put sensors off the end of the model,
    where the forward run would make up their readings.

    >>> spread_problem(72, 1.0, 23.0, "electrodes")
    'The spread is 71 m, longer than the 23 m line: use fewer or closer electrodes.'
    >>> spread_problem(24, 1.0, 23.0, "geophones")
    ''
    """
    span = max(0.0, (int(count) - 1) * float(spacing))
    if span <= float(l_max):
        return ""
    return (f"The spread is {span:.0f} m, longer than the {float(l_max):.0f} m line: "
            f"use fewer or closer {sensors}.")


def spread_problems(methods: Sequence[str], params: Dict[str, Any], l_max: float) -> List[str]:
    """The chosen ERT and SRT spreads that do not fit the line, each as "METHOD: why"."""
    problems = []
    for method, cfg, count_key, spacing_key, sensors in (
            ("ERT", params.get("ert", {}), "num_electrodes", "electrode_spacing", "electrodes"),
            ("SRT", params.get("srt", {}), "num_sensors", "sensor_spacing", "geophones")):
        problem = (spread_problem(cfg.get(count_key, 72), cfg.get(spacing_key, 1.0),
                                  l_max, sensors) if method in methods else "")
        if problem:
            problems.append(f"{method}: {problem}")
    return problems


def range_problem(methods: Sequence[str], params: Dict[str, Any]) -> str:
    """Why a chosen EM survey's times or frequencies cannot run, or "" when they can.

    A first time after the last (or a lowest frequency above the highest) was
    simulated and saved in descending order without a word.

    >>> range_problem(["TDEM"], {"tdem": {"t_min_s": 5e-3, "t_max_s": 1e-5}})
    'TDEM: the first time (0.005 s) must be before the last (1e-05 s).'
    >>> range_problem(["ERT"], {"tdem": {"t_min_s": 5e-3, "t_max_s": 1e-5}})
    ''
    """
    tdem, fdem = params.get("tdem") or {}, params.get("fdem") or {}
    if "TDEM" in methods and float(tdem.get("t_min_s", 0)) >= float(tdem.get("t_max_s", 1)):
        return (f"TDEM: the first time ({float(tdem['t_min_s']):g} s) must be before the "
                f"last ({float(tdem['t_max_s']):g} s).")
    if "FDEM" in methods and float(fdem.get("f_min_hz", 0)) >= float(fdem.get("f_max_hz", 1)):
        return (f"FDEM: the lowest frequency ({float(fdem['f_min_hz']):g} Hz) must be below "
                f"the highest ({float(fdem['f_max_hz']):g} Hz).")
    return ""


def _fit_array_start(start: float, spacing: float, count: int, l_max: float) -> float:
    """Clamp the survey start so the whole array stays on the profile."""
    span = max(0.0, (count - 1) * spacing)
    if span >= l_max:
        return 0.0
    return float(min(max(0.0, start), l_max - span))


def sensor_positions(start: float, spacing: float, count: int, l_max: float) -> np.ndarray:
    """Distances along the profile of a spread's electrodes or geophones.

    Where the forward run puts them: the spread is moved back onto a profile of
    length ``l_max`` if it would run off the end.
    """
    first = _fit_array_start(float(start), float(spacing), int(count), float(l_max))
    return first + float(spacing) * np.arange(int(count))


def station_indices(n_profile: int, stations: int) -> np.ndarray:
    """The profile samples the EM and gravity stations sit on, both ends included.

    Exactly ``stations`` of them, evenly spread, or every sample when the
    profile has fewer. A whole-number step plus the last sample gave 26
    stations for 24 on a 219-sample line.

    >>> station_indices(219, 24).size
    24
    >>> station_indices(10, 4).tolist()
    [0, 3, 6, 9]
    >>> station_indices(5, 8).tolist()
    [0, 1, 2, 3, 4]
    """
    n, count = int(n_profile), max(1, int(stations))
    if count >= n:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, count)).astype(int))


# ---------------------------------------------------------------------------
# Full forward run (requires pygimli)
# ---------------------------------------------------------------------------
def run_hydro_forward(
    context: Dict[str, Any],
    params: Dict[str, Any],
    methods: Sequence[str],
    point1: Sequence[float],
    point2: Sequence[float],
    log: LogFn = _noop,
) -> Dict[str, Any]:
    """Run the real hydro->geophysics forward pipeline.

    Raises ``BackendUnavailable`` if pygimli / the hydro_to_* wrappers cannot be
    imported, so the caller can fall back to config export, and propagates any
    other exception from the forward run unchanged, to be reported as itself.
    """
    try:
        import matplotlib
        # Force the non-interactive Agg backend so pygimli's internal ``plt.show()``
        # cannot try to open a Qt window (which would block forever when a
        # QApplication is live and the forward runs on a worker thread).
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        plt.ioff()
        import pygimli as pg
        import pygimli.physics.traveltime as tt
        from pygimli.physics import ert as pg_ert
        # What build_profile_mesh uses, imported here so a missing backend is
        # reported as BackendUnavailable before any work is done.
        from PyHydroGeophysX.core.interpolation import create_surface_lines  # noqa: F401
        from PyHydroGeophysX.core.mesh_utils import MeshCreator  # noqa: F401
        from PyHydroGeophysX.Hydro_modular import (
            hydro_to_ert,
            hydro_to_fdem,
            hydro_to_gravity,
            hydro_to_srt,
            hydro_to_tdem,
        )
    except Exception as exc:  # ImportError or pygimli init failure
        raise BackendUnavailable(str(exc))
    from PyHydroGeophysX.visualization.axis_units import set_length_axis, set_section_axes

    # Unit the figures' length axes are shown in; the models stay in metres.
    unit = params.get("length_unit")
    methods = [m for m in methods if m in ALL_METHODS]
    # Without SimPEG the EM and gravity converters are placeholders (see
    # Hydro_modular). A run that needs one is refused here, as a missing backend
    # always was, rather than after ERT and SRT have been computed for nothing.
    for method, converter in (("TDEM", hydro_to_tdem), ("FDEM", hydro_to_fdem),
                              ("Gravity", hydro_to_gravity)):
        error = getattr(converter, "unavailable_because", None)
        if method in methods and error is not None:
            raise BackendUnavailable(
                f"{method} needs SimPEG, which could not be imported ({error}). Install "
                f"it with pip install \"pyhydrogeophysx[geophysics]\", or leave {method} "
                f"out to run the other methods.")
    profile = extract_profile(context, params, point1, point2, log=log)
    interpolator = profile["interpolator"]
    L_profile = profile["L_profile"]
    structure = profile["structure"]
    wc_profile = profile["water_content_profile"]
    por_profile = profile["porosity_profile"]
    n_layers, n_profile = wc_profile.shape
    problems = spread_problems(methods, params, float(L_profile[-1]))
    if problems:
        raise ValueError(problems[0])
    problem = range_problem(methods, params)
    if problem:
        raise ValueError(problem)

    out_dir = _output_root(context, params)
    figure_paths: List[str] = []
    data_paths: List[str] = []
    data_summary: Dict[str, Any] = {}
    display_paths: Dict[str, Dict[str, str]] = {}

    def _save_data(fn: Callable[[Path], None], name: str) -> None:
        """Best-effort save of a synthetic-data artifact; never break the run."""
        try:
            path = out_dir / name
            fn(path)
            data_paths.append(str(path))
        except Exception as exc:  # noqa: BLE001
            log(f"Could not save {name}: {exc}")

    def _save_display(method: str, panel: str, name: str, render: Callable[[Any], None]) -> None:
        """Render one method-specific model or measurement panel for the Results UI."""
        fig, ax = plt.subplots(figsize=(6.2, 4.5))
        try:
            render(ax)
            fig.tight_layout()
            path = out_dir / name
            fig.savefig(path, dpi=180, bbox_inches="tight")
            display_paths.setdefault(method, {})[panel] = str(path)
        finally:
            plt.close(fig)

    # Build the mesh once; ERT and SRT share it.
    log("Creating 2D mesh from layer boundaries")
    mesh_cfg = params.get("mesh", {})
    built = build_profile_mesh(L_profile, structure, wc_profile, por_profile,
                               quality=float(mesh_cfg.get("quality", 32)),
                               area=float(mesh_cfg.get("area", 1.0)))
    mesh, mesh_markers = built["mesh"], built["mesh_markers"]
    if built["coarsened"] > 1.0:
        log(f"The section is large: its cells were made {built['coarsened']:.1f} times larger, "
            f"to {mesh.cellCount():,} cells, so the forward runs fit in memory")
    wc_mesh, porosity_mesh = built["water_content"], built["porosity"]
    layer_markers, layer_idx = built["layer_markers"], built["layer_idx"]
    l_max = float(L_profile[-1])

    rho_parameters = _rho_parameters(params)
    ert_cfg = params.get("ert", {})
    srt_cfg = params.get("srt", {})
    seed = int(params.get("seed", 7))

    resistivity_model = velocity_model = None
    ert_data = srt_data = None

    if "ERT" in methods:
        count = int(ert_cfg.get("num_electrodes", 72))
        spacing = float(ert_cfg.get("electrode_spacing", 1.0))
        start = _fit_array_start(float(ert_cfg.get("electrode_start", 0.0)), spacing, count, l_max)
        log(f"Running ERT forward ({count} electrodes, scheme {ert_cfg.get('scheme_name', 'wa')})")
        ert_data, resistivity_model = hydro_to_ert(
            water_content=wc_mesh, porosity=porosity_mesh, mesh=mesh,
            profile_interpolator=interpolator, layer_idx=layer_idx, structure=structure,
            marker_labels=layer_markers, rho_parameters=rho_parameters,
            electrode_spacing=spacing, electrode_start=start, num_electrodes=count,
            scheme_name=str(ert_cfg.get("scheme_name", "wa")),
            noise_level=float(ert_cfg.get("noise_level", 0.03)),
            abs_error=float(ert_cfg.get("abs_error", 0.0)),
            rel_error=float(ert_cfg.get("rel_error", 0.03)),
            mesh_markers=mesh_markers, verbose=False, seed=seed,
        )
        data_summary["ert_count"] = int(ert_data.size())
        _save_data(lambda p: ert_data.save(str(p)), "ert_data.dat")
        _save_data(lambda p: np.save(p, np.asarray(resistivity_model, dtype=float)),
                   "resistivity_model.npy")

    if "SRT" in methods:
        count = int(srt_cfg.get("num_sensors", 72))
        spacing = float(srt_cfg.get("sensor_spacing", 1.0))
        start = _fit_array_start(float(srt_cfg.get("sensor_start", 0.0)), spacing, count, l_max)
        log(f"Running SRT forward ({count} sensors)")
        vel_parameters = params.get("srt_vel") or DEFAULT_VEL_PARAMETERS
        srt_data, velocity_model = hydro_to_srt(
            water_content=wc_mesh, porosity=porosity_mesh, mesh=mesh,
            profile_interpolator=interpolator, layer_idx=layer_idx, structure=structure,
            marker_labels=layer_markers, vel_parameters=vel_parameters,
            sensor_spacing=spacing, sensor_start=start, num_sensors=count,
            shot_distance=int(round(float(srt_cfg.get("shot_distance", 5)))),
            noise_level=float(srt_cfg.get("noise_level", 0.01)),
            noise_abs=float(srt_cfg.get("noise_abs", 1e-5)),
            mesh_markers=mesh_markers, verbose=False, seed=seed,
        )
        data_summary["srt_count"] = int(srt_data.size())
        _save_data(lambda p: srt_data.save(str(p)), "srt_data.dat")
        _save_data(lambda p: np.save(p, np.asarray(velocity_model, dtype=float)),
                   "velocity_model.npy")

    if resistivity_model is not None or velocity_model is not None:
        if resistivity_model is not None:
            def render_ert_model(ax) -> None:
                pg.show(mesh, resistivity_model, ax=ax, cMap="Spectral_r", label="Resistivity (ohm m)")
                set_section_axes(ax, mesh=mesh, unit=unit)
                ax.set_title("ERT resistivity model")

            def render_ert_measurement(ax) -> None:
                pg_ert.show(ert_data, ax=ax)
                ax.set_title("Synthetic ERT measurements")

            _save_display("ERT", "model", "ert_model.png", render_ert_model)
            _save_display("ERT", "measurement", "ert_measurements.png", render_ert_measurement)
        if velocity_model is not None:
            def render_srt_model(ax) -> None:
                pg.show(mesh, velocity_model, ax=ax, cMap="turbo", label="Velocity (m/s)")
                set_section_axes(ax, mesh=mesh, unit=unit)
                ax.set_title("Seismic velocity model")

            def render_srt_measurement(ax) -> None:
                tt.drawFirstPicks(ax, srt_data)
                ax.set_title("Synthetic seismic first arrivals")

            _save_display("SRT", "model", "srt_velocity_model.png", render_srt_model)
            _save_display("SRT", "measurement", "srt_first_arrivals.png", render_srt_measurement)
        fig = plt.figure(figsize=(13, 7))
        if resistivity_model is not None:
            ax1 = fig.add_subplot(2, 2, 1)
            pg.show(mesh, resistivity_model, ax=ax1, cMap="Spectral_r", label="Resistivity (ohm m)")
            set_section_axes(ax1, mesh=mesh, unit=unit)
            ax1.set_title("2D resistivity model")
            ax3 = fig.add_subplot(2, 2, 3)
            pg_ert.show(ert_data, ax=ax3)
            ax3.set_title("Synthetic ERT response")
        if velocity_model is not None:
            ax2 = fig.add_subplot(2, 2, 2)
            pg.show(mesh, velocity_model, ax=ax2, cMap="turbo", label="Velocity (m/s)")
            set_section_axes(ax2, mesh=mesh, unit=unit)
            ax2.set_title("2D velocity model")
            ax4 = fig.add_subplot(2, 2, 4)
            tt.drawFirstPicks(ax4, srt_data)
            ax4.set_title("Synthetic SRT first arrivals")
        fig.tight_layout()
        ert_srt_path = out_dir / "ert_srt_models.png"
        fig.savefig(ert_srt_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figure_paths.append(str(ert_srt_path))
        _save_data(lambda p: mesh.save(str(p)), "model_mesh.bms")

    # Pseudo-2D EM / gravity along the same profile.
    em_methods = [m for m in methods if m in ("TDEM", "FDEM", "Gravity")]
    if em_methods:
        station_idx = station_indices(n_profile, int(params.get("em_stations", 24)))
        x_station = L_profile[station_idx]
        wc_station = wc_profile[:, station_idx]
        por_station = por_profile[:, station_idx]
        structure_station = structure[:, station_idx]

        fig_model, ax_model = plt.subplots(figsize=(6.2, 4.5))
        im_model = ax_model.imshow(np.asarray(wc_profile, dtype=float), aspect="auto", origin="upper",
                                   extent=[float(L_profile[0]), float(L_profile[-1]), n_layers, 0],
                                   cmap="Blues")
        set_length_axis(ax_model, "x", "Distance along profile", unit=unit)
        ax_model.set_ylabel("Layer index (surface \u2192 depth)")
        ax_model.set_title("Hydrologic profile input")
        fig_model.colorbar(im_model, ax=ax_model, label="Water content")
        fig_model.tight_layout()
        hydro_model_path = out_dir / "hydrologic_profile_model.png"
        fig_model.savefig(hydro_model_path, dpi=180, bbox_inches="tight")
        plt.close(fig_model)
        for method in em_methods:
            display_paths.setdefault(method, {})["model"] = str(hydro_model_path)

        fig, axes = plt.subplots(1, max(1, len(em_methods)), figsize=(5.2 * len(em_methods), 4.4), squeeze=False)
        col = 0
        if "TDEM" in methods:
            tdem_cfg = params.get("tdem", {})
            log("Running TDEM forward")
            times = np.logspace(
                float(np.log10(float(tdem_cfg.get("t_min_s", 1e-5)))),
                float(np.log10(float(tdem_cfg.get("t_max_s", 1e-2)))),
                int(tdem_cfg.get("n_gates", 28)),
            )
            tdem_noisy, tdem_clean, _, _ = hydro_to_tdem(
                water_content=wc_station, porosity=por_station, layer_boundaries=structure_station,
                times=times,
                sigma_w=float(tdem_cfg.get("sigma_w", 0.05)),
                m=float(tdem_cfg.get("m", 1.5)),
                n=float(tdem_cfg.get("n", 2.0)),
                sigma_s=float(tdem_cfg.get("sigma_s", 0.0)),
                source_radius=float(tdem_cfg.get("source_radius", 10.0)),
                noise_level=float(tdem_cfg.get("noise_level", 0.03)),
                seed=seed, verbose=False,
            )
            ax = axes[0][col]; col += 1
            im = ax.pcolormesh(x_station, times, np.abs(tdem_clean).T, shading="auto", cmap="magma")
            ax.set_yscale("log"); set_length_axis(ax, "x", "Distance", unit=unit); ax.set_ylabel("Time (s)")
            ax.set_title("Pseudo-2D TDEM |response|"); fig.colorbar(im, ax=ax)
            def render_tdem_measurement(ax) -> None:
                image = ax.pcolormesh(x_station, times, np.abs(tdem_clean).T, shading="auto", cmap="magma")
                ax.set_yscale("log"); set_length_axis(ax, "x", "Distance", unit=unit); ax.set_ylabel("Time (s)")
                ax.set_title("Synthetic TDEM measurements")
                ax.figure.colorbar(image, ax=ax, label="|response|")

            _save_display("TDEM", "measurement", "tdem_measurements.png", render_tdem_measurement)
            data_summary["tdem_shape"] = list(np.asarray(tdem_clean).shape)
            _save_data(lambda p: np.savez(p, times=times, clean=np.asarray(tdem_clean),
                                          noisy=np.asarray(tdem_noisy), x_station=x_station),
                       "tdem_response.npz")
        if "FDEM" in methods:
            fdem_cfg = params.get("fdem", {})
            log("Running FDEM forward")
            freqs = np.logspace(
                float(np.log10(float(fdem_cfg.get("f_min_hz", 10.0)))),
                float(np.log10(float(fdem_cfg.get("f_max_hz", 1e4)))),
                int(fdem_cfg.get("n_freqs", 18)),
            )
            _, fdem_clean, _, _ = hydro_to_fdem(
                water_content=wc_station, porosity=por_station, layer_boundaries=structure_station,
                frequencies=freqs,
                sigma_w=float(fdem_cfg.get("sigma_w", 0.05)),
                m=float(fdem_cfg.get("m", 1.5)),
                n=float(fdem_cfg.get("n", 2.0)),
                sigma_s=float(fdem_cfg.get("sigma_s", 0.0)),
                source_location=np.array([float(fdem_cfg.get("source_x", 0.0)), 0.0, 0.0]),
                receiver_location=np.array([float(fdem_cfg.get("receiver_x", 12.0)), 0.0, 0.0]),
                source_radius=float(fdem_cfg.get("source_radius", 10.0)),
                receiver_orientation=str(fdem_cfg.get("receiver_orientation", "z")),
                receiver_component=str(fdem_cfg.get("receiver_component", "secondary")),
                waveform_type=str(fdem_cfg.get("waveform_type", "dipole")),
                noise_level=float(fdem_cfg.get("noise_level", 0.03)),
                seed=seed, verbose=False,
            )
            ax = axes[0][col]; col += 1
            im = ax.pcolormesh(x_station, freqs, np.abs(np.imag(fdem_clean)).T, shading="auto", cmap="viridis")
            ax.set_yscale("log"); set_length_axis(ax, "x", "Distance", unit=unit); ax.set_ylabel("Frequency (Hz)")
            ax.set_title("Pseudo-2D FDEM |imag|"); fig.colorbar(im, ax=ax)
            def render_fdem_measurement(ax) -> None:
                image = ax.pcolormesh(x_station, freqs, np.abs(np.imag(fdem_clean)).T,
                                      shading="auto", cmap="viridis")
                ax.set_yscale("log"); set_length_axis(ax, "x", "Distance", unit=unit); ax.set_ylabel("Frequency (Hz)")
                ax.set_title("Synthetic FDEM measurements")
                ax.figure.colorbar(image, ax=ax, label="|imaginary response|")

            _save_display("FDEM", "measurement", "fdem_measurements.png", render_fdem_measurement)
            data_summary["fdem_shape"] = list(np.asarray(fdem_clean).shape)
            _save_data(lambda p: np.savez(p, frequencies=freqs, clean=np.asarray(fdem_clean),
                                          x_station=x_station), "fdem_response.npz")
        if "Gravity" in methods:
            grav_cfg = params.get("gravity", {})
            log("Running gravity forward")
            grav_noisy, grav_clean, _, _ = hydro_to_gravity(
                water_content=wc_station, porosity=por_station, layer_boundaries=structure_station,
                station_positions=x_station,
                rho_matrix=float(grav_cfg.get("rho_matrix", 2650.0)),
                rho_water=float(grav_cfg.get("rho_water", 1000.0)),
                rho_air=float(grav_cfg.get("rho_air", 1.225)),
                sensor_height=float(grav_cfg.get("sensor_height", 1.0)),
                noise_level=float(grav_cfg.get("noise_level", 0.02)),
                mesh_nx=int(grav_cfg.get("mesh_nx", 80)),
                mesh_nz=int(grav_cfg.get("mesh_nz", 60)),
                model_width_y=float(grav_cfg.get("model_width_y", 12.0)),
                seed=seed, verbose=False,
            )
            ax = axes[0][col]; col += 1
            ax.plot(x_station, grav_clean, "k-", lw=1.6, label="clean")
            ax.plot(x_station, grav_noisy, "o", ms=3.5, alpha=0.7, label="noisy")
            set_length_axis(ax, "x", "Distance", unit=unit); ax.set_ylabel("Gravity anomaly (mGal)")
            ax.set_title("Pseudo-2D gravity"); ax.grid(True, alpha=0.25); ax.legend(loc="best")
            def render_gravity_measurement(ax) -> None:
                ax.plot(x_station, grav_clean, "k-", lw=1.6, label="clean")
                ax.plot(x_station, grav_noisy, "o", ms=3.5, alpha=0.7, label="noisy")
                set_length_axis(ax, "x", "Distance", unit=unit); ax.set_ylabel("Gravity anomaly (mGal)")
                ax.set_title("Synthetic gravity measurements")
                ax.grid(True, alpha=0.25); ax.legend(loc="best")

            _save_display("Gravity", "measurement", "gravity_measurements.png", render_gravity_measurement)
            data_summary["gravity_range_mGal"] = [float(np.min(grav_clean)), float(np.max(grav_clean))]
            _save_data(lambda p: np.savez(p, station_x=x_station, clean=np.asarray(grav_clean),
                                          noisy=np.asarray(grav_noisy)), "gravity_response.npz")
        fig.tight_layout()
        em_path = out_dir / "em_gravity_profile.png"
        fig.savefig(em_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figure_paths.append(str(em_path))

    # Always write the survey config alongside the figures.
    config = build_survey_config(context, params, methods, point1, point2, profile=profile)
    config_path = out_dir / "survey_config.json"
    io_utils.write_json(config_path, config)

    return {
        "status": "ok",
        "methods": list(methods),
        "selected_points": [profile["point1"], profile["point2"]],
        "snapshot_index": profile["snapshot_index"],
        "num_profile_points": int(n_profile),
        "mesh_cells": int(mesh.cellCount()),
        "config_path": str(config_path),
        "figure_paths": figure_paths,
        "display_paths": display_paths,
        "data_paths": data_paths,
        "data_summary": data_summary,
        "output_dir": str(out_dir),
    }
