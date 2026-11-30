"""Hydrological model output as the bundle the hydro-to-geophysics tools read.

The bundle is four arrays in one folder: water content, porosity, the top
surface and the layer bottoms. The desktop studio's hydro page reads the top
surface as ``top.npy`` (:data:`PyHydroGeophysX.Hydro_modular.hydro_to_geophysics.HYDRO_FILES`);
the Streamlit pages and :mod:`PyHydroGeophysX.data_access` read ``top.txt``.
The MODFLOW and ParFlow converters lived in the Streamlit app and wrote only
``top.txt``, so a converted model could not be opened in the studio. Both
names are written here.

Layers run from the surface down and rows from the north, as in MODFLOW. A
bundle may also hold :data:`GRID_FILE`, its cell sizes in metres; without it
a cell is one metre across.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
#: ``progress(done, total)``: called after each time step a conversion writes.
ProgressFn = Callable[[int, int], None]

#: The files a bundle holds. ``top.txt`` carries the same surface as ``top.npy``.
BUNDLE_FILES = ("Watercontent.npy", "Porosity.npy", "top.npy", "top.txt", "bot.npy")
#: Optional: the cell sizes (``dx`` along a row, ``dy`` along a column, metres)
#: and where the bundle came from.
GRID_FILE = "grid.json"


def read_grid(data_dir: PathLike) -> dict:
    """A bundle's :data:`GRID_FILE` as a dict; empty without a readable one."""
    try:
        grid = json.loads((Path(data_dir) / GRID_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return grid if isinstance(grid, dict) else {}


def read_cell_size(data_dir: PathLike) -> Tuple[float, float]:
    """A bundle's ``(dx, dy)`` in metres, from its :data:`GRID_FILE`; ``(1, 1)`` without one."""
    grid = read_grid(data_dir)
    try:
        dx, dy = float(grid["dx"]), float(grid["dy"])
    except (ValueError, KeyError, TypeError):
        return 1.0, 1.0
    return (dx, dy) if dx > 0 and dy > 0 else (1.0, 1.0)


def write_hydro_bundle(out_dir: PathLike, water_content: np.ndarray, porosity: np.ndarray,
                       top: np.ndarray, bot: np.ndarray) -> Path:
    """Write the four bundle arrays to ``out_dir``.

    Parameters
    ----------
    out_dir : str or Path
        Folder to write into; created when missing.
    water_content : ndarray
        ``(n_time, n_layers, ny, nx)`` volumetric water content.
    porosity : ndarray
        ``(n_layers, ny, nx)``.
    top : ndarray
        ``(ny, nx)`` top surface; written as ``top.npy`` and ``top.txt``.
    bot : ndarray
        ``(n_layers, ny, nx)`` layer bottom elevations.

    Returns
    -------
    Path
        ``out_dir``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path / "Watercontent.npy"), water_content)
    _write_layers(out_path, porosity, top, bot)
    return out_path


def _write_layers(out_path: Path, porosity: np.ndarray, top: np.ndarray, bot: np.ndarray) -> None:
    """The bundle's arrays other than the water content."""
    np.save(str(out_path / "Porosity.npy"), porosity)
    np.save(str(out_path / "top.npy"), top)
    np.savetxt(str(out_path / "top.txt"), top)
    np.save(str(out_path / "bot.npy"), bot)


def _unit_layers(n_lay: int, n_rows: int, n_cols: int):
    """A surface at 0 and layers 1 m thick below it, for models without geometry."""
    top = np.zeros((n_rows, n_cols))
    bot = np.zeros((n_lay, n_rows, n_cols))
    for k in range(n_lay):
        bot[k, :, :] = -(k + 1)
    return top, bot


def modflow_to_hydro_bundle(modflow_dir: PathLike, idomain_file: str, model_name: str,
                            nlay: int = 3, out_dir: Optional[PathLike] = None) -> str:
    """Load MODFLOW outputs and write them as a hydro bundle.

    Water content comes from the model's ``WaterContent`` output, porosity from
    the model files through flopy (a uniform 0.3 when flopy is not installed).
    The model's own layer elevations are not read: the surface is set at 0 and
    each layer is 1 m thick.

    Parameters
    ----------
    modflow_dir : str or Path
        The MODFLOW model folder.
    idomain_file : str
        The active-cell array in that folder (``.npy`` or text).
    model_name : str
        The model name, for the porosity lookup.
    nlay : int
        Layers to read from the water-content output.
    out_dir : str or Path, optional
        Where to write the bundle; a new temporary folder by default.

    Returns
    -------
    str
        The folder holding the bundle.
    """
    from PyHydroGeophysX.model_output.water_content import MODFLOWWaterContent

    modflow_path = Path(modflow_dir)
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="phgx_mf_")

    id_path = modflow_path / idomain_file
    if id_path.suffix == ".npy":
        idomain = np.load(str(id_path))
    else:
        idomain = np.loadtxt(str(id_path))

    # Water content, (nt, nlay, nrows, ncols).
    wc_proc = MODFLOWWaterContent(model_directory=str(modflow_path), idomain=idomain)
    water_content = wc_proc.load_time_range(start_idx=0, end_idx=None, nlay=nlay)

    # Porosity, (nlay, nrows, ncols). flopy is optional.
    porosity = None
    try:
        from PyHydroGeophysX.model_output.water_content import MODFLOWPorosity
        por_proc = MODFLOWPorosity(model_directory=str(modflow_path), model_name=model_name)
        porosity = por_proc.load_porosity()
    except ImportError:
        pass

    _, n_lay, n_rows, n_cols = water_content.shape
    if porosity is None:
        porosity = np.full((n_lay, n_rows, n_cols), 0.3)
    top, bot = _unit_layers(n_lay, n_rows, n_cols)
    return str(write_hydro_bundle(out_dir, water_content, porosity, top, bot))


def _parflow_outputs(folder: Path, run_name: Optional[str] = None
                     ) -> Tuple[Optional[str], List[os.DirEntry]]:
    """A ParFlow run's name and its ``<run>.out.*.pfb`` files, from one listing of ``folder``.

    The run is the first ``*.out.satur.*.pfb`` file's when ``run_name`` is not
    given; ``(None, [])`` when there is none. Names match as
    :meth:`pathlib.Path.glob` matches them (regardless of case on Windows).
    """
    try:
        with os.scandir(folder) as listing:
            entries = [entry for entry in listing if fnmatch.fnmatch(entry.name, "*.out.*.pfb")]
    except OSError:                                            # as Path.glob: no folder, no files
        entries = []
    if not run_name:
        names = sorted(entry.name for entry in entries
                       if fnmatch.fnmatch(entry.name, "*.out.satur.*.pfb"))
        if not names:
            return None, []
        run_name = names[0].split(".out.satur.")[0]
    return run_name, [entry for entry in entries
                      if fnmatch.fnmatch(entry.name, f"{run_name}.out.*.pfb")]


def parflow_run_name(folder: PathLike) -> Optional[str]:
    """The ``<run>`` of a ParFlow output folder's ``<run>.out.satur.*.pfb`` files, or None."""
    return _parflow_outputs(Path(folder))[0]


def _parflow_signature(outputs: List[os.DirEntry]) -> str:
    """Changes whenever one of the run's output files does; one stat of each."""
    stats = []
    for entry in outputs:
        stat = entry.stat()
        stats.append((entry.name, stat.st_size, stat.st_mtime_ns))
    return hashlib.sha1(repr(sorted(stats)).encode()).hexdigest()


def _surface_first(array: np.ndarray) -> np.ndarray:
    """A view of a ParFlow ``(..., nz, ny, nx)`` array with the top layer and the northern row first."""
    return array[..., ::-1, ::-1, :]


def parflow_to_hydro_bundle(parflow_dir: PathLike, run_name: Optional[str] = None,
                            out_dir: Optional[PathLike] = None,
                            progress: Optional[ProgressFn] = None) -> str:
    """Load ParFlow outputs and write them as a hydro bundle.

    ParFlow counts layers from the bottom and rows from the south; the bundle
    counts both from the top, so both are turned round. Water content is
    saturation times porosity; cells outside the mask become NaN, as do the
    layer bottoms of columns with no active cell.

    The geometry is the porosity file's PFB header: cells ``dx`` by ``dy``
    (written to :data:`GRID_FILE`) and layers ``dz`` thick, times the run's
    ``<run>.out.dz_mult.pfb`` when the folder has it. The top is the grid's
    top, ``z0`` plus the layers' thickness: a terrain-following model's land
    surface is not in its outputs.

    Water content is written one time step at a time, so a long run is never
    held in memory whole.

    Parameters
    ----------
    parflow_dir : str or Path
        The ParFlow run folder.
    run_name : str, optional
        The run name the ``.pfb`` files start with; found from the
        saturation files when not given.
    out_dir : str or Path, optional
        Where to write the bundle; a new temporary folder by default.
    progress : callable, optional
        ``progress(done, total)`` after each time step written; an exception
        it raises stops the conversion.

    Returns
    -------
    str
        The folder holding the bundle.
    """
    pf_path = Path(parflow_dir)
    run_name, outputs = _parflow_outputs(pf_path, run_name)
    if not run_name:
        raise FileNotFoundError(f"No ParFlow saturation files (*.out.satur.*.pfb) in {pf_path}.")
    out_path = Path(out_dir if out_dir is not None else tempfile.mkdtemp(prefix="phgx_pf_"))
    _write_parflow_bundle(pf_path, run_name, outputs, _parflow_signature(outputs), out_path,
                          progress)
    return str(out_path)


def _write_parflow_bundle(pf_path: Path, run_name: str, outputs: List[os.DirEntry],
                          signature: str, out_path: Path,
                          progress: Optional[ProgressFn]) -> None:
    """The conversion of :func:`parflow_to_hydro_bundle`, from the run's listed ``outputs``."""
    from PyHydroGeophysX.model_output.parflow_output import (
        ParflowPorosity,
        ParflowSaturation,
        read_pfb,
        read_pfb_header,
    )

    out_path.mkdir(parents=True, exist_ok=True)
    # The grid file is written last, so a conversion that stops part way is
    # never taken for a finished one (parflow_bundle).
    (out_path / GRID_FILE).unlink(missing_ok=True)

    por_proc = ParflowPorosity(model_directory=str(pf_path), run_name=run_name)
    porosity = por_proc.load_porosity()                        # (nz, ny, nx), bottom first
    try:
        inactive = por_proc.load_mask() == 0
    except FileNotFoundError:
        inactive = np.zeros(porosity.shape, dtype=bool)
    porosity[inactive] = np.nan

    # Every output of a run is on the same grid.
    header = read_pfb_header(str(min(
        pf_path / entry.name for entry in outputs
        if fnmatch.fnmatch(entry.name, f"{run_name}.out.satur.*.pfb"))))
    dz_mult_path = pf_path / f"{run_name}.out.dz_mult.pfb"
    thickness = header["dz"] * (read_pfb(str(dz_mult_path)) if dz_mult_path.exists()
                                else np.ones(porosity.shape))
    top = header["z0"] + thickness.sum(axis=0)
    bot = top - np.cumsum(thickness[::-1], axis=0)             # top layer first
    bot[:, inactive.all(axis=0)] = np.nan
    top, bot = top[::-1, :], bot[:, ::-1, :]                   # northern row first

    sat_proc = ParflowSaturation(model_directory=str(pf_path), run_name=run_name)
    times = list(sat_proc.available_timesteps)
    water_content = np.lib.format.open_memmap(
        str(out_path / "Watercontent.npy"), mode="w+", dtype=float,
        shape=(len(times),) + porosity.shape)
    try:
        for index in range(len(times)):
            saturation = sat_proc.load_timestep(index)
            saturation[inactive] = np.nan
            water_content[index] = _surface_first(saturation * porosity)
            if progress is not None:
                progress(index + 1, len(times))
        water_content.flush()
    finally:
        # Unmapped even when stopped, so the next conversion can rewrite the file.
        del water_content

    _write_layers(out_path, _surface_first(porosity), top, bot)
    (out_path / GRID_FILE).write_text(json.dumps({
        "dx": header["dx"], "dy": header["dy"],
        "layer_thickness": ("from dz_mult" if dz_mult_path.exists() else header["dz"]),
        "source": "ParFlow", "run_name": run_name, "source_dir": str(pf_path.resolve()),
        "parflow_timesteps": times,
        "source_signature": signature,
    }, indent=2), encoding="utf-8")


def parflow_bundle(parflow_dir: PathLike, cache_root: PathLike,
                   progress: Optional[ProgressFn] = None) -> Path:
    """The hydro bundle of a ParFlow run folder, converted once into ``cache_root``.

    Converted again when one of the run's output files has changed since;
    ``progress`` is as for :func:`parflow_to_hydro_bundle`.
    """
    pf_path = Path(parflow_dir).resolve()
    run_name, outputs = _parflow_outputs(pf_path)
    if not run_name:
        raise FileNotFoundError(f"No ParFlow saturation files (*.out.satur.*.pfb) in {pf_path}.")
    key = hashlib.sha1(str(pf_path).lower().encode()).hexdigest()[:10]
    out_path = Path(cache_root) / f"parflow_{run_name}_{key}"
    signature = _parflow_signature(outputs)
    current = read_grid(out_path).get("source_signature") == signature
    if not (current and all((out_path / name).exists() for name in BUNDLE_FILES)):
        _write_parflow_bundle(pf_path, run_name, outputs, signature, out_path, progress)
    return out_path


__all__ = ["BUNDLE_FILES", "GRID_FILE", "modflow_to_hydro_bundle", "parflow_bundle",
           "parflow_run_name", "parflow_to_hydro_bundle", "read_cell_size", "read_grid",
           "write_hydro_bundle"]
