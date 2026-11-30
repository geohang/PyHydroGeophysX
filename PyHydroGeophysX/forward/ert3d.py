"""Synthetic 3D ERT forward modeling on a built mesh (Qt-free, worker-safe).

Given a 3D mesh + electrode layout (as produced by
:func:`mesh3d_builder.generate_mesh`) and a resistivity model, this generates
synthetic 3D ERT apparent-resistivity data. It follows the steps of
``examples/Ex_3D_ERT_forward.py``: build an ERT data container with 3D geometric
factors (:func:`core.mesh_3d.create_3d_ert_data_container`), run pygimli's
``ERTModelling`` response via :class:`forward.ert_forward.ERTForwardModeling`, add
noise, and save a pygimli ``.dat`` file plus a resistivity VTK.

Nothing here imports PySide6, so it is safe to call from a worker thread. pygimli
and the geophysics helpers are imported lazily inside :func:`run_ert3d_forward`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from PyHydroGeophysX.data_processing import table_io as io_utils
from PyHydroGeophysX._internal.optional_dependencies import BackendUnavailable


#: Peak memory of PyGIMLi's 3D ERT forward per cell of the mesh it solves on,
#: measured on prism meshes (29.5 kB with singularity removal, 22 kB without:
#: 3.1 and 2.4 GB for 106,000 cells), rounded up, and what the process holds
#: before it starts.
_BYTES_PER_CELL = {True: 32e3, False: 24e3}
_BASE_BYTES = 0.4e9


def forward_plan(n_cells: int, available: Optional[float] = None) -> Dict[str, Any]:
    """How a 3D forward on ``n_cells`` cells is run, and what memory it needs.

    PyGIMLi refines the mesh into eight cells for each (H2) before it solves,
    so a mesh of 12,000 cells is solved on 97,000. With singularity removal
    the error of a Wenner reading is about 1 % on the builder's default mesh
    (3.5 % without), and it costs a third more memory. ``available`` is the
    free memory in bytes (read with psutil when not given). Singularity
    removal is dropped, and ``note`` says so, when only that makes the run
    fit in 70 % of it; a run that does not fit even then raises ValueError
    naming the cells and the memory, before it can exhaust the machine.

    >>> plan = forward_plan(6688, available=16e9)
    >>> plan["forward_cells"], plan["sr"], round(plan["need_gb"], 1)
    (53504, True, 2.1)
    >>> forward_plan(12160, available=4e9)["sr"]
    False
    """
    cells = 8 * int(n_cells)
    if available is None:
        try:
            import psutil

            available = float(psutil.virtual_memory().available)
        except Exception:  # noqa: BLE001 - without psutil the run is not held back
            available = float("inf")
    need = {sr: _BASE_BYTES + per_cell * cells for sr, per_cell in _BYTES_PER_CELL.items()}
    budget = 0.7 * float(available)
    if need[True] <= budget:
        return {"forward_cells": cells, "sr": True, "need_gb": need[True] / 1e9, "note": ""}
    if need[False] <= budget:
        return {"forward_cells": cells, "sr": False, "need_gb": need[False] / 1e9,
                "note": (f"Run without singularity removal, which would need about "
                         f"{need[True] / 1e9:.1f} GB of the {available / 1e9:.1f} GB free: "
                         "the readings carry a few per cent more discretisation error.")}
    raise ValueError(
        f"The 3D forward would solve on {cells:,} cells (PyGIMLi refines each of the mesh's "
        f"{int(n_cells):,} into eight) and need about {need[False] / 1e9:.1f} GB, more than "
        f"the {available / 1e9:.1f} GB free can hold. Build a coarser mesh: a larger "
        "electrode refinement, fine layer dz or largest cell, or fewer sensors.")


def run_ert3d_forward(
    mesh: Any,
    electrodes: Any,
    scheme: str = "dd",
    background_res: float = 100.0,
    marker_res: Optional[Dict[int, float]] = None,
    noise: float = 0.03,
    seed: int = 42,
    output_dir: str = ".",
    log: Optional[Callable[[str], None]] = None,
    zones: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run a 3D ERT forward simulation and save synthetic data.

    Parameters
    ----------
    mesh : pygimli.Mesh
        Forward mesh (e.g. from ``mesh3d_builder.generate_mesh``).
    electrodes : pandas.DataFrame
        Electrode positions with ``x, y, z`` columns.
    scheme : str
        Measurement scheme (``dd``, ``wa``, ``slm``, ``wb`` ...).
    background_res : float
        Resistivity (ohm-m) applied to every cell by default.
    marker_res : dict, optional
        Per-region resistivity override, keyed by mesh cell marker.
    noise : float
        Relative Gaussian noise added to the synthetic apparent resistivity.
    seed : int
        Random seed for the noise.
    output_dir : str
        Directory under which an ``ert3d_forward`` folder is written.
    log : callable, optional
        Progress callback taking one string.
    zones : list of dict, optional
        Boxes of known resistivity (see ``core.mesh_3d.normalize_box_zones``):
        every cell whose centre lies in one takes its resistivity, after
        ``marker_res``, the later zone where they overlap. On a mesh built to
        follow the zones that is the box exactly.
    """
    say = log or (lambda *_: None)
    try:
        from pygimli.physics import ert

        from PyHydroGeophysX.core.mesh_3d import create_3d_ert_data_container
        from PyHydroGeophysX.forward.ert_forward import ERTForwardModeling
    except Exception as exc:  # noqa: BLE001
        raise BackendUnavailable(str(exc))

    if mesh is None or electrodes is None:
        raise ValueError("A generated 3D mesh and electrode layout are required.")

    say(f"Building 3D ERT data container (scheme={scheme})…")
    data = create_3d_ert_data_container(electrodes, scheme=scheme, dimension=3)

    n_cells = int(mesh.cellCount())
    res = np.full(n_cells, float(background_res), dtype=float)
    markers = np.asarray(mesh.cellMarkers(), dtype=int)
    applied_markers: Dict[int, float] = {}
    for m, r in (marker_res or {}).items():
        mask = markers == int(m)
        if mask.any():
            res[mask] = float(r)
            applied_markers[int(m)] = float(r)
    applied_zones = []
    if zones:
        from PyHydroGeophysX.core.mesh_3d import box_zone_owner, normalize_box_zones

        zones = normalize_box_zones(zones)
        owner = box_zone_owner(np.asarray(mesh.cellCenters(), dtype=float), zones)
        for index, zone in enumerate(zones):
            cells = owner == index
            res[cells] = zone["resistivity"]
            applied_zones.append({"name": zone["name"], "resistivity": zone["resistivity"],
                                  "cells": int(cells.sum())})
        say("Zones: " + "; ".join(f"{z['name']} {z['resistivity']:g} ohm-m in "
                                  f"{z['cells']} cells" for z in applied_zones))
    res = np.clip(res, 1e-3, 1e6)

    plan = forward_plan(n_cells)
    say(f"Running 3D ERT forward ({data.size()} measurements, {n_cells} cells, "
        f"{plan['forward_cells']:,} after PyGIMLi's refinement, about {plan['need_gb']:.1f} GB)…")
    if plan["note"]:
        say(plan["note"])
    fwd = ERTForwardModeling(mesh, data, sr=plan["sr"])
    # The forward takes one value per cell of its parameter domain: the outer
    # region (marker 1) is PyGIMLi's background, filled from its neighbours.
    # A value per mesh cell was taken without a word and put on the wrong
    # cells (an 11 for the 13.8 a Wenner array reads over 2 m of 10 on 100).
    para = fwd.fwd_operator.paraDomain
    from scipy.spatial import cKDTree

    index = cKDTree(np.asarray(mesh.cellCenters(), dtype=float)).query(
        np.asarray(para.cellCenters(), dtype=float))[1]
    response = np.asarray(fwd.forward(res[index], log_transform=False), dtype=float)
    # The factors above are a flat ground's. Over topography a uniform ground
    # does not read its own resistivity with them, and the ERT page flagged the
    # file and rebuilt them; the mesh's own, from a uniform run of the same
    # forward, go into the file instead.
    sensors = np.asarray(data.sensorPositions(), dtype=float)
    if np.ptp(sensors[:, 2]) > 1e-6 * max(1.0, float(np.ptp(sensors[:, :2], axis=0).max())):
        say("The ground is not flat: geometric factors from a uniform run on the mesh…")
        uniform = np.asarray(fwd.forward(np.ones(len(index)), log_transform=False), dtype=float)
        data["k"] = np.asarray(data["k"], dtype=float) / uniform
        response = response / uniform

    rng = np.random.default_rng(int(seed))
    noisy = response * (1.0 + float(noise) * rng.standard_normal(response.size))
    data["rhoa"] = noisy
    try:
        mgr = ert.ERTManager(data)
        data["err"] = mgr.estimateError(data, relativeError=float(noise), absoluteUError=1e-4)
    except Exception:  # noqa: BLE001 - error estimate is best effort
        data["err"] = np.abs(float(noise) * noisy)

    out = io_utils.ensure_dir(Path(output_dir) / "ert3d_forward")
    dat_path = out / "synthetic_3d_ert.dat"
    data.save(str(dat_path))
    say(f"Saved synthetic data to {dat_path}")

    vtk_path: Optional[Path] = out / "forward_3d_resistivity.vtk"
    try:
        mesh["resistivity"] = res
        mesh.exportVTK(str(vtk_path))
    except Exception:  # noqa: BLE001 - VTK export is optional
        vtk_path = None

    finite = response[np.isfinite(response)]
    return {
        "status": "ok",
        "scheme": scheme,
        "n_measurements": int(data.size()),
        "n_cells": n_cells,
        "background_res": float(background_res),
        "marker_res": applied_markers,
        "zones": applied_zones,
        "noise": float(noise),
        "forward_cells": plan["forward_cells"],
        "singularity_removal": plan["sr"],
        "rhoa_min": float(np.nanmin(finite)) if finite.size else None,
        "rhoa_max": float(np.nanmax(finite)) if finite.size else None,
        "data_file": str(dat_path),
        "vtk": str(vtk_path) if vtk_path else "",
        "output_dir": str(out),
    }
