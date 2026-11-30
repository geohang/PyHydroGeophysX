"""Visualization utilities for PyHydroGeophysX.

The names below are resolved on first use. Importing this package - or one of
its light modules, such as ``axis_units`` - therefore does not load matplotlib
and every plotting module with it; the desktop studio imports ``axis_units``
at start-up, and paid for all of them before its window appeared.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

_Export = Tuple[str, str]


def _exports(module: str, *names: str) -> Dict[str, _Export]:
    return {name: (f"{__name__}.{module}", name) for name in names}


_EXPORTS: Dict[str, _Export] = {}
# --- Length units and elevation/depth axes ---
_EXPORTS.update(_exports(
    "axis_units",
    "get_length_unit",
    "set_length_unit",
    "length_unit",
))
# --- Multi-method panels ---
_EXPORTS.update(_exports(
    "multi_method",
    "plot_multi_method_panel",
    "plot_hydro_vs_geophys",
    "plot_cross_section_with_wells",
    "plot_em_data_fit",
    "plot_em_residuals",
    "plot_depth_slices",
    "plot_em_fit_and_residuals",
    "plot_signal_and_noise",
    "plot_time_lapse_panel",
    "plot_petrophysical_scatter",
    "plot_layered_profiles",
))
# --- 2-D plotting ---
_EXPORTS.update(_exports(
    "plotting",
    "plot_model_section",
    "plot_timelapse_snapshots",
    "plot_difference_map",
    "plot_convergence",
    "plot_pseudosection_matrix",
    "plot_electrode_layout",
    "plot_topography",
    "plot_monitoring_timeseries",
    "plot_coverage",
    "plot_apparent_resistivity_pseudosection",
    "plot_apparent_resistivity_timelapse",
))
# --- Magnetotellurics ---
_EXPORTS.update(_exports(
    "mt_plots",
    "plot_mt_sounding",
    "plot_mt_model_1d",
    "plot_phase_tensor_pseudosection",
    "plot_mt_section",
    "plot_mt_pseudosection",
    "plot_mt_dimensionality",
))
# --- Animations ---
_EXPORTS.update(_exports(
    "animation",
    "create_timelapse_gif",
    "create_timelapse_mp4",
    "create_difference_gif",
    "create_combined_timelapse_gif",
))
# --- VTK / ParaView export ---
_EXPORTS.update(_exports(
    "vtk_export",
    "export_mesh_to_vtk",
    "export_structured_vtk",
    "export_structured_vtk_multi",
    "export_timelapse_vtk",
    "export_timelapse_structured_vtk",
    "export_points_to_vtk",
))

#: The modules this package used to import itself, which ``visualization.plotting``
#: and the like therefore reached without an import of their own.
_SUBMODULES = frozenset(module.rsplit(".", 1)[1] for module, _name in _EXPORTS.values())


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is not None:
        value = getattr(importlib.import_module(target[0]), target[1])
    elif name in _SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)


__all__ = [
    # Length units
    "get_length_unit",
    "set_length_unit",
    "length_unit",
    # Multi-method
    "plot_multi_method_panel",
    "plot_hydro_vs_geophys",
    "plot_cross_section_with_wells",
    "plot_em_data_fit",
    "plot_em_residuals",
    "plot_depth_slices",
    "plot_em_fit_and_residuals",
    "plot_signal_and_noise",
    "plot_time_lapse_panel",
    "plot_petrophysical_scatter",
    "plot_layered_profiles",
    # 2-D plotting
    "plot_model_section",
    "plot_timelapse_snapshots",
    "plot_difference_map",
    "plot_convergence",
    "plot_pseudosection_matrix",
    "plot_electrode_layout",
    "plot_topography",
    "plot_monitoring_timeseries",
    "plot_coverage",
    "plot_apparent_resistivity_pseudosection",
    "plot_apparent_resistivity_timelapse",
    # Magnetotellurics
    "plot_mt_sounding",
    "plot_mt_model_1d",
    "plot_phase_tensor_pseudosection",
    "plot_mt_section",
    "plot_mt_pseudosection",
    "plot_mt_dimensionality",
    # Animations
    "create_timelapse_gif",
    "create_timelapse_mp4",
    "create_difference_gif",
    "create_combined_timelapse_gif",
    # VTK export
    "export_mesh_to_vtk",
    "export_structured_vtk",
    "export_structured_vtk_multi",
    "export_timelapse_vtk",
    "export_timelapse_structured_vtk",
    "export_points_to_vtk",
]
