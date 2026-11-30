"""Public, import-light API for :mod:`PyHydroGeophysX`.

The package root intentionally contains no eager scientific imports.  Public
objects are resolved on first access so importing a lightweight submodule does
not also initialize plotting libraries or optional geophysics engines.
"""

from __future__ import annotations

import importlib
import os as _os
from typing import Dict, Tuple

__version__ = "0.5.0"

# Keep qtpy-based optional packages on the same Qt binding as the desktop app.
# ``setdefault`` continues to respect an explicit user override.
_os.environ.setdefault("QT_API", "pyside6")

# Windows with ADTLERT and conda's MKL: MKL threads with TBB rather than its own
# OpenMP runtime, which would abort a process that also holds Torch's (OMP Error
# #15). MKL settles this when NumPy is imported, so it is set here, first.
importlib.import_module("PyHydroGeophysX._internal.openmp").keep_mkl_off_openmp()

# PYHYDROGEOPHYSX_MESHER=rustmesh: pyGIMLi's 2D meshing goes to rustmesh
# instead of Triangle (core/rustmesh_backend.py). pyGIMLi is patched when it
# loads, so the import stays light.
if _os.environ.get("PYHYDROGEOPHYSX_MESHER"):
    importlib.import_module("PyHydroGeophysX.core.rustmesh_backend").install_from_environment()

_Export = Tuple[str, str]


def _exports(module: str, *names: str) -> Dict[str, _Export]:
    return {name: (module, name) for name in names}


_EXPORTS: Dict[str, _Export] = {}
_EXPORTS.update(_exports(
    "PyHydroGeophysX.workflows",
    "ArtifactRef",
    "RunContext",
    "WorkflowRunResult",
    "WorkflowSpec",
    "generate_python",
    "get_workflow",
    "list_workflows",
    "load_recipe",
    "run_workflow",
    "save_recipe",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.core.interpolation",
    "ProfileInterpolator",
    "interpolate_to_profile",
    "setup_profile_coordinates",
    "interpolate_structure_to_profile",
    "prepare_2D_profile_data",
    "interpolate_to_mesh",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.core.mesh_utils",
    "MeshCreator",
    "create_mesh_from_layers",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.model_output.water_content",
    "MODFLOWWaterContent",
    "MODFLOWPorosity",
))
_EXPORTS["HydroModelOutput"] = (
    "PyHydroGeophysX.model_output.base",
    "HydroModelOutput",
)
_EXPORTS.update(_exports(
    "PyHydroGeophysX.model_output.parflow_output",
    "ParflowSaturation",
    "ParflowPorosity",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.model_output.ats_output",
    "ATSOutput", "ATSSaturation", "ATSPorosity", "ATSWaterContent",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.model_output.pflotran_output",
    "PFLOTRANOutput", "PFLOTRANSaturation", "PFLOTRANPorosity", "PFLOTRANWaterContent",
))
# The return leg: interpreted geophysics mapped onto a hydrological grid and
# written as inputs for another simulation. Exported beside the readers above
# so both directions of the coupling are reachable from the top level.
_EXPORTS.update(_exports(
    "PyHydroGeophysX.model_input.conversion",
    "HydroGrid",
    "MappedField",
    "interpret_resistivity",
    "saturation_to_pressure",
    "map_to_hydro_grid",
    "prepare_hydro_updates",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.model_input.writers",
    "write_modflow6_inputs",
    "write_parflow_inputs",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.forward.ert_forward",
    "ERTForwardModeling",
    "ertforward",
    "ertforward2",
    "ertforandjac",
    "ertforandjac2",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.base",
    "InversionResult",
    "TimeLapseInversionResult",
    "InversionBase",
))
_EXPORTS["ERTInversion"] = (
    "PyHydroGeophysX.inversion.ert_inversion",
    "ERTInversion",
)
_EXPORTS["TimeLapseERTInversion"] = (
    "PyHydroGeophysX.inversion.time_lapse",
    "TimeLapseERTInversion",
)
_EXPORTS["WindowedTimeLapseERTInversion"] = (
    "PyHydroGeophysX.inversion.windowed",
    "WindowedTimeLapseERTInversion",
)
_EXPORTS.update(_exports(
    "PyHydroGeophysX.solvers.linear_solvers",
    "generalized_solver",
    "LinearSolver",
    "CGLSSolver",
    "LSQRSolver",
    "RRLSQRSolver",
    "RRLSSolver",
    "direct_solver",
    "TikhonvRegularization",
    "IterativeRefinement",
    "get_optimal_solver",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.petrophysics.resistivity_models",
    "water_content_to_resistivity",
    "resistivity_to_water_content",
    "resistivity_to_saturation",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.petrophysics.velocity_models",
    "BaseVelocityModel",
    "VRHModel",
    "BrieModel",
    "DEMModel",
    "HertzMindlinModel",
    "VRH_model",
    "satK",
    "velDEM",
    "vel_porous",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.data_processing",
    "load_ert_resipy",
    "qc_and_visualize",
    "export_for_inversion",
    "LocalRef",
    "FirstBreakPick",
    "read_seg2_seismic",
    "read_segy",
    "apply_agc",
    "normalize_traces",
    "pick_first_breaks",
    "export_first_breaks",
    "first_breaks_to_traveltime",
    "read_tem_fast",
    "export_to_vtk",
    "export_results_to_csv",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.agents",
    "AgentCoordinator",
    "ERTLoaderAgent",
    "ERTInversionAgent",
    "WaterContentAgent",
    "ReportAgent",
    "SeismicAgent",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.forward.fdem_forward",
    "FDEMForwardModeling",
    "FDEMSurveyConfig",
))
_EXPORTS["SRTInversion"] = (
    "PyHydroGeophysX.inversion.srt_inversion",
    "SRTInversion",
)
_EXPORTS["TimeLapseSRTInversion"] = (
    "PyHydroGeophysX.inversion.srt_time_lapse",
    "TimeLapseSRTInversion",
)
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.fdem_inversion",
    "FDEMInversion",
    "FDEMInversionResult",
))
_EXPORTS["GeophysicalInversion"] = (
    "PyHydroGeophysX.inversion.multi_method",
    "GeophysicalInversion",
)
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.cross_constraints",
    "StructuralConstraint",
    "PetrophysicalCoupling",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.joint_api",
    "JointInversionRequest",
    "JointInversionResult",
    "JointPairCapability",
    "get_joint_capabilities",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.joint_ert_srt",
    "JointERTSRTInversion",
    "JointERTSRTResult",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.joint_fdem_tdem",
    "JointFDEMTDEMInversion",
    "JointFDEMTDEMResult",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.joint_gravity_magnetics",
    "JointGravityMagneticsInversion",
    "GravityMagneticsJointResult",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.visualization",
    "plot_model_section",
    "plot_timelapse_snapshots",
    "plot_difference_map",
    "plot_convergence",
    "plot_pseudosection_matrix",
    "plot_electrode_layout",
    "plot_topography",
    "plot_monitoring_timeseries",
    "plot_coverage",
    "create_timelapse_gif",
    "create_timelapse_mp4",
    "create_difference_gif",
    "export_mesh_to_vtk",
    "export_structured_vtk",
    "export_structured_vtk_multi",
    "export_timelapse_vtk",
    "export_timelapse_structured_vtk",
    "export_points_to_vtk",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.data_processing.em1d",
    "load_sounding",
    "load_line_geometry",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.em1d",
    "tdem_invert",
    "fdem_invert",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.em1d_line",
    "invert_line",
    "estimate_data_scale",
    "calibrate_to_reference",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.data_processing.gravmag",
    "regional_residual",
    "qc_products",
    "grid_data",
    "extract_profile",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.forward.gravmag",
    "gravity_sphere",
    "gravity_prism",
    "magnetic_dipole",
    "forward_bodies",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.inversion.gravmag",
    "invert_gravmag",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.data_processing.mt",
    "TransferFunction",
    "TimeSeriesRun",
    "read_transfer_function",
    "read_timeseries",
    "write_edi",
    "write_emtf_xml",
    "process_mt",
    "phase_tensor",
    "occam1d",
))
_EXPORTS.update(_exports(
    "PyHydroGeophysX.data_processing.mt.inversion2d",
    "invert_profile",
))
_EXPORTS["BackendUnavailable"] = (
    "PyHydroGeophysX._internal.optional_dependencies",
    "BackendUnavailable",
)

# These names degrade to ``None`` when their optional backend cannot be
# imported, as they did in 0.4; access to them is lazy.
_OPTIONAL_EXPORTS = {
    "MeshCreator",
    "create_mesh_from_layers",
    "ParflowSaturation",
    "ParflowPorosity",
    "ERTForwardModeling",
    "ertforward",
    "ertforward2",
    "ertforandjac",
    "ertforandjac2",
    "InversionResult",
    "TimeLapseInversionResult",
    "InversionBase",
    "ERTInversion",
    "TimeLapseERTInversion",
    "WindowedTimeLapseERTInversion",
    "AgentCoordinator",
    "ERTLoaderAgent",
    "ERTInversionAgent",
    "WaterContentAgent",
    "ReportAgent",
    "SeismicAgent",
    "FDEMForwardModeling",
    "FDEMSurveyConfig",
    "SRTInversion",
    "TimeLapseSRTInversion",
    "FDEMInversion",
    "FDEMInversionResult",
    "GeophysicalInversion",
    "StructuralConstraint",
    "PetrophysicalCoupling",
    "JointERTSRTInversion",
    "JointERTSRTResult",
    "JointFDEMTDEMInversion",
    "JointFDEMTDEMResult",
    "JointGravityMagneticsInversion",
    "GravityMagneticsJointResult",
}

_FEATURE_FLAGS = {"PYGIMLI_AVAILABLE", "SIMPEG_AVAILABLE"}


def _backend_available(name: str) -> bool:
    modules = ("pygimli",) if name == "PYGIMLI_AVAILABLE" else ("simpeg", "SimPEG")
    for module_name in modules:
        try:
            importlib.import_module(module_name)
            return True
        except ImportError:
            continue
    return False


def run_joint_inversion(*args, **kwargs):
    """Lazily load and run the backend selected by a joint request."""
    from PyHydroGeophysX.inversion.joint import run_joint_inversion as _run

    return _run(*args, **kwargs)


def __getattr__(name: str):
    if name in _FEATURE_FLAGS:
        value = _backend_available(name)
        globals()[name] = value
        return value
    if name == "GeophysicalInversionAgent":
        # Removed in 0.5.0; the agents package warns with what replaced it.
        return importlib.import_module("PyHydroGeophysX.agents")._removed_agent(name)
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    try:
        value = getattr(importlib.import_module(module_name), attribute)
    except ImportError:
        if name not in _OPTIONAL_EXPORTS:
            raise
        value = None
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "PYGIMLI_AVAILABLE",
    "SIMPEG_AVAILABLE",
    *_EXPORTS,
    "run_joint_inversion",
]
