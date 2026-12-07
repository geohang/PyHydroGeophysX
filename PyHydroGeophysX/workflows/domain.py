"""Adapters from serializable workflow contracts to canonical domain APIs.

One handler per registered workflow: it turns a recipe's inputs into the objects
and paths a domain function takes, calls it, and files what comes back as a
:class:`WorkflowRunResult`. Workflow IDs are registry identifiers; they do not
imply that a same-named function exists in the scientific module.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import fields, is_dataclass, replace
import inspect
import json
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

import numpy as np

from PyHydroGeophysX.data_processing import run_inputs

from .models import ArtifactRef, RunContext, WorkflowRunResult, WorkflowSpec


@contextmanager
def _input_directory(
    bundle: Optional[str], fallback: Mapping[str, str]
) -> Iterator[Optional[str]]:
    """Yield a directory holding the run's inputs under their original names.

    A run stores these inputs as one compressed bundle rather than as loose
    copied files, because a time-lapse sequence or a hydrology array set is
    several files that only ever get read together. The readers below are
    PyGIMLi's loaders and ``np.load``, which want a real path, so the bundle is
    expanded for the length of the run and thrown away afterwards; only the
    compressed copy is what the Project keeps.

    ``fallback`` is the ``{name: path}`` mapping that runs recorded without a
    bundle carry. Their copied files are already a directory, so those are used
    where they are.
    """
    if bundle:
        # A file a reader left open cannot be deleted on Windows. Left to raise,
        # that cleanup error would replace whatever the run raised - a survey
        # its reader refused became "used by another process" - so the folder
        # is left for the system's temporary-file cleanup instead.
        with tempfile.TemporaryDirectory(prefix="phgx_inputs_",
                                         ignore_cleanup_errors=True) as scratch:
            yield str(run_inputs.expand_file_bundle(bundle, scratch))
        return
    if not fallback:
        yield None
        return
    parents = {str(Path(path).parent) for path in fallback.values()}
    if len(parents) != 1:
        raise ValueError("Input artifacts must share one directory.")
    yield parents.pop()


def _materialize(value: Any, context: RunContext) -> Any:
    if isinstance(value, ArtifactRef):
        return str(context.resolve_artifact(value))
    if isinstance(value, Mapping):
        return {str(key): _materialize(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [_materialize(item, context) for item in value]
    return value


def _load_array(value: Any, context: RunContext, *, name: str) -> np.ndarray:
    if isinstance(value, ArtifactRef):
        # One .npz holds several arrays, so the member read is part of the key:
        # keyed by the artifact alone, x, y and values taken from one archive
        # all came back as whichever of them was read first.
        cache_key = f"{context.cache_key(value)}#{value.metadata.get('array_key') or name}"
        if cache_key in context.object_cache:
            return np.asarray(context.object_cache[cache_key], dtype=float)
        path = context.resolve_artifact(value)
        suffix = path.suffix.lower()
        if suffix == ".npy":
            array = np.load(path, allow_pickle=False)
        elif suffix == ".npz":
            archive = np.load(path, allow_pickle=False)
            key = str(value.metadata.get("array_key") or name)
            if key not in archive.files:
                if len(archive.files) != 1:
                    raise ValueError(
                        f"Artifact {path} has arrays {archive.files}; metadata.array_key is required."
                    )
                key = archive.files[0]
            array = archive[key]
        else:
            delimiter = "," if suffix == ".csv" else None
            array = np.loadtxt(path, delimiter=delimiter)
        context.object_cache[cache_key] = array
        return np.asarray(array, dtype=float)
    return np.asarray(value, dtype=float)


def _artifact(
    path: Path,
    *,
    context: RunContext,
    artifact_id: str,
    kind: str,
    format: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ArtifactRef:
    return ArtifactRef.from_path(
        path,
        artifact_id=artifact_id,
        kind=kind,
        format=format,
        base_dir=context.project_root,
        metadata=metadata,
    )


def _keywords_for(function: Callable[..., Any], parameters: Mapping[str, Any]) -> Dict[str, Any]:
    """The recipe parameters ``function`` takes as keywords, typed as its defaults are.

    A parameter the recipe leaves out, or sets to None, is not passed, so the
    function's own default applies and cannot drift from a copy kept here. A key
    the function does not take - page bookkeeping such as ``receiver_spacing`` -
    stays in the recipe without reaching it. A value is converted to the type of
    the default it replaces, so a recipe written with ``20.0`` iterations still
    runs, and a JSON list arrives as the tuple a pair of bounds defaults to.
    Arguments without a default (the data and output paths) and ``log`` are the
    handler's to pass.
    """
    keywords: Dict[str, Any] = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if (name == "log" or parameter.default is inspect.Parameter.empty
                or parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                          inspect.Parameter.KEYWORD_ONLY)):
            continue
        value = parameters.get(name)
        if value is None:
            continue
        default = parameter.default
        if isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, (int, float, str)) and not isinstance(value, bool):
            value = type(default)(value)
        elif isinstance(default, tuple) and isinstance(value, list):
            value = tuple(value)            # a pair such as bounds, read back from JSON
        keywords[name] = value
    return keywords


def _json_value(value: Any) -> tuple[bool, Any]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        # Not JSON: in the summary it failed the whole run as it finished (an
        # undefined chi2, an empty range). As an object it comes back as is.
        return False, None
    if value is None or isinstance(value, (str, int, float, bool)):
        return True, value
    if isinstance(value, Mapping):
        result: Dict[str, Any] = {}
        for key, item in value.items():
            ok, encoded = _json_value(item)
            if not ok:
                return False, None
            result[str(key)] = encoded
        return True, result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            ok, encoded = _json_value(item)
            if not ok:
                return False, None
            result.append(encoded)
        return True, result
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(_fields(value))
    return False, None


def _fields(value: Any) -> Dict[str, Any]:
    """A dataclass's fields as they are. ``dataclasses.asdict`` deep-copies
    each one, and a PyGIMLi mesh cannot be copied that way: a joint ERT + SRT
    result, which holds its mesh, failed at the end of the run."""
    return {field.name: getattr(value, field.name) for field in fields(value)}


def _legacy_result(
    spec: WorkflowSpec,
    context: RunContext,
    result: Any,
) -> WorkflowRunResult:
    if is_dataclass(result) and not isinstance(result, type):
        raw = _fields(result)
        objects = {"domain_result": result}
    elif isinstance(result, Mapping):
        raw = dict(result)
        objects = {}
    else:
        raw = {}
        objects = {"domain_result": result}
    status = str(raw.pop("status", "ok"))
    artifacts = []
    # One checksum per file. A time-lapse run lists every per-step VTK twice,
    # in data_paths and in vtk_step_paths, and reading 420 of them a second
    # time cost seconds - minutes on a large mesh - after the run had finished.
    checked: Dict[Path, ArtifactRef] = {}
    summary: Dict[str, Any] = {}
    for key, value in raw.items():
        if key == "output_dir":
            summary[key] = str(value)
            continue
        path_values = []
        if (
            key.endswith("_path") or key in {"vtk", "vtk_combined"}
        ) and isinstance(value, (str, Path)):
            path_values = [value]
        elif key.endswith("_paths") and isinstance(value, (list, tuple)):
            path_values = value
        elif key in {"figure_paths", "data_paths", "artifacts", "outputs"}:
            if isinstance(value, Mapping):
                path_values = list(value.values())
            elif isinstance(value, (list, tuple)):
                path_values = value
        for index, candidate in enumerate(path_values):
            path = Path(str(candidate))
            if path in checked:
                artifacts.append(replace(
                    checked[path], artifact_id=f"{spec.workflow_id}:{key}:{index}",
                    kind=key.rstrip("s")))
            elif path.is_file():
                checked[path] = ArtifactRef.from_path(
                    path,
                    artifact_id=f"{spec.workflow_id}:{key}:{index}",
                    kind=key.rstrip("s"),
                    base_dir=context.project_root,
                )
                artifacts.append(checked[path])
        ok, encoded = _json_value(value)
        if ok:
            summary[key] = encoded
        else:
            objects[key] = value
    metrics = dict(summary.pop("metrics", {}) or {})
    for key in ("chi2", "rrms", "iterations", "n_data"):
        if key in summary:
            metrics.setdefault(key, summary[key])
    return WorkflowRunResult(
        status=status,
        summary=summary,
        metrics=metrics,
        artifacts=artifacts,
        warnings=list(summary.pop("warnings", []) or []),
        provenance={"workflow_id": spec.workflow_id, "schema_version": spec.schema_version},
        objects=objects,
    )


def run_hydro_geophysics(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.Hydro_modular.hydro_to_geophysics import run_hydro_forward

    inputs = _materialize(spec.inputs, context)
    parameters = dict(_materialize(spec.parameters, context))
    parameters["seed"] = int(spec.seed)
    parameters["output_dir"] = str(context.output_dir)
    domain_context = dict(inputs.get("context") or inputs)
    domain_context.setdefault("output_dir", str(context.output_dir))
    methods = list(parameters.pop("methods", inputs.get("methods", [])))
    point1 = parameters.pop("point1", inputs.get("point1"))
    point2 = parameters.pop("point2", inputs.get("point2"))
    with _input_directory(
        inputs.get("hydro_bundle"), dict(inputs.get("hydro_files") or {})
    ) as data_dir:
        if data_dir:
            parameters["hydro_data_dir"] = data_dir
        result = run_hydro_forward(
            domain_context, parameters, methods, point1, point2, log=context.progress
        )
    return _legacy_result(spec, context, result)


def run_geo_hydrology(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.Geophy_modular.ERT_to_WC import run_ert_to_wc

    inputs = _materialize(spec.inputs, context)
    parameters = dict(_materialize(spec.parameters, context))
    parameters["seed"] = int(spec.seed)
    parameters["output_dir"] = str(context.output_dir)
    domain_context = dict(inputs.get("context") or inputs)
    domain_context.setdefault("output_dir", str(context.output_dir))
    with _input_directory(
        inputs.get("model_bundle"), dict(inputs.get("model_files") or {})
    ) as data_dir:
        if data_dir:
            parameters["model_data_dir"] = data_dir
        result = run_ert_to_wc(domain_context, parameters, log=context.progress)
    return _legacy_result(spec, context, result)


def run_seismic3d(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.Geophy_modular.structure_integration import build_3d_model

    inputs = _materialize(spec.inputs, context)
    parameters = dict(_materialize(spec.parameters, context))
    parameters["output_dir"] = str(context.output_dir)
    lines = list(inputs.get("lines") or [])
    domain_context = dict(inputs.get("context") or inputs)
    domain_context.setdefault("output_dir", str(context.output_dir))
    with _input_directory(inputs.get("line_bundle"), {}) as scratch:
        if scratch:
            # The page stored bundle member names in place of the paths, so
            # point each line back at the file the bundle just wrote.
            lines = [
                {
                    **line,
                    **{
                        field: str(Path(scratch) / str(line[field]))
                        for field in ("mesh", "velocity")
                        if field in line
                    },
                }
                for line in lines
            ]
        parameters["lines"] = lines
        result = build_3d_model(domain_context, parameters, log=context.progress)
    return _legacy_result(spec, context, result)


def run_mesh3d(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.core.mesh_3d import generate_mesh, save_outputs

    config = dict(_materialize(spec.parameters, context))
    inputs = _materialize(spec.inputs, context)
    if inputs.get("topography_points"):
        config["topography_points"] = np.load(inputs["topography_points"])
    if inputs.get("electrode_positions"):
        config["electrode_positions"] = np.load(inputs["electrode_positions"])
    if inputs.get("e4d_config"):
        config["e4d_config_path"] = str(inputs["e4d_config"])
    config["output_dir"] = str(context.output_dir)
    output_formats = list(config.pop("output_formats", []))
    output_name = str(config.pop("output_name", "mesh3d"))
    # The E4D engine writes its .cfg, .poly and mesh files under this name.
    config.setdefault("e4d_basename", output_name)
    result = generate_mesh(config, log=context.progress)
    if output_formats:
        # A mesh that generated is worth keeping even when writing it out fails.
        # Letting the export raise here discards it and reports "mesh generation
        # failed", which sends the user looking at meshing parameters for what is
        # really a filesystem or path-encoding problem.
        try:
            result["outputs"] = save_outputs(
                result["mesh"],
                result["electrodes"],
                context.output_dir,
                output_name,
                output_formats,
            )
        except Exception as exc:  # noqa: BLE001 - the mesh itself is still good
            result["outputs"] = {}
            result["output_error"] = str(exc)
            context.progress(
                f"The mesh generated, but saving it to {context.output_dir} failed: {exc}")
    # The E4D engine has already written what E4D runs on beside the mesh.
    for key, path in dict(result.get("e4d_files") or {}).items():
        result.setdefault("outputs", {})[f"e4d_{key}"] = path
    return _legacy_result(spec, context, result)


def _listed_names(bundle: Any, staged: List[str]) -> Dict[str, str]:
    """``{staged name: name as the user listed it}`` for a time-lapse bundle.

    The surveys are staged as ``step_0000.Data``, ``step_0001.Data`` and so on,
    which keeps their order and cannot collide; the names they were listed
    under are in the bundle's ``source_names``, when the run recorded them.
    Empty for an older run without them, which then reports the staged names.
    """
    try:
        names = list((run_inputs.read_manifest(bundle).get("meta") or {})
                     .get("source_names") or [])
    except Exception:  # noqa: BLE001 - the names are for messages only
        return {}
    if len(names) != len(staged):
        return {}
    return {str(step): str(name) for step, name in zip(staged, names)
            if str(name) and str(name) != str(step)}


def _as_listed(text: str, names: Mapping[str, str]) -> str:
    """``text`` with each staged survey name replaced by the name it was listed under.

    The whole name first (``step_0000.Data`` -> ``20171105_1418.Data``), then
    the bare stem a reader may have put another extension on
    (``step_0000.ohm`` -> ``20171105_1418.ohm``).

    >>> _as_listed("No ERT measurements in 'step_0001.Data'; step_0001.ohm",
    ...            {"step_0001.Data": "20171106_1417.Data"})
    "No ERT measurements in '20171106_1417.Data'; 20171106_1417.ohm"
    """
    import re

    for staged, listed in names.items():
        if staged not in text and Path(staged).stem not in text:
            continue
        text = text.replace(staged, listed)
        text = re.sub(rf"\b{re.escape(Path(staged).stem)}\b",
                      lambda _match, stem=Path(listed).stem: stem, text)
    return text


def run_ert_timelapse(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.inversion.time_lapse import run_timelapse_ert

    inputs = _materialize(spec.inputs, context)
    bundle = inputs.get("data_bundle")
    parameters = dict(_materialize(spec.parameters, context))
    with _input_directory(bundle, {}) as scratch:
        names: Dict[str, str] = {}
        if scratch:
            # Names were written in sequence order, and the order is the whole
            # point of a time-lapse: step n is what step n-1 is compared to.
            staged = run_inputs.bundle_file_names(bundle)
            files = [str(Path(scratch) / name) for name in staged]
            names = _listed_names(bundle, staged)
        else:
            files = list(inputs.get("data_files") or [])
        try:
            result = _run_ert_timelapse(context, inputs, parameters, files, names,
                                        run_timelapse_ert)
        except Exception as exc:
            # A survey the reader refused is named as the user listed it, not as
            # step_0003.Data, which says nothing about which file to look at.
            if names and exc.args and isinstance(exc.args[0], str):
                exc.args = (_as_listed(exc.args[0], names),) + tuple(exc.args[1:])
            raise
    return _legacy_result(spec, context, result)


def _run_ert_timelapse(context: RunContext, inputs: Dict[str, Any],
                       parameters: Dict[str, Any], files: List[str],
                       names: Mapping[str, str], run_timelapse_ert: Any) -> Dict[str, Any]:
    """The run itself, every line it logs naming the surveys as they were listed.

    Warnings too: the readers warn about a file they fall back from, and those
    go to the run's log as they are printed, without passing through ``log``.
    """
    import warnings

    def log(message: Any) -> None:
        context.progress(_as_listed(str(message), names) if names else message)

    shown = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        shown(_as_listed(str(message), names), category, filename, lineno, file, line)

    with warnings.catch_warnings():
        if names:
            warnings.showwarning = show
        return _call_timelapse(context, inputs, parameters, files, log, run_timelapse_ert)


def _call_timelapse(context: RunContext, inputs: Dict[str, Any], parameters: Dict[str, Any],
                    files: List[str], log: Callable[[Any], None],
                    run_timelapse_ert: Any) -> Dict[str, Any]:
    times = list(inputs.get("measurement_times") or range(len(files)))
    # The bundle staged the files under generated names, so the acquisition
    # dates survive only in the labels the caller recorded alongside them.
    labels = [str(lbl) for lbl in (inputs.get("time_labels") or [])]
    # Absolute acquisition times, recorded alongside the labels for the same
    # reason: the bundle renamed the files, so this is the only place they
    # survive. They are what the run reports intervals from.
    stamps = [str(value) for value in (inputs.get("timestamps") or [])]
    return run_timelapse_ert(
        files, times, parameters, str(context.output_dir), log=log,
        time_labels=labels or None,
        time_unit=str(inputs.get("time_unit") or ""),
        timestamps=stamps or None,
        # The electrode positions every survey is placed on, when the run
        # was given an electrode file rather than each file's own header.
        electrode_file=inputs.get("electrodes") or None,
    )


def run_ert3d_forward(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    import pandas as pd

    from PyHydroGeophysX.core.mesh_serialization import load_mesh_artifact
    from PyHydroGeophysX.forward.ert3d import run_ert3d_forward as simulate

    mesh_ref = spec.inputs.get("mesh")
    mesh_structure_ref = spec.inputs.get("mesh_structure")
    sensors_ref = spec.inputs.get("sensors")
    if (
        not isinstance(mesh_ref, ArtifactRef)
        or not isinstance(mesh_structure_ref, ArtifactRef)
        or not isinstance(sensors_ref, ArtifactRef)
    ):
        raise ValueError(
            "ert3d.forward requires mesh, mesh_structure, and sensors ArtifactRefs."
        )
    structure_path = context.resolve_artifact(mesh_structure_ref)
    mesh = context.load_object(
        mesh_ref,
        lambda path: load_mesh_artifact(path, structure_path),
    )
    sensors = context.load_object(sensors_ref, pd.read_csv)
    parameters = dict(_materialize(spec.parameters, context))
    parameters["seed"] = int(spec.seed)
    parameters["output_dir"] = str(context.output_dir)
    return _legacy_result(
        spec,
        context,
        simulate(mesh, sensors, log=context.progress, **parameters),
    )


def run_ert_single(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.inversion.ert_inversion import run_ert_manager_inversion

    source = spec.inputs.get("data")
    if not isinstance(source, ArtifactRef):
        raise ValueError("ert.single_inversion requires inputs.data as an ArtifactRef.")
    parameters = dict(spec.parameters)
    # The page records the regularization weight as "lambda", which cannot be a
    # Python keyword; it is the inversion's ``lam``.
    if "lambda" in parameters:
        parameters["lam"] = parameters.pop("lambda")
    options = _keywords_for(run_ert_manager_inversion, parameters)
    # The desktop workflow has already serialized its edited/QC-filtered
    # container in pygimli's native unified format.  Re-running the original
    # instrument parser here is both redundant and harmful in an isolated
    # process: the BERT parser imports pandas/pyarrow even though no tabular
    # conversion remains to do.  On Windows Store Python, arrow.dll has crashed
    # during that unnecessary second parse.  Raw public workflow inputs still
    # retain the caller-selected instrument parser.
    if bool((source.metadata or {}).get("qc_filtered", False)):
        options.pop("instrument", None)
    result = run_ert_manager_inversion(
        context.resolve_artifact(source),
        context.output_dir,
        log=context.progress,
        **options,
    )
    workflow_result = _legacy_result(spec, context, result)
    # The page stages the survey under a generic name, so the file it came from
    # and when it was acquired survive only in what the page recorded with it.
    # Saved results heads the model by that time, as the ERT page does.
    recorded = dict(source.metadata or {})
    for key, name in (("source_file", "survey_file"), ("acquired", "survey_time"),
                      ("acquired_from", "survey_time_source")):
        if recorded.get(key):
            workflow_result.summary[name] = str(recorded[key])
    manager = workflow_result.objects.pop("mgr", None)
    if manager is not None:
        workflow_result.objects["manager"] = manager
    fixed_manager = workflow_result.objects.pop("fixed_mgr", None)
    if fixed_manager is not None:
        workflow_result.objects["fixed_manager"] = fixed_manager
    convergence = list(workflow_result.summary.get("convergence", []) or [])
    workflow_result.objects["convergence"] = convergence
    workflow_result.objects["fixed_convergence"] = list(
        workflow_result.summary.get("fixed_convergence", []) or []
    )
    return workflow_result


def run_srt_inversion(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.inversion.srt_inversion import run_srt_manager_inversion

    travel_time = spec.inputs.get("traveltime")
    if not isinstance(travel_time, ArtifactRef):
        raise ValueError(
            "seismic.srt_inversion requires inputs.traveltime as an ArtifactRef."
        )
    travel_time_path = context.resolve_artifact(travel_time)
    # Only the inversion's own knobs are forwarded; receiver_spacing and any
    # other caller bookkeeping stay in the spec without reaching the solver.
    options = _keywords_for(run_srt_manager_inversion, spec.parameters)
    result = run_srt_manager_inversion(
        travel_time_path,
        context.output_dir,
        log=context.progress,
        **options,
    )
    artifacts = []
    vtk = str(result.get("vtk") or "")
    if vtk and Path(vtk).is_file():
        artifacts.append(_artifact(
            Path(vtk),
            context=context,
            artifact_id="seismic:srt:velocity_vtk",
            kind="velocity_model",
        ))
    # The lambda the run settled on, and why, belong with the misfit: a chi2 is
    # not interpretable without knowing which lambda produced it.
    metrics = dict(result.get("metrics") or {})
    metrics["lambda"] = float(result.get("lambda_used", options.get("lam", 0.0)))
    if result.get("convergence_track"):
        metrics["convergence_track"] = result["convergence_track"]
    return WorkflowRunResult(
        status="ok",
        summary={
            "workflow_id": spec.workflow_id,
            "n": int(result["n"]),
            "pick_source": str(spec.metadata.get("pick_source", "uploaded")),
            "lambda_used": float(result.get("lambda_used", 0.0)),
            "auto_lambda_status": str(result.get("auto_lambda_status", "off")),
            "auto_lambda_note": str(result.get("auto_lambda_note", "")),
        },
        metrics=metrics,
        artifacts=artifacts,
        provenance={
            "workflow_id": spec.workflow_id,
            "schema_version": spec.schema_version,
            "inputs": {"traveltime": travel_time.to_dict()["$artifact"]},
        },
        objects={
            "manager": result["mgr"],
            "convergence": result.get("convergence") or [],
            "lambda_trials": result.get("lambda_trials") or [],
        },
    )


def run_em_inversion(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.data_processing.em1d import (
        load_sounding,
        save_inversion,
        sounding_options,
    )
    from PyHydroGeophysX.inversion.em1d import fdem_invert, tdem_invert, tdem_joint_invert

    source = spec.inputs.get("data")
    if not isinstance(source, ArtifactRef):
        raise ValueError("em.inversion requires inputs.data as an ArtifactRef.")
    parameters = dict(spec.parameters)
    method = str(parameters.pop("method", "TDEM")).upper()
    moment = str(parameters.pop("moment", "HM"))
    sounding = int(parameters.pop("sounding", 0))
    geometry = dict(parameters.pop("geometry", {}))
    data = context.load_object(
        source,
        lambda path: load_sounding(str(path), method, sounding=sounding, moment=moment,
                                   **sounding_options(geometry)),
    )
    if method == "FDEM":
        result = fdem_invert(data, geometry, parameters, log=context.progress)
    elif data.get("moments"):
        result = tdem_joint_invert(
            data, geometry, parameters, log=context.progress
        )
    else:
        result = tdem_invert(data, geometry, parameters, log=context.progress)
    if (result.get("robust") or {}).get("enabled"):
        # The persisted single-sounding path needs the same weight audit as lines.
        result["data_paths"] = save_inversion(result, context.output_dir)
        result["metrics"] = {"chi2_effective": result["chi2_effective"],
                             "downweighted_gates": result["robust"]["downweighted"]}
    return _legacy_result(spec, context, result)


def run_em_line_inversion(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    """A line of soundings inverted together (:func:`~PyHydroGeophysX.inversion.em1d_line.invert_line`).

    ``inputs.data`` is the stored soundings; ``inputs.positions`` and
    ``inputs.heights``, when the survey has them, the along-line distance and
    the sensor height of each, as arrays in an ``.npz``. The parameters are the
    method, ``geometry``, ``inversion`` and the rest of ``invert_line``'s
    keywords.
    """
    from PyHydroGeophysX.inversion.em1d_line import invert_line

    source = spec.inputs.get("data")
    if not isinstance(source, ArtifactRef):
        raise ValueError("em.line_inversion requires inputs.data as an ArtifactRef.")
    parameters = dict(_materialize(spec.parameters, context))
    method = str(parameters.pop("method", "TDEM")).upper()
    geometry = dict(parameters.pop("geometry", {}))
    inversion = dict(parameters.pop("inversion", {}))
    for key in ("positions", "heights"):
        if spec.inputs.get(key) is not None:
            parameters[key] = _load_array(spec.inputs[key], context, name=key)
    result = invert_line(
        str(context.resolve_artifact(source)), method, geometry, inversion,
        out_dir=context.output_dir, log=context.progress, **parameters,
    )
    return _legacy_result(spec, context, result)


def run_joint(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.data_processing.joint_io import load_joint_observations
    from PyHydroGeophysX.inversion.joint import run_joint_inversion
    from PyHydroGeophysX.inversion.joint_api import JointInversionRequest

    parameters = dict(_materialize(spec.parameters, context))
    serialized_data = spec.inputs.get("data")
    if not isinstance(serialized_data, Mapping):
        raise ValueError("joint_inversion.run requires inputs.data artifact mapping.")
    loaded_data: Dict[str, Any] = {}
    for method, reference in serialized_data.items():
        if not isinstance(reference, ArtifactRef):
            raise ValueError(f"Joint input {method!r} must be an ArtifactRef.")
        loaded_data[str(method)] = context.load_object(
            reference,
            lambda path, selected=str(method): load_joint_observations(selected, path),
        )
    run_baseline = bool(parameters.pop("run_baseline", True))
    request = JointInversionRequest(
        method_a=str(parameters.pop("method_a")),
        method_b=str(parameters.pop("method_b")),
        strategy=str(parameters.pop("strategy")),
        data=loaded_data,
        parameters=parameters,
        output_dir=context.output_dir,
        run_baseline=run_baseline,
    )
    return _legacy_result(
        spec,
        context,
        run_joint_inversion(
            request,
            progress=lambda record: context.progress(
                json.dumps(record, sort_keys=True, default=str)
            ),
        ),
    )


def run_gravmag_process(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.data_processing.gravmag import (
        extract_profile,
        missing_station_message,
        qc_products,
        qc_profile,
        save_grid,
    )

    x = _load_array(spec.inputs.get("x"), context, name="x").ravel()
    y = _load_array(spec.inputs.get("y"), context, name="y").ravel()
    values = _load_array(spec.inputs.get("values"), context, name="values").ravel()
    if not (x.size == y.size == values.size):
        raise ValueError("gravmag.process requires x, y, and values of equal length.")
    parameters = dict(spec.parameters)
    qc = qc_products(x, y, values, **_keywords_for(qc_products, parameters))
    artifacts = []
    for label, grid in qc["grids"].items():
        slug = label.lower()
        paths = save_grid(
            grid,
            context.output_dir,
            name=slug,
            log=context.progress,
        )
        artifacts.extend(
            _artifact(
                Path(path),
                context=context,
                artifact_id=f"gravmag:{slug}:{Path(path).suffix.lstrip('.')}",
                kind="gravmag_grid",
                metadata={"field": label},
            )
            for path in paths
        )
    profile = None
    if parameters.get("profile"):
        profile_config = parameters["profile"]
        field = str(profile_config.get("field", "Residual"))
        # A single line of stations is its own profile: it has no map to cut.
        profile = qc_profile(qc, field, profile_config.get("p1"), profile_config.get("p2"),
                             **_keywords_for(extract_profile, profile_config))
        profile_path = context.output_dir / "profile.csv"
        with profile_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["distance", "x", "y", "value"])
            writer.writerows(zip(
                profile["distance"], profile["x"], profile["y"], profile["value"]
            ))
        artifacts.append(_artifact(
            profile_path,
            context=context,
            artifact_id="gravmag:profile:csv",
            kind="gravmag_profile",
        ))
    return WorkflowRunResult(
        status="ok",
        summary={
            "workflow_id": spec.workflow_id,
            "stations": int(x.size),
            "detrend": int(qc["detrend"]),
            "profile": bool(profile is not None),
        },
        metrics=qc["stats"],
        artifacts=artifacts,
        warnings=([missing_station_message(int(qc["n_missing"]), int(x.size), "the maps")]
                  if qc.get("n_missing") else []),
        provenance={"workflow_id": spec.workflow_id, "schema_version": spec.schema_version},
        objects={"qc": qc, "profile": profile},
    )


def run_gravmag_forward_bodies(
    spec: WorkflowSpec,
    context: RunContext,
) -> WorkflowRunResult:
    from PyHydroGeophysX.forward.gravmag import forward_bodies

    x = _load_array(spec.inputs.get("x"), context, name="x").ravel()
    y = _load_array(spec.inputs.get("y"), context, name="y").ravel()
    kind = str(spec.parameters.get("kind", "gravity"))
    bodies = list(spec.parameters.get("bodies") or [])
    field = dict(spec.parameters.get("field") or {})
    response = forward_bodies(
        x, y, kind, bodies, field=field, log=context.progress
    )
    npy_path = context.output_dir / f"{kind}_forward.npy"
    np.save(npy_path, response)
    csv_path = context.output_dir / f"{kind}_forward.csv"
    np.savetxt(
        csv_path,
        np.column_stack([x, y, response]),
        delimiter=",",
        header="x,y,response",
        comments="",
    )
    return WorkflowRunResult(
        status="ok",
        summary={
            "workflow_id": spec.workflow_id,
            "kind": kind,
            "stations": int(x.size),
            "bodies": len(bodies),
        },
        metrics={
            "min": float(np.min(response)),
            "max": float(np.max(response)),
            "mean": float(np.mean(response)),
        },
        artifacts=[
            _artifact(
                npy_path,
                context=context,
                artifact_id=f"gravmag:{kind}:forward:npy",
                kind="gravmag_response",
            ),
            _artifact(
                csv_path,
                context=context,
                artifact_id=f"gravmag:{kind}:forward:csv",
                kind="gravmag_response",
            ),
        ],
        provenance={"workflow_id": spec.workflow_id, "schema_version": spec.schema_version},
        objects={"response": response},
    )


def run_gravmag_inversion(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    from PyHydroGeophysX.inversion.gravmag import invert_gravmag

    parameters = dict(spec.parameters)
    kind = str(parameters.pop("kind", "gravity"))
    z_value = spec.inputs.get("z")
    if z_value is not None:
        parameters["z"] = _load_array(z_value, context, name="z")
    options = _keywords_for(invert_gravmag, parameters)
    options.update(out_dir=str(context.output_dir), random_seed=int(spec.seed))
    result = invert_gravmag(
        _load_array(spec.inputs.get("x"), context, name="x"),
        _load_array(spec.inputs.get("y"), context, name="y"),
        _load_array(spec.inputs.get("values"), context, name="values"),
        kind,
        **options,
        log=context.progress,
    )
    return _legacy_result(spec, context, result)


def _mt_runs(value: Any, context: RunContext, reader: Mapping[str, Any]) -> list:
    """Time series from an artifact: a ``save_runs`` container, or an instrument's files."""
    from PyHydroGeophysX.data_processing import mt

    if value is None:
        return []
    path = context.resolve_artifact(value) if isinstance(value, ArtifactRef) else Path(str(value))
    if path.is_file() and path.suffix.lower() == ".npz":
        return mt.load_runs(path)
    return mt.read_timeseries(path, **dict(reader))


def _mt_table(tf: Any, path: Path) -> Path:
    """Apparent resistivity and phase of each element, one row per frequency."""
    rho, phase = tf.apparent_resistivity(), tf.phase()
    rho_err = tf.apparent_resistivity_err() if tf.z_err is not None else np.full(rho.shape, np.nan)
    phase_err = tf.phase_err() if tf.z_err is not None else np.full(rho.shape, np.nan)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        names = ("xx", "xy", "yx", "yy")
        writer.writerow(["frequency_hz", "period_s"] + [f"{q}_{n}" for n in names
                        for q in ("rho", "rho_err", "phase", "phase_err")])
        index = {"xx": (0, 0), "xy": (0, 1), "yx": (1, 0), "yy": (1, 1)}
        for k in range(tf.n_frequencies):
            row = [tf.frequency[k], tf.period[k]]
            for n in names:
                i, j = index[n]
                row += [rho[k, i, j], rho_err[k, i, j], phase[k, i, j], phase_err[k, i, j]]
            writer.writerow(row)
    return path


def run_mt_process(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    """Time series to impedance and tipper: ``process_mt`` on a site and its remote."""
    from PyHydroGeophysX.data_processing import mt

    parameters = dict(spec.parameters)
    runs = _mt_runs(spec.inputs.get("recording"), context, parameters.pop("reader", None) or {})
    if not runs:
        raise ValueError("mt.process needs a 'recording' input (an instrument's files or a runs container).")
    # One stream of a recording that has several: every reader takes this, not
    # only those that can pick a rate as they read.
    rate = parameters.pop("sample_rate", None)
    if rate is not None:
        runs = [run for run in runs if float(run.sample_rate) == float(rate)]
        if not runs:
            raise ValueError(f"the recording has no runs at {float(rate):g} Hz")
    remote = _mt_runs(spec.inputs.get("remote"), context, parameters.pop("remote_reader", None) or {})
    band_setup = spec.inputs.get("band_setup")
    if band_setup is not None:
        parameters["bands"] = mt.read_band_setup(context.resolve_artifact(band_setup))
    station = parameters.pop("station", None)
    context.progress(f"Read {len(runs)} run(s): " + "; ".join(sorted({f"{r.sample_rate:g} Hz" for r in runs})))
    options = _keywords_for(mt.ProcessingConfig, parameters)
    if "bands" in parameters:
        options["bands"] = parameters["bands"]
    tf = mt.process_mt(runs, remote=remote or None, config=mt.ProcessingConfig(**options),
                       station=station, log=context.progress)
    name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (tf.station or "site")) or "site"
    edi_path = mt.write_edi(tf, context.output_dir / f"{name}.edi")
    xml_path = mt.write_emtf_xml(tf, context.output_dir / f"{name}.xml")
    table_path = _mt_table(tf, context.output_dir / f"{name}_rho_phase.csv")
    coherence = [min(c.get("ex", np.nan), c.get("ey", np.nan)) for c in tf.metadata.get("coherence", [])]
    relative = (tf.z_err[:, 0, 1] / np.abs(tf.z[:, 0, 1])) if tf.z_err is not None else np.array([np.nan])
    artifacts = [
        _artifact(Path(edi_path), context=context, artifact_id="mt:transfer_function:edi",
                  kind="mt_transfer_function", format="edi"),
        _artifact(Path(xml_path), context=context, artifact_id="mt:transfer_function:xml",
                  kind="mt_transfer_function", format="xml"),
        _artifact(table_path, context=context, artifact_id="mt:rho_phase:csv", kind="mt_rho_phase",
                  metadata={"field": "Apparent resistivity", "units": "ohm m", "log_scale": True}),
    ]
    return WorkflowRunResult(
        status="ok",
        summary={
            "workflow_id": spec.workflow_id,
            "station": tf.station,
            "runs": len(runs),
            "remote_runs": len(remote),
            "sample_rates": sorted({float(r.sample_rate) for r in runs}, reverse=True),
            "n_frequencies": int(tf.n_frequencies),
            "period_range_s": [float(tf.period.min()), float(tf.period.max())],
            "tipper": bool(tf.has_tipper),
        },
        metrics={
            "median_coherence": float(np.nanmedian(coherence)) if coherence else float("nan"),
            "median_relative_error_zxy": float(np.nanmedian(relative)),
        },
        artifacts=artifacts,
        provenance={"workflow_id": spec.workflow_id, "schema_version": spec.schema_version},
        objects={"transfer_function": tf},
    )


def _tem_sounding(value: Any, context: RunContext, parameters: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """A TDEM sounding for the joint inversion.

    An ``.npz`` with ``times`` and ``response``, or a text table whose first
    two numeric columns are gate time (s) and response; header lines are skipped.
    """
    if value is None:
        return None
    path = context.resolve_artifact(value) if isinstance(value, ArtifactRef) else Path(str(value))
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            times, response = np.asarray(archive["times"], float), np.asarray(archive["response"], float)
    else:
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append([float(v) for v in line.replace(",", " ").split()[:2]])
            except ValueError:
                continue
        table = np.asarray([r for r in rows if len(r) == 2], dtype=float)
        if table.size == 0:
            raise ValueError(f"{path.name} has no rows of gate time and response")
        times, response = table[:, 0], table[:, 1]
    return {"data": {"times": times.ravel(), "response": response.ravel()},
            "geometry": dict(parameters.get("tem_geometry") or {}),
            "inversion": dict(parameters.get("tem_inversion") or {})}


def run_mt_invert_1d(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    """Occam 1D of one site, optionally with static shift, a TEM sounding and water content."""
    from PyHydroGeophysX.data_processing import mt

    parameters = dict(spec.parameters)
    source = spec.inputs.get("transfer_function")
    if source is None:
        raise ValueError("mt.invert_1d needs a 'transfer_function' input (EDI, EMTF XML, Z- or J-file).")
    tf = mt.read_transfer_function(context.resolve_artifact(source))
    tem = _tem_sounding(spec.inputs.get("tem"), context, parameters)
    options = _keywords_for(mt.occam1d, parameters)
    if parameters.get("period_range"):
        options["period_range"] = tuple(float(v) for v in parameters["period_range"])
    if parameters.get("thickness"):
        options["thickness"] = [float(v) for v in parameters["thickness"]]
    context.progress(f"Occam 1D of {tf.station or 'the site'} ({options.get('mode', 'det')})"
                     + (" jointly with a TEM sounding" if tem else ""))
    result = mt.occam1d(tf, tem=tem, log=context.progress, **options)
    petro = parameters.get("petrophysics")
    water = None
    if petro:
        water = mt.water_content_profile(result, **{k: petro[k] for k in ("rhos", "n", "porosity", "sigma_sur")
                                                     if k in petro})
    model_path = context.output_dir / "mt1d_model.csv"
    tops = result.depth
    bottoms = np.r_[tops[1:], np.inf]
    with model_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["top_m", "bottom_m", "resistivity_ohm_m"] + (["water_content"] if water else []))
        for k in range(result.resistivity.size):
            writer.writerow([tops[k], bottoms[k], result.resistivity[k]]
                            + ([water["water_content"][k]] if water else []))
    fit_path = context.output_dir / "mt1d_fit.csv"
    sounding = result.sounding
    with fit_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "frequency_hz", "log10_rho_observed", "log10_rho_error", "log10_rho_predicted",
                         "phase_observed", "phase_error", "phase_predicted"])
        for k, mode in enumerate(sounding.modes):
            shift = np.log10(result.static_shift.get(mode, 1.0))
            for n in range(sounding.frequency.size):
                writer.writerow([mode, sounding.frequency[n], sounding.log_rho[k, n], sounding.log_rho_err[k, n],
                                 result.predicted["log_rho_a"][n] + shift, sounding.phase[k, n],
                                 sounding.phase_err[k, n], result.predicted["phase"][n]])
    return WorkflowRunResult(
        status="ok",
        summary={
            "workflow_id": spec.workflow_id,
            "station": tf.station,
            "mode": options.get("mode", "det"),
            "layers": int(result.resistivity.size),
            "joint_tem": tem is not None,
            "static_shift": dict(result.static_shift),
            "converged": bool(result.converged),
        },
        metrics={"rms": float(result.rms), "iterations": int(result.iterations),
                 "roughness": float(result.roughness)},
        artifacts=[
            _artifact(model_path, context=context, artifact_id="mt1d:model:csv", kind="mt1d_model",
                      metadata={"field": "Resistivity", "units": "ohm m", "log_scale": True}),
            _artifact(fit_path, context=context, artifact_id="mt1d:fit:csv", kind="mt1d_fit"),
        ],
        provenance={"workflow_id": spec.workflow_id, "schema_version": spec.schema_version},
        objects={"result": result, "transfer_function": tf, "water_content": water},
    )


def run_mt_invert_profile(spec: WorkflowSpec, context: RunContext) -> WorkflowRunResult:
    """2D inversion of a profile's TE and TM impedances on SimPEG."""
    from PyHydroGeophysX.data_processing import mt

    parameters = dict(spec.parameters)
    sources = spec.inputs.get("transfer_functions")
    if isinstance(sources, Mapping):
        sources = list(sources.values())
    if not sources:
        raise ValueError("mt.invert_profile needs 'transfer_functions': a list of the sites' files.")
    tfs = [mt.read_transfer_function(context.resolve_artifact(ref)) for ref in sources]
    if parameters.get("positions"):
        positions = np.asarray(parameters["positions"], dtype=float)
        azimuth = None
    else:
        positions, azimuth = mt.station_distances(tfs)
    strike = parameters.get("strike")
    if strike is None:
        strike = 0.0 if azimuth is None else (azimuth + 90.0) % 180.0
    options = _keywords_for(mt.invert_profile, parameters)
    options.update(strike=float(strike), seed=int(spec.seed))
    if parameters.get("modes"):
        options["modes"] = [str(m).lower() for m in parameters["modes"]]
    if parameters.get("frequencies"):
        options["frequencies"] = [float(f) for f in parameters["frequencies"]]
    context.progress(f"2D inversion of {len(tfs)} sites, strike {float(strike):.0f} deg, "
                     f"modes {', '.join(options.get('modes', ['te', 'tm']))}")
    result = mt.invert_profile(tfs, positions, log=context.progress, **options)
    x_nodes, z_nodes, grid = result.section()
    section_path = context.output_dir / "mt2d_section.npz"
    np.savez_compressed(section_path, x_nodes=x_nodes, z_nodes=z_nodes, resistivity=grid,
                        stations=positions, frequencies=result.frequencies)
    cells_path = context.output_dir / "mt2d_cells.csv"
    centres = result.profile.ground_centers
    np.savetxt(cells_path, np.column_stack([centres, result.resistivity]), delimiter=",",
               header="x_m,z_m,resistivity_ohm_m", comments="")
    return WorkflowRunResult(
        status="ok",
        summary={
            "workflow_id": spec.workflow_id,
            "sites": len(tfs),
            "stations": [tf.station for tf in tfs],
            "positions_m": [float(v) for v in positions],
            "strike_deg": float(strike),
            "modes": list(result.modes),
            "cells": int(result.resistivity.size),
            # Impedance values each site gave the fit; a site that gave fewer
            # than the profile asks for is named in the warnings.
            "data_per_site": [int(v) for v in result.data_per_site],
        },
        metrics={"rms": float(result.rms), "iterations": len(result.history)},
        warnings=list(result.warnings),
        artifacts=[
            _artifact(section_path, context=context, artifact_id="mt2d:section:npz", kind="mt2d_section",
                      metadata={"field": "Resistivity", "units": "ohm m", "log_scale": True,
                                "array_key": "resistivity"}),
            _artifact(cells_path, context=context, artifact_id="mt2d:cells:csv", kind="mt2d_cells"),
        ],
        provenance={"workflow_id": spec.workflow_id, "schema_version": spec.schema_version},
        objects={"result": result},
    )


__all__ = [
    "run_em_inversion",
    "run_em_line_inversion",
    "run_ert3d_forward",
    "run_ert_single",
    "run_ert_timelapse",
    "run_geo_hydrology",
    "run_gravmag_forward_bodies",
    "run_gravmag_inversion",
    "run_gravmag_process",
    "run_hydro_geophysics",
    "run_joint",
    "run_mesh3d",
    "run_mt_invert_1d",
    "run_mt_invert_profile",
    "run_mt_process",
    "run_seismic3d",
    "run_srt_inversion",
]
