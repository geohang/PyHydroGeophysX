"""1D electromagnetic sounding and line-geometry readers."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from PyHydroGeophysX._internal.utils import utc_now as _utc_now
from PyHydroGeophysX.data_processing import run_inputs, table_io
from PyHydroGeophysX.data_processing import temcompany_project, temcompany_stb
from PyHydroGeophysX.data_processing.ttem import is_ttem_source, load_ttem_sounding

TEMCOMPANY_MOMENTS = ("LM+HM", "HM", "LM")

#: The uniform relative error already folded into a stored station-stack STD.
#:
#: The per-gate error in these files is not the bare scatter of the repeat
#: transients. It is that scatter combined in quadrature with a uniform term
#: covering everything the repeats cannot see, calibration and the departure of
#: the ground from a layered earth among it, and the same term stands in for the
#: scatter on a gate stacked only once.
#:
#: The acquisition protocol records the term as ``UniStd``, and
#: :func:`_temcompany_uniform_error` prefers that value; this is the fallback for
#: a project whose protocol file did not travel with it. Two further lines of
#: evidence put it at 0.03. Protocols state exactly that, and no stored error of
#: an enabled gate falls below 0.030000: the smallest sits exactly there, and the
#: distribution piles up just above it. A quadrature sum cannot go below either
#: of its parts, so a hard floor at 0.03 with nothing beneath it is what a
#: folded-in 3% looks like, and a bare scatter, which is free to be arbitrarily
#: small, is not.
#:
#: :func:`PyHydroGeophysX.inversion.em1d._tdem_uncertainty` subtracts this from
#: the uniform error the inversion asks for, so the two do not stack.
TEMCOMPANY_UNIFORM_ERROR = 0.03


def _temcompany_uniform_error(protocol: Optional[Mapping[str, Any]]) -> float:
    """The uniform term folded into this survey's stored errors.

    Taken from the protocol's ``UniStd`` where the file travelled with the
    project, since a survey is free to have been acquired with another value.
    A protocol that is missing, or that states something outside (0, 1), falls
    back to :data:`TEMCOMPANY_UNIFORM_ERROR`; a term of 1.0 or more is not an
    error budget and a term of 0.0 would mean the reader had confirmed there is
    nothing folded in, which a missing key does not confirm.
    """
    value = (protocol or {}).get("uniform_std")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return TEMCOMPANY_UNIFORM_ERROR
    if not (0.0 < value < 1.0):
        return TEMCOMPANY_UNIFORM_ERROR
    return value

#: What :func:`save_sounding_container` writes and :func:`load_sounding` reads
#: back, so a recorded run carries the soundings it imported rather than the
#: acquisition folder they were parsed out of.
SOUNDING_CONTAINER_KIND = "em_soundings"


def is_temcompany_source(path: str) -> bool:
    """Return whether *path* looks like a TEMcompany/TEM2Go export.

    Complete project directories, under either the ``project.tiw`` layout of
    TEMImage 3 or the ``project.db`` layout of earlier releases, and the
    self-describing ``*.xyz`` exports are all accepted. So is an acquisition
    folder holding the instrument's own ``.stb`` raw stream, which needs no
    import to be read.
    """
    source = Path(path)
    if source.is_dir():
        names = {item.name.lower() for item in source.iterdir() if item.is_file()}
        return (any(name in names
                    for name in temcompany_project.PROJECT_FILE_NAMES)
                or any(name.endswith("_stationdata.xyz") for name in names)
                or any(name.endswith("_rawdata.xyz") for name in names)
                or temcompany_stb.is_stb_folder(source))
    if source.suffix.lower() in temcompany_project.PROJECT_SUFFIXES:
        # A suffix is not enough: ``.db`` is a common name for any SQLite file.
        # Opening it and looking for the survey tables costs one page read and
        # keeps an unrelated database from being routed here.
        if not source.is_file():
            return False
        try:
            connection = temcompany_project.open_project(source)
        except (OSError, ValueError, sqlite3.Error):
            return False
        try:
            return not temcompany_project.missing_survey_tables(connection)
        finally:
            connection.close()
    if source.suffix.lower() != ".xyz" or not source.is_file():
        return False
    try:
        with source.open("r", encoding="utf-8-sig", errors="replace") as handle:
            return "temcompany" in "".join(handle.readline() for _ in range(4)).lower()
    except OSError:
        return False


def _temcompany_json_array(value: Any, *, dtype=float) -> np.ndarray:
    """Decode a numeric array stored by TEMcompany in SQLite."""
    if value in (None, ""):
        return np.array([], dtype=dtype)
    parsed = json.loads(value) if isinstance(value, str) else value
    return np.asarray(parsed, dtype=dtype).ravel()


#: How ``max_relative_std`` removes the gates it condemns.
#:
#: ``truncate`` ends the decay at the first bad gate and drops every later one.
#: ``individual`` drops only the gates that fail and keeps the rest, so a late
#: gate that stands on its own merits survives a bad neighbour.
GATE_REJECTION_MODES: Tuple[str, ...] = ("truncate", "individual")


def _check_gate_rejection(mode: str) -> str:
    """Validate and normalise a gate-rejection mode name.

    Called once per survey before the per-station loop, because that loop treats
    a ``ValueError`` from a station as "this station has no usable gates" and
    moves on. A misspelled mode would otherwise surface as an empty survey.
    """
    normalised = str(mode).strip().lower()
    if normalised not in GATE_REJECTION_MODES:
        raise ValueError(
            "gate_rejection must be one of "
            f"{', '.join(GATE_REJECTION_MODES)}; got {mode!r}.")
    return normalised


def _temcompany_valid_channels(
    times: np.ndarray,
    response: np.ndarray,
    relative_std: Optional[np.ndarray] = None,
    flags: Optional[np.ndarray] = None,
    use_flags: bool = True,
    max_relative_std: Optional[float] = None,
    gate_rejection: str = "truncate",
    reject_negative: bool = True,
) -> "tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]":
    """Return usable TEMcompany gates in file order.

    Dummy/non-finite responses, nonpositive times and (when use_flags=True)
    disabled gates are removed first. Input time/response arrays are flattened
    and truncated to their shared length.

    max_relative_std enables the error check; None disables only that check.
    reject_negative controls sign rejection independently of the error threshold.
    With a threshold, gate_rejection="truncate" removes the first noisy gate
    and all later eligible gates; "individual" removes only noisy gates.
    reject_negative removes negative gates individually and overrides a noise
    verdict when both apply. Sign is a selection policy, not proof that a
    measurement is physically impossible; review instrument geometry and
    polarity before choosing it.

    Returns
    -------
    tuple
        Filtered time centres (s), responses in the input units, and relative
        standard deviations as fractions (or None when unavailable). Invalid
        supplied standard deviations are represented as NaN.

    Raises
    ------
    ValueError
        No usable gates remain, or the rejection mode is unsupported.
    """
    status, std, _ = _gate_disposition(
        times, response, relative_std, flags, use_flags, max_relative_std,
        gate_rejection, reject_negative)
    mask = status == "kept"
    if not np.any(mask):
        raise ValueError("The selected TEMcompany sounding has no enabled, finite time gates.")
    t = np.asarray(times, dtype=float).ravel()[:status.size]
    d = np.asarray(response, dtype=float).ravel()[:status.size]
    return t[mask], d[mask], (None if std is None else std[mask])


#: Gate status labels. Dummy/file-flag exclusions take precedence; a sign
#: verdict overrides a noise verdict when both tests apply.
GATE_STATUS = (
    "kept",
    "dummy",             # non-finite, non-positive time, or a fill value
    "flagged out",       # the file's own InUseFlags say the gate is unused
    "noisy",             # relative stack error above the cut
    "after a noisy one",  # truncation carried it out with an earlier gate
    "reversed sign",     # negative, with the sign test on
)


def _gate_disposition(
    times: np.ndarray,
    response: np.ndarray,
    relative_std: Optional[np.ndarray] = None,
    flags: Optional[np.ndarray] = None,
    use_flags: bool = True,
    max_relative_std: Optional[float] = None,
    gate_rejection: str = "truncate",
    reject_negative: bool = True,
) -> "tuple[np.ndarray, Optional[np.ndarray], np.ndarray]":
    """Classify gates without removing rows, using the same rules as the reader.

    Returns (status, cleaned_relative_std, raw_response), truncated to the
    shared time/response length. Missing errors produce None; invalid supplied
    errors become NaN. Dummy and file-flag exclusions take precedence. The sign
    check is independent of max_relative_std, and a negative
    gate's "reversed sign" verdict overrides its noise verdict.
    """
    mode = _check_gate_rejection(gate_rejection)
    n = min(np.size(times), np.size(response))
    t = np.asarray(times, dtype=float).ravel()[:n]
    d = np.asarray(response, dtype=float).ravel()[:n]
    status = np.full(n, "kept", dtype=object)
    dummy = ~(np.isfinite(t) & (t > 0.0) & np.isfinite(d) & (np.abs(d) < 9_000.0))
    status[dummy] = "dummy"
    if use_flags and flags is not None and np.size(flags):
        use = np.asarray(flags, dtype=float).ravel()
        off = ~np.pad(use[:n] > 0, (0, max(0, n - use.size)),
                      constant_values=False)[:n]
        status[(status == "kept") & off] = "flagged out"
    std = None
    if relative_std is not None and np.size(relative_std):
        std = np.asarray(relative_std, dtype=float).ravel()
        std = np.pad(std[:n], (0, max(0, n - std.size)), constant_values=np.nan)[:n]
        std[~np.isfinite(std) | (std < 0.0) | (std >= 9_000.0)] = np.nan
    live = status == "kept"
    if live.any():
        kept = np.flatnonzero(live)                     # gate centres ascend
        errors = std[kept] if std is not None else np.full(kept.size, np.nan)
        noisy = (np.isfinite(errors) & (errors > float(max_relative_std))
                 if max_relative_std is not None else np.zeros(kept.size, dtype=bool))
        reversed_sign = ((d[kept] < 0.0) if reject_negative
                         else np.zeros(kept.size, dtype=bool))
        carried = np.zeros(kept.size, dtype=bool)
        if mode == "truncate" and noisy.any():
            # Truncation applies a conservative noise-floor policy to later
            # eligible gates. The sign test does not trigger truncation.
            first = int(np.argmax(noisy))
            carried[first:] = ~noisy[first:]
            noisy[first:] = True
        status[kept[noisy & ~carried]] = "noisy"
        status[kept[carried]] = "after a noisy one"
        # Applied last so that a gate failing both tests reads as reversed,
        # which is the more specific of the two and the one worth naming.
        status[kept[reversed_sign]] = "reversed sign"
    return status, std, d


def _temcompany_positions(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return cumulative survey distance for map coordinates."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size < 2:
        return np.zeros(x.size, dtype=float)
    steps = np.hypot(np.diff(x), np.diff(y))
    steps[~np.isfinite(steps)] = 0.0
    return np.concatenate([[0.0], np.cumsum(steps)])


def _normalise_temcompany_moment(moment: str) -> str:
    selected = str(moment).upper().replace(" ", "")
    aliases = {"BOTH": "LM+HM", "JOINT": "LM+HM", "HM+LM": "LM+HM"}
    selected = aliases.get(selected, selected)
    if selected not in TEMCOMPANY_MOMENTS:
        raise ValueError(
            f"TEMcompany moment must be one of {TEMCOMPANY_MOMENTS}, got {moment!r}.")
    return selected


def _geometric_layer_thicknesses(
    n_layers: int, first_layer: float, last_depth: float
) -> np.ndarray:
    """Layer thicknesses in geometric progression, from a first layer and a total depth.

    A fixed-layer 1D inversion needs its layers to thicken with depth, because
    the resolving power of a diffusive method falls off the same way: equal
    layers would over-parameterise the top and under-parameterise the bottom.
    Given ``n_layers - 1`` finite layers, a first thickness and the depth to the
    base of the deepest finite layer, the common ratio is fixed by

        first * (ratio**count - 1) / (ratio - 1) = last_depth

    which has no closed form in ``ratio``, so it is bisected. The sum is
    monotone in ``ratio``, so 80 halvings of the bracket reach machine precision.
    """
    count = max(1, int(n_layers) - 1)
    first = max(float(first_layer), 1e-6)
    target = max(float(last_depth), first * count)
    if count == 1:
        return np.asarray([target], dtype=float)
    if np.isclose(target, first * count):
        return np.full(count, first, dtype=float)
    lo, hi = 1.0, 10.0
    for _ in range(80):
        ratio = 0.5 * (lo + hi)
        total = first * (ratio ** count - 1.0) / (ratio - 1.0)
        if total < target:
            lo = ratio
        else:
            hi = ratio
    ratio = 0.5 * (lo + hi)
    return first * ratio ** np.arange(count, dtype=float)


#: Reference resistivity for the default depth scale, in ohm-m.
#:
#: The scale below needs a resistivity before the ground has been inverted for
#: one. It is not estimated from the data: a single late-time power law leaves
#: about 20% residual over the window, which is not solid enough to read a
#: resistivity off one gate. A fixed reference is honest about that, and the
#: calibration below absorbs it.
_DEPTH_SCALE_RESISTIVITY = 100.0

#: How much of the diffusion depth at the latest gate the default model spans.
#:
#: The diffusion depth ``sqrt(2 rho t / mu0)`` is the natural length scale of a
#: transient, but it is not a resolved depth: it keeps growing while the signal
#: sinks into the noise. For ground TDEM data the depth of investigation is a
#: fraction of the diffusion depth that varies from survey to survey: medians
#: between about 0.065 and 0.2, and about 0.25 at the 90th percentile. So the
#: ratio is not a constant, and a default has to clear the top of that range
#: rather than sit at its middle. 0.6 leaves roughly a factor of two over the
#: largest value expected.
#:
#: Erring deep is the safe direction, though not free. A model that stops above
#: the depth of investigation cannot express structure the data does constrain,
#: and nothing downstream can recover it. A model that runs past it is reported
#: as unresolved by the DOI curve, at the cost of coarser layers higher up for a
#: given layer count.
_DEPTH_SCALE_FRACTION = 0.6


def suggest_layer_grid(times: np.ndarray, n_layers: int = 20) -> Dict[str, Any]:
    """A layer grid scaled to the gate range, for data that brought no settings.

    What a sounding can see is set by how late it was recorded, so a fixed grid
    is wrong at both ends: too shallow for a survey that recorded to
    milliseconds, and needlessly coarse for one that stopped at tens of
    microseconds. The depth here follows ``sqrt(t)`` through the diffusion depth
    at the latest gate, taken at :data:`_DEPTH_SCALE_RESISTIVITY` and scaled by
    :data:`_DEPTH_SCALE_FRACTION`.

    The first thickness is a hundredth of that depth, floored at 1 m. It is a
    parameterisation choice rather than something the physics fixes: the layers
    grow geometrically to reach the total depth, so tying the first to the last
    keeps the growth ratio, and with it the conditioning of the deep layers,
    roughly constant however deep the model runs.

    This is a starting point for a project that saved no inversion settings. Any
    grid the file does record is read instead; see
    :func:`_temcompany_inversion_defaults`.
    """
    t = np.asarray(times, dtype=float).ravel()
    t = t[np.isfinite(t) & (t > 0.0)]
    if not t.size:
        raise ValueError("A layer grid needs at least one positive gate time.")
    count = max(2, int(n_layers))
    mu0 = 4.0e-7 * math.pi
    diffusion = math.sqrt(2.0 * _DEPTH_SCALE_RESISTIVITY * float(t.max()) / mu0)
    depth = _DEPTH_SCALE_FRACTION * diffusion
    first = max(1.0, depth / 100.0)
    thickness = _geometric_layer_thicknesses(count, first, depth)
    return {
        "n_layers": count,
        "min_thickness": float(thickness[0]),
        "max_thickness": float(thickness[-1]),
        "layer_thicknesses": thickness,
        "last_depth": float(thickness.sum()),
    }


def _temcompany_stored_thicknesses(
    con: sqlite3.Connection, inversion_name: Optional[str], n_layers: int
) -> Optional[np.ndarray]:
    """The layer grid a project's own inversion ran on, if one is stored.

    The settings carry a layer count, a first thickness and a total depth, and a
    grid can be rebuilt from those. Rebuilding means reproducing a rounding rule
    that is not written down anywhere, so it is worth reading the answer where
    the file already holds it: each row of the model table stores the thicknesses
    that row was solved on.

    A rebuilt grid agrees with the stored one closely but not exactly, because
    the stored values are rounded to two decimals and the shortfall is carried by
    the deepest layer. Reading the stored grid avoids having to know that rule.
    """
    if int(n_layers) < 2:
        return None
    raw = temcompany_project.read_stored_thicknesses(con, inversion_name)
    if not raw:
        return None
    try:
        stored = np.asarray(json.loads(raw), dtype=float).ravel()
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    # One thickness per layer but the last, which a fixed-layer model treats as
    # a halfspace. Anything else is a grid this settings block does not describe.
    if stored.size != int(n_layers) - 1:
        return None
    if not (np.all(np.isfinite(stored)) and np.all(stored > 0.0)):
        return None
    return stored


#: What a saved setting falls back to when its mode reads ``"Auto"``.
#:
#: The project's ``InverseSettings`` block stores a number and, beside it, a
#: mode. When the mode reads ``"Auto"`` the stored number is inert and a default
#: applies instead, so reading only the number reports a constraint the survey
#: never ran under. The gap is not small: a project can store
#: ``LcRefDistance = 10.0`` and ``LcAutoScalePower = 1.0`` while the run used
#: 50.0 and 0.75.
TEMCOMPANY_AUTO_SETTINGS: Dict[str, float] = {
    "LcRefDistance": 50.0,
    "LcAutoScalePower": 0.75,
    "SciMaxDistance": 300.0,
}


def _temcompany_auto_setting(
    settings: Mapping[str, Any], key: str, fallback: float
) -> "tuple[float, Optional[float]]":
    """The value a setting takes, and the one the project stored beside it.

    Returns ``(effective, stored)``. ``stored`` is ``None`` when the mode is not
    ``"Auto"``, because there is then nothing to distinguish: the stored number
    is the effective one. A caller reporting both can show the reader that the
    two differ without having to know the rule.
    """
    try:
        stored = float(settings.get(key, fallback) or fallback)
    except (TypeError, ValueError):
        stored = float(fallback)
    mode = str(settings.get(f"{key}Mode", "") or "").strip().lower()
    if mode == "auto" and key in TEMCOMPANY_AUTO_SETTINGS:
        return TEMCOMPANY_AUTO_SETTINGS[key], stored
    return stored, None


def _temcompany_inversion_defaults(con: sqlite3.Connection) -> Dict[str, Any]:
    """Read the inversion settings saved inside a TEMcompany project.

    TEMImage 3 stores the solver input itself, so the settings a run used can be
    read rather than reconstructed; see
    :func:`PyHydroGeophysX.data_processing.temcompany_project.read_inversion_defaults`.
    The block below handles the older layout, which stores a settings blob whose
    numbers are sometimes inert.
    """
    from_solver = temcompany_project.read_inversion_defaults(con)
    if from_solver:
        return from_solver
    try:
        row = con.execute("SELECT * FROM UserSettingsJson ORDER BY 1 DESC LIMIT 1").fetchone()
        if row is None:
            return {}
        raw = next(
            (value for value in row if isinstance(value, str) and value.lstrip().startswith("{")),
            None,
        )
        settings = json.loads(raw) if raw else {}
        inverse = dict(settings.get("InverseSettings", {}))
        saved = dict(settings.get("SavedInversions", {}))
        last_name = inverse.get("LastInversionName")
        if last_name in saved:
            inverse = {**inverse, **dict(saved[last_name])}
        n_layers = int(inverse.get("Nlayers", 0) or 0)
        first = float(inverse.get("FirstLayer", 0.0) or 0.0)
        last_depth = float(inverse.get("LastDepth", 0.0) or 0.0)
        if n_layers < 2 or first <= 0.0 or last_depth <= 0.0:
            return {}
        thickness = _temcompany_stored_thicknesses(con, last_name, n_layers)
        if thickness is None:
            thickness = _geometric_layer_thicknesses(n_layers, first, last_depth)
        moment = str(inverse.get("InversionMoment", "Both"))
        reference_distance = _temcompany_auto_setting(
            inverse, "LcRefDistance", 10.0)
        auto_scale_power = _temcompany_auto_setting(
            inverse, "LcAutoScalePower", 1.0)
        sci_max_distance = _temcompany_auto_setting(
            inverse, "SciMaxDistance", 150.0)
        return {
            "n_layers": n_layers,
            "min_thickness": float(thickness[0]),
            "max_thickness": float(thickness[-1]),
            "layer_thicknesses": thickness,
            "last_depth": last_depth,
            "starting_resistivity": float(
                inverse.get("ManualStartModelResistivity", 40.0) or 40.0),
            # ``StartModelMode`` usually reads "Auto", in which case the manual
            # resistivity above is a fallback the recorded run never used.
            # Reported so a caller can switch on it rather than silently
            # starting somewhere else.
            "start_model_mode": str(inverse.get("StartModelMode", "") or ""),
            "smoothness": float(inverse.get("VerticalSmoothness", 2.0)),
            "lateral_smoothness": float(inverse.get("LateralSmoothness", 1.3)),
            "tem_moment": _normalise_temcompany_moment(moment),
            "constraint": str(inverse.get("InversionConstraint", "LCI")),
            "norm": str(inverse.get("InversionType", "L2")),
            "reference_distance": reference_distance[0],
            "reference_distance_stored": reference_distance[1],
            "sci_max_distance": sci_max_distance[0],
            "sci_max_distance_stored": sci_max_distance[1],
            # ``LcAutoScale`` switches on the distance fall-off of the lateral
            # constraint, and the exponent sits beside it as a number. Both are
            # about the separation between soundings, so nothing here scales
            # with the layer count: the lateral weight is not multiplied by
            # sqrt(n_layers), which would tie neighbours too tightly.
            "lateral_weight_scale": 1.0,
            # The penalty between neighbours scales as
            # (reference_distance / separation) ** this. The switch being off
            # means no fall-off, which is a power of zero rather than a
            # different multiplier.
            "lateral_distance_power": (
                auto_scale_power[0]
                if bool(inverse.get("LcAutoScale", False)) else 0.0
            ),
            "lateral_distance_power_stored": auto_scale_power[1],
        }
    except (sqlite3.Error, TypeError, ValueError, json.JSONDecodeError):
        return {}


def _response_on_times(data: Dict[str, Any], reference_times: np.ndarray) -> np.ndarray:
    """Place a TDEM response on a reference gate vector, filling absent gates."""
    reference = np.asarray(reference_times, dtype=float).ravel()
    times = np.asarray(data["times"], dtype=float).ravel()
    response = np.asarray(data["response"], dtype=float).ravel()
    if times.size == reference.size and np.allclose(times, reference, rtol=1e-7, atol=0.0):
        return response
    aligned = np.full(reference.size, np.nan, dtype=float)
    for index, value in enumerate(reference):
        matches = np.flatnonzero(np.isclose(times, value, rtol=1e-7, atol=1e-15))
        if matches.size:
            aligned[index] = response[matches[0]]
    return aligned


def _temcompany_protocol(folder: Path) -> Dict[str, Any]:
    """Acquisition settings from the ``.sts`` protocol beside a project.

    Almost everything the forward needs is duplicated in ``project.db``: loop
    geometry, turn-off waveform, gate windows, filter corners, currents. Three
    things are only here.

    ``UniStd`` is the uniform relative uncertainty applied to every gate on top
    of its own stack error, covering what the stack cannot see: system
    calibration, and the error in representing the ground as 1D layers. Reading
    it means the number comes from the protocol that was actually run rather than
    from a default that happens to match this one. ``LM_StackSize`` /
    ``HM_StackSize`` are the transient counts, which an absolute noise model
    would need. ``ChA_WinFunc`` and ``ChA_GateOverlap`` describe the gate taper,
    which the forward applies: the same description is in the project
    database as ``GateShape`` and ``GateShapePar1``, and it is read from there
    rather than from here so that a project copied without its protocol still
    gets it. See ``GATE_WINDOWS`` in ``forward.tdem_forward``.

    Returns an empty dict when no protocol file is present, which is the normal
    case for a project copied without it.
    """
    try:
        files = sorted(Path(folder).glob("*.sts"))
    except OSError:
        return {}
    if not files:
        return {}
    values: Dict[str, str] = {}
    try:
        for line in files[0].read_text(encoding="utf-8-sig",
                                       errors="replace").splitlines():
            body = line.split(";", 1)[0].strip()
            key, sep, value = body.partition("=")
            if sep and key.strip():
                values[key.strip()] = value.strip()
    except OSError:
        return {}

    def number(name: str) -> Optional[float]:
        try:
            return float(values[name].split(",")[0])
        except (KeyError, ValueError):
            return None

    result: Dict[str, Any] = {"protocol_file": files[0].name}
    for key, name in (("uniform_std", "UniStd"),
                      ("stack_size_lm", "LM_StackSize"),
                      ("stack_size_hm", "HM_StackSize"),
                      ("gate_overlap", "ChA_GateOverlap"),
                      ("gates_per_decade", "ChA_GatePerDecade"),
                      ("gate_window_shape", "ChA_WinFunc"),
                      ("gate_window_par", "ChA_WinFuncPar1"),
                      ("powerline_hz", "PowerLineMonitorFreq")):
        value = number(name)
        if value is not None:
            result[key] = value
    # The half-period of the bipolar cycle, in microseconds here and in seconds
    # everywhere else. A project database carries it as {moment}WaveformPeriod
    # and an XYZ export does not, so for an export this file is the only place
    # the repetition correction can come from. See _temcompany_xyz_spec.
    for key, name in (("period_lm", "LM_PeriodTime"),
                      ("period_hm", "HM_PeriodTime")):
        value = number(name)
        if value is not None and value > 0.0:
            result[key] = value * 1e-6
    if "AutoSignDetection" in values:
        result["auto_sign_detection"] = values["AutoSignDetection"]
    return result


def _temcompany_number(spec: Dict[str, Any], key: str,
                       default: Optional[float] = None) -> Optional[float]:
    """One finite scalar out of a spec block, or *default*."""
    try:
        value = float(spec[key])
    except (KeyError, TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _temcompany_transmitter(spec: Dict[str, Any], moment: str) -> Dict[str, Any]:
    """Turn-off waveform and gate windows for one moment, as the file records them.

    TEMcompany stores the measured ramp as (time, amplitude) nodes and every
    gate's open and close time. Both matter for a ground system: the first gate
    opens a microsecond or two after the ramp ends, where a step-off stand-in is
    at its worst, and the late gates are wide enough that the centre value is not
    the window average.

    Four further fields describe how the instrument turns a modelled decay into
    a gate value, and all four are read here so the forward can apply them
    rather than approximate them.

    ``{moment}WaveformPeriod`` is the half-period of the bipolar cycle, 400 us
    for the low moment and 800 us for the high one on a TEM2Go. Superposing the
    earlier pulses of the train only matters once a gate sits an appreciable
    fraction of a half-period after turn-off. With a latest gate near 100 us
    against an 800 us half-period the correction is below the noise; on a quiet
    site holding late gates it is not.

    ``GateShape`` and ``GateShapePar1`` describe the window each gate is
    integrated over: the shape, and its total tapered fraction. The integral
    runs in linear time over the response grid, which is interpolated locally
    with a cubic Hermite rule; see
    :func:`PyHydroGeophysX.forward.tdem_forward._gate_integration_operator`.

    ``{moment}_GateTimeShift`` offsets every gate time. It is normally zero, and
    it is read rather than assumed so that a project which sets it is not
    silently modelled at the wrong times.
    """
    times = np.asarray(spec.get(f"{moment}WaveformTime", []), dtype=float).ravel()
    currents = np.asarray(spec.get(f"{moment}WaveformAmplitude", []),
                          dtype=float).ravel()
    usable = times.size >= 2 and times.size == currents.size
    centre = np.asarray(spec.get(f"{moment}_GateCentreTime", []), dtype=float).ravel()
    opens = np.asarray(spec.get(f"{moment}_GateOpenTime", []), dtype=float).ravel()
    closes = np.asarray(spec.get(f"{moment}_GateCloseTime", []), dtype=float).ravel()
    windows = (centre.size and centre.size == opens.size == closes.size)
    period = _temcompany_number(spec, f"{moment}WaveformPeriod")
    return {
        "waveform_times": times if usable else None,
        "waveform_currents": currents if usable else None,
        "waveform_period": period if (period or 0.0) > 0.0 else None,
        "gate_windows": ({"centre": centre, "open": opens, "close": closes}
                         if windows else None),
        "gate_window_shape": _temcompany_number(spec, "GateShape"),
        "gate_window_par": _temcompany_number(spec, "GateShapePar1"),
        "gate_time_shift": _temcompany_number(
            spec, f"{moment}_GateTimeShift", 0.0),
        "analog_lowpass": _temcompany_lowpass(spec),
        # Recorded, never applied. See _temcompany_system for why.
        "data_factor": _temcompany_number(spec, f"{moment}_DataFactor"),
        "target_current": _temcompany_number(spec, f"{moment}_Tx_TargetCurrent"),
    }


def _temcompany_lowpass(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Receiver low-pass corners, as first-order stages.

    The receiver electronics roll off well above the signal band, which sounds
    ignorable and is not. dB/dt falls steeply at early time, and a causal
    low-pass output is a weighted average of the input over the preceding time
    constant, where the signal was larger. Filtering therefore *raises* the
    modelled value at the earliest gates, by more the steeper the decay, and the
    effect dies away once the signal changes little over a time constant.

    On this instrument the corners are a few hundred kilohertz, so the time
    constants are a fraction of a microsecond, and the first gate opens one or
    two microseconds after the ramp. Leaving the filter out costs about 30 % of
    the amplitude at the first low-moment gate and nothing by the late gates; an
    inversion absorbs that tilt by making the near surface conductive, because a
    conductive near surface is what raises the early-time response.

    The field lists corner frequencies for cascaded first-order stages, unlike
    the damped second-order pair a GEX file gives, so it is reported under its
    own key.
    """
    values = np.asarray(spec.get("LPFilter_1order", []), dtype=float).ravel()
    cutoffs = [float(v) for v in values if np.isfinite(v) and v > 0.0]
    return {"first_order_cutoffs_hz": tuple(cutoffs)} if cutoffs else {}


def _temcompany_column(rows, key: str, dtype=float, default=np.nan) -> np.ndarray:
    """One column of ``StationStackData``, or the default where it is absent.

    The schema has grown across TEMcompany releases, and the synthetic exporter
    writes only what its example needs, so a project may carry no Longitude or
    Latitude at all. ``sqlite3.Row`` raises ``IndexError`` for a name it does
    not hold rather than returning None, which turns a missing optional column
    into a failure to open the survey.
    """
    values = []
    for row in rows:
        try:
            value = row[key]
        except (IndexError, KeyError):
            value = None
        values.append(default if value is None else value)
    return np.asarray(values, dtype=dtype)


def _temcompany_row_value(row: Optional[sqlite3.Row], key: str) -> Optional[float]:
    """One finite scalar out of a ``StationStackData`` row, or ``None``."""
    if row is None:
        return None
    try:
        value = row[key]
    except (IndexError, KeyError):
        return None
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _temcompany_system(spec: Dict[str, Any], row: Optional[sqlite3.Row] = None) -> Dict[str, Any]:
    """Map TEMcompany loop/receiver metadata to the studio geometry.

    The transmitter-receiver separation comes from the station rather than from
    the spec wherever the station records one. The spec states a single nominal
    layout, ``RxCoilXYZPos`` at 15 m on a TEM2Go, while the measured column
    varies by several metres along a survey, so it is a per-station quantity and
    is read as one. Of the three recorded columns
    only ``RxTxDistance`` is the edited one: ``RxTxDistanceBField`` carries
    zeros where the field estimate did not converge, and
    ``RxTxDistanceGPSBased`` carries GPS scatter.

    ``data_factor`` is recorded and never applied. The inversion inputs a
    project stores (``InversionModel.Datasets.InputData``) equal the stored
    ``VoltageValues`` exactly, although ``LM_DataFactor`` and ``HM_DataFactor``
    differ from 1 (for example 1.05 and 1.08). The calibration is therefore
    already inside the stored voltages, and applying it here would introduce a
    5 to 8 percent error that an inversion would absorb into resistivity.
    """
    area = float(spec.get("TxLoopArea", 0.0) or 0.0)
    xy = np.asarray(spec.get("TxLoopXYlength", []), dtype=float).ravel()
    if area <= 0.0 and xy.size >= 2:
        area = float(abs(xy[0] * xy[1]))
    radius = math.sqrt(area / math.pi) if area > 0.0 else 10.0
    tx = np.asarray(spec.get("TxLoopXYZPos", [0.0, 0.0, 0.0]), dtype=float).ravel()
    rx = np.asarray(spec.get("RxCoilXYZPos", [0.0, 0.0, 0.0]), dtype=float).ravel()
    nominal = (float(np.linalg.norm(rx[:2] - tx[:2]))
               if tx.size >= 2 and rx.size >= 2 else 0.0)
    measured = _temcompany_row_value(row, "RxTxDistance")
    sep = measured if (measured or 0.0) > 0.0 else nominal
    spec_z = [arr[2] for arr in (tx, rx) if arr.size >= 3 and np.isfinite(arr[2])]
    fallback = float(np.mean(spec_z)) if spec_z else 0.0
    rx_height = _temcompany_row_value(row, "RxCoilHeight")
    tx_height = _temcompany_row_value(row, "TxCoilHeight")
    if rx_height is None:
        rx_height = float(rx[2]) if rx.size >= 3 and np.isfinite(rx[2]) else fallback
    if tx_height is None:
        tx_height = float(tx[2]) if tx.size >= 3 and np.isfinite(tx[2]) else fallback
    corners_x, corners_y = _temcompany_loop_corners(tx, xy)
    return {
        "source_radius": radius,
        "tx_rx_sep": float(sep),
        # ``height`` stays the single number the rest of the pipeline reads.
        # The two below let a caller that cares place the loop and the coil
        # independently; they are normally equal on a TEM2Go.
        "height": float(rx_height),
        "rx_height": float(rx_height),
        "tx_height": float(tx_height),
        "tx_rx_sep_nominal": nominal,
        "tx_rx_sep_bfield": _temcompany_row_value(row, "RxTxDistanceBField"),
        "tx_rx_sep_gps": _temcompany_row_value(row, "RxTxDistanceGPSBased"),
        "orientation": "z",
        "waveform": "step_off",
        "receiver_type": "dbdt",
        "response_sign": -1.0,
        "data_scale": 1.0,
        "auto_scale": False,
        "loop_area": area,
        "loop_turns": int(spec.get("NTurnsTxLoop", 1) or 1),
        "loop_corners_x": corners_x,
        "loop_corners_y": corners_y,
        "rx_coil_area": _temcompany_number(spec, "RxCoilAreaChA"),
        "instrument": str(spec.get("InstrumentType", "") or ""),
        # The export is dB/dt already divided by the transmitter moment
        # (V/A/m^4), so the forward has to model a UNIT moment. Modelling the
        # real moment on top counts it twice: on this instrument that is a
        # factor turns * area = 1.59, and the inversion pays for it by raising
        # every recovered resistivity to bring the amplitude back down.
        "source_moment": 1.0,
    }


def _temcompany_loop_corners(
    centre: np.ndarray, xy_length: np.ndarray
) -> "tuple[Optional[np.ndarray], Optional[np.ndarray]]":
    """Corner coordinates of the rectangular transmitter loop.

    Recorded so a run can state the loop it modelled, and so a segmented-loop
    forward has the geometry ready should one ever be wanted. It is not wanted
    on this instrument: a 0.63 m square at a 15 m offset departs from its
    equivalent dipole by order ``(a / r) ** 2``, about 0.2 percent, which sits
    an order of magnitude below the gate errors.
    """
    xy = np.asarray(xy_length, dtype=float).ravel()
    if xy.size < 2 or not np.all(np.isfinite(xy[:2])) or not np.all(xy[:2] > 0.0):
        return None, None
    origin = np.asarray(centre, dtype=float).ravel()
    x0 = float(origin[0]) if origin.size >= 1 and np.isfinite(origin[0]) else 0.0
    y0 = float(origin[1]) if origin.size >= 2 and np.isfinite(origin[1]) else 0.0
    half_x, half_y = 0.5 * float(xy[0]), 0.5 * float(xy[1])
    return (np.asarray([x0 - half_x, x0 + half_x, x0 + half_x, x0 - half_x]),
            np.asarray([y0 - half_y, y0 - half_y, y0 + half_y, y0 + half_y]))


def _temcompany_forward_metadata(
    spec: Dict[str, Any], system: Dict[str, Any], moments: "tuple[str, ...]",
    protocol: Mapping[str, Any], qc: Mapping[str, Any],
) -> Dict[str, Any]:
    """Everything a forward run needs to be reproducible from the file alone.

    A figure of the modelled response is only checkable if the reader states
    what it modelled. This is that statement: the geometry,
    the waveform, the gate windows, the electronics, the units convention and
    the gate selection that was applied, all as the project records them.

    It is descriptive. Nothing here is consumed by the forward, which reads the
    same fields directly, so a change to one does not silently fail to appear in
    the other.
    """
    def _listed(value: Any) -> List[float]:
        """A JSON-safe list, treating a missing array as an empty one.

        ``value or []`` cannot do this: a numpy array has no truth value.
        """
        if value is None:
            return []
        return np.asarray(value, dtype=float).ravel().tolist()

    per_moment: Dict[str, Any] = {}
    for name in moments:
        transmitter = _temcompany_transmitter(spec, name)
        windows = transmitter.get("gate_windows") or {}
        per_moment[name] = {
            "waveform_times": _listed(transmitter.get("waveform_times")),
            "waveform_currents": _listed(transmitter.get("waveform_currents")),
            "waveform_period": transmitter.get("waveform_period"),
            "gate_open": _listed(windows.get("open")),
            "gate_centre": _listed(windows.get("centre")),
            "gate_close": _listed(windows.get("close")),
            "gate_time_shift": transmitter.get("gate_time_shift"),
            "data_factor": transmitter.get("data_factor"),
            "target_current": transmitter.get("target_current"),
        }
    corners_x = system.get("loop_corners_x")
    corners_y = system.get("loop_corners_y")
    return {
        "instrument": system.get("instrument", ""),
        "gate_window_shape": _temcompany_number(spec, "GateShape"),
        "gate_window_par": _temcompany_number(spec, "GateShapePar1"),
        "analog_lowpass_hz": _listed(spec.get("LPFilter_1order")),
        "rx_coil_lowpass_hz": _listed(spec.get("LowPassFilterRxCoil")),
        "tx_position": _listed(spec.get("TxLoopXYZPos")),
        "rx_position": _listed(spec.get("RxCoilXYZPos")),
        "tx_rx_sep": system.get("tx_rx_sep"),
        "tx_rx_sep_nominal": system.get("tx_rx_sep_nominal"),
        "tx_height": system.get("tx_height"),
        "rx_height": system.get("rx_height"),
        "loop_area": system.get("loop_area"),
        "loop_turns": system.get("loop_turns"),
        "loop_corners_x": None if corners_x is None else _listed(corners_x),
        "loop_corners_y": None if corners_y is None else _listed(corners_y),
        "rx_coil_area": system.get("rx_coil_area"),
        "source_moment": system.get("source_moment"),
        "response_sign": system.get("response_sign"),
        "data_scale": system.get("data_scale"),
        # Recorded so a reader can see it was read and deliberately not applied;
        # see _temcompany_system for why.
        "data_factor_applied": False,
        "moments": per_moment,
        "protocol": dict(protocol),
        "gate_qc": dict(qc),
    }


def _temcompany_raw_lm_quality(row, spec):
    """Unflagged LM diagnostics, not extra observations for the data misfit.

    Keep all raw gates so a saved Qt input container and a direct project read
    can use the same user-selected reference gate for the empirical prior.
    """
    return {
        "times": np.asarray(spec.get("LM_GateCentreTime", []), dtype=float),
        "transmitter": _temcompany_transmitter(spec, "LM"),
        "response": _temcompany_json_array(row["LM_VoltageValues"] if "LM_VoltageValues" in row.keys() else None),
        "relative_std": _temcompany_json_array(row["LM_VoltageValues_STD"] if "LM_VoltageValues_STD" in row.keys() else None),
    }


#: How many surveys the two caches below keep, matching the project cache.
_TEMCOMPANY_CACHE_LIMIT = temcompany_project.SURVEY_CACHE_LIMIT

_TEMCOMPANY_DEFAULTS_CACHE: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()
_TEMCOMPANY_SELECTION_CACHE: "OrderedDict[Any, List[Any]]" = OrderedDict()
_STB_SURVEY_CACHE: "OrderedDict[Any, Dict[str, Any]]" = OrderedDict()
#: Parsed generic sounding tables and run containers (see
#: :func:`_sounding_table` and :func:`_container_soundings`).
_TABLE_CACHE: "OrderedDict[Any, Any]" = OrderedDict()
_TEMCOMPANY_CACHE_LOCK = threading.Lock()
#: Held while a raw stream is decoded, so the threads of a line read wait for
#: one decode instead of each running their own.
_STB_READ_LOCK = threading.Lock()


def clear_temcompany_caches() -> None:
    """Forget every parsed and gate-selected survey.

    For tests, and for a caller that rewrote a project between reads.
    """
    with _TEMCOMPANY_CACHE_LOCK:
        _TEMCOMPANY_DEFAULTS_CACHE.clear()
        _TEMCOMPANY_SELECTION_CACHE.clear()
        _STB_SURVEY_CACHE.clear()
        _TABLE_CACHE.clear()
    temcompany_project.clear_survey_cache()


def _stb_survey(folder: Path, settings: "temcompany_stb.ProcessingSettings") -> Dict[str, Any]:
    """An acquisition folder's station stacks, decoded once per raw stream.

    Every station of a line inversion reads the folder, and decoding,
    filtering and stacking the whole stream again for each would leave the line
    reading for longer than it inverts. Keyed on each stream file's size and
    modification time, so a stream rewritten between reads is decoded again.
    """
    streams = temcompany_stb.find_stb_files(folder)
    key = (str(Path(folder).resolve()),
           tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in streams),
           repr(settings))
    with _STB_READ_LOCK:
        with _TEMCOMPANY_CACHE_LOCK:
            survey = _STB_SURVEY_CACHE.get(key)
        if survey is None:
            survey = _remember(_STB_SURVEY_CACHE, key,
                               temcompany_stb.read_acquisition_folder(folder, settings))
    return survey


def _sounding_table(path: str) -> np.ndarray:
    """A generic sounding table, parsed once per file version.

    The table holds a whole survey side by side and a read returns one column
    of it, so every caller that walks the soundings - the studio registering
    the survey, a run storing its input, a line inversion reading its
    stations - would otherwise parse the whole file once per sounding. Keyed on
    the file's size and modification time, so a table rewritten between reads
    is parsed again.
    The cached array is read-only; callers get copies of its columns.
    """
    source = Path(path)
    try:
        stat = source.stat()
        key = (str(source.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        key = None   # let the reader report the missing file in its own words
    if key is not None:
        with _TEMCOMPANY_CACHE_LOCK:
            table = _TABLE_CACHE.get(key)
        if table is not None:
            return table
    table = np.atleast_2d(table_io.load_2d_array(path)).astype(float)
    table.setflags(write=False)
    if key is not None:
        _remember(_TABLE_CACHE, key, table)
    return table


def _remember(cache: "OrderedDict[Any, Any]", key: Any, value: Any) -> Any:
    """Store *value* under *key*, dropping the oldest entry past the limit."""
    with _TEMCOMPANY_CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _TEMCOMPANY_CACHE_LIMIT:
            cache.popitem(last=False)
    return value


def _temcompany_survey(path: Path) -> "tuple[Dict[Any, Dict[str, Any]], List[Any], Dict[str, Any]]":
    """Specs, station stacks and saved settings for a project, read once.

    Every station of a line inversion asks for the same three things, and the
    settings are the expensive one on a TEMImage 3 project: they are read out of
    the solver input the run stored, a JSON blob that can run to megabytes. They
    are therefore read once per survey rather than once per station.
    """
    specs, rows = temcompany_project.read_survey(path)
    key = temcompany_project.file_key(temcompany_project.project_file(path))
    defaults = _TEMCOMPANY_DEFAULTS_CACHE.get(key)
    if defaults is None:
        connection = temcompany_project.open_project(path)
        try:
            defaults = _temcompany_inversion_defaults(connection)
        finally:
            connection.close()
        _remember(_TEMCOMPANY_DEFAULTS_CACHE, key, defaults)
    return specs, rows, defaults


def _load_temcompany_database(path: Path, sounding: int, moment: str,
                              use_flags: bool = True,
                              max_relative_std: Optional[float] = None,
                              gate_rejection: str = "truncate",
                              reject_negative: bool = False) -> Dict[str, Any]:
    """Load one stacked sounding and project geometry from a project file."""
    gate_rejection = _check_gate_rejection(gate_rejection)
    specs, all_rows, saved_defaults = _temcompany_survey(path)
    value_key = f"{moment}_VoltageValues"
    # Which stations survive is a property of the survey and the settings, as
    # in the joint reader below, so it is worked out once and cached rather
    # than for every station asked for.
    selection_key = (
        "single", temcompany_project.file_key(temcompany_project.project_file(path)),
        str(moment), bool(use_flags), max_relative_std, gate_rejection,
        bool(reject_negative),
    )
    with _TEMCOMPANY_CACHE_LOCK:
        rows = _TEMCOMPANY_SELECTION_CACHE.get(selection_key)
    if rows is None:
        rows = []
        for candidate in all_rows:
            if candidate[value_key] in (None, "", "[]"):
                continue
            candidate_spec = specs.get(
                candidate["RxTxSpecsId"], next(iter(specs.values()), {}))
            try:
                _temcompany_valid_channels(
                    np.asarray(candidate_spec.get(f"{moment}_GateCentreTime", []), dtype=float),
                    _temcompany_json_array(candidate[value_key]),
                    _temcompany_json_array(candidate[f"{moment}_VoltageValues_STD"]),
                    _temcompany_json_array(candidate[f"{moment}_InUseFlags"]),
                    use_flags, max_relative_std, gate_rejection,
                    reject_negative,
                )
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            rows.append(candidate)
        _remember(_TEMCOMPANY_SELECTION_CACHE, selection_key, rows)
    if not rows:
        raise ValueError(f"No enabled {moment} station stacks were found in {path.name}.")
    s = max(0, min(int(sounding), len(rows) - 1))
    row = rows[s]
    spec = specs.get(row["RxTxSpecsId"], next(iter(specs.values()), {}))
    times = np.asarray(spec.get(f"{moment}_GateCentreTime", []), dtype=float)
    response = _temcompany_json_array(row[value_key])
    std = _temcompany_json_array(row[f"{moment}_VoltageValues_STD"])
    flags = _temcompany_json_array(row[f"{moment}_InUseFlags"])
    times, response, std = _temcompany_valid_channels(
        times, response, std, flags, use_flags, max_relative_std,
        gate_rejection, reject_negative)

    x = np.asarray([item["UtmX"] for item in rows], dtype=float)
    y = np.asarray([item["UtmY"] for item in rows], dtype=float)
    elevation = _temcompany_column(rows, "Elevation")
    heights = _temcompany_column(rows, "RxCoilHeight")
    zone = spec.get("UTMZone")
    zone_letter = str(spec.get("UTMZoneLetter", "") or "").strip()
    coordinate_system = (
        f"UTM zone {zone:g}{zone_letter}"
        if isinstance(zone, (int, float)) else
        f"UTM zone {zone}{zone_letter}" if zone not in (None, "") else "UTM"
    )
    protocol = _temcompany_protocol(path.parent)
    system = _temcompany_system(spec, row)
    result: Dict[str, Any] = {
        "times": times,
        "response": response,
        "n_soundings": len(rows),
        "sounding": s,
        "relative_std": std,
        "uniform_error": _temcompany_uniform_error(protocol),
        "raw_lm_quality": _temcompany_raw_lm_quality(row, spec),
        "positions": _temcompany_positions(x, y),
        "x": x,
        "y": y,
        # Kept alongside the UTM pair so a map view can place imagery
        # without a projection library (see visualization.basemap).
        "longitude": _temcompany_column(rows, "Longitude"),
        "latitude": _temcompany_column(rows, "Latitude"),
        "elevation": elevation,
        "heights": heights,
        "line_numbers": np.asarray([item["LineNumber"] for item in rows], dtype=int),
        "station_ids": np.asarray([str(item["StationId"]) for item in rows]),
        "transmitter": _temcompany_transmitter(spec, moment),
        "temcompany": True,
        "tem_moment": moment,
        "source_format": "TEMcompany project database",
        "coordinate_system": coordinate_system,
        "system": system,
        "rx_tx_distances": _temcompany_column(rows, "RxTxDistance"),
        "rx_heights": _temcompany_column(rows, "RxCoilHeight"),
        "tx_heights": _temcompany_column(rows, "TxCoilHeight"),
        "inversion_defaults": (saved_defaults
                               or suggest_layer_grid(times)),
        "protocol": protocol,
        "forward_metadata": _temcompany_forward_metadata(
            spec, system, (moment,), protocol,
            {"use_flags": bool(use_flags),
             "max_relative_std": max_relative_std,
             "gate_rejection": gate_rejection,
             "reject_negative": bool(reject_negative),
             "gates_kept": int(np.size(times))}),
    }
    return result


def _load_temcompany_joint_database(path: Path, sounding: int,
                                    use_flags: bool = True,
                                    max_relative_std: Optional[float] = None,
                                    gate_rejection: str = "truncate",
                                    reject_negative: bool = False,
                                    min_gates_per_moment: Optional[
                                        Mapping[str, int]] = None) -> Dict[str, Any]:
    """Load all usable LM/HM gates for one station, preserving common station order.

    ``min_gates_per_moment`` drops a moment that survived gate selection with
    too few gates to say anything, as ``{"LM": 1, "HM": 3}``. The argument for a
    floor is that a moment reduced to one or two gates still costs a forward
    call and still enters the misfit, while two points cannot separate the level
    of a decay from its slope; what it adds is a degree of freedom the fit can
    absorb rather than a constraint on the model. The argument against is that
    the deep moment is the only thing that sees deep, so a station stripped of
    its HM keeps its shallow model and loses its depth.

    Which argument wins depends on the survey, so this is off by default. A floor
    such as ``{"HM": 3}`` can leave a station with no data at all.
    """
    gate_rejection = _check_gate_rejection(gate_rejection)
    specs, all_rows, saved_defaults = _temcompany_survey(path)
    protocol = _temcompany_protocol(path.parent)
    uniform_error = _temcompany_uniform_error(protocol)

    # The gate selection below is a property of the survey and the settings, not
    # of the station being asked for, and a line inversion asks once per station
    # for the same answer. Keyed on the file and on every setting that can
    # change which gates survive.
    selection_key = (
        temcompany_project.file_key(temcompany_project.project_file(path)),
        bool(use_flags), max_relative_std, gate_rejection,
        bool(reject_negative),
        tuple(sorted((min_gates_per_moment or {}).items())),
    )
    entries = _TEMCOMPANY_SELECTION_CACHE.get(selection_key)
    if entries is None:
        entries = []
        for row in all_rows:
            spec = specs.get(row["RxTxSpecsId"], next(iter(specs.values()), {}))
            moments: Dict[str, Dict[str, np.ndarray]] = {}
            for selected in ("LM", "HM"):
                try:
                    times, response, std = _temcompany_valid_channels(
                        np.asarray(spec.get(f"{selected}_GateCentreTime", []), dtype=float),
                        _temcompany_json_array(row[f"{selected}_VoltageValues"]),
                        _temcompany_json_array(row[f"{selected}_VoltageValues_STD"]),
                        _temcompany_json_array(row[f"{selected}_InUseFlags"]),
                        use_flags, max_relative_std, gate_rejection,
                        reject_negative,
                    )
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
                if times.size < int((min_gates_per_moment or {}).get(selected, 0)):
                    continue
                moments[selected] = {
                    "times": times,
                    "response": response,
                    "transmitter": _temcompany_transmitter(spec, selected),
                    "relative_std": (
                        np.asarray(std, dtype=float)
                        if std is not None else np.array([], dtype=float)
                    ),
                    # The joint inversion reads its errors from the moment, not
                    # from the station, so the moment has to say what they mean.
                    "uniform_error": uniform_error,
                }
            if moments:
                entries.append((row, moments))
        _remember(_TEMCOMPANY_SELECTION_CACHE, selection_key, entries)
    if not entries:
        raise ValueError(f"No enabled LM/HM station stacks were found in {path.name}.")

    index = max(0, min(int(sounding), len(entries) - 1))
    row, moments = entries[index]
    spec = specs.get(row["RxTxSpecsId"], next(iter(specs.values()), {}))
    station_system = _temcompany_system(spec, row)
    preview_name = "HM" if "HM" in moments else "LM"
    preview = moments[preview_name]
    rows = [entry[0] for entry in entries]
    x = np.asarray([item["UtmX"] for item in rows], dtype=float)
    y = np.asarray([item["UtmY"] for item in rows], dtype=float)
    zone = spec.get("UTMZone")
    zone_letter = str(spec.get("UTMZoneLetter", "") or "").strip()
    coordinate_system = (
        f"UTM zone {zone:g}{zone_letter}"
        if isinstance(zone, (int, float)) else
        f"UTM zone {zone}{zone_letter}" if zone not in (None, "") else "UTM"
    )
    return {
        "times": preview["times"],
        "response": preview["response"],
        "relative_std": preview["relative_std"],
        "uniform_error": uniform_error,
        "moments": moments,
        "raw_lm_quality": _temcompany_raw_lm_quality(row, spec),
        "available_moments": tuple(moments),
        "n_soundings": len(entries),
        "sounding": index,
        "positions": _temcompany_positions(x, y),
        "x": x,
        "y": y,
        "longitude": _temcompany_column(rows, "Longitude"),
        "latitude": _temcompany_column(rows, "Latitude"),
        "elevation": _temcompany_column(rows, "Elevation"),
        "heights": _temcompany_column(rows, "RxCoilHeight"),
        "line_numbers": np.asarray([item["LineNumber"] for item in rows], dtype=int),
        "station_ids": np.asarray([str(item["StationId"]) for item in rows]),
        "average_data_ids": np.asarray(
            [item["AveragedDataId"] for item in rows], dtype=int),
        "temcompany": True,
        "tem_moment": "LM+HM",
        "source_format": "TEMcompany project database",
        "coordinate_system": coordinate_system,
        "system": station_system,
        "rx_tx_distances": _temcompany_column(rows, "RxTxDistance"),
        "rx_heights": _temcompany_column(rows, "RxCoilHeight"),
        "tx_heights": _temcompany_column(rows, "TxCoilHeight"),
        # The instrument's whole gate set, not this station's surviving
        # subset, because the default grid is a property of the survey.
        "inversion_defaults": (
            saved_defaults
            or suggest_layer_grid(np.concatenate([
                np.asarray(spec.get(f"{name}_GateCentreTime", []), dtype=float)
                for name in ("LM", "HM")
            ] + [preview["times"]]))),
        "protocol": protocol,
        "forward_metadata": _temcompany_forward_metadata(
            spec, station_system, tuple(moments), protocol,
            {"use_flags": bool(use_flags),
             "max_relative_std": max_relative_std,
             "gate_rejection": gate_rejection,
             "reject_negative": bool(reject_negative),
             "gates_kept": {name: int(np.size(block["times"]))
                            for name, block in moments.items()}}),
    }


def gate_report(
    path: str,
    sounding: int = 0,
    *,
    moment: str = "LM+HM",
    use_flags: bool = True,
    max_relative_std: Optional[float] = None,
    gate_rejection: str = "truncate",
    reject_negative: bool = False,
) -> Dict[str, Any]:
    """Every gate one station holds, and what the current selection does with it.

    :func:`load_sounding` returns the gates that survive, which is what an
    inversion needs and less than a reader needs. Working out why a station came
    back with four gates out of twenty-five otherwise means changing a setting
    and watching the count move. This returns the whole list instead, each gate
    carrying its verdict from :func:`_gate_disposition`, so the same question is
    answered by looking.

    ``sounding`` indexes the stations the loader would return under these same
    settings, so a station number here and one there mean the same station. A
    station the settings empty is absent from both.
    """
    try:
        source = temcompany_project.project_file(path)
    except ValueError as error:
        raise FileNotFoundError(str(error)) from error
    if not source.exists():
        raise FileNotFoundError(f"No TEMcompany project file at {source}.")
    selected_moment = _normalise_temcompany_moment(moment)
    wanted = ("LM", "HM") if selected_moment == "LM+HM" else (selected_moment,)
    gate_rejection = _check_gate_rejection(gate_rejection)

    specs, all_rows = temcompany_project.read_survey(source)
    kept_rows: List[Any] = []
    for row in all_rows:
        spec = specs.get(row["RxTxSpecsId"], next(iter(specs.values()), {}))
        if any(_gate_verdicts(row, spec, name, use_flags, max_relative_std,
                              gate_rejection, reject_negative)[0] is not None
               for name in wanted):
            kept_rows.append(row)
    if not kept_rows:
        raise ValueError(f"No enabled station stacks were found in {source.name}.")
    index = max(0, min(int(sounding), len(kept_rows) - 1))
    row = kept_rows[index]
    spec = specs.get(row["RxTxSpecsId"], next(iter(specs.values()), {}))

    moments: Dict[str, Dict[str, Any]] = {}
    for name in wanted:
        report, values = _gate_verdicts(
            row, spec, name, use_flags, max_relative_std, gate_rejection,
            reject_negative)
        if report is None:
            continue
        status, std = report
        moments[name] = {
            "times": np.asarray(spec.get(f"{name}_GateCentreTime", []),
                                dtype=float)[:status.size],
            "open": np.asarray(spec.get(f"{name}_GateOpenTime", []),
                               dtype=float)[:status.size],
            "close": np.asarray(spec.get(f"{name}_GateCloseTime", []),
                                dtype=float)[:status.size],
            "values": values,
            "relative_std": (std if std is not None
                             else np.full(status.size, np.nan)),
            "flags": _temcompany_json_array(row[f"{name}_InUseFlags"]),
            "status": status,
            "held": int(status.size),
            "kept": int(np.count_nonzero(status == "kept")),
        }
    return {
        "station": str(row["StationId"]),
        "line": int(row["LineNumber"]),
        "sounding": index,
        "n_soundings": len(kept_rows),
        "moments": moments,
        "settings": {
            "moment": selected_moment,
            "use_flags": bool(use_flags),
            "max_relative_std": max_relative_std,
            "gate_rejection": gate_rejection,
            "reject_negative": bool(reject_negative),
        },
    }


def _gate_verdicts(row, spec, moment, use_flags, max_relative_std,
                   gate_rejection, reject_negative):
    """Verdicts for one station and moment, or ``(None, None)`` if it holds none.

    A station that carries no record for a moment, or whose record does not
    decode, is not an error here: the survey mixes stations that stacked both
    moments with stations that stacked one.
    """
    column = f"{moment}_VoltageValues"
    if column not in row.keys() or row[column] in (None, "", "[]"):
        return None, None
    try:
        values = _temcompany_json_array(row[column])
        status, std, _ = _gate_disposition(
            np.asarray(spec.get(f"{moment}_GateCentreTime", []), dtype=float),
            values,
            _temcompany_json_array(row[f"{moment}_VoltageValues_STD"]),
            _temcompany_json_array(row[f"{moment}_InUseFlags"]),
            use_flags, max_relative_std, gate_rejection, reject_negative,
        )
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None, None
    if not np.any(status == "kept"):
        return None, None
    return (status, std), np.asarray(values, dtype=float)[:status.size]


def _reference_gate_signal(values, relative_std, times, index):
    """Signal, absolute noise and gate time at one index of a moment's table.

    The absolute noise is the stacked voltage times the relative scatter of the
    transients averaged into it, which is what the file records the second of.
    A value that is missing, a dummy or non-finite gives NaN for all three,
    because a substitute here would read as a measurement.
    """
    values = np.asarray(values, dtype=float).ravel()
    errors = np.asarray(relative_std, dtype=float).ravel()
    times = np.asarray(times, dtype=float).ravel()
    index = int(index)
    nan = float("nan")
    if not (0 <= index < values.size):
        return nan, nan, nan
    value = float(values[index])
    if not np.isfinite(value) or abs(value) >= 9_000.0:
        return nan, nan, nan
    error = float(errors[index]) if index < errors.size else nan
    if not np.isfinite(error) or error < 0.0 or error >= 9_000.0:
        error = nan
    at = float(times[index]) if index < times.size else nan
    return abs(value), abs(value) * error, at


def survey_summary(
    path: str, *, moment: str = "LM+HM", use_flags: bool = True,
    max_relative_std: Optional[float] = None, gate_rejection: str = "truncate",
    reject_negative: bool = False, reference_gate: int = 2,
) -> Dict[str, Any]:
    """One row per station: where it is, and how much of it survives the QC.

    A line inversion reads every station anyway, so the question "what will this
    quality-control setting actually cost me" has an answer that costs one pass
    over the file rather than a run. That is what this returns: per station, the
    gates the file holds, the gates the given settings keep, and the stack error
    of what is left, alongside the coordinates and per-station geometry.

    ``rows`` is a list of dicts, one per station, in file order. ``totals``
    carries the survey-wide counts so a caller can report the cost of a setting
    without summing the table itself.

    Each row also carries ``{moment}_signal`` and ``{moment}_noise``, the
    stacked voltage and the absolute noise in volts at one gate common to every
    station, along with the ``{moment}_reference_time`` that gate sits at. They
    answer a question the gate counts cannot: whether a station returns fewer
    gates because the ground is resistive, which makes the response genuinely
    smaller, or because something raised the noise floor. The stored relative
    error is the second divided by the first, so it moves either way and cannot
    tell them apart; the two recorded separately can.

    ``reference_gate`` is the index of that gate within the moment's own table,
    counted from the earliest. The default of 2 is an early gate, which is where
    the shallow ground shows, while being late enough to sit clear of the
    turn-off. The gate table is fixed per project, so one index is one physical
    time at every station, which is what makes the column comparable along a
    line. A station whose value there is a dummy records NaN rather than a
    substitute.
    """
    gate_rejection = _check_gate_rejection(gate_rejection)
    selected_moment = _normalise_temcompany_moment(moment)
    wanted = ("LM", "HM") if selected_moment == "LM+HM" else (selected_moment,)
    source = Path(path)
    try:
        database = temcompany_project.project_file(source)
    except ValueError as error:
        raise ValueError(f"{source} holds no project file to summarise.") from error
    if not database.is_file():
        raise ValueError(f"{source} holds no project file to summarise.")

    rows: List[Dict[str, Any]] = []
    held = kept = 0
    specs, all_rows = temcompany_project.read_survey(database)
    for row in all_rows:
        spec = specs.get(row["RxTxSpecsId"], next(iter(specs.values()), {}))
        entry: Dict[str, Any] = {
            "station": str(row["StationId"]),
            "line": int(row["LineNumber"]),
            "average_data_id": int(row["AveragedDataId"]),
            "x": _temcompany_row_value(row, "UtmX"),
            "y": _temcompany_row_value(row, "UtmY"),
            "longitude": _temcompany_row_value(row, "Longitude"),
            "latitude": _temcompany_row_value(row, "Latitude"),
            "elevation": _temcompany_row_value(row, "Elevation"),
            "rx_tx_distance": _temcompany_row_value(row, "RxTxDistance"),
            "rx_height": _temcompany_row_value(row, "RxCoilHeight"),
            "tx_height": _temcompany_row_value(row, "TxCoilHeight"),
        }
        total_kept = 0
        for name in wanted:
            stored = _temcompany_json_array(row[f"{name}_VoltageValues"])
            entry[f"{name}_gates_held"] = int(stored.size)
            held += int(stored.size)
            gate_times = np.asarray(
                spec.get(f"{name}_GateCentreTime", []), dtype=float)
            signal, noise, at = _reference_gate_signal(
                stored, _temcompany_json_array(row[f"{name}_VoltageValues_STD"]),
                gate_times, reference_gate)
            entry[f"{name}_signal"] = signal
            entry[f"{name}_noise"] = noise
            entry[f"{name}_reference_time"] = at
            try:
                times, _, std = _temcompany_valid_channels(
                    np.asarray(spec.get(f"{name}_GateCentreTime", []), dtype=float),
                    stored,
                    _temcompany_json_array(row[f"{name}_VoltageValues_STD"]),
                    _temcompany_json_array(row[f"{name}_InUseFlags"]),
                    use_flags, max_relative_std, gate_rejection,
                    reject_negative,
                )
            except (ValueError, TypeError, json.JSONDecodeError):
                entry[f"{name}_gates_kept"] = 0
                entry[f"{name}_median_std"] = float("nan")
                continue
            errors = np.asarray(std, dtype=float) if std is not None else np.array([])
            errors = errors[np.isfinite(errors)]
            entry[f"{name}_gates_kept"] = int(times.size)
            entry[f"{name}_median_std"] = (float(np.median(errors))
                                           if errors.size else float("nan"))
            total_kept += int(times.size)
            kept += int(times.size)
        entry["gates_kept"] = total_kept
        rows.append(entry)

    usable = sum(1 for item in rows if item["gates_kept"] > 0)
    return {
        "rows": rows,
        "moments": wanted,
        "totals": {
            "stations": len(rows),
            "stations_with_data": usable,
            "stations_emptied": len(rows) - usable,
            "gates_held": held,
            "gates_kept": kept,
        },
        "settings": {
            "moment": selected_moment, "use_flags": bool(use_flags),
            "max_relative_std": max_relative_std,
            "gate_rejection": gate_rejection,
            "reject_negative": bool(reject_negative),
        },
    }


def _temcompany_comment_values(comments: List[str], key: str) -> np.ndarray:
    wanted = key.lower()
    for line in comments:
        body = line.lstrip("/").strip()
        label, separator, values = body.partition(":")
        if separator and label.strip().lower() == wanted:
            return np.fromstring(values.replace(",", " "), sep=" ", dtype=float)
    return np.array([], dtype=float)


def _temcompany_comment_scalar(comments: List[str], key: str, default: float = 0.0) -> float:
    values = _temcompany_comment_values(comments, key)
    return float(values[0]) if values.size else float(default)


def _temcompany_baked_uniform_error(std: Optional[np.ndarray]) -> float:
    """How much uniform error a column of recorded errors already carries.

    The database tables say which product they hold, so a reader of those can
    assert the answer. A text export cannot: the same writer emits both the
    station-stacked errors, which carry the uniform term, and the raw ones,
    which do not. So the column is asked instead.

    A quadrature sum cannot fall below either of its parts, so a folded-in term
    leaves a hard floor at its own size with nothing beneath it, and a bare
    scatter is free to be arbitrarily small. Positive evidence is required, a
    value sitting on the floor as well as none below it, because the two ways of
    being wrong here are not equal: missing a term that is present inflates the
    errors by a few percent, while claiming one that is absent shrinks them and
    invites the inversion to fit noise. A short column of uniformly clean gates
    is therefore left unmarked.
    """
    if std is None:
        return 0.0
    values = np.asarray(std, dtype=float).ravel()
    values = values[np.isfinite(values) & (values > 0.0) & (values < 9_000.0)]
    if values.size < 8:
        return 0.0
    floor = TEMCOMPANY_UNIFORM_ERROR
    if values.min() < floor * (1.0 - 1e-6):
        return 0.0
    return floor if values.min() <= floor * (1.0 + 1e-3) else 0.0


def _temcompany_xyz_spec(comments: List[str],
                         protocol: Mapping[str, Any]) -> Dict[str, Any]:
    """The instrument description an XYZ export carries, in the spec namespace.

    A station export is not the thin thing it looks like. Its comment block
    states the turn-off waveform of both moments as (time, amplitude) nodes, the
    open, centre and close time of every gate, the receiver's first-order filter
    corners, and the loop and coil geometry. That is everything
    :func:`_temcompany_transmitter` and :func:`_temcompany_system` read out of a
    project's ``RxTxSpecs``, under different names, so translating the names is
    all that stands between an export and the same forward the project path
    gets.

    The export is modelled with these rather than as a bare step-off: the analog
    filter changes the low moment's early amplitude by roughly a fifth, and the
    gate window by a few percent more.

    Two fields are not in the export and come from the ``.sts`` protocol beside
    it: the half-period of the bipolar cycle, without which the repetition
    correction cannot run, and the gate window shape and taper. A project copied
    without its protocol therefore models no repetition and a centre-time gate,
    which is what an export alone can support; ``forward_metadata`` records
    which of the two happened.
    """
    spec: Dict[str, Any] = {}
    for moment in ("LM", "HM"):
        for key, label in (
            (f"{moment}_GateOpenTime", f"{moment}_GateOpenTime"),
            (f"{moment}_GateCentreTime", f"{moment}_GateCentreTime"),
            (f"{moment}_GateCloseTime", f"{moment}_GateCloseTime"),
            (f"{moment}WaveformTime", f"{moment}_WaveformTime"),
            (f"{moment}WaveformAmplitude", f"{moment}_WaveformAmplitude"),
        ):
            values = _temcompany_comment_values(comments, label)
            if values.size:
                spec[key] = values
        period = protocol.get(f"period_{moment.lower()}")
        if period:
            spec[f"{moment}WaveformPeriod"] = float(period)
        spec[f"{moment}_GateTimeShift"] = 0.0

    cutoffs = _temcompany_comment_values(comments, "Cutoff Frequencies")
    if cutoffs.size:
        spec["LPFilter_1order"] = cutoffs

    area = _temcompany_comment_scalar(comments, "LoopArea (m2)", 0.0)
    loop_x = _temcompany_comment_scalar(comments, "LoopX (m)", 0.0)
    loop_y = _temcompany_comment_scalar(comments, "LoopY (m)", 0.0)
    height = _temcompany_comment_scalar(comments, "LoopZ (m)", 0.0)
    rx_x = _temcompany_comment_scalar(comments, "RXcoil X-Position (m)", 0.0)
    if area <= 0.0:
        area = abs(loop_x * loop_y)
    spec["TxLoopArea"] = area
    spec["TxLoopXYlength"] = [loop_x, loop_y]
    spec["TxLoopXYZPos"] = [0.0, 0.0, height]
    spec["RxCoilXYZPos"] = [rx_x, 0.0, height]
    spec["NTurnsTxLoop"] = int(_temcompany_comment_scalar(comments, "LoopTurns", 1.0))
    for key, name in (("GateShape", "gate_window_shape"),
                      ("GateShapePar1", "gate_window_par")):
        value = protocol.get(name)
        if value is not None:
            spec[key] = value
    return spec


def _load_temcompany_xyz(path: Path, sounding: int, moment: str) -> Dict[str, Any]:
    """Load TEMcompany station-stacked or raw ``*.xyz`` text exports."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    comments = [line.strip() for line in lines if line.lstrip().startswith("/")]
    header: Optional[List[str]] = None
    for line in comments:
        fields = line.lstrip("/").split()
        lowered = {field.lower() for field in fields}
        if "project" in lowered and "date" in lowered and "line" in lowered:
            header = fields
    if not header:
        raise ValueError(f"Could not find the TEMcompany column header in {path.name}.")
    records = [
        line.split() for line in lines
        if line.strip() and not line.lstrip().startswith("/")
    ]
    records = [row for row in records if len(row) >= len(header)]
    if not records:
        raise ValueError(f"No TEMcompany data records were found in {path.name}.")
    columns = {name.lower(): index for index, name in enumerate(header)}
    raw_export = "channel" in columns
    joint = moment == "LM+HM"
    if joint and raw_export:
        raise ValueError(
            f"{path.name} is a raw XYZ export, which stores one moment per "
            "record, so LM and HM cannot be paired by station. Select HM or "
            "LM, or use a *_StationData.xyz export.")
    wanted = ("LM", "HM") if joint else (moment,)
    preview_moment = "HM" if joint else moment
    if raw_export:
        channel_index = columns["channel"]
        records = [row for row in records if row[channel_index].upper() == moment]
        gate_names = [name for name in header if name.lower().startswith("gate")]
        std_names: List[str] = []
        station_name = "station-id"
    else:
        gate_names = [name for name in header
                      if name.lower().startswith(preview_moment.lower() + "gate")]
        std_names = [name for name in header
                     if name.lower().startswith(preview_moment.lower() + "std")]
        station_name = "station"
    if not records or not gate_names:
        raise ValueError(f"No {preview_moment} gates were found in {path.name}.")
    gate_names.sort(key=lambda name: int("".join(filter(str.isdigit, name)) or 0))
    std_names.sort(key=lambda name: int("".join(filter(str.isdigit, name)) or 0))
    times = _temcompany_comment_values(comments, f"{preview_moment}_GateCentreTime")
    if not times.size:
        raise ValueError(
            f"{preview_moment} gate centre times are missing from {path.name}.")

    def numeric(name: str, row: List[str], default: float = np.nan) -> float:
        index = columns.get(name.lower())
        try:
            return float(row[index]) if index is not None else float(default)
        except (TypeError, ValueError):
            return float(default)

    lat = np.asarray([numeric("latitude", row) for row in records])
    lon = np.asarray([numeric("longitude", row) for row in records])
    elevation = np.asarray([numeric("elevation", row) for row in records])
    # Standalone XYZ exports carry geographic coordinates but no CRS transform.
    # Use a local tangent-plane approximation so plan/section distances remain
    # metric without introducing a pyproj dependency.
    lat0 = float(np.nanmean(lat))
    lon0 = float(np.nanmean(lon))
    earth_radius = 6_371_000.0
    x = np.deg2rad(lon - lon0) * earth_radius * math.cos(math.radians(lat0))
    y = np.deg2rad(lat - lat0) * earth_radius
    protocol = _temcompany_protocol(path.parent)
    spec = _temcompany_xyz_spec(comments, protocol)

    def gates_for(name: str, row: List[str]):
        """One moment's surviving gates for one record, or ``None``."""
        if raw_export:
            picked, errors = gate_names, std_names
        else:
            picked = sorted(
                (item for item in header
                 if item.lower().startswith(name.lower() + "gate")),
                key=lambda item: int("".join(filter(str.isdigit, item)) or 0))
            errors = sorted(
                (item for item in header
                 if item.lower().startswith(name.lower() + "std")),
                key=lambda item: int("".join(filter(str.isdigit, item)) or 0))
        centres = _temcompany_comment_values(comments, f"{name}_GateCentreTime")
        if not picked or not centres.size:
            return None
        values = np.asarray([numeric(item, row) for item in picked], dtype=float)
        errs = (np.asarray([numeric(item, row) for item in errors], dtype=float)
                if errors else None)
        try:
            return _temcompany_valid_channels(centres, values, errs)
        except (ValueError, TypeError):
            return None

    # Which records carry something usable, so a station the export left empty
    # is absent from the count and from the picker rather than selectable and
    # broken. This mirrors what the project reader does.
    usable = [index for index, item in enumerate(records)
              if any(gates_for(name, item) is not None for name in wanted)]
    if not usable:
        raise ValueError(
            f"No usable {' or '.join(wanted)} gates were found in {path.name}.")
    s = max(0, min(int(sounding), len(usable) - 1))
    row = records[usable[s]]
    records = [records[index] for index in usable]
    x, y, lat, lon, elevation = (value[usable] for value in
                                 (x, y, lat, lon, elevation))

    moments: Dict[str, Dict[str, Any]] = {}
    for name in wanted:
        found = gates_for(name, row)
        if found is None:
            continue
        moment_times, moment_response, moment_std = found
        moments[name] = {
            "times": moment_times,
            "response": moment_response,
            "transmitter": _temcompany_transmitter(spec, name),
            "relative_std": (np.asarray(moment_std, dtype=float)
                             if moment_std is not None
                             else np.array([], dtype=float)),
            "uniform_error": _temcompany_baked_uniform_error(moment_std),
        }
    preview = moments.get(preview_moment) or next(iter(moments.values()))

    height = _temcompany_comment_scalar(comments, "LoopZ (m)", 0.0)
    system = _temcompany_system(spec, None)
    station_index = columns.get(station_name)
    result: Dict[str, Any] = {
        "times": preview["times"],
        "response": preview["response"],
        "n_soundings": len(records),
        "sounding": s,
        "relative_std": preview["relative_std"],
        "uniform_error": preview["uniform_error"],
        "transmitter": preview["transmitter"],
        "positions": _temcompany_positions(x, y),
        "x": x,
        "y": y,
        "longitude": lon,
        "latitude": lat,
        "elevation": elevation,
        "heights": np.full(len(records), height, dtype=float),
        "line_numbers": np.asarray(
            [int(numeric("line", item, 0)) for item in records], dtype=int),
        "station_ids": np.asarray([
            item[station_index] if station_index is not None else str(index + 1)
            for index, item in enumerate(records)
        ]),
        "temcompany": True,
        "tem_moment": moment,
        "source_format": "TEMcompany raw XYZ" if raw_export else "TEMcompany station XYZ",
        "coordinate_system": "local metric (from latitude/longitude)",
        "system": system,
        "protocol": protocol,
        # A text export carries no inversion settings, so the grid is always the
        # one the gate range suggests.
        "inversion_defaults": suggest_layer_grid(preview["times"]),
        "forward_metadata": _temcompany_forward_metadata(
            spec, system, tuple(moments), protocol,
            {"use_flags": False, "max_relative_std": None,
             "gate_rejection": "truncate", "reject_negative": False,
             "gates_kept": {name: int(np.size(block["times"]))
                            for name, block in moments.items()}}),
    }
    if joint:
        result["moments"] = moments
        result["available_moments"] = tuple(moments)
        if "LM" in moments:
            result["raw_lm_quality"] = {
                "times": np.asarray(spec.get("LM_GateCentreTime", []), dtype=float),
                "transmitter": moments["LM"]["transmitter"],
                "response": np.asarray([
                    numeric(item, row) for item in sorted(
                        (name for name in header
                         if name.lower().startswith("lmgate")),
                        key=lambda name: int(
                            "".join(filter(str.isdigit, name)) or 0))],
                    dtype=float),
                "relative_std": np.asarray([
                    numeric(item, row) for item in sorted(
                        (name for name in header
                         if name.lower().startswith("lmstd")),
                        key=lambda name: int(
                            "".join(filter(str.isdigit, name)) or 0))],
                    dtype=float),
            }
    return result


def _load_temcompany_stb(folder: Path, sounding: int, moment: str,
                         max_relative_std: Optional[float],
                         gate_rejection: str, reject_negative: bool,
                         min_gates_per_moment: Optional[Mapping[str, int]],
                         ) -> Dict[str, Any]:
    """Read an acquisition folder that has never been imported.

    The raw stream is decoded, filtered and stacked by
    :mod:`PyHydroGeophysX.data_processing.temcompany_stb`, then presented in the
    shape a project read returns, so everything downstream is unchanged.

    It differs from a project read in two ways. Station boundaries are placed by
    distance travelled and can differ by a record from those an import writes,
    which moves a station's position by a fraction of the spacing. And there
    are no in-use flags to honour, because those are written during import, so
    ``use_flags`` has nothing to act on and gate selection falls to the
    arguments given here.
    """
    settings = temcompany_stb.ProcessingSettings()
    survey = _stb_survey(folder, settings)
    spec = temcompany_stb.legacy_spec(survey["protocol"])
    uniform_error = _temcompany_uniform_error(survey["protocol"])
    selected = _normalise_temcompany_moment(moment)

    paired: "OrderedDict[Tuple[Any, int], Dict[str, Any]]" = OrderedDict()
    for station in survey["stations"]:
        key = (station["line_number"], station["station_number"])
        paired.setdefault(key, {})[station["moment_name"]] = station

    wanted = ("LM", "HM") if selected == "LM+HM" else (selected,)
    entries: List[Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]] = []
    for key, group in paired.items():
        moments: Dict[str, Dict[str, np.ndarray]] = {}
        for name in wanted:
            station = group.get(name)
            if station is None:
                continue
            # A station gate is in use when nothing condemned it.
            flags = np.asarray(station["filtered"], dtype=int) == 0
            try:
                times, response, std = _temcompany_valid_channels(
                    np.asarray(station["times"], dtype=float),
                    np.asarray(station["dbdt"], dtype=float),
                    np.asarray(station["relative_std"], dtype=float),
                    flags.astype(int), True, max_relative_std,
                    gate_rejection, reject_negative)
            except (ValueError, TypeError):
                continue
            if times.size < int((min_gates_per_moment or {}).get(name, 0)):
                continue
            moments[name] = {
                "times": times,
                "response": response,
                "transmitter": _temcompany_transmitter(spec, name),
                "relative_std": np.asarray(std, dtype=float)
                if std is not None else np.array([], dtype=float),
                "uniform_error": uniform_error,
            }
        if moments:
            reference = group.get("HM") or group.get("LM")
            entries.append(({
                "UtmX": reference["x"], "UtmY": reference["y"],
                "Longitude": reference["longitude"],
                "Latitude": reference["latitude"],
                "Elevation": reference["elevation"],
                "RxTxDistance": reference["rx_tx_distance"],
                "RxCoilHeight": None, "TxCoilHeight": None,
                "LineNumber": reference["line_number"],
                "StationId": f"{key[0]}-{key[1]}",
                "AveragedDataId": len(entries),
            }, moments))

    if not entries:
        raise ValueError(
            f"No station stacks survived reading {folder}. The folder has a raw "
            "stream but every station was filtered out; relax max_relative_std "
            "or check the acquisition protocol.")

    index = max(0, min(int(sounding), len(entries) - 1))
    row, moments = entries[index]
    rows = [entry[0] for entry in entries]
    station_system = _temcompany_system(spec, row)
    preview = moments["HM" if "HM" in moments else next(iter(moments))]
    x = np.asarray([item["UtmX"] for item in rows], dtype=float)
    y = np.asarray([item["UtmY"] for item in rows], dtype=float)
    return {
        "times": preview["times"],
        "response": preview["response"],
        "relative_std": preview["relative_std"],
        "uniform_error": uniform_error,
        "moments": moments,
        "available_moments": tuple(moments),
        "n_soundings": len(entries),
        "sounding": index,
        "positions": _temcompany_positions(x, y),
        "x": x,
        "y": y,
        "longitude": _temcompany_column(rows, "Longitude"),
        "latitude": _temcompany_column(rows, "Latitude"),
        "elevation": _temcompany_column(rows, "Elevation"),
        "heights": _temcompany_column(rows, "RxCoilHeight"),
        "line_numbers": np.asarray([item["LineNumber"] for item in rows], dtype=int),
        "station_ids": np.asarray([str(item["StationId"]) for item in rows]),
        "average_data_ids": np.asarray(
            [item["AveragedDataId"] for item in rows], dtype=int),
        "temcompany": True,
        "tem_moment": selected,
        "source_format": "TEM2Go acquisition folder (.stb)",
        "coordinate_system": "local metric (tangent plane)",
        "system": station_system,
        "rx_tx_distances": _temcompany_column(rows, "RxTxDistance"),
        "rx_heights": _temcompany_column(rows, "RxCoilHeight"),
        "tx_heights": _temcompany_column(rows, "TxCoilHeight"),
        "inversion_defaults": suggest_layer_grid(np.concatenate([
            np.asarray(spec.get(f"{name}_GateCentreTime", []), dtype=float)
            for name in ("LM", "HM")] + [preview["times"]])),
        "protocol": survey["protocol"],
        "stb_survey": {
            "n_records": survey["n_records"],
            "n_records_on_a_line": survey["n_records_on_a_line"],
            "n_stations": survey["n_stations"],
            "lines": [item["line_number"] for item in survey["lines"]],
            "files": survey["files"],
        },
        "forward_metadata": _temcompany_forward_metadata(
            spec, station_system, tuple(moments), survey["protocol"],
            {"use_flags": True, "max_relative_std": max_relative_std,
             "gate_rejection": gate_rejection,
             "reject_negative": bool(reject_negative),
             "gates_kept": {name: int(np.size(block["times"]))
                            for name, block in moments.items()}}),
    }


def load_temcompany_sounding(
    path: str, sounding: int = 0, moment: str = "HM", *, use_flags: bool = True,
    max_relative_std: Optional[float] = None, gate_rejection: str = "truncate",
    reject_negative: bool = False,
    min_gates_per_moment: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Load a TEMcompany/TEM2Go sounding from a project folder or XYZ export.

    The defaults reproduce the gate selection the project itself records: the
    gates the stored inversion used (``InversionModel.Datasets``) are exactly
    the gates whose ``InUseFlags`` are set and whose value is finite and not a
    dummy. There is no further sign test, since stored selections keep
    non-positive gates. There is no further error cut either, and none is
    needed, because the stored flags already reflect one. The selection is not
    contiguous, so truncation does not describe it: most high-moment selections
    are not a single run of gates.

    So ``max_relative_std=None`` and ``reject_negative=False`` are the defaults.
    Both arguments remain, because a survey whose flags were written by an older
    acquisition release, or one being deliberately treated more strictly, still
    needs them. Note that the sign test only runs when
    ``max_relative_std`` is set: it condemns a gate alongside a noisy one rather
    than on its own.

    ``use_flags=False`` ignores the project's in-use flags and returns every gate
    with a finite, non-dummy value. Only a project database records those flags,
    so it makes no difference to an XYZ export.

    ``min_gates_per_moment`` applies only to a joint ``LM+HM`` read of a project
    database, which is the only path where dropping one moment still leaves a
    sounding; see :func:`_load_temcompany_joint_database`.
    """
    selected = _normalise_temcompany_moment(moment)
    source = Path(path)
    project = None
    if source.is_dir():
        try:
            project = temcompany_project.project_file(source)
        except ValueError:
            project = None
    elif (source.is_file()
          and source.suffix.lower() in temcompany_project.PROJECT_SUFFIXES):
        # A project file named directly. A folder holding a reprocessing beside
        # the original, ``project2.tiw`` next to ``project.tiw``, can only be
        # reached this way, since the folder lookup takes the standard name.
        project = source
    if project is not None:
        if selected == "LM+HM":
            return _load_temcompany_joint_database(
                project, sounding, use_flags, max_relative_std,
                gate_rejection, reject_negative, min_gates_per_moment)
        return _load_temcompany_database(
            project, sounding, selected, use_flags, max_relative_std,
            gate_rejection, reject_negative)
    if source.is_dir() and temcompany_stb.is_stb_folder(source):
        # No project and no export, but the instrument's own raw stream is
        # here, so read that instead of refusing the folder.
        return _load_temcompany_stb(
            source, sounding, selected, max_relative_std, gate_rejection,
            reject_negative, min_gates_per_moment)
    if source.is_dir():
        # No project in the folder, so fall back to whatever the acquisition
        # left behind. A station export carries both moments and the whole
        # instrument description, so it inverts like a project does; a raw
        # export carries one moment per record and does not.
        xyz = sorted(source.glob("*_StationData.xyz"))
        if not xyz:
            xyz = sorted(source.glob("*_RawData.xyz"))
        if not xyz:
            raise ValueError(
                f"{source} holds nothing this reader can open. A TEMcompany "
                "project has a project.tiw or a project.db; an unimported "
                "acquisition folder has to be exported from TEMImage first, as "
                "a *_StationData.xyz.")
        if len(xyz) != 1:
            raise ValueError(
                f"{source} holds {len(xyz)} XYZ exports "
                f"({', '.join(item.name for item in xyz)}); name the one to "
                "read rather than the folder.")
        source = xyz[0]
    if not source.exists():
        raise ValueError(f"File not found: {source}")
    return _load_temcompany_xyz(source, sounding, selected)


def load_sounding(
    path: str, method: str, sounding: int = 0, *, moment: str = "HM",
    use_flags: bool = True, max_relative_std: Optional[float] = None,
    gate_rejection: str = "truncate", reject_negative: bool = False,
    min_gates_per_moment: Optional[Mapping[str, int]] = None,
    ttem_loop_area: Optional[float] = None, ttem_gex_path: Optional[str] = None,
    ttem_tfi_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Load one sounding from a sounding file.

    The first column is the abscissa (FDEM: frequency Hz; TDEM: time s). The
    remaining columns hold the response(s) — a single sounding, or several stacked
    side by side so one file can carry a whole survey line (common for airborne EM
    exports). ``sounding`` picks which one (0-based):

    - **TDEM**: each extra column is one sounding's response → column ``1 + sounding``.
    - **FDEM**: response columns come in ``(real, imag)`` pairs → one sounding is the
      pair starting at ``1 + 2*sounding``; a lone trailing real column gives imag = 0.

    The returned dict also reports ``n_soundings`` so the caller can offer a picker.
    ``use_flags`` applies only to TEMcompany project databases; see
    :func:`load_temcompany_sounding`.
    """
    if run_inputs.is_container(path):
        return load_sounding_container(path, method, sounding=sounding)
    if is_ttem_source(path):
        if method != "TDEM":
            raise ValueError("TEMcompany tTEM raw data are time-domain EM data; select TDEM.")
        return load_ttem_sounding(path, sounding=sounding, moment=moment,
                                  max_relative_std=max_relative_std,
                                  loop_area=ttem_loop_area,
                                  gex_path=ttem_gex_path,
                                  tfi_path=ttem_tfi_path)
    if is_temcompany_source(path):
        if method != "TDEM":
            raise ValueError("TEMcompany/TEM2Go exports are time-domain EM data; select TDEM.")
        return load_temcompany_sounding(path, sounding=sounding, moment=moment,
                                        use_flags=use_flags,
                                        max_relative_std=max_relative_std,
                                        gate_rejection=gate_rejection,
                                        reject_negative=reject_negative,
                                        min_gates_per_moment=min_gates_per_moment)
    source = Path(path)
    if source.is_dir() and any(source.glob("*.sts")):
        # An acquisition folder carrying a protocol. A raw stream is read
        # directly; without one there is nothing here this reader can use, and
        # saying so beats the generic table reader's complaint about an
        # unsupported extension, which names none of this.
        if temcompany_stb.is_stb_folder(source):
            if method != "TDEM":
                raise ValueError(
                    "TEM2Go acquisition folders are time-domain EM data; "
                    "select TDEM.")
            return load_temcompany_sounding(
                source, sounding=sounding, moment=moment, use_flags=use_flags,
                max_relative_std=max_relative_std,
                gate_rejection=gate_rejection,
                reject_negative=reject_negative,
                min_gates_per_moment=min_gates_per_moment)
        raise ValueError(
            f"{source} looks like a TEM2Go acquisition folder, but it carries "
            "no .stb raw stream, no project.tiw, no project.db and no "
            "*_StationData.xyz, so there is nothing to read. Copy the Data "
            "folder across as well, or export the station stacks as XYZ.")
    table = _sounding_table(path)
    if table.shape[1] < 2:
        raise ValueError(f"Expected >= 2 columns, got shape {table.shape}.")
    # Copies: the parsed table is shared by every read of this file.
    x = table[:, 0].copy()
    if not (np.all(np.isfinite(x)) and np.all(x > 0)):
        # A table of another kind read by position: a GEM-2 survey's line
        # column came in as 24 212 frequencies of 0 Hz, and "loaded".
        what = "frequencies (Hz)" if method == "FDEM" else "gate times (s)"
        raise ValueError(
            f"{Path(path).name}: the first column should hold the {what}, all above 0, "
            f"but it runs {np.nanmin(x):g} to {np.nanmax(x):g}. This reader takes a "
            f"table of {what.split(' ')[0]} and one column per sounding; this file "
            "looks like another kind of table.")
    n_resp = table.shape[1] - 1
    if method == "FDEM":
        n_soundings = max(1, (n_resp + 1) // 2)
        s = max(0, min(int(sounding), n_soundings - 1))
        ri = 1 + 2 * s
        real = table[:, ri].copy()
        imag = table[:, ri + 1].copy() if ri + 1 < table.shape[1] else np.zeros_like(x)
        return {"frequencies": x, "real": real, "imag": imag,
                "n_soundings": n_soundings, "sounding": s}
    n_soundings = n_resp
    s = max(0, min(int(sounding), n_soundings - 1))
    return {"times": x, "response": table[:, 1 + s].copy(),
            "n_soundings": n_soundings, "sounding": s}


def sounding_options(geom: Mapping[str, Any]) -> Dict[str, Any]:
    """The :func:`load_sounding` keywords a geometry dictionary carries.

    The studio keeps the reader's settings - which gates to keep, and the tTEM
    loop area and calibration files - in the same dictionary as the forward
    geometry, under these names, so every run that reads soundings from a
    geometry passes them on through here.
    """
    return {
        "use_flags": bool(geom.get("use_project_flags", True)),
        "max_relative_std": geom.get("tail_max_relative_std"),
        "gate_rejection": str(geom.get("gate_rejection", "truncate")),
        "reject_negative": bool(geom.get("reject_negative", False)),
        "min_gates_per_moment": geom.get("min_gates_per_moment"),
        "ttem_loop_area": geom.get("loop_area"),
        "ttem_gex_path": geom.get("ttem_gex_path"),
        "ttem_tfi_path": geom.get("ttem_tfi_path"),
    }


def read_survey(path: str, method: str, *, progress=None,
                cancelled=None, **options: Any) -> List[Dict[str, Any]]:
    """Every sounding in ``path``, read once, as :func:`load_sounding` returns them.

    ``options`` are :func:`load_sounding`'s keywords. ``progress`` is given a
    line every hundred soundings; ``cancelled``, when it answers true, stops the
    read early with :class:`InterruptedError`, so a caller that has moved on to
    another file need not wait for this one.

    A project sounding carries the survey's per-station columns (positions,
    coordinates, line numbers, heights) as well as its own gates, so a list of
    them grows with the square of the station count. Those columns are the same
    in every sounding, so each one here is the first sounding's array rather
    than a copy of it.
    """
    head = load_sounding(path, method, sounding=0, **options)
    total = max(1, int(head.get("n_soundings", 1)))
    shared = {key: value for key, value in head.items()
              if isinstance(value, np.ndarray) and value.ndim == 1
              and value.size == total and total > 1}
    soundings: List[Dict[str, Any]] = [head]
    for index in range(1, total):
        if cancelled is not None and cancelled():
            raise InterruptedError("The survey read was superseded.")
        sounding = load_sounding(path, method, sounding=index, **options)
        for key, column in shared.items():
            value = sounding.get(key)
            if (isinstance(value, np.ndarray) and value.shape == column.shape
                    and value.dtype == column.dtype
                    and np.array_equal(value, column,
                                       equal_nan=column.dtype.kind == "f")):
                sounding[key] = column
        soundings.append(sounding)
        if progress is not None and index % 100 == 0:
            progress(f"  read {index + 1}/{total} soundings")
    return soundings


def save_sounding_container(
    destination: str | Path, path: str, method: str, *, moment: str = "HM",
    use_flags: bool = True, max_relative_std: Optional[float] = None,
    gate_rejection: str = "truncate", reject_negative: bool = False,
    min_gates_per_moment: Optional[Mapping[str, int]] = None,
    ttem_loop_area: Optional[float] = None, ttem_gex_path: Optional[str] = None,
    ttem_tfi_path: Optional[str] = None, progress=None,
    soundings: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Materialize every sounding in ``path`` into one compressed container.

    Copying the acquisition folder into a recorded run would store hundreds of
    megabytes per inversion for a TEMcompany project. The soundings are far
    smaller, and they are the only part the inversion reads, so this parses the
    survey once and stores the result.

    The load settings are baked in, because they decide what the arrays contain:
    a container written for ``LM+HM`` holds joint moments, and re-reading it
    under another moment would silently return the wrong gates. They travel in
    the manifest so a reader can report what it was given.

    ``soundings`` are the survey already read under exactly these settings
    (:func:`read_survey`); the file is then not read again.
    """
    settings = dict(
        moment=moment, use_flags=use_flags, max_relative_std=max_relative_std,
        gate_rejection=gate_rejection, reject_negative=reject_negative,
        min_gates_per_moment=(dict(min_gates_per_moment)
                              if min_gates_per_moment else None),
        ttem_loop_area=ttem_loop_area, ttem_gex_path=ttem_gex_path,
        ttem_tfi_path=ttem_tfi_path,
    )
    if not soundings:
        soundings = read_survey(path, method, progress=progress, **settings)
    head = soundings[0]
    total = len(soundings)
    return run_inputs.save_sequence_container(
        destination,
        soundings,
        kind=SOUNDING_CONTAINER_KIND,
        meta={
            "method": str(method).upper(),
            "n_soundings": total,
            "source_name": Path(path).name,
            "source_format": str(head.get("source_format", "")),
            **{key: value for key, value in settings.items() if value is not None},
        },
    )


def load_sounding_container(
    path: str | Path, method: str, sounding: int = 0
) -> Dict[str, Any]:
    """Return one sounding from a container written by :func:`save_sounding_container`.

    The moment and flag settings are not arguments here: they were applied when
    the container was written, and the stored arrays are what they produced.

    The container is read whole once per file version and the soundings served
    from memory, because a line inversion asks for every one of them in turn.
    """
    soundings, meta = _container_soundings(path)
    stored_method = str(meta.get("method", "")).upper()
    if stored_method and str(method).upper() != stored_method:
        raise ValueError(
            f"{Path(path).name} holds {stored_method} soundings; {str(method).upper()} "
            "was requested. Re-import the survey to invert it as the other method."
        )
    if not soundings:
        raise ValueError(f"{Path(path).name} holds no soundings.")
    position = max(0, min(int(sounding), len(soundings) - 1))
    return _fresh(soundings[position])


def _fresh(value: Any) -> Any:
    """A copy of a cached sounding that its caller may change freely."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: _fresh(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_fresh(item) for item in value]
    return value


def _container_soundings(path: str | Path) -> "tuple[List[Dict[str, Any]], Dict[str, Any]]":
    """A run container's soundings and settings, read once per file version."""
    source = Path(path)
    stat = source.stat()
    key = ("container", str(source.resolve()), stat.st_size, stat.st_mtime_ns)
    with _TEMCOMPANY_CACHE_LOCK:
        cached = _TABLE_CACHE.get(key)
    if cached is None:
        cached = _remember(_TABLE_CACHE, key, run_inputs.load_sequence(
            source, kind=SOUNDING_CONTAINER_KIND))
    return cached


def load_line_geometry(path: str) -> Dict[str, Any]:
    """Load per-sounding line geometry: along-line ``positions`` (m), optional
    sensor ``heights`` (m), and optional map coordinates ``x``/``y`` (e.g.
    easting/northing) for plan-view depth slices. Recognizes header names
    (distance/position for the position; alt/height for the height;
    easting/northing for the map coordinates, which also derive the distance when
    no distance column is present). A header-less file is read by column order
    (1 column = position; 2+ = position, height). ``positions`` is shifted to
    start at 0.
    """
    positions = heights = xs = ys = None
    try:
        import pandas as pd
        df = pd.read_csv(path)
        if df.shape[1] >= 1 and any(not str(c).replace(".", "").lstrip("-").isdigit()
                                    for c in df.columns):
            cols = {str(c).lower().strip(): c for c in df.columns}

            def pick(names):
                for nm in names:
                    if nm in cols:
                        return np.asarray(df[cols[nm]], dtype=float).ravel()
                return None

            positions = pick(["dist_m", "distance", "position", "dist", "offset"])
            heights = pick(["sensor_alt_m", "alt", "altitude", "height", "sensor_height", "clearance"])
            xs = pick(["e_utm13n", "easting_m", "easting", "east", "e", "x_utm", "x_m", "x"])
            ys = pick(["n_utm13n", "northing_m", "northing", "north", "n", "y_utm", "y_m", "y"])
            if positions is None and xs is not None and ys is not None:
                positions = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
            elif positions is None and xs is not None:
                positions = xs
    except Exception:  # noqa: BLE001 - fall back to a plain numeric table
        positions = None
    if positions is None:
        arr = np.atleast_2d(table_io.load_2d_array(path)).astype(float)
        positions = arr[:, 0]
        heights = arr[:, 1] if arr.shape[1] >= 2 else None
    positions = np.asarray(positions, dtype=float).ravel()
    positions = positions - float(np.nanmin(positions))
    if heights is not None:
        heights = np.asarray(heights, dtype=float).ravel()
    has_xy = xs is not None and ys is not None
    return {"positions": positions, "heights": heights,
            "x": np.asarray(xs, dtype=float).ravel() if xs is not None else None,
            "y": np.asarray(ys, dtype=float).ravel() if ys is not None else None,
            "n": int(positions.size), "has_heights": heights is not None, "has_xy": has_xy}


def example_catalog() -> Dict[str, Dict[str, Any]]:
    """Return the desktop EM examples and their documented settings.

    The example soundings ship with the source repository (``examples/data/EM``),
    not with the pip package. They are looked for in the checkout this package
    runs from, then in the clone that ``PHGX_EXAMPLES_DIR`` names (the clone or
    its ``examples`` folder), then under the working folder and its parents.
    When none has them the paths still point at the checkout layout, so a
    caller can report the file as missing.
    """
    import os

    package_root = Path(__file__).resolve().parents[1]
    checkout_root = package_root.parent / "examples" / "data" / "EM"
    bases = [package_root.parent]
    configured = os.environ.get("PHGX_EXAMPLES_DIR", "").strip()
    if configured:
        bases.append(Path(configured).expanduser())
    try:
        cwd = Path.cwd().resolve()
        bases.extend([cwd, *cwd.parents])
    except OSError:
        pass
    candidates = [
        (base if base.name.lower() == "examples" else base / "examples") / "data" / "EM"
        for base in bases
    ]
    root = next((folder for folder in candidates if folder.is_dir()), checkout_root)
    east_river = root / "EastRiver_VTEM"
    return {
        "east_river_vtem": {
            "label": "East River VTEM (recommended)",
            "method": "TDEM",
            "path": east_river / "eastriver_vtem_line22030.csv",
            "geometry_path": east_river / "eastriver_vtem_line22030_geometry.csv",
            # Airborne, so the generic preset: the ground preset's 1e4 ohm-m
            # ceiling and depth-of-investigation threshold are tuned for a
            # walking survey and pin the deep layers here.
            "preset": "generic",
            "params": {
                "source_radius": 13.0, "height": 82.0, "orientation": "z",
                "waveform": "step_off", "n_layers": 13, "min_thickness": 8.0,
                "max_thickness": 55.0, "smoothness": 0.5, "rel_error": 0.08,
                "max_iterations": 10, "ref_resistivity": 320.0,
                "auto_scale": False, "max_soundings": 22,
            },
            "note": "Configured VTEM line with companion geometry and reference calibration.",
        },
        "skytem_bhmar": {
            "label": "SkyTEM BHMAR (quick preview)",
            "method": "TDEM",
            "path": root / "skytem_bhmar_tdem.csv",
            "geometry_path": root / "skytem_bhmar_geometry.csv",
            "preset": "generic",
            # 20 %: the amplitude is only estimated from the decay shape, and at
            # the default 5 % the fit stops near chi-squared 30.
            "params": {"auto_scale": True, "ref_resistivity": 0.0, "max_soundings": 5,
                       "rel_error": 0.2},
            "note": ("Relative airborne TDEM preview; system calibration is not "
                     "supplied, so the data carry a 20 % error."),
        },
        "synthetic_fdem": {
            "label": "Synthetic FDEM (1D)",
            "method": "FDEM",
            "path": root / "synthetic_fdem.csv",
            "params": {
                "source_radius": 10.0, "tx_rx_sep": 10.0, "height": 30.0,
                "orientation": "z", "component": "secondary", "waveform": "dipole",
                "auto_scale": False, "ref_resistivity": 0.0,
            },
            "note": "Deterministic 3% noisy response of 50/200/20 ohm-m layers (10/20 m).",
        },
        "synthetic_tem_lci": {
            "label": "Synthetic LM+HM line (LCI)",
            "method": "TDEM",
            "path": root / "synthetic_tem_lci",
            # Clean data with one uniform 3 % error: the ground preset's robust
            # errors, background prior and 1e4 ohm-m ceiling answer problems it
            # does not have, and recover the truth less well (log10 RMSE 0.17
            # against 0.12, see the example's README).
            "preset": "generic",
            "params": {
                "tem_moment": "LM+HM", "data_scale": 1.0,
                "auto_scale": False, "ref_resistivity": 0.0,
                "max_iterations": 6, "max_soundings": 9,
                "lateral_smoothness": 1.3, "lci_passes": 1,
            },
            "note": (
                "Nine-station synthetic LM+HM line with 3% deterministic noise "
                "and a known smooth lateral resistivity trend."
            ),
        },
    }


def save_line_csv(result: Dict[str, Any], out_dir: Path) -> List[str]:
    """Write the section as two flat tables; return the paths written.

    ``model_cells.csv`` is one row per layer per sounding, which is the form a
    GIS or a gridding package wants: every row carries its own map coordinate
    and its own elevation, so the section can be reconstructed without knowing
    anything about the layer grid. ``soundings.csv`` is the per-station summary
    that would otherwise have to be recovered by grouping the first table.

    Depths are below each station's own ground level, and ``z`` is the elevation
    of the cell centre where the survey carries ground elevations. A cell below
    the depth of investigation is written out with its resistivity and flagged
    rather than dropped: what the inversion produced there is still the answer
    to a question the data cannot settle, and a reader filtering on the flag can
    decide for themselves.
    """
    out = table_io.ensure_dir(out_dir)
    res = np.asarray(result["model3d"], dtype=float)[:, 0, :][:, ::-1]  # surface first
    depth_edges = np.asarray(result["depth_edges"], dtype=float).ravel()
    n_pos, n_layers = res.shape
    top, bottom = depth_edges[:n_layers], depth_edges[1:n_layers + 1]
    centre = 0.5 * (top + bottom)

    def column(key: str, fill=np.nan) -> np.ndarray:
        values = np.asarray(result.get(key, []), dtype=float).ravel()
        return values[:n_pos] if values.size >= n_pos else np.full(n_pos, fill)

    lines = np.asarray(result.get("line_numbers", []), dtype=int).ravel()
    lines = lines[:n_pos] if lines.size >= n_pos else np.zeros(n_pos, dtype=int)
    stations = np.asarray(result.get("station_ids", []), dtype=object).ravel()
    stations = stations[:n_pos] if stations.size >= n_pos else np.arange(1, n_pos + 1)
    surface = column("surface_elevation")
    x, y = column("x"), column("y")
    longitude, latitude = column("longitude"), column("latitude")
    position, chi2 = column("positions"), column("chi2_list")
    doi = column("doi", fill=np.inf)
    counts = np.asarray(result.get("data_count_list", []), dtype=float).ravel()
    counts = counts[:n_pos] if counts.size >= n_pos else np.zeros(n_pos)
    sensitivity = np.asarray(result.get("sensitivity", []), dtype=float)
    has_sensitivity = sensitivity.shape == res.shape

    cells = []
    for s in range(n_pos):
        for k in range(n_layers):
            cells.append((
                int(lines[s]), stations[s], _round(x[s], 3), _round(y[s], 3),
                _round(longitude[s], 8), _round(latitude[s], 8),
                _round(surface[s], 3), _round(position[s], 3),
                _round(top[k], 3), _round(bottom[k], 3), _round(centre[k], 3),
                _round(surface[s] - centre[k], 3),
                _round(res[s, k], 6),
                _round(sensitivity[s, k], 6) if has_sensitivity else "",
                int(centre[k] > doi[s]),
                _round(chi2[s], 4),
            ))
    paths = [str(table_io.write_csv(
        out / "model_cells.csv", cells,
        header=["line", "station", "x", "y", "longitude", "latitude",
                "surface_elevation", "distance_m", "depth_top_m",
                "depth_bottom_m", "depth_center_m", "z", "resistivity_ohm_m",
                "sensitivity", "below_doi", "chi2"]))]
    summary = [(
        int(lines[s]), stations[s], _round(x[s], 3), _round(y[s], 3),
        _round(longitude[s], 8), _round(latitude[s], 8),
        _round(surface[s], 3), _round(position[s], 3), _round(chi2[s], 4),
        int(counts[s]), _round(doi[s], 3) if np.isfinite(doi[s]) else "",
    ) for s in range(n_pos)]
    paths.append(str(table_io.write_csv(
        out / "soundings.csv", summary,
        header=["line", "station", "x", "y", "longitude", "latitude",
                "surface_elevation", "distance_m", "chi2", "n_data", "doi_m"])))
    return paths


def _round(value: float, digits: int):
    """A finite number rounded for a table; an empty field for anything else."""
    number = float(value)
    return round(number, digits) if np.isfinite(number) else ""


def build_em_config(method: str, model: Dict[str, Any], geom: Dict[str, Any],
                    inv: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "created_time": _utc_now(),
        "method": method,
        "model": {"thickness": list(model.get("thickness", [])),
                  "resistivity": list(model.get("resistivity", []))},
        "geometry": dict(geom),
        "inversion": dict(inv),
    }


def save_inversion(result: Dict[str, Any], out_dir: Path) -> List[str]:
    """Save recovered model + data fit to npy/csv; return written paths."""
    out = table_io.ensure_dir(out_dir)
    paths: List[str] = []
    res = np.asarray(result["resistivity"], dtype=float)
    thick = np.asarray(result["thickness"], dtype=float)
    np.save(out / "recovered_resistivity.npy", res); paths.append(str(out / "recovered_resistivity.npy"))
    rows = [(float(t),) for t in thick]
    table_io.write_csv(out / "recovered_thickness.csv", rows, header=["thickness_m"])
    paths.append(str(out / "recovered_thickness.csv"))
    depth = np.asarray(result["depth"], dtype=float)
    rstep = np.asarray(result["resistivity_step"], dtype=float)
    table_io.write_csv(out / "model_depth_resistivity.csv",
                       list(zip(depth.tolist(), rstep.tolist())),
                       header=["depth_m", "resistivity_ohm_m"])
    paths.append(str(out / "model_depth_resistivity.csv"))
    robust = result.get("robust") or {}
    if robust.get("enabled"):
        keys = ("observed", "predicted", "uncertainty_original", "uncertainty_effective",
                "error_factor", "weights", "residual_original")
        if result["method"] == "FDEM":
            labels = [(name, i, float(f)) for name in ("real", "imag")
                      for i, f in enumerate(result["frequencies"])]
        else:
            moments = result.get("moments") or {"TDEM": result}
            labels = [(name, i, float(t)) for name, item in moments.items()
                      for i, t in enumerate(item["times"])]
        rows = [(*labels[i], *(robust[key][i] for key in keys))
                for i in range(robust["kept"])]
        paths.append(str(table_io.write_csv(
            out / "robust_gate_errors.csv", rows,
            header=["moment", "gate_index", "time_s_or_frequency_hz", "observed", "predicted",
                    "error_original", "error_effective", "error_factor",
                    "inverse_variance_weight", "residual_original"])))
        paths.append(str(table_io.write_json(out / "robust_errors.json", robust)))
    return paths


__all__ = [
    "SOUNDING_CONTAINER_KIND",
    "TEMCOMPANY_MOMENTS",
    "is_temcompany_source",
    "is_ttem_source",
    "load_temcompany_sounding",
    "load_ttem_sounding",
    "load_sounding",
    "load_sounding_container",
    "load_line_geometry",
    "read_survey",
    "save_sounding_container",
    "sounding_options",
    "build_em_config",
    "example_catalog",
    "save_inversion",
    "save_line_csv",
]
