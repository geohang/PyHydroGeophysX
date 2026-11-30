"""ERT instrument-format readers and reciprocal analysis.

The readers are written from the instruments' file descriptions and the
standard DC-resistivity literature; three PRIME layout details noted in
:func:`parse_bgs_prime` match ResIPy's reader. The DAS-1 reader works off the
column map the format writes into its own header, so it reads the layout out of
each file rather than assuming one. The reciprocal analysis implements the
definition given in the induced-polarisation literature (Slater et al. 2000;
Binley and Kemna 2005; Binley and Slater 2020, ch. 6).

The return contract matches the other readers in
:mod:`PyHydroGeophysX.data_processing.ert_data_agent`: ``(elec, df)`` where
``elec`` is an ``(n_electrodes, 3)`` array of x, y, z and ``df`` carries 1-based
``a``, ``b``, ``m``, ``n`` electrode indices alongside the measured columns.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

__all__ = ["parse_das1", "parse_res2dinv_general", "looks_like_res2dinv_general",
           "parse_sting", "parse_tx0", "looks_like_tx0",
           "parse_subsurface_insights", "looks_like_subsurface_insights",
           "parse_bgs_prime", "looks_like_bgs_prime",
           "guess_ert_format", "implausible_survey",
           "reciprocal_errors"]


# The DAS-1 header writes its own layout as ``#key= value`` directives, so the
# column positions below are only the fallback for a file that omits them. They
# are the positions the column-name comment above the data block describes.
_DAS1_DEFAULT_COLUMNS: Dict[str, int] = {
    "elec_cable_col": 1, "elec_id_col": 2,
    "elec_x_col": 3, "elec_y_col": 4, "elec_z_col": 5,
    "data_id_col": 1,
    "data_a_cable_col": 2, "data_a_elec_col": 3,
    "data_b_cable_col": 4, "data_b_elec_col": 5,
    "data_m_cable_col": 6, "data_m_elec_col": 7,
    "data_n_cable_col": 8, "data_n_elec_col": 9,
    "data_res_col": 10, "data_std_res_col": 11,
    "data_amp_col": 12,
    "data_ip_wind_col": 14, "data_std_ip_col": 15,
    "data_i_curr_col": 18, "data_contact_r_col": 19,
}

#: Coordinates the instrument writes for an electrode that is not on the line.
#: A remote (infinity) electrode is recorded as a large sentinel or as a
#: non-finite value; either way it has no real position and must not be treated
#: as one when the survey extent is computed.
_REMOTE_SENTINELS = (-9999999.0, -999999.0, -99999.0, -9999.0, -999.0,
                     9999.0, 99999.0, 999999.0, 9999999.0)

_DIRECTIVE = re.compile(r"^\s*#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(\S+)")


def _das1_tokens(line: str) -> List[str]:
    """Split a DAS-1 record into the fields its column map counts.

    An electrode is written as ``cable,number`` in one whitespace-delimited
    field, and the header's column numbers count the two halves separately, so
    the comma is a field separator exactly like a space.
    """
    return [tok for tok in re.split(r"[\s,]+", line.strip()) if tok]


def _pick(tokens: List[str], column: Optional[int]) -> Optional[str]:
    """One 1-based column from a token list, or None when it is absent."""
    if column is None or column < 1 or column > len(tokens):
        return None
    return tokens[column - 1]


def _as_float(text: Optional[str]) -> float:
    """One numeric field as a float, NaN when the field is not numeric.

    Shared by the readers in this module because every instrument here writes
    numbers ``float`` already accepts -- DAS-1 writes an explicit sign and a
    leading decimal point (``+.0018633``), SuperSting writes padded scientific
    notation (`` 1.88352E-01``) -- and every one of them writes a text message
    in place of the whole numeric run when a reading failed.
    """
    if text is None:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _columns_from_mode(lines: List[str]) -> Dict[str, int]:
    """Column map inferred from the acquisition-mode flags in the header.

    Used only when the file omits its ``#..._col`` directives. The data record
    grows with what the acquisition recorded, so the position of every field
    after the quadrupole depends on the mode:

    * ``#SAprs`` adds an apparent-resistivity column ahead of the resistance;
    * each ``#TW`` time window adds an IP value and its standard deviation;
    * ``#SCltSP`` adds a self-potential column.

    The four electrode fields sit at fixed positions, so only the tail moves.
    """
    apparent = any(line.lstrip().startswith("#SAprs") for line in lines)
    windows = sum(1 for line in lines if line.lstrip().startswith("#TW"))
    self_potential = 1 if any(line.lstrip().startswith("#SCltSP") for line in lines) else 0

    columns = {key: value for key, value in _DAS1_DEFAULT_COLUMNS.items()
               if not key.startswith("data_") or key.endswith(("_cable_col", "_elec_col"))}
    columns["data_id_col"] = 1
    base = 10 + (1 if apparent else 0)           # 1-based: after a,b,m,n
    columns["data_res_col"] = base
    columns["data_std_res_col"] = base + 1
    columns["data_amp_col"] = base + 2
    tail = base + 4 + 2 * windows + self_potential
    columns["data_i_curr_col"] = tail
    columns["data_contact_r_col"] = tail + 1
    if windows:
        columns["data_ip_wind_col"] = base + 4
        columns["data_std_ip_col"] = base + 5
    return columns


def _read_directives(lines: List[str]) -> Dict[str, int]:
    """Column map for a DAS-1 file, from its directives where it writes them.

    The format can write its own layout as ``#elec_*_col`` and ``#data_*_col``
    directives, which is the reliable route because it removes the guesswork
    entirely. The directives sit between the electrode block and the data block
    in the files seen here, so the whole file is scanned rather than its head.
    A column of -1 marks a field the acquisition did not record.

    Where a file omits them the layout has to be inferred from the mode flags
    instead, which is what :func:`_columns_from_mode` does.
    """
    found: Dict[str, int] = {}
    for line in lines:
        match = _DIRECTIVE.match(line)
        if match is None:
            continue
        key, value = match.group(1), match.group(2)
        if not key.endswith("_col"):
            continue
        try:
            index = int(value)
        except ValueError:
            continue
        found[key] = index if index > 0 else -1

    columns = _columns_from_mode(lines)
    columns.update(found)                        # a written layout always wins
    return columns


def _block(lines: List[str], start: str, end: str) -> List[str]:
    """The records between two DAS-1 section markers, comments dropped.

    ``!`` opens a comment in this format, and the column-name legend above each
    block is written as one.
    """
    try:
        first = next(i for i, line in enumerate(lines) if line.strip().startswith(start))
        last = next(i for i, line in enumerate(lines) if line.strip().startswith(end))
    except StopIteration:
        raise ValueError(f"DAS-1 file has no {start} ... {end} section.")
    if last <= first:
        raise ValueError(f"DAS-1 section {start} closes before it opens.")
    return [line for line in lines[first + 1:last]
            if line.strip() and not line.lstrip().startswith("!")]


def _electrode_table(rows: List[str], columns: Dict[str, int]):
    """Electrode coordinates and the ``(cable, number) -> index`` lookup.

    The lookup is what the data block needs: it addresses electrodes by cable
    and position on that cable, not by a global number.
    """
    positions: List[Tuple[float, float, float]] = []
    lookup: Dict[Tuple[str, str], int] = {}
    for row in rows:
        tokens = _das1_tokens(row)
        cable = _pick(tokens, columns.get("elec_cable_col"))
        number = _pick(tokens, columns.get("elec_id_col"))
        if cable is None or number is None:
            continue
        x = _as_float(_pick(tokens, columns.get("elec_x_col")))
        y = _as_float(_pick(tokens, columns.get("elec_y_col")))
        z = _as_float(_pick(tokens, columns.get("elec_z_col")))
        key = (cable.lstrip("0") or "0", number.lstrip("0") or "0")
        if key in lookup:
            continue
        lookup[key] = len(positions) + 1        # 1-based, as the readers agree
        positions.append((x, y, z))
    if not positions:
        raise ValueError("DAS-1 file has no readable electrode rows.")
    return np.asarray(positions, dtype=float), lookup


def _mark_remote(elec: np.ndarray) -> np.ndarray:
    """True where an electrode carries a sentinel or non-finite coordinate."""
    remote = ~np.isfinite(elec).all(axis=1)
    for sentinel in _REMOTE_SENTINELS:
        remote |= np.isclose(elec[:, 0], sentinel)
    return remote


def parse_das1(path: str | Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read a DAS-1 ``.Data`` acquisition into electrodes and measurements.

    The format is self-describing: it writes ``#elec_*_col`` and ``#data_*_col``
    directives that give the column of every field, so the layout is read from
    each file instead of assumed. Records whose reading failed carry a text
    message where the numbers belong (a contact-resistance or compliance
    failure, which is the majority of rows in a survey run against dry ground);
    those rows parse to NaN and are dropped.

    Returns ``(elec, df)``. ``elec`` is ``(n_electrodes, 3)`` in the file's own
    coordinates. ``df`` carries 1-based ``a``, ``b``, ``m``, ``n``, the transfer
    resistance ``resist`` in ohm, its standard deviation ``dev`` in ohm, the same
    quantity as a fraction of the reading in ``error``, and, where the
    acquisition recorded them, ``ip`` in mV/V, the injected current ``current``
    in mA, and the transmitter ``contact_r`` in ohm. ``elec`` is every electrode
    the header lists; ``df.attrs["survey_electrodes"]`` names, as 1-based
    indices into it, the ones this acquisition's sequence addresses.

    Both forms of the stacking error are reported on purpose. ``dev`` is what the
    file holds; ``error`` is ``dev / |resist|``. A consumer handed only the
    absolute form has to guess its units from the magnitudes, and that guess
    fails on this instrument: its stacking standard deviations run to a few
    tenths of an ohm, which a magnitude test reads as a fraction and so as a
    several-percent error, where the true relative error is under 0.1 %. The
    units are known here, so the division belongs here.
    """
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    columns = _read_directives(lines)

    elec, lookup = _electrode_table(_block(lines, "#elec_start", "#elec_end"), columns)

    records: List[Dict[str, Any]] = []
    # The electrodes the sequence addresses, failed readings included. The
    # header lists every electrode of the installation (280 on nine cables for
    # the sample) where one acquisition uses a subset (56 on one cable), and an
    # electrode file surveyed for the acquisition lists only that subset.
    # Counting failed readings too keeps the subset - and so the numbering of
    # an electrode file laid onto it - the same from repeat to repeat.
    addressed: set = set()
    for row in _block(lines, "#data_start", "#data_end"):
        tokens = _das1_tokens(row)
        quad: List[int] = []
        for role in ("a", "b", "m", "n"):
            cable = _pick(tokens, columns.get(f"data_{role}_cable_col"))
            number = _pick(tokens, columns.get(f"data_{role}_elec_col"))
            if cable is None or number is None:
                break
            index = lookup.get((cable.lstrip("0") or "0", number.lstrip("0") or "0"))
            if index is None:
                break
            quad.append(index)
        if len(quad) != 4:
            continue
        addressed.update(quad)
        resist = _as_float(_pick(tokens, columns.get("data_res_col")))
        if not np.isfinite(resist):
            continue                            # the reading failed; no value here
        record = {
            "a": quad[0], "b": quad[1], "m": quad[2], "n": quad[3],
            "resist": resist,
            "dev": _as_float(_pick(tokens, columns.get("data_std_res_col"))),
        }
        for name, key in (("ip", "data_ip_wind_col"),
                          ("current", "data_i_curr_col"),
                          ("contact_r", "data_contact_r_col")):
            value = _as_float(_pick(tokens, columns.get(key)))
            if np.isfinite(value):
                record[name] = value
        records.append(record)

    if not records:
        raise ValueError(
            f"{Path(path).name}: every DAS-1 record failed its reading, so the "
            "file holds no usable measurement.")

    df = pd.DataFrame.from_records(records)
    if "ip" not in df.columns:
        df["ip"] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = df["dev"].abs() / df["resist"].abs()
    df["error"] = relative.where(np.isfinite(relative))
    df.attrs["remote_electrodes"] = _mark_remote(elec)
    # A tuple, not an array: pandas compares attrs when frames are combined.
    df.attrs["survey_electrodes"] = tuple(sorted(addressed))
    return elec, df


_TX0_ELECTRODE = re.compile(
    r"^\*\s*Electrode\s*\[\s*(\d+)\s*\]\s*x\s*y\s*z\s*\(m\)\s*=\s*"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)")

#: Column names in the ``* num`` legend, mapped to what this package calls them.
_TX0_COLUMNS = {
    "a": "a", "b": "b", "m": "m", "n": "n",
    "rho": "rhoa",          # apparent resistivity, ohm m
    "phi": "ip",            # phase, mrad
    "i": "current",         # mA
    "u": "voltage",         # mV
    "du": "error_percent",  # relative error on U, already a percentage
}


def looks_like_tx0(path: str | Path, max_lines: int = 400) -> bool:
    """True when the file carries a ``.tx0`` mark: an ``* Electrode [n]`` line or
    the ``* num`` column legend - enough to know it is one even when
    :func:`parse_tx0` cannot read it."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for _ in range(int(max_lines)):
                line = handle.readline()
                if not line:
                    break
                if _TX0_ELECTRODE.match(line) or line.lstrip().startswith("* num"):
                    return True
    except OSError:
        return False
    return False


def parse_tx0(path: str | Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read a ``.tx0`` acquisition (Lippmann 4-Point Light / GeoTest export).

    Two things make this format pleasant to read, and both are used here rather
    than assumed away. It writes an explicit electrode table, one ``* Electrode
    [n] x y z (m) =`` line per electrode, so the geometry needs no separate file
    and survives an irregular layout. And it names its data columns in a
    ``* num A B M N ...`` legend, so the columns are located by name instead of
    by position, which is what keeps the reader working when an acquisition
    records a different set of them.

    The quadrupole is given as electrode numbers, so it maps onto the electrode
    table directly. ``dU`` is the relative error on the measured voltage and is
    already a percentage; it is converted to a fraction and returned as
    ``error``, because the units are known here and a consumer would otherwise
    have to guess them from the magnitudes.

    Returns ``(elec, df)`` with 1-based ``a``, ``b``, ``m``, ``n``, apparent
    resistivity ``rhoa``, phase ``ip`` in mrad, and ``error`` as a fraction.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()

    numbered: Dict[int, Tuple[float, float, float]] = {}
    for line in lines:
        found = _TX0_ELECTRODE.match(line)
        if found:
            numbered[int(found.group(1))] = (
                float(found.group(2)), float(found.group(3)), float(found.group(4)))
    if not numbered:
        raise ValueError(
            f"{Path(path).name}: no '* Electrode [n] x y z' block, so the "
            "electrode geometry cannot be recovered from this file alone.")
    order = sorted(numbered)
    elec = np.asarray([numbered[k] for k in order], dtype=float)
    index = {number: position for position, number in enumerate(order, start=1)}

    try:
        legend = next(i for i, line in enumerate(lines)
                      if line.lstrip().startswith("* num"))
    except StopIteration:
        raise ValueError(f"{Path(path).name}: no '* num' column legend.")
    names = [tok.lower() for tok in lines[legend].lstrip("* ").split()]
    # First occurrence wins. The legend reuses "n": once for the N electrode and
    # again, ten columns later, for the stack count. The quadrupole is written
    # first, so keeping the earlier column is what reads N rather than a count of
    # stacks, which is otherwise a silent and very plausible-looking error.
    wanted: Dict[int, str] = {}
    claimed: set = set()
    for position, name in enumerate(names):
        key = _TX0_COLUMNS.get(name)
        if key is None or key in claimed:
            continue
        wanted[position] = key
        claimed.add(key)
    if not {"a", "b", "m", "n"} <= set(wanted.values()):
        raise ValueError(f"{Path(path).name}: the column legend names no quadrupole.")

    records: List[Dict[str, Any]] = []
    for line in lines[legend + 1:]:
        stripped = line.strip()
        # The units row and the acquisition's own warnings both start with '*'.
        if not stripped or stripped.startswith("*"):
            continue
        tokens = stripped.split()
        if len(tokens) <= max(wanted):
            continue
        row: Dict[str, Any] = {}
        for position, key in wanted.items():
            row[key] = _as_float(tokens[position])
        quad = [index.get(int(row[role])) for role in ("a", "b", "m", "n")
                if np.isfinite(row.get(role, float("nan")))]
        if len(quad) != 4 or any(q is None for q in quad):
            continue
        row.update(zip(("a", "b", "m", "n"), quad))
        records.append(row)

    if not records:
        raise ValueError(f"{Path(path).name}: the data block holds no readable rows.")

    df = pd.DataFrame.from_records(records)
    if "error_percent" in df.columns:
        df["error"] = df.pop("error_percent") / 100.0
    if "ip" not in df.columns:
        df["ip"] = np.nan
    return elec, df


#: Array-type code of the Res2DInv general array, the layout that writes every
#: electrode's position on the data row.
_R2D_GENERAL_ARRAY = 11


def looks_like_res2dinv_general(path: str | Path) -> bool:
    """True when the file opens with the Res2DInv general-array header.

    The header is positional and names its own layout: array type 11 on the
    third line, the ``Type of measurement (0=app. resistivity,1=resistance)``
    line fifth, then that 0/1 flag and the number of data. Whoever wrote the
    file - instrument software exports this layout too - it is read by that
    header, so the loaders consult this before any guess from the data rows.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            lines = [handle.readline().strip() for _ in range(9)]
    except OSError:
        return False
    try:
        return (int(float(lines[2])) == _R2D_GENERAL_ARRAY
                and "type of measurement" in lines[4].lower()
                and int(float(lines[5])) in (0, 1)
                and int(float(lines[6])) > 0
                and np.isfinite(float(lines[1])))
    except ValueError:
        return False


def parse_res2dinv_general(path: str | Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read a Res2DInv general-array ``.dat`` file.

    The general array format is positional: a short fixed header, then one
    record per measurement holding the number of electrodes in the array, the
    (x, z) of each of the four in turn, and the measured value - apparent
    resistivity or transfer resistance, as the header's measurement-type line
    says - followed by the IP value when the header's IP flag is set.

    The format gives electrode *positions* rather than indices, so the electrode
    table has to be recovered from the measurements: every distinct x that
    appears in any role is an electrode, and sorting them left to right gives
    the numbering the rest of the package expects. That works because a surface
    line has one electrode per position; it would not survive a borehole layout,
    where two electrodes share an x, which is why z is checked and the file is
    rejected rather than silently flattened when it is not a surface survey.

    Returns ``(elec, df)`` with 1-based ``a``, ``b``, ``m``, ``n``, the value as
    ``rhoa`` (measurement type 0) or ``resist`` in ohm (type 1), and ``ip`` in
    the unit the header's IP block names (``df.attrs["ip_unit"]``), NaN when the
    file has no IP.
    """
    lines = [line.strip() for line in
             Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()]
    if len(lines) < 10:
        raise ValueError("Res2DInv general-array file is too short to hold a header.")
    try:
        spacing = float(lines[1])
        measurement_type = int(float(lines[5]))
        n_measurements = int(float(lines[6]))
    except (ValueError, IndexError) as error:
        raise ValueError(f"Res2DInv header is not in the general-array layout: {error}")
    # The line under "Type of measurement" says what the value column holds.
    # Taken as apparent resistivity regardless, a file of resistances came back
    # smaller or larger by the geometric factor of every reading, and nothing
    # downstream could tell: the loaders pass rhoa through as given.
    if measurement_type not in (0, 1):
        raise ValueError(
            f"Res2DInv header gives measurement type {lines[5]!r}; the general-array "
            "layout writes 0 (apparent resistivity) or 1 (resistance) there.")
    if n_measurements <= 0:
        raise ValueError("Res2DInv header reports no measurements.")
    try:
        has_ip = int(float(lines[8])) == 1
    except ValueError:
        has_ip = False

    records = []
    ip_values = []
    for line in lines[9:]:
        if not line:
            continue
        parts = re.split(r"[\s,]+", line)
        if len(parts) < 10:
            continue                              # IP block, or a topography one
        try:
            values = [float(p) for p in parts[:10]]
        except ValueError:
            continue                              # a trailing topography block
        records.append(values)
        ip_values.append(_as_float(parts[10]) if has_ip and len(parts) > 10
                         else float("nan"))
        if len(records) >= n_measurements:
            break
    if not records:
        raise ValueError("Res2DInv file holds no readable measurement rows.")

    table = np.asarray(records, dtype=float)
    xs = table[:, [1, 3, 5, 7]]                   # x of A, B, M, N
    zs = table[:, [2, 4, 6, 8]]                   # z of the same four
    measured = table[:, 9]
    if not np.allclose(zs, zs.flat[0]):
        raise ValueError(
            "This Res2DInv file places electrodes at more than one elevation, so "
            "position alone does not identify them. Read it with ResIPy instead.")

    positions = np.unique(xs)
    index = {value: number for number, value in enumerate(positions, start=1)}
    elec = np.column_stack([positions,
                            np.zeros_like(positions),
                            np.full_like(positions, float(zs.flat[0]))])
    df = pd.DataFrame({
        "a": [index[v] for v in xs[:, 0]],
        "b": [index[v] for v in xs[:, 1]],
        "m": [index[v] for v in xs[:, 2]],
        "n": [index[v] for v in xs[:, 3]],
        "resist" if measurement_type == 1 else "rhoa": measured,
        "ip": np.asarray(ip_values, dtype=float),
    })
    df.attrs["electrode_spacing"] = spacing
    if has_ip:
        # The IP block is a quantity line ("Chargeability"), then its unit.
        df.attrs["ip_unit"] = lines[10] if len(lines) > 10 else ""
    return elec, df


# A ``.stg`` record writes its measurement before its geometry, always in this
# order and always comma separated: record number, measurement mode, date, time,
# transfer resistance, stacking error, injected current, apparent resistivity,
# command-file name, and then the four electrodes as x/y/z triplets in A, B, M,
# N order. The instrument writes no header row above the data block, so these
# positions are the format itself rather than an assumption about one.
_STG_COLUMNS = {
    "resist": 4,          # V/I, ohm
    "error_percent": 5,   # spread across the measurement cycles, %
    "current": 6,         # injected current, mA
    "rhoa": 7,            # apparent resistivity, in the file's own length unit
    "command": 8,         # the command file, which is the operator's line name
}
_STG_FIRST_COORD = 9
_STG_N_FIELDS = _STG_FIRST_COORD + 12   # the shortest record the format writes

#: The header declares the length unit. Coordinates, geometric factors and
#: apparent resistivities are all written in it, so it is recorded rather than
#: converted: a file in feet is internally consistent in feet.
_STG_UNIT = re.compile(r"^\s*Unit\s*:\s*(\S+)", re.IGNORECASE)
_STG_RECORDS = re.compile(r"Records\s*:\s*(\d+)", re.IGNORECASE)
_STG_SETTING = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)=(.*)$")


def _stg_record(fields: List[str]) -> Optional[Dict[str, Any]]:
    """One ``.stg`` data line as a record, or None when the line is not one.

    The header carries no comment marker, so "is this a measurement?" has to be
    answered from the line itself: a record starts with an integer and holds
    twelve readable coordinates after the command-file name. Header lines, blank
    lines and a truncated final record all fail that test.
    """
    if len(fields) < _STG_N_FIELDS:
        return None
    try:
        record_no = int(fields[0])
    except ValueError:
        return None

    coords = np.array([_as_float(f) for f in
                       fields[_STG_FIRST_COORD:_STG_FIRST_COORD + 12]], dtype=float)
    if not np.isfinite(coords).all():
        return None

    resist = _as_float(fields[_STG_COLUMNS["resist"]])
    if not np.isfinite(resist):
        return None                    # the cycle failed; there is no reading here

    record: Dict[str, Any] = {
        "record": record_no,
        "command": fields[_STG_COLUMNS["command"]].strip(),
        "resist": resist,
        "error_percent": _as_float(fields[_STG_COLUMNS["error_percent"]]),
        "current": _as_float(fields[_STG_COLUMNS["current"]]),
        "rhoa": _as_float(fields[_STG_COLUMNS["rhoa"]]),
        "coords": coords.reshape(4, 3),
    }

    # Whatever follows the geometry is annotation. An IP acquisition writes its
    # decay windows there as bare numbers; the firmware writes the acquisition
    # settings as ``key=value``. Neither sits at a fixed column, so they are
    # told apart by shape instead of by position.
    windows: List[float] = []
    settings: Dict[str, str] = {}
    for field in fields[_STG_FIRST_COORD + 12:]:
        field = field.strip()
        if not field:
            continue
        setting = _STG_SETTING.match(field)
        if setting:
            settings[setting.group(1)] = setting.group(2).strip()
            continue
        value = _as_float(field)
        if np.isfinite(value):
            windows.append(value)
    record["ip_windows"] = windows
    record["settings"] = settings
    return record


def _stg_electrodes(coords: np.ndarray) -> Tuple[np.ndarray, Dict[tuple, int]]:
    """The electrode table implied by every position the records mention.

    A ``.stg`` file addresses electrodes by position and never writes an
    electrode table, so the table has to be recovered from the measurements.
    Positions are rounded to a micrometre first, because they reach this point
    as text and AGI does not spell them one way: the raw export writes
    ``6.18000E+02`` where a rescaled one writes ``618.0000``. A difference far
    below any survey's precision must not become a second electrode.

    Numbering runs along the axis the array is longest in, so a straight line
    gets its along-line order whichever compass direction it was laid out in,
    and a genuinely three-dimensional array still gets a stable, reproducible
    one.
    """
    unique = np.unique(np.round(coords.reshape(-1, 3), 6), axis=0)
    extent = unique.max(axis=0) - unique.min(axis=0)
    primary, secondary, tertiary = np.argsort(extent)[::-1]
    order = np.lexsort((unique[:, tertiary], unique[:, secondary], unique[:, primary]))
    elec = unique[order]
    lookup = {tuple(row): i + 1 for i, row in enumerate(elec)}  # 1-based, as the readers agree
    return elec, lookup


def parse_sting(path: str | Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read an AGI SuperSting / Sting R1 ``.stg`` export.

    The format is a short header followed by one comma-separated record per
    measurement. Two of its properties shape this reader:

    * Electrodes are identified by their coordinates, not by a number, and the
      file holds no electrode table. The table returned here is therefore built
      from the positions the records use, and ``a``/``b``/``m``/``n`` are 1-based
      indices into it. An electrode that was laid out but never energised or read
      does not appear in it, because the file never mentions it.
    * The instrument writes both the transfer resistance and the apparent
      resistivity it derived from it, so their ratio is the geometric factor the
      instrument itself used. It is carried in ``k`` rather than recomputed,
      which lets a caller see whether the file's own geometry agrees with the
      electrode positions it wrote.

    Column 6 is the stacking error in percent -- the spread across the
    measurement cycles, not a reciprocal error -- and is reported both as written
    (``error_percent``) and as the fraction (``error``) the rest of this package
    expects. Negative resistances are kept: a reversed or noisy reading is a
    quality-control decision for the caller, not a parse failure.

    Lengths come back in whatever unit the header declares, which is reported in
    ``df.attrs["unit"]``. A survey recorded in feet is returned in feet, with
    apparent resistivity in ohm-feet to match, because converting the coordinates
    without also rescaling the resistivities would leave the two disagreeing.

    Returns ``(elec, df)``: an ``(n_electrodes, 3)`` array of x, y, z, and a
    frame carrying ``a``, ``b``, ``m``, ``n``, ``resist``, ``rhoa``, ``k``,
    ``error``, ``error_percent``, ``current`` and ``ip``.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()

    unit = "meter"
    declared: Optional[int] = None
    for line in lines[:8]:
        found_unit = _STG_UNIT.search(line)
        if found_unit:
            unit = found_unit.group(1).strip().lower()
        found_records = _STG_RECORDS.search(line)
        if found_records and declared is None:
            declared = int(found_records.group(1))

    records: List[Dict[str, Any]] = []
    skipped = 0
    for line in lines:
        if not line.strip():
            continue
        record = _stg_record(line.split(","))
        if record is None:
            skipped += 1
            continue
        records.append(record)

    if not records:
        raise ValueError(
            f"{Path(path).name}: no SuperSting records could be read. A .stg record "
            "is a comma-separated line that starts with a record number and carries "
            "four x/y/z electrode positions.")

    coords = np.round(np.array([r["coords"] for r in records], dtype=float), 6)
    elec, lookup = _stg_electrodes(coords)
    quads = np.array([[lookup[tuple(row[role])] for role in range(4)] for row in coords],
                     dtype=int)

    resist = np.array([r["resist"] for r in records], dtype=float)
    rhoa = np.array([r["rhoa"] for r in records], dtype=float)
    error_percent = np.array([r["error_percent"] for r in records], dtype=float)

    # The instrument's own geometric factor, recovered from the two numbers it
    # wrote. A reading of exactly zero resistance carries no factor, so it stays
    # NaN rather than becoming an infinity the inversion would have to filter.
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(np.abs(resist) > 0, rhoa / resist, np.nan)

    df = pd.DataFrame({
        "a": quads[:, 0], "b": quads[:, 1], "m": quads[:, 2], "n": quads[:, 3],
        "resist": resist,
        "rhoa": rhoa,
        "k": k,
        "error": error_percent / 100.0,
        "error_percent": error_percent,
        "current": np.array([r["current"] for r in records], dtype=float),
        "record": np.array([r["record"] for r in records], dtype=int),
        "command": [r["command"] for r in records],
    })

    # An IP acquisition writes one column per decay window and a DC acquisition
    # writes none, but ``ip`` has to exist either way because the callers read it.
    n_windows = max((len(r["ip_windows"]) for r in records), default=0)
    for window in range(n_windows):
        df[f"ip_{window + 1}"] = [
            r["ip_windows"][window] if window < len(r["ip_windows"]) else np.nan
            for r in records]
    df["ip"] = df["ip_1"] if n_windows else np.nan

    df.attrs["remote_electrodes"] = _mark_remote(elec)
    df.attrs["unit"] = unit
    df.attrs["records_declared"] = declared
    df.attrs["lines_skipped"] = skipped
    df.attrs["acquisition_settings"] = records[0]["settings"]
    return elec, df


# ---------------------------------------------------------------------------
# Subsurface Insights
# ---------------------------------------------------------------------------

#: What a Subsurface Insights results file calls each column, and what this
#: package calls it. Columns are found by name, never by position: the firmware
#: inserts columns between releases - builds from 2026-05 write
#: ``resistance_contact[ohms]`` straight after the apparent resistivity, which
#: moves every column after it - and a reader that counts columns then takes the
#: stacking spread for the voltage without any error.
_SI_COLUMNS: Dict[str, str] = {
    "timestamp[seconds]": "time",
    "electrode_a": "a", "electrode_b": "b",
    "electrode_m": "m", "electrode_n": "n",
    "v_applied[volts]": "v_applied",
    "v_potential[volts]": "u",
    "current[amps]": "i",
    "resistance[ohms]": "resist",
    "geometric_factor[meters]": "k",
    "resistivity_apparent[ohm-meters]": "rhoa_instrument",
    "resistance_contact[ohms]": "contact_r",
    "v_applied_stddev[volts]": "v_applied_sd",
    "v_potential_stddev[volts]": "u_sd",
    "current_stddev[amps]": "i_sd",
    "self_potential": "sp",
    "ip_integration_time[seconds]": "ip_window",
}

#: First cell of the row that opens the measurement table.
_SI_TABLE_KEY = "timestamp[seconds]"

#: Largest scatter of spacing estimates, as a fraction, still read as one
#: straight and evenly spaced line rather than a placeholder.
_SI_LINE_TOLERANCE = 0.005

_SI_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def looks_like_subsurface_insights(path: str | Path, max_lines: int = 120) -> bool:
    """True when the file opens like a Subsurface Insights results export.

    The export starts with ``#System Metadata`` and opens its table with a
    ``timestamp[seconds],electrode_a,...`` row - neither of which any other
    format this package reads writes.

    The row is split as CSV, the way :func:`parse_subsurface_insights` reads
    it: compared as raw text, a header written with quoted cells went
    unrecognised although the reader itself reads it.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for _ in range(int(max_lines)):
                line = handle.readline()
                if not line:
                    break
                if _SI_TABLE_KEY not in line.lower():
                    continue
                try:
                    cells = [cell.strip().lower() for cell in next(csv.reader([line]))]
                except (csv.Error, StopIteration):
                    continue
                if cells and cells[0] == _SI_TABLE_KEY and "electrode_a" in cells:
                    return True
    except OSError:
        return False
    return False


def _si_electrode(text: str) -> Optional[Tuple[int, int]]:
    """``(cable, number)`` from a ``cable-number`` label such as ``1-22``.

    A bare number is taken as already global, on a cable of its own numbered 0.
    """
    token = str(text).strip()
    cable, sep, number = token.partition("-")
    try:
        return (int(cable), int(number)) if sep else (0, int(token))
    except ValueError:
        return None


def _si_first_number(text: str) -> float:
    """The first number in a cell, for the bracketed ``[44.7]`` IP windows."""
    found = _SI_NUMBER.search(str(text))
    return float(found.group(0)) if found else float("nan")


def _si_line_spacing(quads: np.ndarray, k_file: np.ndarray) -> Tuple[float, float]:
    """The electrode spacing that reproduces the file's geometric factors.

    On a straight surface line with even spacing ``s`` every half-space
    geometric factor is ``s`` times the one for unit spacing, so the ratio of the
    instrument's factor to the unit-spacing one *is* the spacing, measurement by
    measurement, and the scatter of the ratios says whether the line is straight
    and evenly spaced at all. Returns ``(spacing, scatter)`` with the scatter as
    the largest fractional departure from the median, or NaNs when the file
    carries no usable geometric factors.
    """
    a, b, m, n = (quads[:, i] for i in range(4))

    def inverse(p, q):
        distance = np.abs(p - q)
        with np.errstate(divide="ignore"):
            return np.where(distance > 0, 1.0 / np.maximum(distance, 1e-12), 0.0)

    geometry = inverse(a, m) - inverse(a, n) - inverse(b, m) + inverse(b, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        unit = 2.0 * np.pi / geometry
        ratio = np.abs(k_file) / np.abs(unit)
    good = np.isfinite(ratio) & (ratio > 0)
    if not good.any():
        return float("nan"), float("nan")
    spacing = float(np.median(ratio[good]))
    return spacing, float(np.max(np.abs(ratio[good] / spacing - 1.0)))


def parse_subsurface_insights(path: str | Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read a Subsurface Insights ``results_processed_*.csv`` export.

    The file is a block of ``key,value`` metadata rows under ``#System``,
    ``#Input``, ``#Measurement`` and ``#Control`` headings, then one table with
    a row per measurement. Columns are looked up by name (see ``_SI_COLUMNS``)
    because the firmware has inserted new ones between releases.

    Electrodes are written ``cable-number``. They are numbered along the cables
    in cable order, each cable taking as many numbers as its highest electrode -
    the convention of the vendor-side processing scripts, which lets cables of
    unequal length share one numbering. A monitoring sequence uses every
    electrode, so the numbering agrees from survey to survey.

    The file carries no electrode coordinates, only the geometric factors the
    instrument computed from its own geometry file. On a straight, evenly spaced
    surface line those factors fix the spacing exactly (``_si_line_spacing``), so
    the positions are rebuilt from them and checked against every measurement.
    When they fit no such line - boreholes, topography, uneven spacing - the
    positions are a unit-spacing placeholder and ``geometry_note`` says so; the
    surveyed coordinates then have to come from an electrode file.

    Returns ``(elec, df)``. ``df`` carries 1-based ``a``, ``b``, ``m``, ``n``,
    the transfer resistance ``resist`` in ohm, the potential ``u`` in V and the
    current ``i`` in A, the instrument's geometric factor ``k`` and apparent
    resistivity ``rhoa_instrument``, the transmitter contact resistance
    ``contact_r`` in ohm (the firmware's own column where it writes one, else
    ``v_applied / current``, as the vendor scripts compute it), the potential's
    sample spread ``u_sd`` and the same as a fraction, ``stack``, the
    self-potential ``sp``, the first IP window ``ip`` and the ``time`` of each
    reading, with the original ``label_a`` ... ``label_n``.

    No error column is produced on purpose. ``v_potential_stddev`` is the spread
    of the thousand samples within one reading, not the uncertainty of the
    reading: on the Fulton surveys it runs to a median of 8 % where the
    normal/reciprocal disagreement is 1.4 %, and handed to the inversion it would
    over-weight nothing and under-fit everything. The reciprocal error, where a
    survey has reciprocals, or the inversion's own error model does that job.
    """
    source = Path(path)
    meta: Dict[str, str] = {}
    header: Optional[List[str]] = None
    rows: List[List[str]] = []
    with open(source, "r", newline="", encoding="utf-8", errors="ignore") as handle:
        for row in csv.reader(handle):
            if not row or not any(cell.strip() for cell in row):
                continue
            first = row[0].strip()
            if header is None:
                if first.lower() == _SI_TABLE_KEY:
                    header = [cell.strip() for cell in row]
                elif not first.startswith("#") and len(row) >= 2:
                    # A value may itself contain commas (the modem status does).
                    meta[first] = ",".join(row[1:]).strip()
                continue
            rows.append(row)
    if header is None:
        raise ValueError(
            f"{source.name}: no '{_SI_TABLE_KEY},electrode_a,...' row opens a "
            "measurement table, so this is not a Subsurface Insights results file.")

    columns: Dict[str, int] = {}
    for index, name in enumerate(header):
        # Case-blind, like the match on the table key above: a header that the
        # key test accepted must not then lose every column to its spelling.
        target = _SI_COLUMNS.get(name.lower())
        if target is None and name.lower().startswith("chargeability"):
            target = "ip"          # labelled [mV/V] or [seconds], by firmware
        if target is not None and target not in columns:
            columns[target] = index
    missing = [name for name in ("a", "b", "m", "n", "resist") if name not in columns]
    if missing:
        spelled = {target: column for column, target in _SI_COLUMNS.items()}
        raise ValueError(
            f"{source.name}: the measurement table has no "
            + ", ".join(repr(spelled[name]) for name in missing) + " column.")

    def cell(row: List[str], name: str) -> Optional[str]:
        index = columns.get(name)
        return row[index] if index is not None and index < len(row) else None

    numeric = ("u", "i", "v_applied", "k", "rhoa_instrument", "contact_r",
               "u_sd", "i_sd", "v_applied_sd", "sp", "ip_window")
    records: List[Dict[str, Any]] = []
    skipped = 0
    for row in rows:
        labels = [cell(row, role) for role in ("a", "b", "m", "n")]
        quad = [_si_electrode(label) if label is not None else None for label in labels]
        resist = _as_float(cell(row, "resist"))
        if any(item is None for item in quad) or not np.isfinite(resist):
            skipped += 1
            continue
        record: Dict[str, Any] = {"quad": quad, "labels": labels, "resist": resist}
        for name in numeric:
            if name in columns:
                text = cell(row, name)
                record[name] = (_si_first_number(text) if name == "ip_window"
                                else _as_float(text))
        if "ip" in columns:
            record["ip"] = _si_first_number(cell(row, "ip"))
        if "time" in columns:
            record["time"] = str(cell(row, "time") or "").strip()
        records.append(record)
    if not records:
        raise ValueError(f"{source.name}: the measurement table holds no readable row.")

    # Cables are numbered in order, each taking as many numbers as its highest
    # electrode, so unequal cables still share one numbering.
    sizes: Dict[int, int] = {}
    for record in records:
        for cable, number in record["quad"]:
            sizes[cable] = max(sizes.get(cable, 0), number)
    offsets: Dict[int, int] = {}
    total = 0
    for cable in sorted(sizes):
        offsets[cable] = total
        total += sizes[cable]
    quads = np.asarray([[offsets[cable] + number for cable, number in record["quad"]]
                        for record in records], dtype=int)

    k_file = np.asarray([record.get("k", np.nan) for record in records], dtype=float)
    spacing, scatter = _si_line_spacing(quads.astype(float), k_file)
    if np.isfinite(spacing) and scatter <= _SI_LINE_TOLERANCE:
        fit = ("reproduces all of them exactly" if scatter < 1e-6
               else f"reproduces each to within {100.0 * scatter:.2g} %")
        geometry_note = (
            f"a straight line at {spacing:.4g} m spacing, rebuilt from the file's own "
            f"geometric factors ({fit})")
    else:
        why = ("the file carries no geometric factors" if not np.isfinite(spacing)
               else f"its geometric factors fit no straight, evenly spaced line "
                    f"(they scatter by {100.0 * scatter:.0f} %)")
        spacing = 1.0 if not np.isfinite(spacing) else spacing
        geometry_note = (
            f"placeholder positions at {spacing:.4g} m spacing, because {why}; load "
            f"the surveyed electrode file for real coordinates")
    elec = np.column_stack([np.arange(total, dtype=float) * spacing,
                            np.zeros(total), np.zeros(total)])

    df = pd.DataFrame({"a": quads[:, 0], "b": quads[:, 1],
                       "m": quads[:, 2], "n": quads[:, 3],
                       "resist": [record["resist"] for record in records]})
    for name in numeric + ("ip",):
        if name in columns:
            df[name] = [record.get(name, np.nan) for record in records]
    if "contact_r" not in df.columns and {"v_applied", "i"} <= set(df.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            contact = df["v_applied"].abs() / df["i"].abs()
        df["contact_r"] = contact.where(np.isfinite(contact))
    if {"u_sd", "u"} <= set(df.columns):
        with np.errstate(divide="ignore", invalid="ignore"):
            stack = df["u_sd"].abs() / df["u"].abs()
        df["stack"] = stack.where(np.isfinite(stack))
    if "ip" not in df.columns:
        df["ip"] = np.nan
    if "time" in columns:
        df["time"] = [record.get("time", "") for record in records]
    for index, role in enumerate(("a", "b", "m", "n")):
        df[f"label_{role}"] = [str(record["labels"][index]).strip() for record in records]

    try:
        declared = int(float(meta.get("total_number_of_measurements", "")))
    except ValueError:
        declared = None
    df.attrs.update({
        "instrument": "Subsurface Insights",
        "sequence_file": meta.get("sequence_file", ""),
        "survey_name": meta.get("survey_name", ""),
        "acquired": meta.get("system_datetime", ""),
        "firmware": meta.get("code_version", ""),
        "data_format_version": meta.get("data_format_version", ""),
        "electrode_geometry_file": meta.get("electrode_geometry_file", ""),
        "cables": {int(cable): int(size) for cable, size in sorted(sizes.items())},
        "electrode_spacing": float(spacing),
        "spacing_scatter": float(scatter) if np.isfinite(scatter) else None,
        "geometry_note": geometry_note,
        "records_declared": declared,
        "records_read": len(records),
        "rows_skipped": skipped,
    })
    return elec, df


# ---------------------------------------------------------------------------
# BGS PRIME / RESIMGR (.tab)
# ---------------------------------------------------------------------------

#: Names in the column row that opens a PRIME table, which no other format here
#: writes: the reading number, its resistance and two of its electrodes. Every
#: name in that row ends in a colon.
_PRIME_KEYS = ("pt_line_number:", "pt_calc_res:", "pt_c1_no:", "pt_p1_no:")

#: The columns read, by their name in the export (colon dropped).
_PRIME_COLUMNS = {
    "pt_line_number": "line",
    "pt_calc_res": "resist",
    "pt_calc_res_error": "error",
    "pt_c1_no": "a", "pt_c2_no": "b", "pt_p1_no": "m", "pt_p2_no": "n",
    "pt_meas_voltage_mean": "u",
    "pt_meas_current_mag": "i",
    "pt_meas_applied_voltage": "v_applied",
    "pt_meas_contact_resistance": "contact_r",
    "pt_calc_phase_mag": "phase_deg",
    "pt_meas_channel": "channel",
    "pt_cmd_line_no": "sequence_line",
    "pt_time": "time",
    "pt_error_code": "error_code",
}

#: The unit each read column is in when the export has no ``#Units`` row: the
#: ones the PRIME firmware writes there.
_PRIME_DEFAULT_UNITS = {"resist": "Ohm", "error": "Tenths %", "u": "mV", "i": "mA",
                        "v_applied": "V", "contact_r": "Ohm", "phase_deg": "Degrees"}

#: Each unit as a factor to SI, and each error unit as a factor to a fraction.
#: A column in a unit not listed here is left out rather than guessed at.
_PRIME_UNIT_FACTORS = {"ohm": 1.0, "v": 1.0, "mv": 1e-3, "uv": 1e-6, "a": 1.0,
                       "ma": 1e-3, "ua": 1e-6, "%": 1e-2, "tenths %": 1e-3,
                       "degrees": 1.0}

#: The PRIME placeholder spacing, used when the file carries no electrode table.
_PRIME_SPACING = 1.0


def looks_like_bgs_prime(path: str | Path, max_lines: int = 1000) -> bool:
    """True when the file holds a BGS PRIME (or RESIMGR) ``.tab`` table.

    Found by the column row under ``data:``, whose names - ``pt_line_number:``,
    ``pt_calc_res:``, ``pt_c1_no:`` ... - no other format read here writes. The
    header above it can carry an electrode table, so the search runs further
    down than the other signatures'.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for _ in range(int(max_lines)):
                line = handle.readline()
                if not line:
                    break
                if "pt_calc_res:" not in line:
                    continue
                cells = {cell.strip().lower() for cell in line.split()}
                if all(key in cells for key in _PRIME_KEYS):
                    return True
    except OSError:
        return False
    return False


def _prime_factor(unit: str) -> Optional[float]:
    """A PRIME unit label as a factor, None for a label not known here."""
    return _PRIME_UNIT_FACTORS.get(re.sub(r"\s+", " ", str(unit).strip().lower()))


def parse_bgs_prime(path: str | Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read a BGS PRIME ``.tab`` export (RESIMGR writes the same layout).

    The file is a block of ``key:<tab>value`` settings (the command file, the
    start time, the measurement count), a ``#Units`` row, ``data:``, and then a
    tab-separated table whose column row names every column with a trailing
    colon. Columns are looked up by those names (see ``_PRIME_COLUMNS``).

    ``pt_c1_no``/``pt_c2_no`` are the current electrodes and ``pt_p1_no``/
    ``pt_p2_no`` the potential ones, so they become ``a``, ``b``, ``m``, ``n``
    in that order. A row that leaves the current electrodes blank keeps the
    previous row's, as the firmware writes repeated injections. Rows the
    firmware writes as ``**Error`` lines, or with no numeric resistance, are
    skipped and counted.

    Units come from the ``#Units`` row (or the firmware's own when it is
    missing): ``resist`` is in ohm, ``u`` in V and ``i`` in A, ``v_applied`` in
    V, ``contact_r`` in ohm and ``phase_deg`` in degrees. ``error`` is the
    instrument's stacking error of the resistance as a fraction, from
    ``pt_calc_res_error`` in the unit that row gives it ("Tenths %" on the
    firmware seen so far, so a value of 1 is 0.1 %). The phase is kept apart
    and ``ip`` is left empty: on a resistivity-only measurement it is the
    quadrature of the cables, not chargeability. ``pt_error_code`` is kept as
    written (``error_code``); its flags are not documented, so no reading is
    dropped for one. Each reading's own ``time`` is kept too.

    The table numbers electrodes as the system's channels do (113-160 on a
    48-electrode line), and the export carries no positions unless its header
    has a ``no_of_electrodes:`` table of ``label x y z`` rows. With that table
    the positions are the file's own. Without it they are a placeholder - one
    metre per electrode number from the lowest - and ``geometry_note`` says so;
    the surveyed positions then come from an electrode file, in the same
    electrode order. Gaps in the numbering are kept as gaps, and
    ``survey_electrodes`` lists the electrodes the readings use.

    The layout is that of a 48-electrode export (firmware RX 1.00.5974).
    Three details that export does not show - blank current electrodes, the
    ``**Error`` lines and the ``no_of_electrodes:`` table of ``label x y z``
    rows after one header line - are handled as ResIPy's PRIME reader
    (``primeParserTab``; Blanchy et al., 2020) expects them.
    """
    source = Path(path)
    meta: Dict[str, str] = {}
    units: List[str] = []
    header: Optional[List[str]] = None
    rows: List[List[str]] = []
    table: List[Tuple[str, float, float, float]] = []
    table_size: Optional[int] = None
    with open(source, "r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            cells = [cell.strip() for cell in line.split("\t")]
            if header is not None:
                rows.append(cells)
                continue
            lowered = [cell.lower() for cell in cells]
            if all(key in lowered for key in _PRIME_KEYS):
                header = [cell.rstrip(":").strip().lower() for cell in cells]
                continue
            if table_size is not None and len(table) < table_size:
                tokens = line.split()
                if len(tokens) >= 4 and all(_is_number(token) for token in tokens[:4]):
                    table.append((tokens[0], float(tokens[1]), float(tokens[2]),
                                  float(tokens[3])))
                    continue
            first = cells[0]
            if first.lower().startswith("#units"):
                units = cells
            elif first.startswith("#"):
                if first.lower().lstrip("# ").startswith(("prime", "resimgr")):
                    meta["firmware"] = " ".join(cells[1:]).strip()
            elif first.endswith(":"):
                key = first[:-1].strip().lower()
                meta[key] = " ".join(cell for cell in cells[1:] if cell).strip()
                if key == "no_of_electrodes":
                    try:
                        table_size = int(float(meta[key].split()[0]))
                    except (ValueError, IndexError):
                        table_size = None
    if header is None:
        raise ValueError(
            f"{source.name}: no 'pt_line_number: pt_calc_res: pt_c1_no: ...' row "
            "opens a measurement table, so this is not a BGS PRIME .tab file.")

    columns: Dict[str, int] = {}
    for index, name in enumerate(header):
        target = _PRIME_COLUMNS.get(name)
        if target is not None and target not in columns:
            columns[target] = index
    missing = [name for name in ("a", "b", "m", "n", "resist") if name not in columns]
    if missing:
        spelled = {target: column for column, target in _PRIME_COLUMNS.items()}
        raise ValueError(
            f"{source.name}: the measurement table has no "
            + ", ".join(repr(spelled[name] + ":") for name in missing) + " column.")

    factors: Dict[str, Optional[float]] = {}
    unit_text: Dict[str, str] = {}
    for name, default in _PRIME_DEFAULT_UNITS.items():
        if name not in columns:
            continue
        index = columns[name]
        written = units[index].strip() if units and index < len(units) else ""
        unit = written if written and written != "-" else default
        unit_text[name] = unit
        factors[name] = _prime_factor(unit)

    def cell(row: List[str], name: str) -> str:
        index = columns.get(name)
        return row[index].strip() if index is not None and index < len(row) else ""

    records: List[Dict[str, Any]] = []
    error_lines = 0
    skipped = 0
    current: Tuple[str, str] = ("", "")
    for row in rows:
        if "error" in cell(row, "line").lower():
            error_lines += 1                    # the firmware's "**Error" lines
            continue
        c1, c2 = cell(row, "a"), cell(row, "b")
        if not c1 and not c2:
            c1, c2 = current                    # a repeated injection
        current = (c1, c2)
        labels = [c1, c2, cell(row, "m"), cell(row, "n")]
        resist = _as_float(cell(row, "resist"))
        if not all(_WHOLE.match(label) for label in labels) or not np.isfinite(resist):
            skipped += 1
            continue
        record: Dict[str, Any] = {"labels": [int(label) for label in labels],
                                  "resist": resist * (factors.get("resist") or 1.0)}
        for name in ("error", "u", "i", "v_applied", "contact_r", "phase_deg"):
            if name in columns and factors.get(name) is not None:
                record[name] = _as_float(cell(row, name)) * factors[name]
        for name in ("time", "error_code", "channel", "sequence_line"):
            if name in columns:
                record[name] = cell(row, name)
        records.append(record)
    if not records:
        raise ValueError(f"{source.name}: the measurement table holds no readable row.")

    used = sorted({label for record in records for label in record["labels"]})
    by_label = {label: index for index, (label, *_rest) in enumerate(table, start=1)}
    try:
        on_table = {int(float(label)): index for label, index in by_label.items()}
    except ValueError:
        on_table = {}
    from_table = bool(table) and all(label in on_table for label in used)
    if from_table:
        index_of = on_table
        elec = np.asarray([[x, y, z] for _label, x, y, z in table], dtype=float)
        geometry_note = (f"positions from the electrode table in the file's header "
                         f"({len(table)} electrodes)")
    else:
        lowest, highest = used[0], used[-1]
        index_of = {label: label - lowest + 1 for label in used}
        count = highest - lowest + 1
        elec = np.column_stack([np.arange(count, dtype=float) * _PRIME_SPACING,
                                np.zeros(count), np.zeros(count)])
        why = ("the header's electrode table does not list every electrode the "
               "readings use" if table else "the file carries no electrode coordinates")
        geometry_note = (
            f"placeholder positions at {_PRIME_SPACING:g} m spacing for electrodes "
            f"{lowest}-{highest}, because {why}; load the surveyed electrode file "
            f"for real coordinates")

    quads = np.asarray([[index_of[label] for label in record["labels"]]
                        for record in records], dtype=int)
    df = pd.DataFrame({"a": quads[:, 0], "b": quads[:, 1],
                       "m": quads[:, 2], "n": quads[:, 3],
                       "resist": [record["resist"] for record in records]})
    for name in ("error", "u", "i", "v_applied", "contact_r", "phase_deg"):
        if name in columns and factors.get(name) is not None:
            df[name] = [record.get(name, np.nan) for record in records]
    if "error" in df.columns:
        df["error"] = df["error"].abs().where(df["error"] > 0)
    df["ip"] = np.nan
    for name in ("time", "error_code", "channel", "sequence_line"):
        if name in columns:
            df[name] = [record.get(name, "") for record in records]
    for index, role in enumerate(("a", "b", "m", "n")):
        df[f"label_{role}"] = [str(record["labels"][index]) for record in records]

    try:
        declared = int(float(meta.get("set_no_of_meas", "")))
    except ValueError:
        declared = None
    codes: Dict[str, int] = {}
    if "error_code" in df.columns:
        codes = {str(code): int(count)
                 for code, count in df["error_code"].value_counts().sort_index().items()}
    df.attrs.update({
        "instrument": "PRIME/RESIMGR",
        "firmware": meta.get("firmware", ""),
        "sequence_file": meta.get("cmd_file", ""),
        "survey_name": meta.get("set_name", "") or meta.get("site_name", ""),
        "site_name": meta.get("site_name", ""),
        "acquired": meta.get("set_actual_start_time", ""),
        "measurement_type": meta.get("set_meas_type", ""),
        "units": dict(unit_text),
        "electrode_numbers": f"{used[0]}-{used[-1]}",
        "electrode_spacing": None if from_table else _PRIME_SPACING,
        "geometry_note": geometry_note,
        "error_codes": codes,
        "records_declared": declared,
        "records_read": len(records),
        "rows_skipped": skipped,
        "error_lines": error_lines,
        # A tuple, not an array: pandas compares attrs when frames are combined.
        "survey_electrodes": tuple(sorted(index_of[label] for label in used)),
    })
    return elec, df


# ---------------------------------------------------------------------------
# Which format a file is in
# ---------------------------------------------------------------------------

#: The head a format guess reads. Every signature below sits in a file's first
#: lines, and a monitoring survey can run to hundreds of megabytes.
_GUESS_HEAD_LINES = 60
_GUESS_HEAD_BYTES = 16 * 1024
#: Ceiling for the count-prefixed layouts (BERT, E4D, protocol), whose second
#: header sits below the electrode table and so below the head of any real
#: survey. Reaching it means "unsure", never a guess.
_GUESS_MAX_BYTES = 256 * 1024

_DAS1_VERSION = re.compile(r"^#IVersion\b.*\bDAS-1\b")
_DAS1_WRITER = re.compile(r"^!.*written\s+by\s+ERTLab\s+DACQ", re.IGNORECASE)
#: AGI's name for itself and its meters, as the first lines of a ``.stg`` say.
_STG_MAKER = re.compile(r"advanced\s+geosciences|super\s*sting|\bsting\s*r1\b", re.IGNORECASE)
_ARES_ELECTRODES = ("c1[el]", "c2[el]", "p1[el]", "p2[el]")
_SYSCAL_SPACING = re.compile(r"(?<![\w.])Spa\.([1-4])(?![\w.])")
_SYSCAL_POSITIONS = {"xa(m)", "xb(m)", "xm(m)", "xn(m)"}
_SYSCAL_READINGS = {"vmn(mv)", "iab(ma)"}
_WHOLE = re.compile(r"^[-+]?\d+$")


def _guess_text(path, limit: int) -> Optional[str]:
    """Up to ``limit`` bytes of a file as text, whole lines only.

    None for a file that cannot be opened, or that is not text: one holding a
    NUL byte, or so many control characters that no instrument wrote it as
    text. Any byte that is not UTF-8 is replaced rather than refused, so a
    Latin-1 header (an ABEM ``T(°C)`` column) still reads.
    """
    with open(path, "rb") as handle:
        raw = handle.read(limit)
    truncated = len(raw) == limit
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    elif b"\x00" in raw:
        return None
    else:
        text = raw.decode("utf-8", errors="replace").lstrip("﻿")
    control = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r\f\v\x1a")
    if control > 0.01 * max(len(text), 1):
        return None
    if truncated:
        # The last line was cut short; a file with no line break at all in its
        # head is no text format read here.
        text = text[:text.rfind("\n") + 1]
    return text


def _fields(line: str) -> List[str]:
    """A data row's whitespace-separated fields, a trailing ``#`` comment dropped."""
    return line.split("#", 1)[0].split()


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _lone_count(line: str) -> Optional[int]:
    """The count on a line of its own (``112`` or ``112 # Number of electrodes``)."""
    fields = _fields(line)
    if len(fields) == 1 and fields[0].isascii() and fields[0].isdigit():
        return int(fields[0])
    return None


def _token_names(line: str) -> List[str]:
    """The column names of a unified-format ``# x y z`` line, units dropped."""
    return [token.split("/", 1)[0].lower()
            for token in re.split(r"[\s,]+", line.lstrip("#")) if token]


def _is_das1(lines: List[str]) -> bool:
    """DAS-1: the version directive naming it, its acquisition software's
    banner, or the ``#elec_start`` marker both DAS-1 readers start from."""
    return any(_DAS1_VERSION.match(line.strip()) or _DAS1_WRITER.match(line.strip())
               or line.strip().lower().startswith("#elec_start") for line in lines)


def _is_sting(lines: List[str]) -> bool:
    """A ``.stg``: AGI named in the three header lines, then a record
    :func:`parse_sting` reads. Either alone is not enough - other AGI exports
    carry the name, and a wide numeric CSV can pass for a record."""
    return (any(_STG_MAKER.search(line) for line in lines[:3])
            and any(_stg_record(line.split(",")) is not None for line in lines[3:]))


def _is_ares(lines: List[str]) -> bool:
    """ARES ``.2dm``: the ``C1[el] C2[el] P1[el] P2[el]`` legend ResIPy's reader needs."""
    return any(all(name in {t.lower() for t in line.split()} for name in _ARES_ELECTRODES)
               for line in lines)


def _is_electra(lines: List[str]) -> bool:
    """Electra: the electrode-count and ``#XYZ`` headings ResIPy's reader keys on."""
    squeezed = [re.sub(r"\s+", "", line) for line in lines]
    return (any(s.startswith(("#Totalelectrodes", "#Totalenabledelectrodes")) for s in squeezed)
            and any(s.startswith("#XYZ") for s in squeezed))


def _is_syscal(lines: List[str]) -> bool:
    """A Syscal (Prosys) text export, by the column header on its first line.

    Prosys writes the electrodes as ``Spa.1`` ... ``Spa.4`` (the name both
    ResIPy's and PyGIMLi's readers look for), or, from Prosys II on, as
    ``xA (m)`` ... ``xN (m)`` beside ``VMN (mV)`` and ``IAB (mA)``.
    """
    header = next((line for line in lines if line.strip()), "")
    if set(_SYSCAL_SPACING.findall(header)) == {"1", "2", "3", "4"}:
        return True
    columns = {re.sub(r"\s+", "", cell).strip("\"'").lower()
               for cell in re.split(r"[,;\t]", header)}
    return _SYSCAL_POSITIONS <= columns and _SYSCAL_READINGS <= columns


def _unified_layout(rows: List[str], at: int, n_electrodes: int) -> bool:
    """BERT's unified layout from ``rows[at]``: ``# x y z``, that many electrode
    rows, a measurement count, then a ``# a b m n ...`` line.

    The second token line is what makes it ERT: PyGIMLi writes seismic
    travel times in the same layout, under ``# s g t``.
    """
    names = _token_names(rows[at])
    if "x" not in names or not set(names) <= {"x", "y", "z"}:
        return False
    first = at + 1
    block = rows[first:first + n_electrodes]
    if len(block) < n_electrodes or any(
            line.startswith("#") or len(_fields(line)) < len(names)
            or not all(_is_number(f) for f in _fields(line)) for line in block):
        return False
    rest = rows[first + n_electrodes:first + n_electrodes + 2]
    return (len(rest) == 2 and _lone_count(rest[0]) is not None and rest[1].startswith("#")
            and {"a", "b", "m", "n"} <= set(_token_names(rest[1])))


def _survey_layout(rows: List[str], at: int, n_electrodes: int) -> bool:
    """E4D's survey (``.srv``) layout from ``rows[at]``: numbered electrode rows
    ``i x y z [flag]``, a measurement count, then numbered ``i a b m n V ...``.

    The numbering, and no ``#`` token line, is what tells it from BERT's.
    """
    block = rows[at:at + n_electrodes]
    if len(block) < n_electrodes:
        return False
    for number, line in enumerate(block, start=1):
        fields = _fields(line)
        if not (4 <= len(fields) <= 5 and fields[0] == str(number)
                and all(_is_number(f) for f in fields)):
            return False
    rest = rows[at + n_electrodes:at + n_electrodes + 2]
    if len(rest) < 2 or not _lone_count(rest[0]):
        return False
    fields = _fields(rest[1])
    return (len(fields) >= 6 and fields[0] == "1" and _is_number(fields[5])
            and all(_WHOLE.match(f) and 1 <= int(f) <= n_electrodes for f in fields[1:5]))


def _protocol_layout(rows: List[str], at: int, n_measurements: int) -> Optional[str]:
    """R2/R3t protocol, numbered ``i a b m n R ...`` rows under a count.

    Only the column counts that name one reading are taken (ResIPy's protocol
    reader lists them): 6 is DC and 9 IP with errors in 2D; 10 is DC and 13 IP
    with errors in 3D, where each electrode is a string and a number. 7, 8, 11
    and 12 columns are a DC file with errors or an IP file alike.
    """
    first = _fields(rows[at]) if at < len(rows) else []
    width = len(first)
    kind = {6: ("Protocol DC", 4), 9: ("Protocol IP", 4),
            10: ("Protocol DC", 8), 13: ("Protocol IP", 8)}.get(width)
    if kind is None:
        return None
    name, n_electrode_columns = kind
    block = rows[at:at + min(n_measurements, 10)]
    if len(block) < min(n_measurements, 10):
        return None
    for number, line in enumerate(block, start=1):
        fields = _fields(line)
        electrodes = fields[1:1 + n_electrode_columns]
        if (len(fields) != width or fields[0] != str(number)
                or not all(_WHOLE.match(f) and int(f) >= 1 for f in electrodes)
                or not all(_is_number(f) for f in fields)):
            return None
    return name


def _count_prefixed(path, lines: List[str]) -> Optional[str]:
    """BERT, E4D or a protocol file: a file that opens with a count.

    Their second header sits below the electrode table, so past the head of a
    real survey; only a file whose head opens with a count is read that far,
    and never past ``_GUESS_MAX_BYTES``.
    """
    rows = [line.strip() for line in lines if line.strip()]
    start = 0
    while start < len(rows) and rows[start].startswith("#"):
        start += 1                              # BERT allows comments first
    count = _lone_count(rows[start]) if start < len(rows) else None
    if not count:
        return None
    text = _guess_text(path, _GUESS_MAX_BYTES)
    if text is None:
        return None
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    at = start + 1
    if at >= len(rows):
        return None
    if rows[at].startswith("#"):
        return "BERT" if _unified_layout(rows, at, count) else None
    if _survey_layout(rows, at, count):
        return "E4D"
    return _protocol_layout(rows, at, count)


def guess_ert_format(path) -> Optional[str]:
    """The instrument value whose signature the file's first lines carry, or None when unsure.

    A hint for whoever picks the format ("This file looks like DAS-1. Read it as
    DAS-1?"), never a switch: the readers are chosen, not guessed, because
    PyGIMLi's own reader parses several of these formats without an error and
    gets them wrong. A wrong hint is worse than none, so a name is returned
    only for a signature that format's reader keys on, and only when exactly
    one format claims the file.

    The signatures, each the mark a reader (this package's, ResIPy's parsers
    or PyGIMLi's importers) finds the format by:

    * ``"DAS-1"`` - ``#IVersion ... DAS-1``, the ``written by ERTLab DACQ``
      banner, or the ``#elec_start`` section marker.
    * ``"Sting"`` - AGI or SuperSting named in the three header lines and a
      comma-separated ``.stg`` record after them.
    * ``"Syscal"`` - a first-line column header with ``Spa.1`` ... ``Spa.4``, or
      ``xA (m)`` ... ``xN (m)`` with ``VMN (mV)`` and ``IAB (mA)``.
    * ``"ARES"`` - the ``C1[el] C2[el] P1[el] P2[el]`` column legend.
    * ``"Lippmann"`` - a ``.tx0``, by :func:`looks_like_tx0`.
    * ``"Electra"`` - the ``#Total electrodes`` and ``#XYZ`` headings.
    * ``"ResInv"`` - a Res2DInv general-array header, by
      :func:`looks_like_res2dinv_general`.
    * ``"Subsurface Insights"`` - by :func:`looks_like_subsurface_insights`.
    * ``"PRIME/RESIMGR"`` - the ``pt_line_number: pt_calc_res: pt_c1_no: ...``
      column row of a BGS PRIME ``.tab``, by :func:`looks_like_bgs_prime`.
    * ``"BERT"`` - the unified layout: a count, ``# x ...``, that many
      electrodes, a count, ``# a b m n ...``.
    * ``"E4D"`` - E4D's survey layout: a count, numbered ``i x y z [flag]``
      electrode rows, a count, numbered ``i a b m n V ...`` rows. The ``.ohm``
      surveys under ``examples/data/ERT/E4D`` are in it, not in BERT's.
    * ``"Protocol DC"`` / ``"Protocol IP"`` - an R2/R3t protocol file, where its
      column count names one of them.

    ABEM-Lund is never named - its ``.ohm`` and its Terrameter exports carry no
    mark the other formats lack, and the loaders already read a file with its
    look as one - and neither is ``"Custom"``.

    Reads the first 60 lines (16 KB); a count-prefixed file is followed to its
    second header, never past 256 KB, and PRIME's column row is looked for in
    the first 1000 lines, below any electrode table in its header. Never raises: a missing, unreadable or
    binary file gives None.
    """
    try:
        head = _guess_text(path, _GUESS_HEAD_BYTES)
        if not head:
            return None
        lines = head.splitlines()[:_GUESS_HEAD_LINES]
        found = set()
        if looks_like_subsurface_insights(path):
            found.add("Subsurface Insights")
        if looks_like_bgs_prime(path):
            found.add("PRIME/RESIMGR")
        if looks_like_tx0(path, max_lines=_GUESS_HEAD_LINES):
            found.add("Lippmann")
        if looks_like_res2dinv_general(path):
            found.add("ResInv")
        for name, test in (("DAS-1", _is_das1), ("Sting", _is_sting), ("ARES", _is_ares),
                           ("Electra", _is_electra), ("Syscal", _is_syscal)):
            if test(lines):
                found.add(name)
        layout = _count_prefixed(path, lines)
        if layout:
            found.add(layout)
        return found.pop() if len(found) == 1 else None
    except Exception:  # noqa: BLE001 - a hint that cannot be formed is no hint
        return None


#: Fewest electrodes a survey can have: one four-electrode reading needs four.
_MIN_SURVEY_ELECTRODES = 4


def implausible_survey(n_electrodes: int, n_measurements: int) -> Optional[str]:
    """A plain sentence saying why a parsed survey cannot be a real one, else None.

    Fewer than 4 electrodes, or no measurements, is not a survey. It is what a
    reader returns when it was handed the wrong format: the unified
    reader takes a DAS-1 file for one electrode and one measurement without an
    error, and nothing complains until the inversion fails.
    """
    electrodes = max(int(n_electrodes), 0)
    measurements = max(int(n_measurements), 0)
    if electrodes >= _MIN_SURVEY_ELECTRODES and measurements > 0:
        return None

    def counted(n: int, noun: str) -> str:
        return f"no {noun}s" if n == 0 else f"{n} {noun}" + ("" if n == 1 else "s")

    read_as = (f"The file was read as {counted(electrodes, 'electrode')} "
               f"and {counted(measurements, 'measurement')}")
    if electrodes == 0 and measurements == 0:
        return read_as + " — nothing in it was recognised as survey data."
    if electrodes < _MIN_SURVEY_ELECTRODES:
        return read_as + (" — far too few for a survey, which needs at least "
                          f"{_MIN_SURVEY_ELECTRODES} electrodes.")
    return read_as + " — there is nothing to invert."


def _reciprocal_key(frame: pd.DataFrame) -> Tuple[pd.Series, np.ndarray]:
    """A label shared by a measurement and its reciprocal, plus a sign correction.

    Reciprocity says that exchanging the current pair with the potential pair
    leaves the transfer resistance unchanged, so the label has to be invariant
    under that exchange. It also has to survive a pair being written in either
    order, since an operator or an instrument may record (B, A) for (A, B).

    Order within a pair is not free, though. ``R = V_MN / I_AB``, so reversing
    the current pair flips the sign of the current, reversing the potential pair
    flips the sign of the voltage, and either one alone flips the sign of R.
    Sorting the pairs to build the label therefore has to report what it did:
    when an odd number of reversals was applied, the recorded resistance belongs
    to the opposite sign convention and must be negated before two rows are
    compared. Ignoring that turns a perfectly good pair holding R and -R into an
    error of 200 %, and rejects it.

    Returns the label, one integer per distinct quadrupole (pandas groups
    integers far faster than tuples), and the multiplier (+1 or -1) that
    brings each row into the canonical convention.
    """
    quad, sign = _canonical_quadrupoles(frame)
    if not len(quad):
        return pd.Series(np.zeros(0, dtype=np.int64), index=frame.index), sign
    shifted = quad - quad.min()          # pyGIMLi numbers a remote electrode -1
    base = int(shifted.max()) + 1
    if base ** 4 < 2 ** 63:
        # The four electrodes as one number in base ``base``: one per quadrupole.
        number = ((shifted[:, 0] * base + shifted[:, 1]) * base + shifted[:, 2]) * base + shifted[:, 3]
        label = pd.factorize(number)[0]
    else:
        label = np.unique(quad, axis=0, return_inverse=True)[1]
    return pd.Series(np.asarray(label, dtype=np.int64).reshape(-1), index=frame.index), sign


def _canonical_quadrupoles(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Each row's quadrupole as ``_reciprocal_key`` labels it - the lower pair
    first, each pair sorted - and the sign that sorting the pairs implies."""
    current = frame[["a", "b"]].to_numpy(dtype=np.int64)
    potential = frame[["m", "n"]].to_numpy(dtype=np.int64)

    flip_current = current[:, 0] > current[:, 1]
    flip_potential = potential[:, 0] > potential[:, 1]
    current = np.sort(current, axis=1)
    potential = np.sort(potential, axis=1)

    # An odd number of reversals flips the sign; two reversals cancel.
    sign = np.where(flip_current ^ flip_potential, -1.0, 1.0)

    # Exchanging the two pairs is the reciprocal itself and does not touch sign.
    swap = (current[:, 0] > potential[:, 0]) | (
        (current[:, 0] == potential[:, 0]) & (current[:, 1] > potential[:, 1]))
    low = np.where(swap[:, None], potential, current)
    high = np.where(swap[:, None], current, potential)
    return np.column_stack([low, high]).reshape(-1, 4), sign


def _reciprocal_direction(frame: pd.DataFrame) -> np.ndarray:
    """Whether each row was measured with its dipoles exchanged.

    ``_reciprocal_key`` labels a quadrupole with its lower pair first; a row
    whose current pair is that pair is one direction, a row injecting on the
    other pair the reciprocal. Only rows of opposite directions pair.
    """
    current = np.sort(frame[["a", "b"]].to_numpy(dtype=np.int64), axis=1)
    quad, _ = _canonical_quadrupoles(frame)
    return ~(current == quad[:, :2]).all(axis=1)


def reciprocal_errors(
    df: pd.DataFrame,
    max_reciprocal_error: float = 0.05,
    *,
    drop_failed: bool = True,
) -> pd.DataFrame:
    """Pair each measurement with its reciprocal and score the disagreement.

    For a quadrupole measured both ways, the relative reciprocal error is

        e = |R_reciprocal - R_normal| / |(R_reciprocal + R_normal) / 2|

    which is the standard definition in the DC and IP literature (Slater et al.
    2000; Binley and Kemna 2005; Binley and Slater 2020, ch. 6). It is the most
    useful single error estimate a DC survey produces, because it carries
    everything that is not repeatable about the measurement, contact resistance
    and telluric noise included, where a stacking standard deviation carries
    only the scatter within one reading.

    The error is computed on transfer resistance rather than on apparent
    resistivity on purpose: the geometric factor is identical for a pair and for
    its reciprocal, so it cancels, and computing the error before any geometry
    is applied keeps a large geometric factor from inflating the difference.

    Both members of a pair receive the same error, and both receive
    ``reciprocalMean``, the average of the two resistances. That average is the
    better value to invert: the two readings are independent measurements of the
    same quantity, so averaging them halves the variance.

    Only exchanging the current and potential pairs makes a reciprocal. The
    same quadrupole repeated in the same direction is a stack of one
    measurement: repeats are averaged within each direction before the two
    directions are compared, and repeats with no reciprocal stay unpaired.

    A measurement with no reciprocal keeps its row and takes NaN, so a survey
    that was never measured reciprocally passes through unchanged. With
    ``drop_failed`` set, pairs above the threshold are removed; the caller keeps
    the returned frame's index, so a parallel column can be realigned to it.
    """
    if df.empty or not {"a", "b", "m", "n", "resist"}.issubset(df.columns):
        out = df.copy()
        out["reciprocalErrRel"] = np.nan
        out["reciprocalMean"] = pd.to_numeric(out.get("resist"), errors="coerce")
        return out

    out = df.copy()
    key, sign = _reciprocal_key(out)
    # Compare in one sign convention, then report in the row's own convention.
    canonical = pd.to_numeric(out["resist"], errors="coerce") * sign

    # A repeat in the same direction is not a reciprocal: a 1.00 / 1.08 stack
    # would read as a 7.7 % reciprocal error. Stack each direction first, then
    # compare the two directions.
    exchanged = pd.Series(_reciprocal_direction(out), index=out.index)
    stacks = canonical.groupby(2 * key + exchanged.astype(np.int64)).transform("mean")
    normal = stacks.where(~exchanged).groupby(key).transform("mean")
    reverse = stacks.where(exchanged).groupby(key).transform("mean")
    paired = normal.notna() & reverse.notna()
    mean = (normal + reverse) / 2.0

    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.abs(reverse - normal) / np.abs(mean)
    # A pair straddling zero has a mean near zero and an error that says nothing
    # about the measurement, so it is left unscored rather than rejected.
    error = error.where(np.isfinite(error) & paired)
    out["reciprocalErrRel"] = error
    out["reciprocalMean"] = np.where(paired, mean * sign, canonical * sign)

    if drop_failed and np.isfinite(error).any():
        keep = ~(error > float(max_reciprocal_error))    # NaN stays, being unpaired
        out = out.loc[keep]
    return out
