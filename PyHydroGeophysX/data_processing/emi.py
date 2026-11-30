"""Ground conductivity meter (EMI) surveys: Geonics EM31-MK2 files.

A ground conductivity meter reads one apparent conductivity and one in-phase
value per station, at a fixed coil spacing and frequency (EM31-MK2: 3.66 m,
9.8 kHz). A survey is therefore a map of readings, not a sounding to invert.

The EM31-MK2 logger writes its raw ``.R31`` file; Geonics' DAT31W converts it
to the ASCII ``.G31`` file read here, with the values already in mS/m and ppt::

    GP31M W1.08 03262021                                   logger program, file
    L   1        BV1  S A0.2                               line header
    T   26/03/2021 10:10:45                                date and time (logger clock)
    SV10       0.000    56.300     0.068 10:10:48.790      reading
    @,151049.00,4139.89146,N,09135.07016,W,2,12,0.74,10:10:49.446   GPS fix

A reading gives the dipole mode as its second letter: ``V`` vertical dipole
(coils horizontal coplanar, about 6 m deep) or ``H`` horizontal dipole (coils
vertical coplanar, about 3 m). The letter follows the mode bit of the
instrument's own record in the ``.R31`` file. Then the station, apparent
conductivity (mS/m), in-phase (ppt) and the logger's local time. A GPS fix gives
the GGA time (UTC), latitude and longitude (degrees and minutes), fix quality,
satellites, HDOP and the logger time it arrived at, which is what places it
among the readings.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from PyHydroGeophysX.data_processing import table_io

UNITS = {"conductivity": "mS/m", "inphase": "ppt"}
MODES = {"V": "vertical dipole", "H": "horizontal dipole"}


def _clock(date: Optional[datetime], text: str) -> datetime:
    """``date``'s day at the logger time ``text`` (``HH:MM:SS`` or ``HH:MM:SS.fff``).

    Split by hand: ``strptime`` took two thirds of a long survey's reading time.
    """
    if date is None:
        raise ValueError("A reading comes before the file's date record (T).")
    hours, minutes, seconds = text.split(":")
    h, m, s = int(hours), int(minutes), float(seconds)
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        raise ValueError(f"{text!r} is not a time of day")
    return datetime(date.year, date.month, date.day) + timedelta(hours=h, minutes=m, seconds=s)


def _degrees(value: str, hemisphere: str, width: int) -> float:
    degrees = float(value[:width]) + float(value[width:]) / 60.0
    return -degrees if hemisphere in ("S", "W") else degrees


def _g31_source(path: Path) -> Path:
    """The ``.G31`` file to read for ``path``: itself, or the one beside an ``.R31``."""
    if path.suffix.lower() == ".g31":
        return path
    if path.suffix.lower() == ".r31":
        for sibling in path.parent.glob(path.stem + ".*"):
            if sibling.suffix.lower() == ".g31":
                return sibling
        raise ValueError(
            f"{path.name} is the EM31 logger's raw file. Convert it to "
            f"{path.stem}.G31 with Geonics DAT31W and read that.")
    raise ValueError(f"{path.name} is not a Geonics EM31 file (.G31 or .R31).")


def read_geonics_g31(path: Any, *, max_gps_gap: float = 5.0) -> Dict[str, Any]:
    """Read a Geonics EM31-MK2 ``.G31`` survey.

    Each reading is placed at the GPS position interpolated in time between the
    fixes on either side of it, on the logger clock both carry. A reading
    before the first fix, after the last, or between two fixes more than
    ``max_gps_gap`` seconds apart has no position (NaN) rather than one guessed
    across the gap. Positions are those of the GPS antenna; an offset between
    antenna and instrument is not applied.

    Given an ``.R31`` file, the ``.G31`` beside it is read.

    Returns a dictionary of per-reading arrays - ``line``, ``station``,
    ``mode`` (``'V'`` or ``'H'``), ``conductivity`` (mS/m), ``inphase`` (ppt),
    ``time`` (logger local time), ``longitude``, ``latitude`` and, with pyproj
    installed, ``easting`` and ``northing`` in the WGS 84 UTM zone named by
    ``crs`` - and the GPS fixes themselves under ``gps``.
    """
    source = _g31_source(Path(path))
    date: Optional[datetime] = None
    line = ""
    previous: Optional[datetime] = None
    readings: List[tuple] = []
    fixes: List[tuple] = []
    logger = ""
    with source.open(encoding="ascii", errors="replace") as handle:
        for number, raw in enumerate(handle, 1):
            text = raw.strip()
            if not text:
                continue
            try:
                if text.startswith("GP31"):
                    logger = text
                elif text.startswith("L "):
                    line = text.split()[1] if len(text.split()) > 1 else ""
                elif text.startswith("T "):
                    date = datetime.strptime(" ".join(text.split()[1:3]), "%d/%m/%Y %H:%M:%S")
                    previous = None
                elif text[0] == "S" and text[1:2] in MODES:
                    parts = text.split()
                    when = _clock(date, parts[4])
                    # The clock is a time of day: a survey running past midnight
                    # starts it again.
                    if previous is not None and when < previous - timedelta(hours=12):
                        date += timedelta(days=1)
                        when += timedelta(days=1)
                    previous = when
                    readings.append((line, float(parts[1]), text[1], float(parts[2]),
                                     float(parts[3]), when))
                elif text.startswith("@,"):
                    fields = text.split(",")
                    quality = int(fields[6]) if fields[6] else 0
                    if quality > 0 and fields[2] and fields[4]:
                        when = _clock(date, fields[-1])
                        if previous is not None and when < previous - timedelta(hours=12):
                            when += timedelta(days=1)
                        fixes.append((when, _degrees(fields[2], fields[3], 2),
                                      _degrees(fields[4], fields[5], 3), quality,
                                      float(fields[8]) if fields[8] else np.nan))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{source.name}, line {number}: cannot read {text!r} ({exc}).") from exc
    if not readings:
        raise ValueError(f"{source.name} holds no EM31 readings.")

    time = np.array([r[5] for r in readings], dtype="datetime64[ms]")
    survey: Dict[str, Any] = {
        "instrument": "Geonics EM31-MK2",
        "logger": logger,
        "file": source.name,
        "line": np.array([r[0] for r in readings]),
        "station": np.array([r[1] for r in readings], dtype=float),
        "mode": np.array([r[2] for r in readings]),
        "conductivity": np.array([r[3] for r in readings], dtype=float),
        "inphase": np.array([r[4] for r in readings], dtype=float),
        "time": time,
        "units": dict(UNITS),
    }
    longitude = np.full(time.size, np.nan)
    latitude = np.full(time.size, np.nan)
    if fixes:
        fixes.sort(key=lambda f: f[0])
        fix_time = np.array([f[0] for f in fixes], dtype="datetime64[ms]")
        seconds = (time - fix_time[0]) / np.timedelta64(1, "s")
        fix_seconds = (fix_time - fix_time[0]) / np.timedelta64(1, "s")
        fix_lat = np.array([f[1] for f in fixes])
        fix_lon = np.array([f[2] for f in fixes])
        after = np.searchsorted(fix_seconds, seconds, side="left")
        before = np.clip(np.searchsorted(fix_seconds, seconds, side="right") - 1, 0, None)
        after = np.clip(after, 0, fix_seconds.size - 1)
        placed = ((seconds >= fix_seconds[0]) & (seconds <= fix_seconds[-1])
                  & (fix_seconds[after] - fix_seconds[before] <= max_gps_gap))
        latitude[placed] = np.interp(seconds[placed], fix_seconds, fix_lat)
        longitude[placed] = np.interp(seconds[placed], fix_seconds, fix_lon)
        survey["gps"] = {"time": fix_time, "latitude": fix_lat, "longitude": fix_lon,
                         "quality": np.array([f[3] for f in fixes], dtype=int),
                         "hdop": np.array([f[4] for f in fixes], dtype=float)}
    survey["longitude"], survey["latitude"] = longitude, latitude
    survey["crs"] = None
    if np.isfinite(longitude).any():
        try:
            from pyproj import Transformer
        except ImportError:
            pass
        else:
            zone = int((np.nanmedian(longitude) + 180.0) // 6.0) % 60 + 1
            epsg = (32600 if np.nanmedian(latitude) >= 0 else 32700) + zone
            east, north = Transformer.from_crs(4326, epsg, always_xy=True).transform(
                longitude, latitude)
            survey["easting"] = np.asarray(east, dtype=float)
            survey["northing"] = np.asarray(north, dtype=float)
            survey["crs"] = f"EPSG:{epsg}"
    return survey


def write_emi_csv(survey: Dict[str, Any], path: Any) -> Path:
    """Write a survey from :func:`read_geonics_g31` as one row per reading.

    Columns: line, station, time (ISO 8601, logger clock), mode,
    conductivity_mS_m, inphase_ppt, longitude, latitude and, when the survey
    has them, easting and northing (in ``survey['crs']``). A reading without a
    position leaves those cells empty.
    """
    def cell(value: float) -> Any:
        return "" if not np.isfinite(value) else f"{value:.9g}"

    projected = "easting" in survey
    header = ["line", "station", "time", "mode", "conductivity_mS_m", "inphase_ppt",
              "longitude", "latitude"] + (["easting", "northing"] if projected else [])
    rows = []
    for k in range(survey["station"].size):
        row = [survey["line"][k], f"{survey['station'][k]:g}",
               str(survey["time"][k]), survey["mode"][k],
               cell(survey["conductivity"][k]), cell(survey["inphase"][k]),
               cell(survey["longitude"][k]), cell(survey["latitude"][k])]
        if projected:
            row += [cell(survey["easting"][k]), cell(survey["northing"][k])]
        rows.append(row)
    return table_io.write_csv(path, rows, header)
