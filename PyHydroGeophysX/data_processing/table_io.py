"""Lightweight numeric table I/O shared by core and desktop workflows."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
_ARRAY_SUFFIXES = {".npy", ".npz", ".csv", ".txt", ".dat"}

__all__ = [
    "PathLike",
    "ensure_dir",
    "load_2d_array",
    "load_xyz_table",
    "npy_shape",
    "read_electrode_positions",
    "read_electrode_table",
    "read_table",
    "table_header",
    "save_npy_atomic",
    "write_csv",
    "write_json",
    "read_json",
]


def ensure_dir(path: PathLike) -> Path:
    """Create *path* and its parents if needed, then return it."""
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result


def npy_shape(path: PathLike) -> Tuple[int, ...]:
    """Read an ``.npy`` file's shape from its header, without opening the data.

    ``np.load(..., mmap_mode="r")`` is the usual way to ask an array how big it
    is, but a mapping keeps the file open for as long as the array lives, and
    Windows then refuses to let anything overwrite it. Reading the header costs
    one short read, closes immediately, and works even while another process is
    rewriting the file.
    """
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(handle)
        else:
            shape, _, _ = np.lib.format.read_array_header_2_0(handle)
    return tuple(int(value) for value in shape)


def save_npy_atomic(path: PathLike, array: Any) -> Path:
    """Write an ``.npy`` via a sibling temp file, then swap it into place.

    A direct ``np.save`` over an existing result truncates it first, so a write
    that fails part way leaves a corrupt file that still looks like a result.
    Staging keeps the previous file intact on failure and never publishes a
    half-written array.

    This does not defeat a lock: replacing a file another process holds mapped
    still raises, by design. It makes that failure clean rather than destructive.
    """
    import tempfile

    target = Path(path)
    ensure_dir(target.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".partial", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, array)
        os.replace(temporary_name, target)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return target


# ---------------------------------------------------------------------------
# Text tables: encoding, delimiter, preamble and decimal commas
# ---------------------------------------------------------------------------

def _read_text(path: Path) -> str:
    """A text file's contents: UTF-8 (a byte-order mark dropped), else Latin-1.

    Instrument exports write a degree or micro sign in Latin-1, which UTF-8 refuses.
    """
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _sniff_delimiter(text: str, default: Optional[str] = ",") -> Optional[str]:
    """The delimiter that splits the first lines of a table into the same number of fields.

    Comma, semicolon, tab or bar; ``default`` when none does (a one-column
    table, or one split by spaces). When the semicolon splits as many lines as
    the comma it wins: a comma inside a semicolon table is its decimal mark.
    """
    import csv

    lines = [line for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith("#")][:20]
    best, best_score = default, (0, False, 0)
    for delimiter in (",", ";", "\t", "|"):
        try:
            widths = [len(row) for row in csv.reader(lines, delimiter=delimiter)]
        except csv.Error:
            continue
        if not widths:
            continue
        modal = max(set(widths), key=widths.count)
        if modal < 2:
            continue
        score = (widths.count(modal), delimiter == ";", modal)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _preamble_lines(text: str, delimiter: str) -> int:
    """How many lines at the top of a file come before its table.

    Instrument exports (a Solinst or Hobo logger file) open with lines of
    "Serial number:, 1081234" before the header. The table starts at the first
    line that has as many fields as most lines of the file; the lines before it
    are skipped when there are two or more of them or the one is a lone title.
    """
    import csv

    rows = []                           # (line number, fields) of the filled lines
    for number, line in enumerate(text.splitlines()):
        if line.strip() and not line.lstrip().startswith("#"):
            try:
                rows.append((number, len(next(csv.reader([line], delimiter=delimiter)))))
            except (csv.Error, StopIteration):
                continue
        if len(rows) >= 200:
            break
    if not rows:
        return 0
    widths = [width for _number, width in rows]
    modal = max(set(widths), key=widths.count)
    first = next(index for index, width in enumerate(widths) if width == modal)
    if first >= 2 or (first == 1 and widths[0] == 1):
        return rows[first][0]
    return 0


#: A whole number, or one written with a decimal comma (and dots between thousands).
_DECIMAL_COMMA = re.compile(r"^[+-]?(\d+|\d{1,3}(\.\d{3})+),\d+$|^[+-]?\d+$")


def _decimal_commas(frame: Any) -> Any:
    """Text columns of numbers written ``617700,5`` (or ``617.700,5``) as numbers.

    Only called for a file whose delimiter is not the comma, where a comma inside a
    value can only be the decimal mark. A column converts when every filled cell
    is such a number; one with a stray word stays as text, and the reader that
    needs numbers reports the cells it cannot read.
    """
    import pandas as pd

    for column in frame.columns:
        # pandas 3 reads text as its ``str`` dtype, earlier versions as object.
        dtype = frame[column].dtype
        if dtype != object and not pd.api.types.is_string_dtype(dtype):
            continue
        cells = frame[column].dropna().astype(str).str.strip()
        cells = cells[cells != ""]
        if cells.empty or not cells.map(lambda cell: bool(_DECIMAL_COMMA.match(cell))).all():
            continue
        if not cells.str.contains(",").any():
            continue
        frame[column] = pd.to_numeric(
            frame[column].astype(str).str.strip().str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False), errors="coerce")
    return frame


def _decimal_number(cell: str) -> float:
    """One cell of a table whose delimiter is not the comma: ``617.700,5`` is 617700.5.

    NumPy 1.x's ``loadtxt`` hands converters bytes, NumPy 2 hands them text.
    """
    if isinstance(cell, bytes):
        cell = cell.decode("latin-1")
    cell = cell.strip()
    if "," in cell and _DECIMAL_COMMA.match(cell):
        cell = cell.replace(".", "").replace(",", ".")
    return float(cell)


def read_table(source: Any, sheet: Any = 0):
    """A pandas DataFrame from a CSV/TXT or XLSX/XLS path, or a DataFrame.

    The delimiter (comma, semicolon, tab or bar) is sniffed; a file that is not
    UTF-8 is read as Latin-1 (instrument exports with a degree sign); numbers
    written with a decimal comma are read in a file whose delimiter is not the
    comma. An empty file raises a ValueError saying so.
    """
    import io

    import pandas as pd

    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet)
    text = _read_text(path)
    if not any(line.strip() and not line.lstrip().startswith("#") for line in text.splitlines()):
        raise ValueError(f"{path.name} is empty: it has no header row.")
    delimiter = _sniff_delimiter(text)
    try:
        frame = pd.read_csv(io.StringIO(text), sep=delimiter, comment="#",
                            skipinitialspace=True, skiprows=_preamble_lines(text, delimiter))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"{path.name} could not be read as a table: {exc}") from exc
    return _decimal_commas(frame) if delimiter != "," else frame


def _number_lines(path: Path) -> Tuple[List[str], Optional[str], Optional[List[str]]]:
    """``(lines, delimiter, header)`` of a numeric text table.

    ``lines`` are its filled, uncommented lines after the header; ``delimiter``
    is the one :func:`_sniff_delimiter` finds, ``None`` for whitespace;
    ``header`` is the first line's fields when every one is a label, else None.
    """
    import csv

    text = _read_text(path)
    lines = [line for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    delimiter = _sniff_delimiter(text, default=None)
    if not lines:
        return lines, delimiter, None
    first = lines[0].split("#", 1)[0]
    fields = next(csv.reader([first], delimiter=delimiter)) if delimiter else first.split()
    number = _decimal_number if delimiter not in (",", None) else float

    def is_number(value: str) -> bool:
        try:
            number(value)
            return True
        except ValueError:
            return False

    # A header must consist entirely of labels. A damaged first measurement
    # (one bad cell beside numeric coordinates) must never be silently skipped.
    if fields and not any(is_number(value) for value in fields):
        return lines[1:], delimiter, [value.strip() for value in fields]
    return lines, delimiter, None


def _load_text_matrix(path: Path) -> np.ndarray:
    """Read numeric tables with an optional header, without dropping columns.

    Read as :func:`read_table` reads a table: the delimiter sniffed (whitespace
    when none of its delimiters splits the lines), Latin-1 when the file is not
    UTF-8, and decimal commas in a table whose delimiter is not the comma.
    """
    import io

    lines, delimiter, header = _number_lines(path)
    if not lines:
        raise ValueError(f"'{path.name}' contains a header but no numeric rows." if header
                         else f"'{path.name}' contains no numeric rows.")
    # Only a table that has a comma in it pays for parsing cell by cell.
    decimal = delimiter not in (",", None) and any("," in line for line in lines)
    try:
        return np.loadtxt(io.StringIO("\n".join(lines)), delimiter=delimiter,
                          quotechar='"', ndmin=2,
                          converters=_decimal_number if decimal else None)
    except ValueError as exc:
        raise ValueError(f"Could not parse numeric table '{path.name}': {exc}") from exc


def load_2d_array(path: PathLike) -> np.ndarray:
    """Load an array from NPY, NPZ, CSV, TXT, or DAT input."""
    source = Path(path)
    if not source.exists():
        raise ValueError(f"File not found: {source}")
    suffix = source.suffix.lower()
    if suffix == ".npy":
        try:
            return np.asarray(np.load(source, allow_pickle=False))
        except Exception as exc:
            raise ValueError(f"Failed to read .npy file '{source.name}': {exc}") from exc
    if suffix == ".npz":
        try:
            with np.load(source, allow_pickle=False) as data:
                if not data.files:
                    raise ValueError(f"'{source.name}' is an empty .npz archive.")
                return np.asarray(data[data.files[0]])
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to read .npz file '{source.name}': {exc}") from exc
    if suffix in {".csv", ".txt", ".dat"}:
        return _load_text_matrix(source)
    raise ValueError(
        f"Unsupported file type '{suffix}'. Use one of: "
        f"{', '.join(sorted(_ARRAY_SUFFIXES))}."
    )


def load_xyz_table(path: PathLike, min_cols: int = 2) -> np.ndarray:
    """Load a two-dimensional table with at least *min_cols* columns."""
    array = np.atleast_2d(np.asarray(load_2d_array(path), dtype=float))
    if array.ndim != 2 or array.shape[1] < min_cols:
        raise ValueError(
            f"Expected a table with at least {min_cols} columns, got shape "
            f"{array.shape} from '{Path(path).name}'."
        )
    return array


def table_header(path: PathLike) -> Optional[list]:
    """The header row of a text table, or None when it has none.

    Found the way :func:`load_2d_array` finds it - the first non-comment line,
    the same delimiter, a header only when every field is a label - so each
    name lines up with the column the table is returned with.
    """
    source = Path(path)
    if source.suffix.lower() in {".npy", ".npz"}:
        return None
    try:
        return _number_lines(source)[2]
    except OSError:
        return None


#: Header words that name an electrode's elevation.
_ELEVATION_NAMES = ("z", "elevation", "elev", "height", "altitude")


def read_electrode_table(path: PathLike) -> Tuple[np.ndarray, np.ndarray, str]:
    """Electrode coordinates from a table, its columns chosen by what they are.

    Returns ``(coords, elevation, how)``. ``coords`` holds the coordinate
    columns in the file's own order - ``(x, elevation)`` for a 2-D line,
    ``(x, y, z)`` otherwise - which is what reading the table by position gives
    for a plain two- or three-column file. ``elevation`` is each electrode's
    height, and ``how`` says which columns were read.

    Vendors lay the table out several ways - ``X,Y,Z,Global ID``, a leading or
    trailing electrode number, plain ``x z`` - and reading columns by position
    would take an ID column as the elevation, or the electrode number as the
    position, without a word. A header decides when there is one. Without one, an
    electrode-number column (1..n) is set aside, and a layout that still cannot
    be told apart is refused rather than guessed. The elevation is the column a
    header names as such; otherwise, of y and z, the one that varies: PyGIMLi
    writes a 2-D line with its elevation in y, and ``ert_io.electrode_elevation``
    reads a loaded survey by the same rule.
    """
    return _electrode_columns(path)[:3]


def read_electrode_positions(path: PathLike) -> Tuple[np.ndarray, bool, str]:
    """``(positions, named, how)``: each electrode's x, y and z from a table.

    ``positions`` is ``(n, 3)``. ``named`` is whether a header row named the y
    and the z column, which makes them coordinates of a volume: a 3-D survey's
    electrodes when they cover an area. Otherwise a table of x and the elevation
    is a line along x at y = 0, and three unnamed columns are taken as x, y, z
    in that order (PyGIMLi writes a line as x, elevation, 0).
    """
    coords, elevation, how, named = _electrode_columns(path)
    if coords.shape[1] == 2:
        coords = np.column_stack([coords[:, 0], np.zeros(len(coords)), elevation])
    return np.asarray(coords[:, :3], dtype=float), bool(named), how


def _electrode_columns(path: PathLike) -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """:func:`read_electrode_table`, and whether a header named y and z."""
    source = Path(path)
    if source.suffix.lower() in _ARRAY_SUFFIXES:
        table = load_xyz_table(source, min_cols=2)
    else:
        # Electrode files come as .xyz, .elec and the like; they are text tables.
        table = np.atleast_2d(_load_text_matrix(source))
        if table.shape[1] < 2:
            raise ValueError(f"'{source.name}' needs at least two columns: x and the elevation.")
    rows, cols = table.shape
    name = source.name
    header = table_header(source)
    if header is not None and len(header) == cols:
        keys = []
        for label in header:
            words = label.lower().replace("(", " ").replace("[", " ").replace("_", " ").split()
            keys.append(words[0] if words else "")
        x_col = keys.index("x") if "x" in keys else None
        y_col = keys.index("y") if "y" in keys else None
        z_col = next((keys.index(key) for key in _ELEVATION_NAMES if key in keys), None)
        if x_col is None or (y_col is None and z_col is None):
            raise ValueError(
                f"{name}: none of its columns ({', '.join(header)}) reads as x and "
                "the elevation. Name them x and z (or elevation) in the header row.")
        # A named elevation is the elevation; a table of x and y alone is a 2-D
        # line written the PyGIMLi way, with y the vertical.
        height = z_col if z_col is not None else y_col
        picked = [x_col, y_col, z_col] if (y_col is not None and z_col is not None) else [x_col, height]
        return (table[:, picked].copy(), table[:, height].copy(),
                f"x from '{header[x_col]}', elevation from '{header[height]}'",
                len(picked) == 3)

    def numbering(col: int) -> bool:
        return rows >= 3 and np.array_equal(table[:, col], np.arange(1, rows + 1))

    first, last = numbering(0), numbering(cols - 1)
    if cols == 3 and first and np.ptp(table[:, 1]) == 0:
        # An "x" after the number that never changes would put every electrode
        # in one place: the first column was x, at 1 m spacing.
        first = False
    picked = None
    if cols == 2:
        picked = [0, 1]
    elif cols in (3, 4) and not (first and last):
        rest = [c for c in range(cols)
                if not ((c == 0 and first) or (c == cols - 1 and last))]
        if len(rest) in (2, 3):              # x and elevation, or x y z
            picked = rest
    if picked is None:
        raise ValueError(
            f"{name}: {cols} columns and no header row, so which of them are x "
            "and the elevation cannot be told. Add a header naming them "
            "(x, y, z or elevation).")
    coords = table[:, picked].copy()
    if coords.shape[1] == 2:
        height = 1
    else:
        height = 1 if np.std(coords[:, 1]) >= np.std(coords[:, 2]) else 2
    columns = [c + 1 for c in picked]
    how = ("x, elevation" if picked == [0, 1] else
           f"x from column {columns[0]}, elevation from column {columns[height]}")
    return coords, coords[:, height].copy(), how, False


def write_csv(
    path: PathLike,
    rows: Sequence[Sequence[Any]],
    header: Optional[Iterable[str]] = None,
) -> Path:
    """Write rows to a CSV file."""
    import csv

    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if header is not None:
            writer.writerow(list(header))
        for row in rows:
            writer.writerow(list(row))
    return target


def write_json(path: PathLike, obj: Any) -> Path:
    """Atomically write a JSON document."""
    import json
    import os
    import tempfile

    target = Path(path)
    ensure_dir(target.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=2, default=str)
        os.replace(temporary_name, target)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return target


def read_json(path: PathLike) -> Optional[dict[str, Any]]:
    """Read JSON, returning ``None`` for a missing or malformed document."""
    import json

    source = Path(path)
    if not source.exists():
        return None
    try:
        with source.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except Exception:
        return None
    return value if isinstance(value, dict) else None
