"""Tests for the ERT instrument readers and reciprocal analysis.

The DAS-1 tests run against the real acquisitions under ``examples/data/ERT/DAS``
rather than a fixture, because the point of the reader is that it survives what
an instrument actually writes: failed readings carrying a text message where the
numbers belong, multi-cable electrode addressing, and a column layout that moves
with the acquisition mode.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from PyHydroGeophysX.data_processing.ert_formats import (
    _columns_from_mode,
    _read_directives,
    guess_ert_format,
    implausible_survey,
    parse_das1,
    parse_res2dinv_general,
    parse_sting,
    parse_tx0,
    reciprocal_errors,
)

DAS_DIR = Path(__file__).resolve().parents[1] / "examples" / "data" / "ERT" / "DAS"
DAS_FILES = sorted(DAS_DIR.glob("*.Data"))

pytestmark = pytest.mark.skipif(not DAS_FILES, reason="DAS-1 sample acquisitions absent")


@pytest.mark.parametrize("path", DAS_FILES, ids=lambda p: p.name)
def test_every_sample_acquisition_reads_consistently(path: Path) -> None:
    """Every acquisition addresses the same 56-electrode line, whatever its header.

    November 2017 to May 2018 address cable 9 of a 280-electrode installation;
    August 2018 addresses cable 1 of 112, and its instrument writes ``nan``
    instead of a message where a reading failed. The electrodes a survey
    addresses - the ones electrodes.dat positions, in order - and the readings
    that succeeded must come out right either way.
    """
    raw = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    def records(start, end):
        first = next(i for i, l in enumerate(raw) if l.strip().startswith(start))
        last = next(i for i, l in enumerate(raw) if l.strip().startswith(end))
        return [l for l in raw[first + 1:last] if l.strip() and not l.lstrip().startswith("!")]

    body = records("#data_start", "#data_end")
    failed = [l for l in body if "out of range" in l or "nan" in l.split()]

    elec, df = parse_das1(path)

    assert elec.shape == (len(records("#elec_start", "#elec_end")), 3)
    assert np.isfinite(elec).all()
    used = np.asarray(df.attrs["survey_electrodes"]) - 1
    step = np.diff(elec[used, :2], axis=0)
    assert len(used) == 56 and np.allclose(np.hypot(step[:, 0], step[:, 1]), 1.5)
    assert len(df) == len(body) - len(failed)
    assert np.isfinite(df["resist"]).all()
    assert {"a", "b", "m", "n", "resist", "dev", "ip"} <= set(df.columns)


def test_electrode_indices_address_the_electrode_table() -> None:
    """a/b/m/n are 1-based indices into ``elec``, which is what the callers assume."""
    elec, df = parse_das1(DAS_FILES[0])
    quad = df[["a", "b", "m", "n"]].to_numpy()

    assert quad.min() >= 1
    assert quad.max() <= len(elec)
    # A quadrupole never reuses an electrode in two roles.
    assert all(len(set(row)) == 4 for row in quad)


def test_records_whose_reading_failed_are_dropped() -> None:
    """A failed reading writes a message where the numbers go; it is not a datum."""
    path = DAS_FILES[0]
    raw = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = next(i for i, l in enumerate(raw) if l.strip().startswith("#data_start"))
    end = next(i for i, l in enumerate(raw) if l.strip().startswith("#data_end"))
    body = [l for l in raw[start + 1:end] if l.strip() and not l.lstrip().startswith("!")]
    failed = [l for l in body if "out of range" in l]

    _, df = parse_das1(path)

    assert failed, "this sample is expected to contain failed readings"
    assert len(df) == len(body) - len(failed)
    assert np.isfinite(df["resist"]).all()


def test_the_mode_flags_reproduce_the_written_column_map() -> None:
    """Two independent routes to the layout have to agree where both are available.

    The format can write its layout as ``#..._col`` directives, and it can be
    inferred from the acquisition-mode flags. A file carrying both is the only
    chance to check the inference, so it is worth spending a test on.
    """
    lines = DAS_FILES[0].read_text(encoding="utf-8", errors="ignore").splitlines()
    written = _read_directives(lines)
    inferred = _columns_from_mode(lines)

    for key in ("data_res_col", "data_std_res_col", "data_amp_col",
                "data_ip_wind_col", "data_std_ip_col",
                "data_i_curr_col", "data_contact_r_col"):
        assert inferred[key] == written[key], key


def test_a_file_with_no_electrode_section_is_refused() -> None:
    with pytest.raises(ValueError, match="elec_start"):
        parse_das1(__file__)


def test_the_stacking_error_is_reported_as_a_fraction_too() -> None:
    """``dev`` is in ohm, so a consumer cannot tell its units from its size.

    The stacking standard deviations here reach a few tenths of an ohm, which a
    magnitude test reads as a fraction and therefore as a several-percent error,
    where the true relative error is under 0.1 %. Emitting ``error`` alongside
    removes the guess.
    """
    _, df = parse_das1(DAS_FILES[0])

    assert "error" in df.columns
    np.testing.assert_allclose(
        df["error"], df["dev"].abs() / df["resist"].abs(), rtol=1e-12)
    assert df["error"].median() < 0.01 < df["dev"].abs().max()


# --- reciprocal analysis -----------------------------------------------------

def _pair(a, b, m, n, resist):
    return pd.DataFrame({"a": a, "b": b, "m": m, "n": n, "resist": resist})


_NAN = float("nan")


@pytest.mark.parametrize("df, errors, means", [
    # A strict reciprocal pair scores zero.
    (_pair([1, 3], [2, 4], [3, 1], [4, 2], [100.0, 100.0]), [0.0, 0.0], [100.0, 100.0]),
    # R = V_MN / I_AB, so reversing one pair alone negates R; the pair still pairs.
    (_pair([1, 4], [2, 3], [3, 1], [4, 2], [100.0, -100.0]), [0.0, 0.0], None),
    # Reversing both pairs leaves the sign alone.
    (_pair([1, 4], [2, 3], [3, 2], [4, 1], [100.0, 100.0]), [0.0, 0.0], None),
    # A disagreeing pair is scored by its difference over its mean.
    (_pair([1, 3], [2, 4], [3, 1], [4, 2], [100.0, 120.0]), [20.0 / 110.0] * 2, None),
    # A measurement with no reciprocal passes through unscored.
    (_pair([1], [2], [3], [4], [100.0]), [_NAN], [100.0]),
    # Distinct quadrupoles are never paired with each other.
    (_pair([1, 1], [2, 3], [3, 2], [4, 4], [100.0, 500.0]), [_NAN, _NAN], None),
    # A frame without the needed columns passes through.
    (pd.DataFrame({"a": [1], "b": [2]}), [_NAN], None),
])
def test_reciprocal_pairs_are_scored_or_left_unscored(df, errors, means) -> None:
    out = reciprocal_errors(df, 0.05, drop_failed=False)

    assert len(out) == len(errors)
    np.testing.assert_allclose(out["reciprocalErrRel"].to_numpy(dtype=float), errors)
    if means is not None:
        np.testing.assert_allclose(out["reciprocalMean"].to_numpy(dtype=float), means)


@pytest.mark.parametrize("threshold, kept", [(0.05, 0), (0.25, 2)])
def test_a_disagreeing_pair_is_removed_above_the_threshold(threshold, kept) -> None:
    # A 20 % disagreement fails a 5 % cut and passes a 25 % one.
    df = _pair([1, 3], [2, 4], [3, 1], [4, 2], [100.0, 120.0])

    assert len(reciprocal_errors(df, threshold)) == kept


def test_the_real_survey_pairs_without_collisions() -> None:
    """Every group in the sample is a lone measurement or exactly one pair."""
    _, df = parse_das1(DAS_FILES[0])
    out = reciprocal_errors(df, 0.05, drop_failed=False)
    paired = out["reciprocalErrRel"].notna().sum()

    assert paired % 2 == 0
    assert 0 < paired <= len(out)
    assert out["reciprocalErrRel"].dropna().max() < 0.10


def test_every_quadrupole_of_a_layout_with_a_remote_electrode_keeps_its_own_pair() -> None:
    """All 378 quadrupoles of nine electrodes, one remote (pyGIMLi's -1), each measured
    both ways and disagreeing by its own 2e: a label two quadrupoles shared would
    mix their readings, and their errors would no longer be 2e."""
    pairs = [(p, q) for p in range(-1, 8) for q in range(p + 1, 8)]
    quads = [(*one, *two) for i, one in enumerate(pairs) for two in pairs[i + 1:]
             if not set(one) & set(two)]
    e = 1e-3 * np.arange(1, len(quads) + 1)
    rows = np.array(quads + [(m, n, a, b) for a, b, m, n in quads])
    df = pd.DataFrame(rows, columns=list("abmn")).assign(resist=5.0 * np.concatenate([1 + e, 1 - e]))
    out = reciprocal_errors(df, drop_failed=False)
    np.testing.assert_allclose(out["reciprocalErrRel"].to_numpy(dtype=float), np.tile(2 * e, 2), rtol=1e-12)
    np.testing.assert_allclose(out["reciprocalMean"].to_numpy(dtype=float), 5.0, rtol=1e-12)


# --- Res2DInv general array --------------------------------------------------

RES2DINV_SURFACE = """Demo line
2.0
11
0
Type of measurement (0=app.resistivity,1=resistance)
0
3
0
0
4 0.0 0.0 6.0 0.0 2.0 0.0 4.0 0.0 100.0
4 2.0 0.0 8.0 0.0 4.0 0.0 6.0 0.0 110.0
4 4.0 0.0 10.0 0.0 6.0 0.0 8.0 0.0 120.0
0
0
"""


def test_res2dinv_general_array_recovers_electrodes_from_positions(tmp_path) -> None:
    path = tmp_path / "line.dat"
    path.write_text(RES2DINV_SURFACE, encoding="utf-8")

    elec, df = parse_res2dinv_general(path)

    assert len(df) == 3
    np.testing.assert_allclose(elec[:, 0], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    assert df["a"].tolist() == [1, 2, 3]
    assert df["b"].tolist() == [4, 5, 6]
    assert df["rhoa"].tolist() == [100.0, 110.0, 120.0]
    assert df.attrs["electrode_spacing"] == pytest.approx(2.0)


def test_a_borehole_layout_is_refused_rather_than_flattened(tmp_path) -> None:
    """Two electrodes can share an x below surface, so position stops identifying them."""
    path = tmp_path / "borehole.dat"
    path.write_text(RES2DINV_SURFACE.replace(
        "4 2.0 0.0 8.0 0.0 4.0 0.0 6.0 0.0 110.0",
        "4 2.0 -5.0 8.0 0.0 4.0 0.0 6.0 0.0 110.0"), encoding="utf-8")

    with pytest.raises(ValueError, match="more than one elevation"):
        parse_res2dinv_general(path)


def _general_array(path, *, measurement_type=0, ip=False):
    """Twenty Wenner readings on a 2 m line, written as a Res2DInv general array.

    With measurement type 0 the values are apparent resistivities 100, 101, ...;
    with type 1 they are the transfer resistance of a 100 ohm m half-space at
    a = 2 m, 100 / (4 pi). With ``ip`` each row also carries a chargeability.
    """
    rows = []
    for i in range(20):
        a, m, n, b = (2.0 * (i + k) for k in range(4))
        value = 100.0 / (4 * np.pi) if measurement_type else 100.0 + i
        tail = f" {5.0 + 0.1 * i:.1f}" if ip else ""
        rows.append(f"4 {a} 0 {b} 0 {m} 0 {n} 0 {value:.6f}{tail}")
    header = ["Wenner as general array", "2.0", "11", "0",
              "Type of measurement (0=app. resistivity,1=resistance)",
              str(measurement_type), str(len(rows)), "1", "1" if ip else "0"]
    if ip:
        header += ["Chargeability", "mV/V", "0.12,0.26"]
    path.write_text("\n".join(header + rows + ["0", "0", "0", "0"]) + "\n",
                    encoding="utf-8")
    return path


def test_res2dinv_resistances_come_back_as_resistances(tmp_path) -> None:
    """The line under "Type of measurement" says the values are resistances.

    Read as apparent resistivities regardless, a 100 ohm m ground came back as
    7.96 ohm m - off by each reading's geometric factor - and the loaders pass
    rhoa through as given, so nothing downstream could catch it.
    """
    _, df = parse_res2dinv_general(_general_array(tmp_path / "r.dat", measurement_type=1))

    assert "rhoa" not in df.columns
    np.testing.assert_allclose(df["resist"], 100.0 / (4 * np.pi), rtol=1e-6)


def test_res2dinv_resistances_load_as_the_true_resistivity(tmp_path) -> None:
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.data_processing import ert_data_agent as agent
    from PyHydroGeophysX.data_processing.ert_io import standard_to_pg

    ert = agent._load_ert_embedded_parsers(
        data_file=str(_general_array(tmp_path / "r.dat", measurement_type=1)),
        project_dir=str(tmp_path), instrument="ResInv")
    assert ert.metadata["app_res_source"] == "resistance"
    data = standard_to_pg(ert)      # kept alive: data["rhoa"] is a view into it
    np.testing.assert_allclose(np.asarray(data["rhoa"], dtype=float), 100.0, rtol=1e-5)


def test_res2dinv_ip_values_are_read_as_ip(tmp_path) -> None:
    _, df = parse_res2dinv_general(_general_array(tmp_path / "ip.dat", ip=True))

    assert df["rhoa"].tolist()[:3] == [100.0, 101.0, 102.0]
    np.testing.assert_allclose(df["ip"].iloc[:3], [5.0, 5.1, 5.2])
    assert df.attrs["ip_unit"] == "mV/V"


@pytest.mark.parametrize("ip", [False, True], ids=["dc", "ip"])
@pytest.mark.parametrize("picked", ["ResInv", "ABEM-Lund", "BERT"])
def test_a_general_array_file_is_read_as_one_whatever_was_picked(tmp_path, ip, picked) -> None:
    """Every general-array file carries both marks the ABEM guess looked for.

    The "Type of measurement" header line, and rows opening with 4 - there the
    electrode count. Handed to the ABEM reader, a file with IP came back with
    the chargeability (5.0, 5.1, 5.2) as its apparent resistivity, and one
    without IP loaded on no route at all.
    """
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    path = _general_array(tmp_path / "line.dat", ip=ip)
    assert not agent._looks_like_abem_lund_file(path)

    ert = agent._load_ert_embedded_parsers(
        data_file=str(path), project_dir=str(tmp_path), instrument=picked)

    assert ert.instrument == "ResInv"
    assert [o.app_res for o in ert.observations[:3]] == [100.0, 101.0, 102.0]


def test_the_resipy_route_reads_a_general_array_file_as_one(tmp_path) -> None:
    """With ResIPy installed its own Res2DInv reader takes the file (resistances
    plus k); without it, this package's. Either way the section is the same."""
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.data_processing import ert_data_agent as agent
    from PyHydroGeophysX.data_processing.ert_io import standard_to_pg

    ert = agent.load_ert_resipy(
        project_dir=str(tmp_path / "prj"),
        data_file=str(_general_array(tmp_path / "line.dat", ip=True)),
        instrument="ABEM-Lund")

    assert ert.instrument == "ResInv"
    data = standard_to_pg(ert)      # kept alive: data["rhoa"] is a view into it
    np.testing.assert_allclose(np.asarray(data["rhoa"], dtype=float)[:3],
                               [100.0, 101.0, 102.0], rtol=1e-6)


def test_an_abem_style_export_is_still_recognised(tmp_path) -> None:
    """The guess still stands for the layout the ABEM reader was written for."""
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    path = tmp_path / "abem.dat"
    rows = [f"4 {a} 0 {a + 3} 0 {a + 1} 0 {a + 2} 0 0.1 15.9155 100.0" for a in range(10)]
    path.write_text("Type of measurement\n" + "\n".join(rows) + "\n", encoding="utf-8")

    assert agent._looks_like_abem_lund_file(path)


# --- tx0 (Lippmann 4-Point Light) --------------------------------------------

# The legend is the real one. It names "n" twice: the N electrode at column 4,
# and the stack count ten columns later. That collision is the whole reason this
# fixture exists, so the stack column is given a value (7) that could never be a
# plausible N for these quadrupoles.
TX0 = """* Data file >demo.tx0<  * 1/1/2024
* Measuring device * type = LGM 4-Point Light 10W
* Electrode positions ******************************************************
* Electrode [  1] x y z (m) =       0.000       0.000       0.000
* Electrode [  2] x y z (m) =       1.000       0.000      -0.100
* Electrode [  3] x y z (m) =       2.000       0.000      -0.200
* Electrode [  4] x y z (m) =       3.000       0.000      -0.300
* Electrode [  5] x y z (m) =       4.000       0.000      -0.400
* Electrode [  6] x y z (m) =       5.000       0.000      -0.500
* num    A    B    M    N        I         U      dU       U90    dU90       rho     phi     f   n nAB
*                               mA        mV       %        mV       %      Ohmm    mrad    Hz   -   -
    1    1    4    2    3   0.1000  55.71550   0.500   3.18665   0.079  3500.708  57.195  2.50   7   1
    2    2    5    3    4   0.1000  90.33770   1.000  -1.29470   4.850  5676.085 -14.332  2.50   7   1
    3    3    6    4    5   0.1000  65.22535   2.500   3.56825   1.438  4098.229  54.706  2.50   7   1
* 188 : Sender open I=  1.000 mA
* 188 : U out of range
"""


def test_tx0_reads_geometry_and_measurements(tmp_path) -> None:
    path = tmp_path / "demo.tx0"
    path.write_text(TX0, encoding="utf-8")

    elec, df = parse_tx0(path)

    assert elec.shape == (6, 3)
    np.testing.assert_allclose(elec[:, 0], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_allclose(elec[:, 2], [0.0, -0.1, -0.2, -0.3, -0.4, -0.5])
    assert len(df) == 3             # neither the units row nor the trailing warnings
    assert df["rhoa"].tolist() == [3500.708, 5676.085, 4098.229]
    assert df["ip"].tolist() == [57.195, -14.332, 54.706]


def test_tx0_takes_n_from_the_electrode_column_not_the_stack_count(tmp_path) -> None:
    """The legend names "n" twice; the first one is the electrode.

    Reading the later column instead gives every measurement the same "N", which
    parses cleanly and is entirely wrong.
    """
    path = tmp_path / "demo.tx0"
    path.write_text(TX0, encoding="utf-8")

    _, df = parse_tx0(path)

    assert df["n"].tolist() == [3, 4, 5]
    assert df["n"].nunique() == 3


def test_tx0_reports_the_error_as_a_fraction(tmp_path) -> None:
    """dU is a percentage in the file; a consumer needs a fraction."""
    path = tmp_path / "demo.tx0"
    path.write_text(TX0, encoding="utf-8")

    _, df = parse_tx0(path)

    np.testing.assert_allclose(df["error"], [0.005, 0.010, 0.025])


def test_tx0_without_an_electrode_block_is_refused(tmp_path) -> None:
    path = tmp_path / "bare.tx0"
    path.write_text("\n".join(l for l in TX0.splitlines()
                              if "Electrode [" not in l), encoding="utf-8")

    with pytest.raises(ValueError, match="Electrode"):
        parse_tx0(path)


# --- AGI SuperSting .stg -----------------------------------------------------

#: Four dipole-dipole records on a six-electrode, 6 m line, written the way a
#: SuperSting R8 writes them: three header lines, then record number, mode,
#: date, time, V/I, stacking error, current, apparent resistivity, command file,
#: the four x/y/z triplets, and the acquisition settings as key=value.
#: Electrodes sit at 0, 6, 12, 18 and 24 m. Records 3 and 4 are one reciprocal
#: pair, record 2 is a negative reading, and every apparent resistivity is the
#: resistance times the analytic dipole-dipole factor for that quadrupole.
STG = """Advanced Geosciences, Inc. SuperSting R8-IP Resistivity meter. S/N: SS1006019 Type: 3D
Firmware version: 01.23.75E Survey period: 20260811 Records: 4
Unit: meter
   1,USER   ,20260811,10:15:00, 1.00000E-01,   1,488, 1.13097E+01,LINE1    , 1.80000E+01, 0.00000E+00, 0.00000E+00, 2.40000E+01, 0.00000E+00, 0.00000E+00, 1.20000E+01, 0.00000E+00, 0.00000E+00, 6.00000E+00, 0.00000E+00, 0.00000E+00,Cmd=29,HV=221,Cyk=2,MTime=1.2,Gain=10,Ch=1
   2,USER   ,20260811,10:15:00,-5.00000E-02,   3,488,-2.26195E+01,LINE1    , 1.80000E+01, 0.00000E+00, 0.00000E+00, 2.40000E+01, 0.00000E+00, 0.00000E+00, 6.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00,Cmd=29,HV=221,Cyk=2,MTime=1.2,Gain=20,Ch=2
   3,USER   ,20260811,10:15:12, 1.00000E-01,  12,488, 1.13097E+01,LINE1    , 1.20000E+01, 0.00000E+00, 0.00000E+00, 1.80000E+01, 0.00000E+00, 0.00000E+00, 6.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00,Cmd=37,HV=178,Cyk=2,MTime=1.2,Gain=50,Ch=3
   4,USER   ,20260811,10:15:12, 1.02000E-01,   0,488, 1.15359E+01,LINE1    , 6.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 0.00000E+00, 1.20000E+01, 0.00000E+00, 0.00000E+00, 1.80000E+01, 0.00000E+00, 0.00000E+00,Cmd=37,HV=178,Cyk=2,MTime=1.2,Gain=50,Ch=4
"""


def _sting_east_west(tmp_path):
    """The fixture as written: a line running along x."""
    path = tmp_path / "reference.stg"
    path.write_text(STG, encoding="utf-8")
    return parse_sting(path)


def test_sting_recovers_the_electrode_table_from_the_measurements(tmp_path) -> None:
    """The format writes positions, never an electrode table, so it is rebuilt."""
    path = tmp_path / "line.stg"
    path.write_text(STG, encoding="utf-8")

    elec, df = parse_sting(path)

    assert elec.shape == (5, 3)
    np.testing.assert_allclose(elec[:, 0], [0.0, 6.0, 12.0, 18.0, 24.0])
    quad = df[["a", "b", "m", "n"]].to_numpy()
    assert quad.min() >= 1 and quad.max() <= len(elec)
    # Record 1 is A=18 m, B=24 m, M=12 m, N=6 m on that table.
    assert quad[0].tolist() == [4, 5, 3, 2]


def test_sting_header_lines_are_not_mistaken_for_records(tmp_path) -> None:
    path = tmp_path / "line.stg"
    path.write_text(STG, encoding="utf-8")

    _, df = parse_sting(path)

    assert len(df) == 4 == df.attrs["records_declared"]
    assert df.attrs["lines_skipped"] == 3
    assert df.attrs["unit"] == "meter"


def test_sting_carries_the_instruments_own_geometric_factor(tmp_path) -> None:
    """k = rhoa / R is what the instrument used, and is not the same claim as
    the factor the electrode positions imply."""
    path = tmp_path / "line.stg"
    path.write_text(STG, encoding="utf-8")

    _, df = parse_sting(path)

    np.testing.assert_allclose(df["k"], df["rhoa"] / df["resist"])
    # For record 1 the analytic dipole-dipole factor is 2*pi / (1/6 - 1/12 - 1/12 + 1/18).
    np.testing.assert_allclose(df["k"].iloc[0], 113.097, rtol=1e-4)


def test_sting_reports_the_stacking_error_as_a_fraction_too(tmp_path) -> None:
    """Column 6 is a percentage; a consumer needs the fraction."""
    path = tmp_path / "line.stg"
    path.write_text(STG, encoding="utf-8")

    _, df = parse_sting(path)

    np.testing.assert_allclose(df["error_percent"], [1.0, 3.0, 12.0, 0.0])
    np.testing.assert_allclose(df["error"], [0.01, 0.03, 0.12, 0.0])


def test_sting_keeps_a_negative_reading(tmp_path) -> None:
    """A reversed or noisy reading is a QC decision, not a parse failure."""
    path = tmp_path / "line.stg"
    path.write_text(STG, encoding="utf-8")

    _, df = parse_sting(path)

    assert (df["resist"] < 0).sum() == 1
    assert (df["rhoa"] < 0).sum() == 1


def test_sting_pairs_a_reciprocal_written_as_positions(tmp_path) -> None:
    """Records 3 and 4 are one reciprocal pair, which only works if both map
    onto the same electrode numbers."""
    path = tmp_path / "line.stg"
    path.write_text(STG, encoding="utf-8")

    _, df = parse_sting(path)

    scored = reciprocal_errors(df, max_reciprocal_error=0.5)
    assert np.isfinite(scored["reciprocalErrRel"]).sum() == 2


def test_sting_reads_ip_windows_without_a_column_map(tmp_path) -> None:
    """An IP acquisition appends decay windows after the geometry; a DC one
    appends nothing, and ``ip`` has to exist in both cases."""
    dc_path = tmp_path / "dc.stg"
    dc_path.write_text(STG, encoding="utf-8")
    ip_lines = []
    for line in STG.splitlines():
        if line.startswith(("Advanced", "Firmware", "Unit")):
            ip_lines.append(line)
            continue
        head, settings = line.split(",Cmd=", 1)
        ip_lines.append(f"{head}, 4.500, 3.200, 2.100,Cmd={settings}")
    (tmp_path / "ip.stg").write_text("\n".join(ip_lines), encoding="utf-8")

    _, dc = parse_sting(dc_path)
    _, ip = parse_sting(tmp_path / "ip.stg")

    assert dc["ip"].isna().all()
    assert "ip_1" not in dc.columns
    np.testing.assert_allclose(ip["ip"], 4.5)
    np.testing.assert_allclose(ip["ip_3"], 2.1)
    # The geometry must survive the extra columns untouched.
    assert ip[["a", "b", "m", "n"]].equals(dc[["a", "b", "m", "n"]])


def test_sting_numbers_electrodes_along_the_line_whatever_its_bearing(tmp_path) -> None:
    """A line laid out north-south must get the same numbering as one laid out
    east-west, because the index is only a handle on a position."""
    swapped = []
    for line in STG.splitlines():
        if line.startswith(("Advanced", "Firmware", "Unit")):
            swapped.append(line)
            continue
        head, rest = line.split(",LINE1    ,", 1)
        coords = [c.strip() for c in rest.split(",") if "=" not in c]
        settings = rest[rest.index("Cmd="):]
        flipped = []
        for i in range(0, 12, 3):
            x, y, z = coords[i:i + 3]
            flipped += [y, x, z]          # put the line on the y axis instead
        swapped.append(f"{head},LINE1    , " + ", ".join(flipped) + "," + settings)
    path = tmp_path / "northsouth.stg"
    path.write_text("\n".join(swapped), encoding="utf-8")

    elec, df = parse_sting(path)
    _, reference = _sting_east_west(tmp_path)

    np.testing.assert_allclose(elec[:, 1], [0.0, 6.0, 12.0, 18.0, 24.0])
    assert df[["a", "b", "m", "n"]].equals(reference[["a", "b", "m", "n"]])


def test_a_file_that_is_not_a_sting_export_is_refused(tmp_path) -> None:
    path = tmp_path / "notsting.stg"
    path.write_text("some,other,file\nwith,two,rows\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no SuperSting records"):
        parse_sting(path)


# --- which format a file is in -----------------------------------------------

def test_the_format_hint_names_a_format_only_on_its_signature(tmp_path) -> None:
    """Read as BERT, a DAS-1 file loads as 1 electrode and 1 measurement without
    an error, so the hint has to know it; and a wrong hint is worse than none.

    The E4D example ``.ohm`` files are E4D's numbered survey layout, not BERT's
    unified one, and PyGIMLi's seismic travel times share BERT's layout under a
    ``# s g t`` header, which must not pass for ERT.
    """
    examples = DAS_DIR.parents[1]
    (tmp_path / "survey.stg").write_text(STG, encoding="utf-8")
    (tmp_path / "survey.tx0").write_text(TX0, encoding="utf-8")
    (tmp_path / "junk.bin").write_bytes(bytes(range(256)) * 64)
    expected = {
        DAS_FILES[0]: "DAS-1",
        examples / "ERT" / "Bert" / "fielddataline2.dat": "BERT",
        examples / "ERT" / "E4D" / "2021-10-08_1400.ohm": "E4D",
        tmp_path / "survey.stg": "Sting",
        tmp_path / "survey.tx0": "Lippmann",
        DAS_DIR / "electrodes.dat": None,
        examples / "Seismic" / "srtfieldline2.dat": None,
        tmp_path / "junk.bin": None,
        tmp_path / "missing.dat": None,
    }
    for path, name in expected.items():
        assert guess_ert_format(path) == name, path.name

    assert implausible_survey(1, 1) is not None
    assert implausible_survey(64, 0) is not None
    assert implausible_survey(64, 500) is None


# --- a format with no reader must refuse, not fall through -------------------

def test_the_generic_fallback_does_not_swallow_that_refusal(tmp_path) -> None:
    """A missing reader is a fact about the format, not a parse failure.

    The loader retries a failed parse with the unified reader, which will
    consume almost any whitespace-delimited table and return a quadrupole built
    from the wrong columns. Letting it answer "this format needs ResIPy" turns an
    honest refusal into silent, plausible-looking nonsense, so the refusal has to
    travel through that retry untouched.
    """
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    original = dict(agent._EMBEDDED_PARSER_MAP)
    try:
        agent._EMBEDDED_PARSER_MAP.pop("DAS-1", None)   # pretend it has no reader
        with pytest.raises(NotImplementedError, match="needs ResIPy"):
            agent._load_ert_embedded_parsers(
                data_file=str(DAS_FILES[0]),
                electrode_file=None,
                project_dir=str(tmp_path),
                instrument="DAS-1",
            )
    finally:
        agent._EMBEDDED_PARSER_MAP.clear()
        agent._EMBEDDED_PARSER_MAP.update(original)


def test_the_four_electrode_columns_share_one_numbering(tmp_path) -> None:
    """fielddataline2.dat numbers its electrodes from 0, and only column A has a 0.

    Deciding 0- or 1-based per column would shift A by one and leave B, M and N
    alone, giving readings with coincident electrodes.
    """
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    source = DAS_DIR.parent / "Bert" / "fielddataline2.dat"
    if not source.exists():
        pytest.skip("fielddataline2.dat is not present")
    ert = agent._load_ert_embedded_parsers(
        data_file=str(source), electrode_file=None,
        project_dir=str(tmp_path), instrument="BERT")
    quads = np.array([[o.quad.A, o.quad.B, o.quad.M, o.quad.N] for o in ert.observations])
    assert quads[0].tolist() == [1, 38, 19, 20]        # the file's 0 37 18 19, all shifted
    coincident = ((quads[:, 0] == quads[:, 2]) | (quads[:, 0] == quads[:, 3])
                  | (quads[:, 1] == quads[:, 2]) | (quads[:, 1] == quads[:, 3]))
    assert not coincident.any()


def test_a_bert_file_with_its_own_k_reads_the_resistance_it_was_formed_from(tmp_path) -> None:
    """A BERT file giving apparent resistivity and its own k (a topography-aware
    code's, say): its apparent resistivity is read with that k, kept as k_file,
    so the resistance is rhoa / k with the file's k. ResIPy formed it with
    factors of its own, a flat ground's, and the file's went unused: over a
    2 m hill the resistances were 1.26 times the measured ones."""
    pg = pytest.importorskip("pygimli")
    pytest.importorskip("resipy")
    from PyHydroGeophysX.data_processing.ert_io import load_ert_container

    data = pg.DataContainerERT()
    for x in range(8):
        data.createSensor(pg.Pos(float(x), 0.0, 0.0))
    for quad in ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6), (0, 1, 3, 4)):
        data.createFourPointData(data.size(), *quad)
    own = np.array(pg.core.geometricFactors(data, dim=3)) * np.array([1.0, 1.3, 0.8, 1.1, 0.7])
    resistance = np.array([2.0, 1.5, 1.2, 0.9, 0.4]) * np.sign(own)
    data["k"], data["rhoa"], data["err"] = own, own * resistance, np.full(5, 0.02)
    path = tmp_path / "survey.dat"
    data.save(str(path), "a b m n rhoa k err")

    loaded = load_ert_container(str(path), instrument="BERT")
    np.testing.assert_allclose(np.array(loaded["k_file"]), own, rtol=1e-9)
    np.testing.assert_allclose(np.array(loaded["rhoa"]) / np.array(loaded["k_file"]), resistance,
                               rtol=1e-6)


def test_the_pygimli_fallback_reads_resistances_and_percent_errors(tmp_path) -> None:
    """pyGIMLi lists rhoa, err and k even when a file has none, zero-filled.

    A resistance-only file must not read as apparent resistivity of zero, and
    an error column in percent (fielddataline2.dat) must go through the same
    percent check the embedded parsers apply. This is the route that file takes
    whenever ResIPy is installed, because ResIPy cannot parse it.
    """
    from PyHydroGeophysX.data_processing import ert_data_agent as agent
    from PyHydroGeophysX.data_processing.ert_io import standard_to_pg

    pytest.importorskip("pygimli")
    # Twelve electrodes 1 m apart and Wenner quadrupoles: rhoa = 100 Ohm m is a
    # resistance of 100 / (2 pi).
    quads = [(a, a + 3, a + 1, a + 2) for a in range(1, 10)]
    lines = ["12", "# x y z"] + [f"{i:.1f} 0 0" for i in range(12)]
    lines += [str(len(quads)), "# a b m n r err"]
    lines += [f"{a} {b} {m} {n} {100 / (2 * np.pi):.6f} 0.02" for a, b, m, n in quads]
    resistances = tmp_path / "r_only.dat"
    resistances.write_text("\n".join(lines) + "\n")
    ert = agent._load_ert_pygimli(data_file=str(resistances), project_dir=str(tmp_path))
    # Keep the container alive: data["rhoa"] is a view into it, and indexing a
    # temporary left numpy reading freed memory (an access violation).
    data = standard_to_pg(ert)
    assert np.asarray(data["rhoa"], dtype=float) == pytest.approx(100.0, rel=1e-3)

    source = DAS_DIR.parent / "Bert" / "fielddataline2.dat"
    if source.exists():
        ert = agent._load_ert_pygimli(data_file=str(source), project_dir=str(tmp_path))
        assert np.median([o.rel_err for o in ert.observations]) < 0.05


def test_an_electrode_file_for_the_survey_lines_up_with_its_electrodes(tmp_path) -> None:
    """The DAS-1 header lists 280 electrodes on nine cables; the survey uses 56.

    electrodes.dat lists those 56. Its rows go to the electrodes the sequence
    addresses, in order, which is the numbering ResIPy gives them.
    """
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    listed_path = DAS_DIR / "electrodes.dat"
    if not listed_path.exists():
        pytest.skip("electrodes.dat is not present")
    listed = np.loadtxt(listed_path)
    _, df = parse_das1(DAS_FILES[0])
    assert len(df.attrs["survey_electrodes"]) == len(listed) == 56

    ert = agent._load_ert_embedded_parsers(
        data_file=str(DAS_FILES[0]), electrode_file=str(listed_path),
        project_dir=str(tmp_path), instrument="DAS-1")

    assert len(ert.electrodes) == 56
    np.testing.assert_allclose([[e.x, e.y, e.z] for e in ert.electrodes], listed)
    quads = np.array([[o.quad.A, o.quad.B, o.quad.M, o.quad.N] for o in ert.observations])
    assert len(quads) == len(df)
    assert quads.min() >= 1 and quads.max() <= 56
    # The first good reading, 009,02 009,05 009,03 009,04: electrodes 2 5 3 4.
    assert quads[0].tolist() == [2, 5, 3, 4]

    # A file that lists neither the table's 280 electrodes nor the survey's 56 is refused.
    short = tmp_path / "ten.dat"
    np.savetxt(short, np.column_stack([np.arange(10.0), np.zeros(10), np.zeros(10)]))
    with pytest.raises(RuntimeError):
        agent._load_ert_embedded_parsers(
            data_file=str(DAS_FILES[0]), electrode_file=str(short),
            project_dir=str(tmp_path), instrument="DAS-1")


def test_the_unified_reader_keeps_an_exponent_without_a_decimal_point(tmp_path) -> None:
    """"2e-05" is one number, not 2 and -5, which would shift every later column.

    pyGIMLi writes the decimal point (2.00000000000000e-05); other writers of
    the format do not.
    """
    from PyHydroGeophysX.data_processing.ert_data_agent import _unified_ert_parser

    path = tmp_path / "exponent.dat"
    path.write_text("4\n# x y z\n0 0 0\n1 0 0\n2 0 0\n3 0 0\n"
                    "1\n# a b m n r err\n1 4 2 3 2e-05 3E-2\n", encoding="utf-8")

    _, df = _unified_ert_parser(path)

    assert df[["a", "b", "m", "n"]].iloc[0].tolist() == [1, 4, 2, 3]
    assert df["resist"].iloc[0] == pytest.approx(2e-05)
    assert df["dev"].iloc[0] == pytest.approx(0.03)


BERT_SURVEY = DAS_DIR.parent / "Bert" / "fielddataline2.dat"


@pytest.mark.parametrize("name, first_line, expected, origin", [
    ("wennerv2_64_sorted_2026_01_12_05_50_38.dat", "", "2026-01-12 05:50:38", "file name"),
    ("site_2026-01-12_05-50-38.dat", "", "2026-01-12 05:50:38", "file name"),
    ("site_20260112_055038.dat", "", "2026-01-12 05:50:38", "file name"),
    ("site_2026-01-12T05-50-38.dat", "", "2026-01-12 05:50:38", "file name"),
    ("site.dat", "# date: 2026-01-12 05:50:38", "2026-01-12 05:50:38", "file header"),
    ("site.dat", "#time=2026-01-12T05:50:38", "2026-01-12 05:50:38", "file header"),
    # Undated: its electrode at x = 36.76100516 used to read as 7610-05-16.
    ("site.dat", "", None, ""),
], ids=["underscores", "recommended", "compact", "iso", "date-line", "time-line", "undated"])
def test_a_survey_is_dated_by_its_name_or_its_first_line(
        tmp_path, name, first_line, expected, origin) -> None:
    """A misread time silently reorders or rescales a time-lapse series.

    The documented forms - a year-first name, or a ``# date:`` line on the first
    line of a BERT file - must date the survey, the line must stay invisible to
    the readers, and a file with neither must stay undated rather than be dated
    by its own numbers.
    """
    from PyHydroGeophysX.data_processing.ert_data_agent import _unified_ert_parser
    from PyHydroGeophysX.data_processing.survey_timing import survey_timing

    path = tmp_path / name
    path.write_text((first_line + "\n" if first_line else "") + BERT_SURVEY.read_text())

    timing = survey_timing([str(path)])
    stamp = timing.timestamps[0]
    assert (stamp.isoformat(sep=" ") if stamp else None) == expected
    assert timing.sources[0] == origin
    if first_line:
        elec, df = _unified_ert_parser(path)
        ref_elec, ref_df = _unified_ert_parser(BERT_SURVEY)
        assert (len(elec), len(df)) == (len(ref_elec), len(ref_df))
        pg_ert = pytest.importorskip("pygimli.physics.ert")
        data, ref = pg_ert.load(str(path), verbose=False), pg_ert.load(str(BERT_SURVEY), verbose=False)
        assert (data.size(), data.sensorCount()) == (ref.size(), ref.sensorCount())


# --- ResIPy is handed the file types it dispatches on ------------------------

@pytest.mark.parametrize("instrument, ftype", [
    ("Protocol DC", "ProtocolDC"), ("Protocol IP", "ProtocolIP"),
    ("ARES", "ARES"), ("ResInv", "ResInv"),
])
def test_resipy_is_handed_the_file_type_it_dispatches_on(
        tmp_path, monkeypatch, instrument, ftype) -> None:
    """Given its GUI labels ("Protocol DC", "ResInv (2D/3D)", "ARES (beta)"),
    ResIPy raised "not implemented yet", so these never reached its parsers."""
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    seen = []

    class StubProject:
        def __init__(self, *args, **kwargs):
            self.surveys = []

        def createSurvey(self, fname=None, ftype=None, **kwargs):
            seen.append(ftype)
            raise RuntimeError("stub: nothing is parsed here")

    monkeypatch.setattr(agent, "_HAS_RESIPY", True)
    monkeypatch.setattr(agent, "Project", StubProject, raising=False)
    monkeypatch.setattr(agent, "_HAS_PYGIMLI", False)      # keep the fallback local
    path = tmp_path / "survey.txt"
    path.write_text("not a survey\n", encoding="utf-8")

    with pytest.raises(Exception):
        agent.load_ert_resipy(project_dir=str(tmp_path / "prj"), data_file=str(path),
                              instrument=instrument)
    assert seen == [ftype]


def test_every_mapped_file_type_is_one_resipy_dispatches_on(tmp_path) -> None:
    survey_module = pytest.importorskip("resipy.Survey")
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    junk = tmp_path / "junk.txt"
    junk.write_text("1 2 3\n", encoding="utf-8")
    for instrument, ftype in agent._FTYPE_MAP.items():
        if instrument in agent._NOT_RESIPY_FTYPES:
            continue
        try:
            survey_module.Survey(str(junk), ftype=ftype)
        except Exception as error:  # noqa: BLE001 - a parse error is expected
            assert "not implemented" not in str(error), (instrument, ftype)


@pytest.mark.parametrize("instrument, data, electrodes", [
    ("E4D", DAS_DIR.parent / "E4D" / "2021-10-08_1400.ohm", None),
    ("DAS-1", DAS_FILES[0] if DAS_FILES else None, DAS_DIR / "electrodes.dat"),
], ids=["e4d", "das1-electrode-file"])
def test_a_survey_built_without_a_resipy_project_reads_as_the_projects(
        tmp_path, monkeypatch, instrument, data, electrodes) -> None:
    """The survey is built without ResIPy's Project, for speed, only where the
    Project would leave it unchanged; the readings must be the Project's own."""
    pytest.importorskip("resipy")
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    built = []
    without_project = agent._survey_without_project

    def recording(*args):
        built.append(without_project(*args))
        return built[-1]

    def load():
        return agent.load_ert_resipy(
            str(tmp_path), str(data), instrument,
            electrode_file=str(electrodes) if electrodes else None)

    monkeypatch.setattr(agent, "_survey_without_project", recording)
    fast = load()
    assert built and built[0] is not None          # it was built without the Project
    monkeypatch.setattr(agent, "_SURVEY_ONLY_FTYPES", ())
    through_project = load()
    assert fast.electrodes == through_project.electrodes
    assert fast.observations == through_project.observations
    assert fast.metadata == through_project.metadata


# --- ABEM-Lund rows give positions --------------------------------------------

def _abem_walk(positions):
    """ABEM rows for a Wenner walk along ``positions``."""
    rows = [f"4 {positions[i]} 0 {positions[i + 3]} 0 {positions[i + 1]} 0 "
            f"{positions[i + 2]} 0 0.1 15.9155 100.0" for i in range(len(positions) - 3)]
    return "Type of measurement\n" + "\n".join(rows) + "\n"


@pytest.mark.parametrize("positions", [
    [p for p in range(25) if p != 11],
    list(range(-5, 19)),
    [2 * p for p in range(24)],
], ids=["one-electrode-missing", "left-of-origin", "2m"])
def test_abem_positions_become_the_right_electrodes(tmp_path, positions) -> None:
    """Handed over as positions, whole metres that fit 1..n were read as indices:
    a 1 m line with one electrode missing came back with 20 of 21 wrong."""
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    path = tmp_path / "abem.dat"
    path.write_text(_abem_walk(positions), encoding="utf-8")

    ert = agent._load_ert_embedded_parsers(
        data_file=str(path), project_dir=str(tmp_path), instrument="ABEM-Lund")

    x = {e.id: e.x for e in ert.electrodes}
    assert len(ert.electrodes) == len(positions)
    got = [(x[o.quad.A], x[o.quad.B], x[o.quad.M], x[o.quad.N]) for o in ert.observations]
    want = [(positions[i], positions[i + 3], positions[i + 1], positions[i + 2])
            for i in range(len(positions) - 3)]
    assert got == [tuple(float(v) for v in quad) for quad in want]


def test_the_abem_reader_keeps_signs_and_exponents(tmp_path) -> None:
    """"-3" read as 3, and "2e-05" as the two numbers 2 and 5."""
    from PyHydroGeophysX.data_processing.ert_data_agent import _abem_lund_parser

    path = tmp_path / "abem.dat"
    path.write_text("Type of measurement\n4 -3 0 0 0 -2 0 -1 0 0.1 2e-05 100.0\n",
                    encoding="utf-8")

    elec, df = _abem_lund_parser(path)

    np.testing.assert_allclose(elec[:, 0], [-3.0, -2.0, -1.0, 0.0])
    assert df[["a", "b", "m", "n"]].iloc[0].tolist() == [1, 4, 2, 3]
    assert df["resist"].iloc[0] == pytest.approx(2e-05)
    assert df["app"].iloc[0] == pytest.approx(100.0)


# --- a reader's refusal is the answer -----------------------------------------

def _das_without_data_marker(tmp_path):
    text = DAS_FILES[0].read_text(encoding="utf-8", errors="ignore")
    path = tmp_path / "broken.Data"
    path.write_text(text.replace("#data_start", "#data_begin"), encoding="utf-8")
    return path


def test_a_chosen_reader_that_refuses_is_not_second_guessed(tmp_path) -> None:
    """Retried with the unified reader, this file loaded as one reading on one
    electrode, and the error naming the missing section was lost."""
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    with pytest.raises(ValueError, match="#data_start") as raised:
        agent._load_ert_embedded_parsers(
            data_file=str(_das_without_data_marker(tmp_path)),
            project_dir=str(tmp_path), instrument="DAS-1")
    assert "BERT" not in str(raised.value)


def test_the_studio_loader_does_not_sweep_past_a_refusal(tmp_path) -> None:
    """Its recovery sweep "auto-recovered" the file above as E4D: one reading."""
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.data_processing.ert_io import load_ert_container

    with pytest.raises(ValueError, match="#data_start"):
        load_ert_container(str(_das_without_data_marker(tmp_path)), instrument="DAS-1")


def test_a_tx0_file_is_not_retried_as_a_converted_table(tmp_path) -> None:
    from PyHydroGeophysX.data_processing.ert_data_agent import _lippmann_parser

    path = tmp_path / "nolegend.tx0"
    path.write_text("\n".join(line for line in TX0.splitlines()
                              if not line.lstrip().startswith("* num")), encoding="utf-8")

    with pytest.raises(ValueError, match="legend"):
        _lippmann_parser(str(path))


def test_the_lippmann_entry_still_reads_a_converted_table(tmp_path) -> None:
    from PyHydroGeophysX.data_processing.ert_data_agent import _lippmann_parser

    path = tmp_path / "converted.dat"
    path.write_text("4\n# x y z\n0 0 0\n1 0 0\n2 0 0\n3 0 0\n1\n# a b m n r\n1 4 2 3 10.0\n",
                    encoding="utf-8")

    _, df = _lippmann_parser(str(path))
    assert df["resist"].tolist() == [10.0]


def _abem_lookalike(path, *, unified_blocks):
    """A file the ABEM guess keys on ("Type of measurement", rows opening with 4)
    whose rows the ABEM reader cannot use; optionally a unified survey too."""
    lines = ["# Type of measurement"]
    if unified_blocks:
        lines += ["4", "# x y z", "0 0 0", "1 0 0", "2 0 0", "3 0 0",
                  "1", "# a b m n r", "1 4 2 3 10.0"]
    lines += ["4 " + " ".join(["x"] * 10)] * 3
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_failed_guess_falls_back_to_the_reader_asked_for(tmp_path) -> None:
    from PyHydroGeophysX.data_processing import ert_data_agent as agent

    path = _abem_lookalike(tmp_path / "guess.dat", unified_blocks=True)
    assert agent._looks_like_abem_lund_file(path)

    ert = agent._load_ert_embedded_parsers(
        data_file=str(path), project_dir=str(tmp_path), instrument="BERT")

    assert ert.instrument == "BERT"
    assert ert.metadata["parser_used"] == "BERT (fallback)"
    assert [o.app_res for o in ert.observations] == [10.0]


# -- a survey written as a forward and a reciprocal file ----------------------------
_WENNER = [(1, 4, 2, 3), (2, 5, 3, 4), (3, 6, 4, 5), (1, 7, 3, 5)]


def _survey(rows, resistance, positions):
    """A container on electrodes at ``positions``; ``rows`` number them 1-based
    in the order of a line from x = 0, as an instrument does."""
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert as pg_ert

    data = pg.DataContainerERT()
    for x in positions:
        data.createSensor(pg.Pos(float(x), 0.0))
    index = {x: i for i, x in enumerate(positions)}
    data.resize(len(rows))
    for column, token in enumerate("abmn"):
        data.set(token, [index[float(row[column] - 1)] for row in rows])
    data.set("r", np.asarray(resistance, dtype=float))
    data.set("k", pg_ert.createGeometricFactors(data, numerical=False))
    data.set("rhoa", np.asarray(data["r"]) * np.asarray(data["k"]))
    data.set("err", np.full(len(rows), 0.05))
    return data


@pytest.mark.parametrize("reversed_electrodes", [False, True], ids=["same", "reversed"])
def test_a_reciprocal_file_joins_its_forward_file_as_one_survey(reversed_electrodes) -> None:
    """The names pair forward and reciprocal files measured minutes apart; a
    reciprocal without its forward file is left out rather than joined to an
    earlier survey; merged, the reciprocal readings land on the forward file's
    electrodes - wherever its own table lists them - and pair with theirs."""
    from PyHydroGeophysX.data_processing.ert_io import merge_reciprocal, reciprocal_scores
    from PyHydroGeophysX.data_processing.survey_timing import reciprocal_pairs, survey_timing
    from PyHydroGeophysX.qt_apps.ert_records import reciprocal_pairing

    names = ["w_sorted_2026_01_12_05_50_38.dat", "w_recip_sorted_2026_01_12_06_12_23.dat",
             "w_sorted_2026_01_12_14_59_22.dat",                     # no reciprocal
             "w_recip_sorted_2026_01_13_20_44_58.dat",               # no forward file
             "w_sorted_2026_01_14_10_36_13.dat", "w_recip_sorted_2026_01_14_10_54_01.dat",
             "w_sorted_2026_01_15_02_55_59.dat", "w_recip_sorted_2026_01_15_03_13_46.dat"]
    found = reciprocal_pairs(names, survey_timing(names).found)
    assert found["pairs"] == [(0, 1), (4, 5), (6, 7)]
    assert found["orphans"] == [3]

    positions = [float(x) for x in range(7)]
    forward = _survey(_WENNER, [10.0, 20.0, 30.0, 40.0], positions)
    # The reciprocal file: current and potential exchanged, one reading missing.
    recip_rows = [(m, n, a, b) for a, b, m, n in _WENNER[:3]]
    reciprocal = _survey(recip_rows, [10.5, 19.0, 30.0],
                         positions[::-1] if reversed_electrodes else positions)
    merged, info = merge_reciprocal(forward, reciprocal)
    assert (info["forward"], info["reciprocal"], info["total"]) == (4, 3, 7)
    assert merged.sensorCount() == 7
    pairing = reciprocal_pairing(reciprocal_scores(merged))
    assert (pairing["pairs"], pairing["unpaired_readings"]) == (3, 1)
    errors = reciprocal_scores(merged)["reciprocalErrRel"].to_numpy()
    np.testing.assert_allclose(errors[[0, 1, 2]], [0.5 / 10.25, 1.0 / 19.5, 0.0])
    assert np.isnan(errors[3])
    np.testing.assert_allclose(np.asarray(merged["k"])[4:], np.asarray(forward["k"])[:3])

    # A field only one file carries (a reader's k_file): pyGIMLi's add() stops
    # on it unless both sides hold it, and it is then dropped and named.
    forward.set("k_file", np.asarray(forward["k"], dtype=float))
    merged, info = merge_reciprocal(forward, reciprocal)
    assert info["dropped_fields"] == ["k_file"] and not merged.haveData("k_file")
    assert merged.size() == 7 and merged.sensorCount() == 7


@pytest.mark.parametrize("floor", [0.0, 0.03])
def test_averaged_pairs_and_the_error_model_give_the_stated_errors(floor) -> None:
    """Check 0 makes each pair one reading - the mean resistance, the pair's
    difference as its error, never below the floor - and the reciprocal error
    model recovers m and b from pairs that follow it and gives every reading
    10**b * R**(m - 1), never below the floor."""
    from PyHydroGeophysX.data_processing.ert_io import (
        average_reciprocal_pairs,
        merge_reciprocal,
        reciprocal_model_errors,
    )
    from PyHydroGeophysX.qt_apps.ert_records import fit_series_error_model

    positions = [float(x) for x in range(7)]
    forward = _survey(_WENNER, [10.0, 20.0, 30.0, 40.0], positions)
    reciprocal = _survey([(m, n, a, b) for a, b, m, n in _WENNER[:3]],
                         [10.5, 19.0, 30.0], positions)
    merged, _info = merge_reciprocal(forward, reciprocal)
    averaged, reciprocal_error, counts = average_reciprocal_pairs(merged, floor=floor)
    assert (counts["pairs"], counts["removed"], counts["kept"]) == (3, 3, 4)
    np.testing.assert_allclose(np.asarray(averaged["r"]), [10.25, 19.5, 30.0, 40.0])
    np.testing.assert_allclose(np.asarray(averaged["rhoa"]) / np.asarray(averaged["k"]),
                               [10.25, 19.5, 30.0, 40.0])
    np.testing.assert_allclose(
        np.asarray(averaged["err"]),
        [max(0.5 / 10.25, floor), max(1.0 / 19.5, floor), max(0.0, floor), 0.05])
    assert np.isnan(reciprocal_error[3])

    m, b = 0.58, -2.18                       # slope and intercept of the error model
    R = np.logspace(-1, 2, 200)
    fit = fit_series_error_model([{"available": True, "scored_pairs": R.size,
                                   "R": R, "dR": 10 ** b * R ** m}])
    # Fitted to the groups' mean R and mean dR, so a curved law moves it slightly.
    assert fit["m"] == pytest.approx(m, abs=0.005) and fit["b"] == pytest.approx(b, abs=0.005)
    errors = reciprocal_model_errors([0.1, 1.0, 100.0, 0.0], m, b, floor)
    np.testing.assert_allclose(errors[:3], np.maximum(10 ** b * np.array([0.1, 1.0, 100.0])
                                                      ** (m - 1.0), floor))
    assert np.isnan(errors[3])

# -- reciprocal error model ------------------------------------------------------
def _reciprocal_qc():
    return dict(min_rhoa=.1, max_rhoa=10000., max_error=20., more_checks=False,
                drop_nonpositive=True, min_voltage=0., min_current=0., max_k=0.,
                max_contact_r=0., max_stack=0., max_reciprocal=5.)


@pytest.mark.parametrize('R,dR', [
    ([], []), ([1, 2], [0, np.nan]), ([1, 2, 3], [.01, .02, .03]),
    (np.ones(30), np.linspace(.01, .03, 30)),     # no spread of resistance to fit across
])
def test_too_few_or_unspread_pairs_give_no_error_model(R, dR):
    from PyHydroGeophysX.qt_apps import ert_records
    assert ert_records.fit_error_model_binned(np.asarray(R, float), np.asarray(dR, float)) is None


def test_fit_to_the_pairs_the_filter_kept_leaves_outliers_out(tmp_path):
    """"Pairs kept by the filter" fits the model without the pairs a check
    removed - a pair goes when either of its readings does - and writing the
    records leaves the pairs as they were."""
    import pandas as pd
    from PyHydroGeophysX.data_processing.ert_formats import reciprocal_errors
    from PyHydroGeophysX.qt_apps import ert_records

    n = 200
    R = np.geomspace(.05, 50., n)
    dR = 10 ** -2.2 * R ** .6 * np.exp(np.random.default_rng(5).normal(0, .2, n))
    outlier = np.arange(n) % 25 == 3
    dR[outlier] = .3 * R[outlier]
    i = np.arange(n)
    frame = pd.DataFrame({'a': np.r_[np.ones(n), 3 + i], 'b': np.r_[2 * np.ones(n), 4 + i],
                          'm': np.r_[3 + i, np.ones(n)], 'n': np.r_[4 + i, 2 * np.ones(n)],
                          'resist': np.r_[R + dR / 2, R - dR / 2]}).astype({k: int for k in 'abmn'})
    scores = reciprocal_errors(frame, drop_failed=False)
    keep = scores['reciprocalErrRel'].to_numpy() <= .05     # the reciprocal-error check
    keep[7] = False                                          # another check drops one reading
    pairing = ert_records.reciprocal_pairing(scores)
    pairing['kept'] = ert_records.reciprocal_pair_kept(scores, keep)
    expected = ~outlier & (i != 7)
    np.testing.assert_array_equal(pairing['kept'], expected)

    kept = ert_records.fit_series_error_model([pairing], 'kept')
    every = ert_records.fit_series_error_model([pairing], 'all')
    reference = ert_records.fit_error_model_binned(R[expected], dR[expected])
    assert kept['m'] == pytest.approx(reference['m']) and kept['b'] == pytest.approx(reference['b'])
    # The outliers lift the all-pairs model; without them the law used to make the data returns.
    assert abs(kept['b'] + 2.2) < .05 < .2 < every['b'] - kept['b'] and abs(kept['m'] - .6) < .05
    assert kept['left_out'] == n - expected.sum() and every['left_out'] == 0

    # Writing the records leaves the pairs as they were: the figure and report
    # describe the errors, they never change them.
    before = (pairing['R'].copy(), pairing['dR'].copy())
    model = dict(m=kept['m'], b=kept['b'], floor=.01)
    report = dict(pairing=pairing, readings=2 * n, kept=int(keep.sum()), checks=[])
    ert_records.write_single_qc_report(tmp_path, source='a.dat', acquired='', reader='BERT',
        qc=_reciprocal_qc(), report=report, error_model='', applied_model=model, fit_to='kept')
    np.testing.assert_array_equal(pairing['R'], before[0])
    np.testing.assert_array_equal(pairing['dR'], before[1])


def test_bgs_prime_tab_reads_roles_units_and_channel_numbers(tmp_path) -> None:
    """A PRIME .tab numbers electrodes by channel, writes potential and current
    in mV and mA and its error in tenths of a percent; ResIPy's reader swapped
    the current and potential electrodes and took the error as a percentage."""
    from PyHydroGeophysX.data_processing import ert_data_agent as agent
    from PyHydroGeophysX.data_processing.ert_formats import parse_bgs_prime

    columns = ("pt_line_number:", "pt_calc_res:", "pt_calc_res_error:", "pt_c1_no:", "pt_c2_no:",
               "pt_p1_no:", "pt_p2_no:", "pt_meas_voltage_mean:", "pt_meas_current_mag:",
               "pt_meas_contact_resistance:", "pt_time:", "pt_error_code:")
    rows = [("1", "13.2831", "5", "113", "116", "114", "115", "200.284", "15.0782", "5302.75",
             "2026-07-25T09:30:59", "0x02"),
            ("2", "7.5", "1", "", "", "118", "120", "90", "12", "6965.7", "2026-07-25T09:31:04", "0x00"),
            ("**Error 3",),
            ("4", "13.30", "8", "114", "115", "113", "116", "199", "14.96", "5310", "2026-07-25T09:31:10",
             "0x04")]
    path = tmp_path / "Site_SEQ_2026-07-25_093054.tab"
    path.write_text("\n".join(
        ["# Prime:\tRX Ver.1.00", "cmd_file:\tSEQ", "set_actual_start_time:\t2026-07-25T09:30:54",
         "set_no_of_meas:\t4",
         "\t".join(("#Units", "Ohm", "Tenths %", "-", "-", "-", "-", "mV", "mA", "Ohm",
                    "YYYY-MM-DDTHH:MM:SS", "-")),
         "data:", "\t".join(columns)] + ["\t".join(row) for row in rows]) + "\n", encoding="utf-8")

    elec, df = parse_bgs_prime(path)
    # Channels 113-120 with 117 and 119 unused: the gap stays a gap.
    np.testing.assert_array_equal(elec[:, 0], np.arange(8.0))
    assert df[["a", "b", "m", "n"]].values.tolist() == [[1, 4, 2, 3], [1, 4, 6, 8], [2, 3, 1, 4]]
    assert df.attrs["survey_electrodes"] == (1, 2, 3, 4, 6, 8) and df.attrs["error_lines"] == 1
    np.testing.assert_allclose(df["error"], [0.005, 0.001, 0.008])
    np.testing.assert_allclose(df["u"], [0.200284, 0.09, 0.199])
    np.testing.assert_allclose(df["i"], [0.0150782, 0.012, 0.01496])
    np.testing.assert_allclose(df["resist"][:1], df["u"][:1] / df["i"][:1], rtol=1e-5)
    assert df.attrs["acquired"] == "2026-07-25T09:30:54" and df["ip"].isna().all()
    assert guess_ert_format(path) == "PRIME/RESIMGR"

    # Picked as another format, the file still goes to this reader.
    std = agent.load_ert_resipy(project_dir=str(tmp_path / "prj"), data_file=str(path),
                                instrument="BERT")
    assert std.instrument == "PRIME/RESIMGR" and len(std.electrodes) == 8
    assert std.observations[0].quad == agent.Quadruplet(1, 4, 2, 3)


def test_rustmesh_backend_meshes_like_triangle_without_calling_it() -> None:
    """With PYHYDROGEOPHYSX_MESHER=rustmesh, pyGIMLi's 2D meshes come from
    rustmesh: the boundary appended around a mesh meets it node for node (a
    Steiner node on the shared edges would leave the forward mesh open), the
    markers are Triangle's, and nothing reaches Triangle."""
    pg = pytest.importorskip("pygimli")
    rustmesh = pytest.importorskip("rustmesh")
    import inspect

    import pygimli.meshtools as mt

    from PyHydroGeophysX.core import rustmesh_backend as rb

    # A folder called rustmesh on the path (the rustmesh repository checked out
    # beside this one) imports as an empty namespace package.
    if not hasattr(rustmesh, "triangulate"):
        pytest.skip("rustmesh is not installed")
    if "keep_boundary" not in inspect.signature(rustmesh.triangulate).parameters:
        pytest.skip("rustmesh without keep_boundary")
    inner = pg.createGrid(np.arange(0.0, 20.5, 5.0), np.arange(-10.0, 0.5, 5.0), marker=2)
    world = mt.createWorld(start=[-20, 0], end=[20, -15], layers=[-3], worldMarker=True)
    plc = world + mt.createCircle(pos=[0, -6], radius=2, marker=3, area=0.2)
    triangle = mt.createMesh(plc, quality=33, area=2)
    with rb.rustmesh_meshing():
        appended = mt.appendTriangleBoundary(inner, marker=1, xbound=20, ybound=20, area=2)
        # The plan mesh of a 3D extrusion: appended around a mesh rustmesh made.
        plan = mt.createMesh(mt.createRectangle(start=[0, 0], end=[20, 20], marker=2), quality=34, area=5)
        ring = mt.appendTriangleBoundary(plan, isSubSurface=False, marker=1)
        mesh = mt.createMesh(plc, quality=33, area=2)
        report = rb.last_report()
        with pytest.raises(RuntimeError, match="Triangle is switched off"):
            pg.core.TriangleWrapper(plc)
    assert not rb.is_enabled() and report["call"] >= 2 and report["quality_met"]

    # No node of the appended mesh lies inside an edge of the original grid.
    xy = np.array(appended.positions())[:, :2]
    for b in inner.boundaries():
        if b.outside():
            a, c = np.array(b.node(0).pos())[:2], np.array(b.node(1).pos())[:2]
            t = (xy - a) @ (c - a) / ((c - a) @ (c - a))
            d = np.abs((xy[:, 0] - a[0]) * (c - a)[1] - (xy[:, 1] - a[1]) * (c - a)[0])
            assert not np.any((t > 1e-9) & (t < 1 - 1e-9) & (d < 1e-9))
    assert sum(appended.cellSizes()) == pytest.approx((20 + 2 * 20) * (10 + 20), rel=1e-12)
    assert appended.cellCount() > inner.cellCount() and min(appended.cellSizes()) > 0

    # The whole outline counts as outside, so nothing is meshed twice.
    assert sum(ring.cellSizes()) == pytest.approx((20 + 2 * 10) ** 2, rel=1e-12)

    # Same area, outline, region markers, boundary and node markers as Triangle's mesh.
    assert sum(mesh.cellSizes()) == pytest.approx(sum(triangle.cellSizes()), rel=1e-12)
    outline = [sum(b.size() for b in m.boundaries() if b.outside()) for m in (mesh, triangle)]
    assert outline[0] == pytest.approx(outline[1], rel=1e-12)
    for marks in (lambda m: m.cellMarkers(), lambda m: m.boundaryMarkers(),
                  lambda m: [n.marker() for n in m.nodes()]):
        assert set(np.unique(marks(mesh))) == set(np.unique(marks(triangle)))
    assert report["min_angle"] >= 33.0 - 1e-6


_GRID = [(x, y) for x in (0.0, 15.0, 30.0) for y in (0.0, 7.0, 14.0, 21.0)]


@pytest.mark.parametrize("table, three_d, stretch", [
    ("Cable,Elec,X,Y,Z\n" + "".join(f"1,{i + 1},{x},{y},{100 + 0.1 * x}\n"
                                    for i, (x, y) in enumerate(_GRID)), True, np.sqrt(1.01)),
    ("Cable,Elec,X,Y,Z\n" + "".join(f"1,{i + 1},{x},{y},211\n"
                                    for i, (x, y) in enumerate(_GRID)), True, 1.0),
    ("x,z\n" + "".join(f"{x},{100 + 3 * np.sin(x)}\n" for x in range(12)), False, None),
    ("X,Y,Z\n" + "".join(f"{x},{x},{100 + 0.1 * x}\n" for x in range(12)), False, None),
    ("".join(f"{x} {100 + 3 * np.sin(x)} 0\n" for x in range(12)), False, None),
], ids=["grid on a slope", "flat grid off z = 0", "profile", "line in plan", "pygimli profile"])
def test_electrodes_that_cover_an_area_keep_their_y(tmp_path, table, three_d, stretch) -> None:
    """A 3-D survey's electrode file places (x, y, z) and its factors use the
    distances in 3-D, at any elevation; a profile keeps PyGIMLi's
    (x, elevation, 0)."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.data_processing import ert_io

    path = tmp_path / "electrodes.csv"
    path.write_text(table)
    positions, found, _ = ert_io.read_electrode_layout(path)
    assert found is three_d
    data = pg.DataContainerERT()
    for index in range(len(positions)):
        data.createSensor(pg.Pos(float(index), 0.0, 0.0))     # the file's placeholders
    for a in range(len(positions) - 3):
        data.createFourPointData(a, a, a + 1, a + 2, a + 3)
    data["r"] = np.ones(data.size())
    data["k"] = ert_io.analytic_geometric_factors(data)
    data["rhoa"] = data["k"]
    ert_io.place_electrodes(data, path)
    assert np.allclose(np.array(data.sensorPositions()), positions)
    if three_d:
        assert np.ptp(positions[:, 1]) > 0
        # On a plane the factors are those of the plane laid flat at z = 0.
        flat = pg.DataContainerERT(data)
        for index, (x, y, _) in enumerate(positions):
            flat.setSensorPosition(index, pg.Pos(x * stretch, y, 0.0))
        k = ert_io.analytic_geometric_factors(flat)
        assert np.allclose(data["k"], k) and np.allclose(data["rhoa"], k)


def test_em31_readings_keep_their_mode_and_get_positions_only_between_close_fixes(tmp_path):
    """A Geonics EM31 .G31 survey: values, dipole mode and logger time as written;
    a GPS position interpolated in time between fixes, none before the first
    fix or across a gap; an .R31 is read through the .G31 beside it."""
    from PyHydroGeophysX.data_processing.emi import read_geonics_g31

    (tmp_path / "survey.G31").write_text(
        "GP31M W1.08 survey\r\n"
        "L   1        BV1  S A0.2\r\n"
        "T   26/03/2021 10:10:45\r\n"
        "SV10       0.000    56.300     0.068 10:10:48.000\r\n"
        "@,151049.00,4139.89146,N,09135.07016,W,2,12,0.74,10:10:49.000\r\n"
        "SV10       1.000    56.000     0.030 10:10:49.500\r\n"
        "SH10       2.000    55.000    -0.010 10:10:50.000\r\n"
        "@,151051.00,4139.90146,N,09135.08016,W,2,12,0.74,10:10:51.000\r\n"
        "SV10       3.000    57.000     0.100 10:10:52.000\r\n"
        "@,151101.00,4139.95146,N,09135.08016,W,2,12,0.74,10:11:01.000\r\n")
    (tmp_path / "survey.R31").write_bytes(b"EM31MK2 W108GPS2000   1\n")

    survey = read_geonics_g31(tmp_path / "survey.R31")

    assert survey["file"] == "survey.G31"
    assert list(survey["mode"]) == ["V", "V", "H", "V"]
    assert np.allclose(survey["station"], [0, 1, 2, 3])
    assert np.allclose(survey["conductivity"], [56.3, 56.0, 55.0, 57.0])
    assert np.allclose(survey["inphase"], [0.068, 0.030, -0.010, 0.100])
    assert survey["time"][2] == np.datetime64("2021-03-26T10:10:50.000")
    lat = 41 + np.array([np.nan, 39.89396, 39.89646, np.nan]) / 60
    lon = -(91 + np.array([np.nan, 35.07266, 35.07516, np.nan]) / 60)
    assert np.allclose(survey["latitude"], lat, equal_nan=True, rtol=0, atol=1e-10)
    assert np.allclose(survey["longitude"], lon, equal_nan=True, rtol=0, atol=1e-10)
