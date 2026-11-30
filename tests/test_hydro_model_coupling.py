"""Tests for the hydrologic-model readers and hydro-to-ERT coupling.

* ``MODFLOWWaterContent`` reads each record's value count from its header, so
  it follows a model of any layer count rather than assuming three layers.
* ``hydro_to_ert`` leaves the layer markers of the caller's mesh as they are, so
  the ``model_mesh.bms`` that ``run_hydro_forward`` saves keeps them.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from PyHydroGeophysX.model_output.water_content import MODFLOWWaterContent

_HEADER = np.dtype([
    ("kstp", "<i4"), ("kper", "<i4"), ("pertim", "<f8"), ("totim", "<f8"),
    ("text", "S16"), ("maxbound", "<i4"), ("1", "<i4"), ("11", "<i4"),
])


def _write_water_content(folder, idomain, nlay, n_steps):
    n_cells = int(np.count_nonzero(idomain)) * nlay
    with open(os.path.join(folder, "WaterContent"), "wb") as handle:
        for k in range(n_steps):
            np.array([(k + 1, 1, float(k + 1), 10.0 * (k + 1), b"   WATER-CONTENT",
                       n_cells, 1, 1)], dtype=_HEADER).tofile(handle)
            np.full(n_cells, 0.1 + 0.01 * k).tofile(handle)


@pytest.mark.parametrize("nlay", [1, 2, 5])
def test_timestep_info_follows_the_file_for_any_layer_count(tmp_path, nlay):
    idomain = np.array([[1, 0, 1], [1, 1, 0]])
    _write_water_content(str(tmp_path), idomain, nlay, n_steps=4)
    info = MODFLOWWaterContent(str(tmp_path), idomain).get_timestep_info()
    assert [int(kstp) for kstp, _, _, _ in info] == [1, 2, 3, 4]
    assert [float(totim) for _, _, _, totim in info] == [10.0, 20.0, 30.0, 40.0]


def _write_distinct(folder, idomain, nlay, n_steps):
    """A WaterContent file whose every value says which step, layer and cell it is."""
    n_uzf = int(np.count_nonzero(idomain))
    with open(os.path.join(folder, "WaterContent"), "wb") as handle:
        for k in range(n_steps):
            np.array([(k + 1, 1, float(k + 1), 10.0 * (k + 1), b"   WATER-CONTENT",
                       n_uzf * nlay, 1, 1)], dtype=_HEADER).tofile(handle)
            (1000.0 * k + np.arange(n_uzf * nlay, dtype=float)).tofile(handle)


@pytest.mark.parametrize("nlay", [1, 2, 5])
def test_each_value_lands_on_its_own_layer_and_cell(tmp_path, nlay):
    idomain = np.array([[1, 0, 1], [1, 1, 0]])
    _write_distinct(str(tmp_path), idomain, nlay, n_steps=3)
    reader = MODFLOWWaterContent(str(tmp_path), idomain)
    wc = reader.load_time_range(nlay=nlay)
    assert wc.shape == (3, nlay, 2, 3)
    active = idomain != 0
    for k in range(3):
        for layer in range(nlay):
            # Row-major UZF numbering, a layer's cells after the one above.
            expected = 1000.0 * k + layer * 4 + np.arange(4)
            np.testing.assert_array_equal(wc[k, layer][active], expected)
            assert np.all(np.isnan(wc[k, layer][~active]))
    np.testing.assert_array_equal(reader.load_time_range(1, 3, nlay=nlay), wc[1:3])
    np.testing.assert_array_equal(reader.load_timestep(2, nlay=nlay), wc[2])


def test_a_layer_count_the_file_does_not_hold_is_refused(tmp_path):
    idomain = np.array([[1, 0, 1], [1, 1, 0]])
    _write_distinct(str(tmp_path), idomain, nlay=2, n_steps=2)
    with pytest.raises(ValueError, match="the file has 2 layers"):
        MODFLOWWaterContent(str(tmp_path), idomain).load_time_range()   # nlay=3 default


def test_the_shipped_model_reads_as_the_value_by_value_reader_did():
    folder = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "data", "modflow")
    if not os.path.exists(os.path.join(folder, "WaterContent")):
        pytest.skip("examples/data/modflow is not present")
    reader = MODFLOWWaterContent(folder, np.loadtxt(os.path.join(folder, "id.txt")))
    wc = reader.load_time_range(2, 5)
    # The old reader, one value at a time, for the same three records.
    reference = []
    with open(os.path.join(folder, "WaterContent"), "rb") as handle:
        for record in range(5):
            header = np.fromfile(handle, _HEADER, 1)
            values = np.fromfile(handle, "<f8", int(header["maxbound"][0]))
            if record >= 2:
                grid = np.full((3, reader.nrows, reader.ncols), np.nan)
                for layer in range(3):
                    for n in range(reader.nuzfcells):
                        i, j = reader.iuzno_dict_rev[n]
                        grid[layer, i, j] = values[layer * reader.nuzfcells + n]
                reference.append(grid)
    np.testing.assert_array_equal(wc, np.array(reference))
    info = reader.get_timestep_info()
    assert len(info) == 2922 and float(info[-1][3]) == 2922.0


def test_hydro_to_ert_keeps_the_callers_layer_markers():
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.Hydro_modular.hydro_to_ert import hydro_to_ert

    mesh = pg.createGrid(x=np.linspace(0, 24, 25), y=np.linspace(-8, 0, 9))
    depth = -np.array(mesh.cellCenters())[:, 1]
    markers = np.where(depth < 3, 3, np.where(depth < 6, 0, 2))
    mesh.setCellMarkers(markers)
    n = mesh.cellCount()
    profile = SimpleNamespace(L_profile=np.array([0.0, 24.0]),
                              surface_profile=np.array([0.0, 0.0]))
    data, res = hydro_to_ert(
        water_content=np.full(n, 0.2), porosity=np.full(n, 0.35), mesh=mesh,
        profile_interpolator=profile, layer_idx=[0, 1, 2], structure=None,
        marker_labels=[3, 0, 2], rho_parameters={}, electrode_spacing=1.0,
        num_electrodes=24, noise_level=0.0, seed=0)
    np.testing.assert_array_equal(np.asarray(mesh.cellMarkers()), markers)
    assert res.shape == (n,) and np.all(res > 0)
    assert data.size() > 0


@pytest.mark.parametrize("n_profile, stations", [(219, 24), (220, 24), (50, 7), (24, 24), (5, 8)])
def test_em_and_gravity_get_the_stations_asked_for(n_profile, stations):
    from PyHydroGeophysX.Hydro_modular.hydro_to_geophysics import station_indices

    idx = station_indices(n_profile, stations)
    assert idx.size == min(stations, n_profile)
    assert idx[0] == 0 and idx[-1] == n_profile - 1
    assert np.all(np.diff(idx) > 0)


def test_parflow_bundle_has_the_surface_and_the_north_first_on_its_own_grid(tmp_path):
    # ParFlow's k = 0 is the bottom layer and j = 0 the southern row; read as
    # they were, the section came out upside down, 1 m cells and layers.
    from pathlib import Path

    from PyHydroGeophysX.Hydro_modular.hydro_to_geophysics import extract_profile
    from PyHydroGeophysX.model_output.hydro_bundle import parflow_to_hydro_bundle
    from PyHydroGeophysX.model_output.parflow_output import read_pfb

    src = Path(__file__).resolve().parents[1] / "examples" / "data" / "parflow" / "test2"
    out = Path(parflow_to_hydro_bundle(src, out_dir=tmp_path))
    mask = read_pfb(str(src / "test2.out.mask.pfb")) != 0
    expected = np.where(mask, read_pfb(str(src / "test2.out.satur.00050.pfb"))
                        * read_pfb(str(src / "test2.out.porosity.pfb")), np.nan)
    np.testing.assert_allclose(np.load(out / "Watercontent.npy")[5], expected[::-1, ::-1, :])
    top, bot = np.load(out / "top.npy"), np.load(out / "bot.npy")
    active = mask.any(axis=0)[::-1, :]
    np.testing.assert_allclose((top - bot[0])[active], 10.0)    # dz from the PFB header
    assert np.isnan(bot[:, ~active]).all()
    profile = extract_profile({}, {"hydro_data_dir": str(out), "snapshot_index": 5},
                              [9, 23], [32, 23])
    # 23 cells of the header's dx = 5.04 m, not 23 m.
    assert profile["L_profile"][-1] == pytest.approx(23 * 5.041667, rel=0.01)


def test_a_spread_longer_than_the_line_is_refused(tmp_path):
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.Hydro_modular.hydro_to_geophysics import run_hydro_forward
    from PyHydroGeophysX.model_output.hydro_bundle import write_hydro_bundle

    n = 30
    write_hydro_bundle(tmp_path, np.full((1, 3, n, n), 0.2), np.full((3, n, n), 0.3),
                       np.full((n, n), 10.0), np.stack([np.full((n, n), 9.0 - k) for k in range(3)]))
    params = {"hydro_data_dir": str(tmp_path), "output_dir": str(tmp_path / "out"),
              "ert": {"num_electrodes": 72, "electrode_spacing": 1.0}}
    # 71 m of electrodes on a 20 m line would sit off the end of the model.
    with pytest.raises(ValueError, match="spread"):
        run_hydro_forward({}, params, ["ERT"], [0, 5], [20, 5])


@pytest.mark.parametrize("source", ["mf6", "lpf", "upw", "ss_only"])
def test_modflow_porosity_never_substitutes_specific_storage(tmp_path, monkeypatch, source):
    flopy = pytest.importorskip("flopy")
    from PyHydroGeophysX.model_output.water_content import MODFLOWPorosity

    # Deliberately different physical quantities: sy=.18, ss=1e-5 (1/m).
    sy = np.full((1, 2, 2), .18)
    storage = SimpleNamespace(ss=SimpleNamespace(array=np.full_like(sy, 1e-5)))
    if source != "ss_only":
        storage.sy = SimpleNamespace(array=sy)
    if source == "mf6":
        (tmp_path / "mfsim.nam").touch()
        dis = SimpleNamespace(**{name: SimpleNamespace(data=value)
                                 for name, value in (("nlay", 1), ("nrow", 2), ("ncol", 2))})
        model = SimpleNamespace(get_package=lambda name: {"DIS": dis, "STO": storage}[name])
        simulation = SimpleNamespace(get_model=lambda name: model)
        monkeypatch.setattr(flopy.mf6.MFSimulation, "load", lambda **kwargs: simulation)
    else:
        model = SimpleNamespace(nlay=1, nrow=2, ncol=2, upw=None, lpf=None)
        setattr(model, "upw" if source == "upw" else "lpf", storage)
        monkeypatch.setattr(flopy.modflow.Modflow, "load", lambda *args, **kwargs: model)
    reader = MODFLOWPorosity(str(tmp_path), "aquifer")
    with pytest.warns(RuntimeWarning):
        actual = reader.load_porosity()
    # Retained sy approximation is explicit; ss is NEVER a porosity.
    np.testing.assert_array_equal(actual, np.full_like(sy, .3) if source == "ss_only" else sy)
