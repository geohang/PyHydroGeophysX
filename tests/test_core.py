"""Regression tests for the computations whose failures do not announce themselves.

Each of these once returned numbers that looked plausible and were wrong, or
read a file into the wrong values: a saturation inverse that missed its root,
water mass placed below the model, a data-assimilation schedule that used the
data twice, a Jacobian of a different model than the forward call's, a profile
run backwards that swapped regolith and bedrock, SEG-2 traces decoded at the
wrong width, an E4D mesh left in local coordinates. Optional packages are
guarded per test, so the file runs with the package alone.
"""

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from PyHydroGeophysX.analysis import compute_cumulative_sensitivity, compute_resolution_matrix
from PyHydroGeophysX.assimilation import ESMDA, EnsembleKalmanFilter, HydroGeophysObsOperator
from PyHydroGeophysX.core.hydro_profile import interpolate_layer_samples, sample_profile
from PyHydroGeophysX.core.interpolation import setup_profile_coordinates
from PyHydroGeophysX.petrophysics.monte_carlo import run_petrophysics_monte_carlo
from PyHydroGeophysX.petrophysics.resistivity_models import (
    resistivity_to_porosity, resistivity_to_saturation, resistivity_to_saturation2,
    resistivity_to_water_content,
)
from PyHydroGeophysX.petrophysics.velocity_models import (
    velocity_to_water_content, water_content_to_velocity,
)
from PyHydroGeophysX.uncertainty import linearized_posterior


# --------------------------------------------------------------------------
# Petrophysics
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1.01, 1.1, 1.5, 2., 4., 6.])
@pytest.mark.parametrize("surface", [0., 1e-5, .1])
def test_saturation_inverse_recovers_forward_saturation_and_conductivity(n, surface):
    expected = np.array([1e-20, 1e-10, 1e-5, .01, .2, .8, 1.])
    conductivity = expected**n / 100. + surface * expected**(n - 1)
    actual = resistivity_to_saturation2(1. / conductivity, 100., n, surface)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=0.)
    recovered = actual**n / 100. + surface * actual**(n - 1)
    np.testing.assert_allclose(recovered, conductivity, rtol=2e-12, atol=0.)


@pytest.mark.parametrize("n,surface,rho,expected", [
    (1.5, .1, 1000., .000099998000069997),
    (1.1, .1, 1000., 1e-20),
    (1.5, 1., 1e5, 1e-10),
    (2., 0., 1e12, 1e-5),
])
def test_all_public_routes_solve_the_dry_end(n, surface, rho, expected):
    # phi=.25, m=2, rho_fluid=6.25 gives rhos=100.
    results = [
        resistivity_to_saturation2(rho, 100., n, surface),
        resistivity_to_saturation(rho, .25, 2., 6.25, n, surface),
        resistivity_to_water_content(rho, 100., n, .25, surface) / .25,
    ]
    np.testing.assert_allclose(results, expected, rtol=1e-10, atol=0.)


def test_scalar_and_singleton_return_conventions_are_preserved():
    assert isinstance(resistivity_to_saturation2(400., 100., 2.), float)
    for rho in ([400.], np.array([400.]), np.array(400.)):
        result = resistivity_to_saturation2(rho, 100., 2.)
        assert isinstance(result, np.ndarray) and result.shape == (1,)
        np.testing.assert_allclose(result, [.5])
        assert isinstance(resistivity_to_saturation(rho, .25, 2., 6.25, 2.), float)
        assert isinstance(resistivity_to_water_content(rho, 100., 2., .25), float)
    # One value in a 2-D or 3-D array is still one value.
    for rho in (np.array([[400.]]), np.full((1, 1, 1), 400.)):
        assert isinstance(resistivity_to_saturation(rho, .25, 2., 6.25, 2.), float)
        assert isinstance(resistivity_to_water_content(rho, 100., 2., .25, .001), float)
    assert resistivity_to_saturation2([], 100., 2., .1).shape == (0,)


def test_monte_carlo_parameter_routes_match_known_saturations():
    expected = np.array([[1e-10, .01], [.1, .2], [.5, .8]])
    rho = 1. / (expected**1.5 / 100. + .1 * expected**.5)
    common = dict(marker=3, n=1.5, sigma_sur=.1, porosity=.25)
    for layer in (dict(common, rho_sat=100.), dict(common, m=2., rho_fluid=6.25)):
        result = run_petrophysics_monte_carlo(
            rho, np.full(3, 3), [layer], n_realizations=3,
            return_realizations=True, cell_chunk_size=1)
        assert result["saturation_all"].shape == (3, 3, 2)
        np.testing.assert_allclose(result["saturation_all"], np.tile(expected, (3, 1, 1)), rtol=1e-10)
        np.testing.assert_allclose(result["water_content_all"], result["saturation_all"] * .25)
        for key in ("mean", "p10", "p50", "p90"):
            np.testing.assert_allclose(result["statistics"]["water_content"][key],
                                       expected * .25, rtol=1e-10)


def test_seeded_monte_carlo_matches_the_legacy_converter_in_any_chunking():
    from PyHydroGeophysX.Geophy_modular.ert_to_wc_model import ERTtoWC

    rho = np.array([[1000., 2000.], [4000., 1e5], [100., 1000.]])
    distributions = {"rhos": {"mean": 100., "std": 10.}, "n": {"mean": 1.5, "std": .1},
                     "sigma_sur": {"mean": .1, "std": .01}, "porosity": {"mean": .25, "std": .01}}
    converter = ERTtoWC(None, rho, np.full(3, 3))
    converter.setup_layer_distributions({3: distributions})
    water, saturation, parameters = converter.run_monte_carlo(5, progress_bar=False, seed=42)
    for chunk in (1, 1024):
        result = run_petrophysics_monte_carlo(
            rho, np.full(3, 3), [dict(distributions, marker=3)], n_realizations=5,
            seed=42, return_realizations=True, cell_chunk_size=chunk)
        np.testing.assert_allclose(result["water_content_all"], water, rtol=1e-12)
        np.testing.assert_allclose(result["saturation_all"], saturation, rtol=1e-12)
        for name, value in parameters[3].items():
            np.testing.assert_array_equal(
                result["params_used"][3]["rho_sat" if name == "rhos" else name], value)


def test_the_inversions_uncertainty_propagates_into_the_water_content():
    # Exact parameters, so the spread is the resistivity's alone. Water content
    # is porosity * (rho_sat / rho)^(1/n), so ln(theta) moves by -1/n of ln(rho):
    # with sigma(ln rho) = 0.2 and n = 2, theta is lognormal with s = 0.1. The
    # draws are the same in any chunking, and a cell with no std draws nothing.
    rho = np.array([[400.], [1600.], [6400.]])
    layer = dict(marker=1, rho_sat=100., n=2., sigma_sur=0., porosity=.3)
    runs = [run_petrophysics_monte_carlo(
        rho, np.ones(3), [layer], n_realizations=4000, seed=3, cell_chunk_size=chunk,
        log_resistivity_std=np.array([.2, .2, 0.]), return_realizations=True)
        for chunk in (1, 1024)]
    np.testing.assert_array_equal(runs[0]["water_content_all"], runs[1]["water_content_all"])
    theta = .3 * np.sqrt(100. / rho.ravel())
    s = .1
    expected = theta * np.exp(s ** 2 / 2) * np.sqrt(np.exp(s ** 2) - 1)
    std = runs[0]["statistics"]["water_content"]["std"][:, 0]
    np.testing.assert_allclose(std[:2], expected[:2], rtol=.05)
    assert std[2] < 1e-12 and runs[0]["resistivity_drawn"]


@pytest.mark.parametrize("surface", [0., 1e-3, 1 / 200])
def test_porosity_inverse_is_exact_and_reports_where_no_porosity_exists(surface):
    phi, S, n, m = np.array([.05, .2, .4]), .7, 2., 1.5
    rho = 1. / (phi**m * S**n / 20. + surface * S**(n - 1))
    np.testing.assert_allclose(resistivity_to_porosity(rho, S, m, 20., n, surface), phi, rtol=1e-12)
    if not surface:
        return
    # Surface conduction alone explains resistivity only up to 1/(sigma_sur S**(n-1));
    # above it no porosity exists, and fsolve's starting guess (~0.05) came back.
    beyond = 2. / (surface * S**(n - 1))
    with pytest.warns(RuntimeWarning, match="no porosity"):
        assert np.isnan(resistivity_to_porosity(beyond, S, m, 20., n, surface))
    # The Monte Carlo leaves those draws out of the statistics and counts them.
    layer = dict(marker=1, m=m, rho_fluid=20., n=n, porosity=.3,
                 sigma_sur=dict(mean=surface, std=surface))
    with pytest.warns(RuntimeWarning, match="no Waxman-Smits porosity"):
        result = run_petrophysics_monte_carlo(
            np.r_[rho, beyond], np.ones(4), [layer], products=("porosity",),
            n_realizations=40, saturation_value=S, return_realizations=True)
    draws, stats = result["porosity_all"], result["statistics"]["porosity"]
    assert result["warnings"] and 0 < stats["no_root_fraction"].max() < 1
    np.testing.assert_array_equal(stats["no_root_fraction"], np.isnan(draws).mean(axis=0))
    np.testing.assert_allclose(stats["mean"], np.nanmean(draws, axis=0), rtol=1e-12)
    np.testing.assert_allclose([stats["p10"], stats["p50"], stats["p90"]],
                               np.nanpercentile(draws, [10, 50, 90], axis=0), rtol=1e-12)


@pytest.mark.parametrize("model", ["linear", "wyllie", "raymer"])
def test_velocity_inverse_round_trips_with_variable_porosity(model):
    phi = np.array([.25, .3, .4, .5])
    water = phi * np.array([0., 1. / 3., 2. / 3., 1.])
    velocity = water_content_to_velocity(water, porosity=phi, model=model)
    np.testing.assert_allclose(velocity_to_water_content(velocity, porosity=phi, model=model),
                               water, atol=1e-12)


@pytest.mark.parametrize("matrix", [(36.6, 45., .1), (50., 35., .05), (55., 50., .03),
                                    (20., 8., .5), (36., 30., .01)])
def test_dem_moduli_solved_together_are_the_roots_of_each_cell(matrix):
    """The DEM moduli of every cell are bisected together. They must be the
    roots scipy.optimize.root finds cell by cell, the earlier solve, for wet
    and dry cells, a porosity of zero (the mineral itself) and a high one."""
    from PyHydroGeophysX.petrophysics.velocity_models import (
        DEMModel, _dem_cell_by_root, _dem_coefficients, velDEM)

    bulk, shear, aspect = matrix
    phi = np.array([0., 1e-6, .05, .2, .35, .6, .9])
    sat = np.array([0., 1., .5, .25, 1., .8, 0.])
    k_eff, g_eff, vp = DEMModel().calculate_velocity(phi, sat, bulk, shear, 2650., aspect)
    fluid = 1.99 * sat**3 + .01
    by_root = np.array([_dem_cell_by_root(i, phi[i], fluid[i], bulk, shear,
                                          _dem_coefficients(bulk, shear, aspect))
                        for i in range(phi.size)])
    np.testing.assert_allclose(k_eff, by_root[:, 0], rtol=1e-12)
    np.testing.assert_allclose(g_eff, by_root[:, 1], rtol=1e-12)
    assert k_eff[0] == bulk and g_eff[0] == shear
    np.testing.assert_array_equal(np.stack(velDEM(phi, bulk, shear, 2650., sat, aspect)),
                                  np.stack([k_eff, g_eff, vp]))


@pytest.mark.parametrize("model", ["linear", "wyllie", "raymer"])
@pytest.mark.parametrize("alias", [True, False])
def test_coupling_inverts_the_velocity_model_it_forwards_with(model, alias):
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion.cross_constraints import PetrophysicalCoupling

    params = {"porosity": .3, "velocity_model": "empirical" if alias else model,
              "empirical_model": model}
    wc = np.array([.1, .2])
    forward = PetrophysicalCoupling.water_content_to_all_geophysics(wc, **params)
    result = PetrophysicalCoupling.compare_inversions_to_hydro(
        wc, None, srt_result=SimpleNamespace(final_model=forward["velocity"]), petro_params=params)
    np.testing.assert_allclose(result["srt"]["water_content"], wc, atol=1e-12)


@pytest.mark.parametrize("offset", [1.0, 30.0, -10.0, 1000.0])
@pytest.mark.parametrize("start_day", [100.0, 365.0])
def test_seasonal_temperature_correction_is_relative_to_the_first_survey(offset, start_day):
    from PyHydroGeophysX.petrophysics.temperature import (
        correct_time_lapse_models, temperature_field)

    spec = {"mode": "seasonal", "start_day": start_day}
    times = np.array([0.0, 0.5, 2.0, 30.0])
    depths = [0.0, 0.5, 2.0]
    expected, _ = temperature_field(spec, depths, len(times), days=times)
    actual, _ = temperature_field(spec, depths, len(times), days=times + offset)
    np.testing.assert_allclose(actual, expected)
    models = np.full((len(depths), len(times)), 100.0)
    expected_models, _ = correct_time_lapse_models(models, spec, depths, days=times)
    actual_models, _ = correct_time_lapse_models(models, spec, depths, days=times + offset)
    np.testing.assert_allclose(actual_models, expected_models)


# --------------------------------------------------------------------------
# Gravity from a hydrological model
# --------------------------------------------------------------------------

def test_collinear_layer_samples_are_interpolated_along_their_line():
    x = np.array([0., 10., 20.])
    flat = np.column_stack((x, np.full(3, -5.)))
    query = np.array([[5., -1.], [15., -8.], [-4., -5.], [30., -2.]])
    np.testing.assert_allclose(interpolate_layer_samples(flat, [.1, .3, .2], query),
                               [.2, .25, .1, .2])
    # A single station of several layers is a vertical line.
    column = np.array([[0., -1.], [0., -3.], [0., -5.]])
    np.testing.assert_allclose(interpolate_layer_samples(column, [.3, .2, .1], [[4., -2.]]), [.25])


def test_a_single_flat_layer_runs_the_gravity_forward_model():
    pytest.importorskip("simpeg")
    from PyHydroGeophysX.Hydro_modular.hydro_to_gravity import hydro_to_gravity

    _, clean, _, contrast = hydro_to_gravity(
        np.full((1, 3), .2), np.full((1, 3), .4), [0., -10.],
        mesh_nx=3, mesh_nz=3, noise_level=0)
    # Water in the pores adds mass below the stations: the anomaly is positive
    # (positive down), not the negative SimPEG's upward gz gave.
    assert clean.shape == (3,) and np.all(np.isfinite(clean)) and np.all(clean > 0)
    np.testing.assert_allclose(clean[0], clean[2])   # a symmetric model, a symmetric response
    np.testing.assert_allclose(contrast, 200., rtol=.01)   # 0.2 of water in place of air


def test_a_gravity_body_given_its_density_in_g_per_cc_is_that_body():
    """``density`` (g/cc), the key the joint page's example passes, is the
    body's contrast: it was ignored for the 300 kg/m3 default, so a 0.5 g/cc
    body gave a 0.3 g/cc anomaly. A value no rock has is refused."""
    from PyHydroGeophysX.forward.gravmag import gravity_sphere

    x, y = np.array([0.0, 30.0]), np.zeros(2)
    body = {"z0": 45.0, "radius": 28.0}
    np.testing.assert_allclose(gravity_sphere(x, y, {**body, "density": 0.5}),
                               gravity_sphere(x, y, {**body, "density_contrast": 500.0}))
    with pytest.raises(ValueError):
        gravity_sphere(x, y, {**body, "density": 300.0})


@pytest.mark.parametrize("bottom", [np.full(4, -10.), np.array([-10., -7., -5., -8.])],
                         ids=["flat_bottom", "variable_bottom"])
@pytest.mark.parametrize("reverse", [False, True])
def test_gravity_puts_no_water_mass_below_each_column(monkeypatch, bottom, reverse):
    pytest.importorskip("simpeg")
    from simpeg.potential_fields.gravity.simulation import Simulation3DIntegral

    from PyHydroGeophysX.Hydro_modular.hydro_to_gravity import hydro_to_gravity

    x = np.array([0., 3., 7., 10.])
    captured = {}
    original = Simulation3DIntegral.dpred

    def capture_and_compute(self, model, *args, **kwargs):
        captured["centers"], captured["density"] = self.mesh.cell_centers.copy(), model.copy()
        return original(self, model, *args, **kwargs)

    monkeypatch.setattr(Simulation3DIntegral, "dpred", capture_and_compute)
    order = np.arange(4)[::-1] if reverse else np.arange(4)
    hydro_to_gravity(np.full((2, 4), .2), np.full((2, 4), .4),
                     np.vstack([np.zeros(4), .5 * bottom, bottom])[:, order],
                     station_positions=x[order], mesh_nx=8, mesh_nz=12, noise_level=0.)
    centers, density = captured["centers"], captured["density"]
    outside = (centers[:, 2] < np.interp(centers[:, 0], x, bottom)) | (centers[:, 2] > 0.)
    np.testing.assert_array_equal(density[outside], 0.)
    np.testing.assert_allclose(density[~outside], .2 * (1000. - 1.225) / 1000.)


# --------------------------------------------------------------------------
# Inversion numerics
# --------------------------------------------------------------------------

def _identity():
    return HydroGeophysObsOperator(lambda x: x, lambda x: x)


@pytest.mark.parametrize("n_steps,schedule,valid", [
    (4, [1., 1., 1., 1.], False),   # the data four times over
    (2, [4., 4.], False),           # half of it
    (2, [2., -2.], False),
    (2, [2., np.nan], False),
    (1, [0.], False),
    (3, [2., 4., 4.], True),
    (4, None, True),                # the default: n_steps each
    (4, [9.333, 7., 4., 2.], True),  # the decreasing schedule as usually quoted
    (4, [9.33, 7., 4., 2.], True),   # ... to fewer figures
])
def test_esmda_takes_only_a_schedule_that_uses_the_data_once(n_steps, schedule, valid):
    def build():
        return ESMDA(_identity(), np.eye(1), n_steps=n_steps, inflation_factors=schedule)

    if not valid:
        with pytest.raises(ValueError, match="inflation_factors"):
            build()
    elif schedule is None:
        assert build().inflation_factors == [float(n_steps)] * n_steps
    else:
        assert build().inflation_factors == schedule


@pytest.mark.parametrize("method", ["enkf", "esmda"])
def test_ensemble_update_matches_the_gaussian_posterior(method):
    # Standardized members give exactly zero prior mean and unit sample variance.
    prior = np.random.default_rng(7).normal(size=(1, 20000))
    prior -= prior.mean()
    prior /= prior.std(ddof=1)
    if method == "enkf":
        posterior = EnsembleKalmanFilter(_identity(), np.array([[.25]])).update(
            prior, [2.], rng=np.random.default_rng(42))
    else:
        posterior = ESMDA(_identity(), np.array([[.25]]), n_steps=3,
                          inflation_factors=[2., 4., 4.]).update(
            prior, [2.], rng=np.random.default_rng(42))["ensemble"]
    assert posterior.mean() == pytest.approx(1.6, abs=.015)
    assert posterior.var(ddof=1) == pytest.approx(.2, abs=.01)


def test_correlated_posterior_matches_gaussian_conditioning():
    J = np.array([[1., 2., 0.], [0., 1., 1.]])
    prior = np.array([[3., .5, .2], [.5, 2., .3], [.2, .3, 1.]])
    Cd = np.array([[.4, .1], [.1, .5]])
    expected = prior - prior @ J.T @ np.linalg.solve(Cd + J @ prior @ J.T, J @ prior)
    posterior = linearized_posterior(J, Cd, prior)
    np.testing.assert_allclose(posterior, expected, atol=1e-13)
    assert np.linalg.eigvalsh(prior - posterior).min() > -1e-12


@pytest.mark.parametrize("sparse_wm,alpha,held", [(True, 0., False), (True, .05, True), (False, .05, False)])
def test_regularized_posterior_std_is_the_inverse_precisions_diagonal(sparse_wm, alpha, held):
    """The variances come from the Cholesky factor, inverted in the precision's
    own buffer, without forming the covariance. They have to be the diagonal
    of the inverse of J^T Wd^2 J + lambda (Wm^T Wm + alpha I), over more rows
    than one block of the in-place symmetrisation, held cells given zero."""
    import scipy.sparse as sp

    from PyHydroGeophysX.uncertainty import regularized_posterior_std

    rng = np.random.default_rng(8)
    n, lam = 700, 3.
    J = rng.standard_normal((300, n)) * np.exp(-np.arange(n) / 300.)
    weights = rng.uniform(1., 4., 300)
    differences = sp.diags([np.ones(n - 1), -np.ones(n - 1)], [0, 1], shape=(n - 1, n)).tocsr()
    free = np.ones(n, dtype=bool)
    if held:
        free[::7] = False
    std = regularized_posterior_std(J, weights, differences if sparse_wm else differences.toarray(),
                                    lam, alpha, free=free)
    Jf, Wf = J[:, free], differences[:, free]
    precision = (Jf.T @ (Jf * weights[:, None] ** 2) + lam * (Wf.T @ Wf).toarray()
                 + lam * alpha * np.eye(int(free.sum())))
    np.testing.assert_allclose(std[free], np.sqrt(np.diag(np.linalg.inv(precision))), rtol=1e-9)
    assert np.all(std[~free] == 0.)


def test_resolution_whitens_with_the_transpose_of_a_nonsymmetric_weight():
    J, Wd = np.eye(2), np.array([[1., 1.], [0., 1.]])
    normal = (Wd @ J).T @ (Wd @ J)
    np.testing.assert_allclose(compute_resolution_matrix(J, Wd, 1., 1.),
                               np.linalg.solve(normal + np.eye(2), normal))


def test_cumulative_sensitivity_does_not_cancel_signed_derivatives():
    np.testing.assert_array_equal(
        compute_cumulative_sensitivity([[1., -2., 0.], [-1., 3., 0.]]), [2., 5., 0.])


@pytest.mark.parametrize("sparse", [False, True])
def test_dense_and_sparse_smoothness_matrices_scale_alike(sparse):
    pytest.importorskip("pygimli")
    from scipy.sparse import csr_matrix, issparse

    from PyHydroGeophysX.inversion.cross_constraints import StructuralConstraint

    scale = StructuralConstraint.apply_structural_weights_to_Wm
    Wm = np.array([[1., -1., 0.], [0., 1., -1.]])
    given = csr_matrix(Wm) if sparse else Wm

    def dense(result):
        assert issparse(result) is sparse
        result = result.toarray() if sparse else result
        assert result.dtype == float
        return result

    np.testing.assert_allclose(dense(scale(given, [1., 2., 3.])), [[1., -2., 0.], [0., 2., -3.]])
    np.testing.assert_allclose(dense(scale(given, [2., 5.])), [[2., -2., 0.], [0., 5., -5.]])


@pytest.mark.parametrize("mode", ["direct", "spatial"])
def test_sparse_cross_gradient_operators_equal_the_dense_assembly(mode):
    pg = pytest.importorskip("pygimli")
    from scipy.sparse import csr_matrix, diags, issparse

    from PyHydroGeophysX.inversion.cross_constraints import StructuralConstraint
    from PyHydroGeophysX.inversion.joint_ert_srt import JointERTSRTInversion

    # Graded cells; every neighbourhood spans three non-collinear centres.
    mesh = pg.createGrid(x=30. * np.linspace(0., 1., 31)**1.3, y=-6. * np.linspace(1., 0., 9)**1.5)
    n = mesh.cellCount()
    pairs = np.asarray(StructuralConstraint._cell_neighbors(mesh))
    Wm = csr_matrix((np.tile([1., -1.], len(pairs)),
                     (np.repeat(np.arange(len(pairs)), 2), pairs.ravel())), shape=(len(pairs), n))
    X = StructuralConstraint.build_local_design_matrix(mesh)
    ma = np.sin(X[:, 0] / 2.) + X[:, 1] / 3.
    mb = np.cos(X[:, 0] / 3.) * np.exp(X[:, 1] / 4.)

    # Independent weighted least squares, minimizing ||sqrt(W) (X beta-m)||.
    # The historical dense reference squared W on only one side and therefore
    # reproduced the spatial-mode bug instead of testing the physical gradient.
    if mode == "direct":
        R = (Wm.T @ Wm).toarray()
    else:
        R = np.asarray(pg.utils.covarianceMatrix(mesh, I=[4., 4.]), dtype=float)
    R[np.abs(R) < .01] = 0.
    if mode == "direct":
        R = (R != 0).astype(float)
    B1_ref, B2_ref = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        sqrt_w = np.sqrt(R[i])
        Xbar = np.linalg.lstsq(sqrt_w[:, None] * X, np.diag(sqrt_w), rcond=None)[0][:2]
        g1, g2 = Xbar @ ma, Xbar @ mb
        g1[np.abs(g1) < 1e-8] = 0.
        g2[np.abs(g2) < 1e-8] = 0.
        B1_ref[i] = Xbar[0] * g2[1] - Xbar[1] * g2[0]
        B2_ref[i] = -(Xbar[0] * g1[1] - Xbar[1] * g1[0])

    RCM = StructuralConstraint.build_neighborhood_matrix(
        mesh, Wm=Wm, source="smoothness" if mode == "direct" else "geostat",
        correlation_lengths=(4., 4.), threshold=.01, binarize=mode == "direct")
    assert issparse(RCM)
    np.testing.assert_array_equal(RCM.toarray(), R)
    for given in (RCM, R):
        B1, B2 = StructuralConstraint.build_linearized_cross_gradient_blocks(given, X, ma, mb, mode=mode)
        assert issparse(B1) and issparse(B2)
        for B, ref in ((B1, B1_ref), (B2, B2_ref)):
            np.testing.assert_allclose(B.toarray(), ref, rtol=0., atol=1e-11 * np.abs(ref).max())

    # A pair of affine planes has cross-gradient 2*4-3*(-1) = 11,
    # regardless of offsets, nonuniform neighborhood weights or their scale.
    coordinates = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [2., .5]])
    aa = coordinates @ [2., 3.] + 5
    bb = coordinates @ [-1., 4.] + 7
    for offset in ([0., 0.], [500000., 4500000.]):
        design = np.column_stack([coordinates + offset, np.ones(5)])
        for scale in (1., 17.):
            weights = np.tile([1., .3, .7, .1, .8], (5, 1)) * scale
            first, second = StructuralConstraint.build_linearized_cross_gradient_blocks(
                weights, design, aa, bb, mode=mode)
            np.testing.assert_allclose(first @ aa, 11., atol=1e-11)
            np.testing.assert_allclose(second @ bb, 11., atol=1e-11)
            np.testing.assert_allclose(first @ np.ones(5), 0., atol=1e-11)

    # The stacked system keeps a dense Jacobian dense and the rest sparse.
    inv = object.__new__(JointERTSRTInversion)
    J = np.random.default_rng(0).standard_normal((9, n))
    Wd = diags(np.linspace(1., 2., 9), format="csr")
    d_obs, d_pred = np.ones((9, 1)), np.full((9, 1), 1.1)
    A = inv._stack_system(J, Wd, Wm, B1, ma, 0. * ma, d_pred, d_obs, 10., 80.)[0]
    assert [issparse(block) for block in A.blocks] == [False, True, True]
    np.testing.assert_allclose(
        A.toarray(), np.vstack([Wd @ J, np.sqrt(10.) * Wm.toarray(), np.sqrt(80.) * B1_ref]),
        rtol=0., atol=1e-11 * np.abs(B1_ref).max())


class _LinearForward:
    """Positive, non-diagonal response with an exact physical Jacobian."""

    def __init__(self, size):
        self.matrix = np.eye(size) + 0.1
        self.calls = 0

    def response(self, rho):
        self.calls += 1
        return self.matrix @ np.asarray(rho).ravel()

    def createJacobian(self, rho):
        import pygimli as pg

        self._jacobian = pg.matrix.Matrix(self.matrix)

    def jacobian(self):
        return self._jacobian


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("logs", [
    np.log([0.0005, 0.002, 0.1]),          # below the clipping limit
    np.log([1e5, 2e6, 5e6]),               # above it
    np.array([-1000., 2., 1000.]),
    np.log([20., 100., 300.]),
])
def test_ert_log_jacobian_differentiates_the_forward_calls_model(logs, cached):
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.forward.ert_forward import ertforandjac2, ertforward2

    operator = _LinearForward(len(logs))
    expected, response = ertforward2(operator, logs, None, with_response=True)
    operator.calls = 0
    actual, jacobian, returned = ertforandjac2(
        operator, logs, None, response=response if cached else None, with_response=True)
    assert operator.calls == (0 if cached else 1)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(returned, response)
    step = 1e-5
    columns = [(ertforward2(operator, logs + step * np.eye(len(logs))[i], None)
                - ertforward2(operator, logs - step * np.eye(len(logs))[i], None)) / (2 * step)
               for i in range(len(logs))]
    np.testing.assert_allclose(jacobian, np.column_stack(columns), rtol=2e-6, atol=1e-9)


def test_ert_forward_refuses_a_non_finite_resistivity_model():
    """pyGIMLi models a NaN cell without a word (fielddataline2: every rhoa
    finite) and an infinite one with a printed warning, so each forward entry
    refuses the model before the solve. A NaN water content keeps its NaN
    through the petrophysical clip, which is how one reaches hydro_to_ert."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.forward.ert_forward import (
        ERTForwardModeling, ertforandjac, ertforward2)
    from PyHydroGeophysX.Hydro_modular.hydro_to_ert import hydro_to_ert

    rho = np.array([20., np.nan, np.inf, 300.])
    operator = _LinearForward(len(rho))
    mesh = pg.createGrid(x=np.linspace(0, 12, 13), y=np.linspace(-4, 0, 5))
    forward = ERTForwardModeling(mesh)
    forward.fwd_operator = operator
    water = np.full(mesh.cellCount(), .2)
    water[7] = np.nan
    calls = [
        lambda: forward.forward(rho, log_transform=False),
        lambda: forward.forward_and_jacobian(rho, log_transform=False),
        lambda: ertforandjac(operator, rho, np.log(rho)),
        lambda: ertforward2(operator, np.log(rho), None),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"1 NaN, 1 infinite"):
            call()
    assert operator.calls == 0
    with pytest.raises(ValueError, match=r"1 NaN of its 48 cells"):
        hydro_to_ert(water_content=water, porosity=np.full(mesh.cellCount(), .35), mesh=mesh,
                     profile_interpolator=SimpleNamespace(L_profile=np.array([0., 12.]),
                                                          surface_profile=np.zeros(2)),
                     layer_idx=[0, 1, 2], structure=None, marker_labels=[2, 0, 3],
                     rho_parameters={}, num_electrodes=12, noise_level=0.,
                     mesh_markers=np.full(mesh.cellCount(), 2))


def test_ertforward_updates_only_marker_2_and_keeps_the_rest_in_ohm_m():
    """ertforward passed every cell outside marker 2 as ln(resistivity), a
    100 ohm-m background modelled at 4.6 ohm-m."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.forward.ert_forward import ertforward

    mesh = pg.createGrid(x=np.linspace(0, 4, 5), y=np.linspace(-1, 0, 2))
    mesh.setCellMarkers(np.array([1, 2, 2, 1]))
    operator = _LinearForward(4)
    log_response, model = ertforward(operator, mesh, pg.Vector(4, 100.), np.log([20., 300.]))
    expected = np.array([100., 20., 300., 100.])
    np.testing.assert_allclose(np.array(model), expected)
    np.testing.assert_allclose(log_response, np.log(operator.matrix @ expected))


@pytest.mark.parametrize("change,in_the_run", [
    (None, True), ("readings", True), ("electrodes", True), ("readings", False)])
def test_an_ert_operator_handed_primary_potentials_solves_as_pygimlis_own(change, in_the_run):
    """The operators of one profile take the primary potentials the first one
    worked out, each as a copy of its own. pyGIMLi's core empties the matrix
    it was handed when the operator's data change and solves on with zeros:
    apparent resistivities half off on fielddataline2, with a console warning
    only. So a handed operator is given whole potentials again, during the
    run and after it, whether a response or a Jacobian is asked for first.

    The potentials and the response are compared, not the Jacobian's entries:
    after the tests before this one, pyGIMLi's own operator builds a Jacobian
    with a few entries off in about one build in twenty."""
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.forward._primary_potentials import (
        SharedPotentialERTModelling, shared_primary_potentials)

    x = np.arange(12.)
    survey = ert.createData(elecs=np.column_stack([x, 1.5 * np.sin(x / 3.)]), schemeName="dd")
    survey["k"] = pg.Vector(survey.size(), 1.)
    mesh = pg.meshtools.createParaMesh(survey, quality=32, paraDepth=4, boundary=1)

    def operator(kind, data):
        fop = kind()
        fop.setData(data)
        fop.setMesh(mesh)
        return fop

    def potentials(fop):
        return np.array(pg.Matrix(fop._core.primaryPotential()))

    changed = survey.copy()
    if change == "readings":
        changed.markInvalid(pg.core.BVector(np.arange(survey.size()) % 3 == 0))
    elif change == "electrodes":
        used = np.column_stack([np.asarray(survey[name], dtype=int) for name in "abmn"])
        changed.markInvalid(pg.core.BVector((used == 11).any(axis=1)))
    changed.removeInvalid()
    changed.removeUnusedSensors()

    own = operator(ert.ERTModelling, changed)
    centres = np.array(own.paraDomain.cellCenters())
    model = 100. * 3. ** np.sin(centres[:, 0] / 2.)
    expected = np.array(own.response(model))

    with shared_primary_potentials():
        first = operator(SharedPotentialERTModelling, survey)
        first.response(model)
        handed = operator(SharedPotentialERTModelling, survey)
        handed.response(model)
        assert first._phgx_handed is None and handed._phgx_handed is not None
        if change and in_the_run:
            handed.setData(changed)
            handed.createJacobian(model)
            np.testing.assert_array_equal(potentials(handed), potentials(own))
    if change and not in_the_run:
        handed.setData(changed)
    np.testing.assert_allclose(np.array(handed.response(model)), expected, rtol=1e-8)
    np.testing.assert_array_equal(potentials(handed), potentials(own))


@pytest.fixture
def em_line(monkeypatch):
    """A two-sounding line with its file input and physics replaced; the LCI solver is real."""
    from PyHydroGeophysX.inversion import em1d, em1d_lci
    from PyHydroGeophysX.inversion import em1d_line as workflow

    # Only the first two layers are observed. The third must be determined by
    # the specified prior, not accidentally anchored to the starting model.
    observed = np.log10([30.0, 30.0])
    uncertainty = np.full(2, 0.001)

    def forward(sigma):
        return np.log10(1.0 / np.asarray(sigma))[:2]

    def jacobian(sigma):
        return np.diag(-1.0 / (np.log(10.0) * np.asarray(sigma)))[:2]

    data = dict(n_soundings=2, times=np.array([1e-4, 2e-4]), frequencies=np.array([100., 200.]),
                response=observed, uncertainty=uncertainty)
    monkeypatch.setattr(workflow, "load_sounding", lambda *a, **kw: data)
    monkeypatch.setattr(em1d, "build_sounding_block", lambda *a, **kw: em1d_lci.SoundingBlock(
        forward, jacobian, observed, uncertainty, position=kw["position"], line=kw["line"]))
    monkeypatch.setattr(workflow, "_best_starting_resistivity", lambda *a, **kw: 75.0)
    monkeypatch.setattr(em1d, "tdem_moment_blocks", lambda *a, **kw: [
        {"observed": observed, "uncertainty": uncertainty}])
    monkeypatch.setattr(em1d, "_moment_forward", lambda blocks: forward)
    monkeypatch.setattr(em1d, "_moment_jacobian", lambda blocks: jacobian)
    return workflow


@pytest.mark.parametrize("method", ["TDEM", "FDEM"])
@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("reference", [25.0, 0.0])
def test_em_line_damping_honors_its_reference_with_any_start(
        em_line, method, automatic, warm, reference):
    options = dict(n_layers=3, parallel_workers=1, auto_starting_model=automatic,
                   starting_resistivity=100.0, reference_resistivity=reference,
                   model_damping=100.0, lateral_smoothness=1.0, smoothness=0.01,
                   auto_lambda=False, verbose=False)
    result = em_line.invert_line(
        "synthetic.xyz", method, {}, options, max_soundings=2, doi_blank=False,
        initial_models=np.full((2, 3), 70.0) if warm else None, log=lambda message: None)
    # The section stores the deepest layer first.
    expected = reference or (75.0 if automatic else 100.0)
    np.testing.assert_allclose(result["model3d"][:, 0, 0], expected, rtol=1e-3)
    np.testing.assert_allclose(result["model3d"][:, 0, 1:], 30.0, rtol=1e-3)


def test_a_failed_em_sounding_is_counted_named_and_left_blank(em_line, monkeypatch):
    # A station that could not be read kept the starting model the coupled
    # solve gave it as a node: it was counted among the inverted soundings,
    # drawn in the section and saved as data, and only the log said otherwise.
    data = em_line.load_sounding("synthetic.xyz", "TDEM")

    def load(path, method, sounding=0, **options):
        if sounding == 1:
            raise ValueError("no gates survive selection")
        return {**data, "n_soundings": 3}

    monkeypatch.setattr(em_line, "load_sounding", load)
    options = dict(n_layers=3, parallel_workers=1, auto_starting_model=False,
                   starting_resistivity=100.0, lateral_smoothness=1.0, smoothness=0.01,
                   auto_lambda=False, verbose=False)
    result = em_line.invert_line("synthetic.xyz", "TDEM", {}, options, max_soundings=3,
                                 doi_blank=False, log=lambda message: None)
    assert (result["n_soundings"], result["n_inverted"], result["n_failed"]) == (3, 2, 1)
    assert np.isnan(result["model3d"][1]).all() and np.isfinite(result["model3d"][[0, 2]]).all()
    assert result["data_count_list"][1] == 0 and np.isnan(result["chi2_list"][1])
    assert result["warnings"][0].startswith("Inverted 2 of 3 soundings")
    assert "sounding 2" in result["warnings"][0] and "no gates survive" in result["warnings"][0]


def test_an_independent_em_line_reads_its_depth_from_the_sensitivity():
    # Independent 1D fits left no sensitivity behind: the section faded every
    # column as unresolved at S >= 0.8, while the quality page quoted the
    # diffusion-depth rule under that threshold's label.
    pytest.importorskip("simpeg")
    from PyHydroGeophysX.workflows import em1d

    project = str(em1d.example_catalog()["synthetic_tem_lci"]["path"])
    head = em1d.load_sounding(project, "TDEM", moment="LM+HM")
    inversion = {**em1d.preset_inversion("ground_tem"), **head["inversion_defaults"],
                 "lci_mode": "off", "robust_errors": False, "reject_outliers": False,
                 "parallel_workers": 1}
    result = em1d.invert_line(project, "TDEM", {**head["system"], "tem_moment": "LM+HM"},
                              inversion, max_soundings=3)
    sensitivity, edges = result["sensitivity"], np.asarray(result["depth_edges"])
    assert result["n_inverted"] == 3 and np.isfinite(sensitivity).all()
    threshold = result["doi_threshold"]
    expected = [edges[min(np.flatnonzero(row >= threshold)[-1] + 1, edges.size - 1)]
                for row in sensitivity]
    np.testing.assert_allclose(result["doi"], expected)


def test_a_tem_line_inverts_alike_with_or_without_its_recorded_system():
    # The data sign was read from the caller's geometry alone, while the rest
    # of the forward geometry was completed from the station's recorded system:
    # a TEM2Go line given only its moment was fitted with every gate's sign
    # flipped, at chi-squared ~750 with a blank section, and no error.
    pytest.importorskip("simpeg")
    from PyHydroGeophysX.workflows import em1d

    project = str(em1d.example_catalog()["synthetic_tem_lci"]["path"])
    head = em1d.load_sounding(project, "TDEM", moment="LM+HM")
    assert head["system"]["response_sign"] == -1.0
    inversion = {**em1d.preset_inversion("ground_tem"), **head["inversion_defaults"],
                 "parallel_workers": 1}
    bare, full = (em1d.invert_line(project, "TDEM", geometry, inversion, max_soundings=9)
                  for geometry in ({"tem_moment": "LM+HM"},
                                   {**head["system"], "tem_moment": "LM+HM"}))
    assert bare["chi2_global"] < 2.0
    np.testing.assert_allclose(bare["chi2_global"], full["chi2_global"], rtol=1e-6)
    np.testing.assert_allclose(bare["model3d"], full["model3d"], rtol=1e-6)


def test_a_tem_jacobian_and_its_operators_are_what_the_line_needs():
    pytest.importorskip("simpeg")
    pytest.importorskip("numba")
    from PyHydroGeophysX.inversion import em1d as inv1d
    from PyHydroGeophysX.inversion.em1d_lci import _LANE, _map_soundings, _worker_pool
    from PyHydroGeophysX.workflows import em1d

    # The compiled response and conductivity Jacobian are SimPEG's dpred and
    # getJ, without the thickness and permeability gradients getJ also
    # computes and a line inversion discards.
    project = str(em1d.example_catalog()["synthetic_tem_lci"]["path"])
    data = em1d.load_sounding(project, "TDEM", sounding=2, moment="LM+HM")
    inv = {**em1d.preset_inversion("ground_tem"), **data["inversion_defaults"]}
    thick = inv1d._layer_thicknesses(int(inv["n_layers"]), float(inv["min_thickness"]),
                                     float(inv["max_thickness"]))
    sigma = 1.0 / np.geomspace(5.0, 2000.0, thick.size + 1)
    for item in inv1d.tdem_moment_blocks(data, {"tem_moment": "LM+HM"}, inv, thick):
        modeler = inv1d._block_modeler(item)
        weights = modeler._gate_weights
        for fast, slow in ((modeler.forward, modeler.simulation.dpred),
                           (modeler.sensitivity, modeler.simulation.getJ)):
            reference = np.asarray(slow(sigma))
            reference = reference if weights is None else weights @ reference
            np.testing.assert_allclose(fast(sigma), reference,
                                       atol=1e-8 * np.abs(reference).max())

    # A chunk of soundings keeps its operator cache from one pass to the next;
    # a cache per thread was rebuilt by every thread for nearly every station.
    with _worker_pool(4) as pool:
        passes = [_map_soundings(pool, lambda s: id(_LANE.cache), 12) for _ in range(3)]
    assert passes[0] == passes[1] == passes[2] and len(set(passes[0])) == 4


def test_a_tilted_tem_coil_sees_the_horizontal_field_too():
    # Three TEM2Go repeats carried with the coil tilted ~10 degrees towards the
    # loop inverted, with a level coil, to a top 4-5 times more resistive
    # than on the other days. The tilted coil records cos(a) Bz + sin(a) Bh,
    # Bh pointing to the loop: here the -x field, which lowers early gates.
    pytest.importorskip("simpeg")
    from PyHydroGeophysX.forward.em1d import _tdem_config
    from PyHydroGeophysX.forward.tdem_forward import TDEMForwardModeling

    geom = {"source_radius": 0.355, "loop_turns": 4, "source_moment": 1.0, "tx_rx_sep": 15.0,
            "height": 1.0, "receiver_type": "dbdt"}
    times = np.geomspace(6e-6, 4e-4, 12)
    thick, sigma = np.array([2.0, 8.0]), np.array([0.05, 0.1, 0.01])
    level, tilted = (TDEMForwardModeling(thick, _tdem_config({**geom, "rx_tilt": a}, times))
                     for a in (0.0, 12.0))
    a = np.radians(12.0)
    weights = tilted._gate_weights
    for fast, slow in ((tilted.forward, tilted.simulation.dpred),
                       (tilted.sensitivity, tilted.simulation.getJ)):
        bz, bx = np.split(np.asarray(slow(sigma), dtype=float), 2)
        expected = np.cos(a) * bz - np.sin(a) * bx
        expected = expected if weights is None else weights @ expected
        np.testing.assert_allclose(fast(sigma), expected, atol=1e-8 * np.abs(expected).max())
    ratio = tilted.forward(sigma) / level.forward(sigma)
    assert ratio[0] < 0.75 and abs(ratio[-1] - 1.0) < 0.1


def test_a_survey_is_mapped_between_its_lines_and_no_further(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    from PyHydroGeophysX.visualization.basemap import local_basemap_image
    from PyHydroGeophysX.visualization.em_maps import resistivity_depth_slices

    # Three lines 20 m apart, a sounding every 2 m, a conductor under the
    # middle line at 5-10 m, the third line not reaching 10-20 m, and nothing
    # resolved below 20 m.
    x, y = np.repeat([0.0, 20.0, 40.0], 26), np.tile(np.arange(0.0, 52.0, 2.0), 3)
    lines = np.repeat([1, 2, 3], 26)
    edges = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 40.0])
    models = np.full((x.size, 5), 100.0)
    models[lines == 2, 2] = 10.0
    models[:, 3] = 100.0 * 10 ** (0.2 * np.sin(y / 6.0))
    models[lines == 3, 3] = np.nan
    models[:, 4] = np.nan
    grids = resistivity_depth_slices(x, y, models, edges, depths=[7.5, 15.0, 30.0], lines=lines)
    gx, gy = np.meshgrid(grids["x"], grids["y"])

    def at(px, py, k=0, key="slices", source=None):
        return (source or grids)[key][k][np.unravel_index(
            np.argmin((gx - px) ** 2 + (gy - py) ** 2), gx.shape)]

    assert at(20, 25) == pytest.approx(10.0, rel=0.05)
    assert 10.0 < at(10, 25) < 100.0                         # between lines: kriged
    assert np.isnan(at(60, 25))                              # 20 m past the outer line
    assert np.isnan(grids["slices"][2]).all() and grids["soundings_used"][2] == 0
    # Filled where the third line does not reach 15 m, and less sure there.
    assert np.isfinite(at(38, 25, k=1))
    assert at(38, 25, k=1, key="std") > 2 * at(2, 25, k=1, key="std")
    # The kriging error is small beside a sounding and larger between lines.
    assert at(20, 24, key="std") < 0.1 < at(10, 25, key="std")
    assert grids["variograms"][0]["fitted"] and grids["variograms"][2] is None
    # Asked to, the maps stop short of the gaps between lines.
    near = resistivity_depth_slices(x, y, models, edges, depths=[7.5], lines=lines,
                                    max_distance=5.0)
    assert np.isnan(at(10, 25, source=near)) and np.isfinite(at(20, 25, source=near))
    # What the agent and the EM page both draw from a line inversion.
    from PyHydroGeophysX.visualization.em_maps import draw_survey_plan_maps, survey_plan_grids
    section = {"model3d": models[:, ::-1][:, None, :], "x": x, "y": y, "depth_edges": edges,
               "line_numbers": lines}
    drawn = draw_survey_plan_maps(survey_plan_grids(section, basemap="none"), tmp_path,
                                  unit="ft")
    assert Path(drawn["map_figure"]).exists() and Path(drawn["map_uncertainty_figure"]).exists()
    assert any(p.endswith("_std.asc") for p in drawn["map_grids"])
    with pytest.raises(ValueError, match="one line"):
        resistivity_depth_slices(np.zeros(5), np.arange(5.0), models[:5], edges)

    # A world-file image in the axes' own coordinates lands where it says.
    picture = np.zeros((20, 40, 3), dtype=np.uint8)
    picture[:, :20, 0] = 255                                  # west half red
    picture[:, 20:, 2] = 255                                  # east half blue
    Image.fromarray(picture).save(tmp_path / "field.png")
    (tmp_path / "field.pgw").write_text("2\n0\n0\n-2\n-9\n51\n")   # x -10..70, y 12..52
    image = local_basemap_image(tmp_path / "field.png", (0.0, 60.0), (20.0, 40.0),
                                transform=(1.0 + 0j, 0j), target_pixels=60)
    assert image["image"][5, 5, 0] == 255 and image["image"][5, 55, 2] == 255


# --------------------------------------------------------------------------
# ERT zones, profiles and meshes
# --------------------------------------------------------------------------

BLOCK = {"name": "Block", "polygon": [[5, -4], [12, -4], [12, -7], [5, -7]],
         "resistivity": 400.0, "fixed": True}
TOP = {"name": "Top", "polygon": [[14, 0], [20, 0], [20, -2], [14, -2]], "resistivity": 50.0}


@pytest.fixture(scope="module")
def synthetic_series(tmp_path_factory):
    """Three surveys over a two-layer ground, and the mesh built for the first."""
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.forward.ert_forward import ERTForwardModeling
    from PyHydroGeophysX.inversion.ert_mesh import build_inversion_mesh

    folder = tmp_path_factory.mktemp("zones")
    grid = pg.createGrid(x=np.linspace(-5, 28, 34), y=np.linspace(-10, 0, 11))
    depth = np.asarray(grid.cellCenters())[:, 1]
    files = []
    for step, top in enumerate((50.0, 60.0, 75.0)):
        path = folder / f"step{step}.dat"
        ERTForwardModeling.create_synthetic_data(
            xpos=np.linspace(0, 23, 24), mesh=grid, res_models=np.where(depth > -3, top, 400.0),
            seed=step + 1, noise_level=0.01, relative_error=0.02, save_path=str(path))
        files.append(str(path))
    return files, build_inversion_mesh(ert.load(files[0]), mesh_quality=33, para_depth=8)


@pytest.mark.parametrize("method", ["cgls", "spd_cholesky"])
def test_single_inversion_holds_a_fixed_zone(synthetic_series, method):
    from PyHydroGeophysX.inversion.ert_inversion import ERTInversion

    files, mesh = synthetic_series
    inversion = ERTInversion(files[0], mesh=mesh, max_iterations=3, lambda_val=10.0,
                             method=method, verbose=False, zones=[BLOCK, TOP])
    model = np.asarray(inversion.run().final_model, dtype=float).ravel()
    prior = inversion.zone_prior()
    assert prior.fixed.sum() > 0 and np.allclose(model[prior.fixed], 400.0)
    # An a-priori zone that is not fixed is inverted like the rest.
    assert not np.allclose(model[prior.in_zone & ~prior.fixed], 50.0)


def test_time_lapse_holds_a_fixed_zone_in_every_survey(synthetic_series):
    from PyHydroGeophysX.inversion.time_lapse import TimeLapseERTInversion

    files, mesh = synthetic_series
    inversion = TimeLapseERTInversion(
        files, [0.0, 1.0, 2.0], mesh=mesh, lambda_val=20.0, alpha=10.0, max_iterations=2,
        method="spd_cholesky", model_constraints=(1.0, 1e4), verbose=False, zones=[BLOCK])
    models = np.asarray(inversion.run().final_models, dtype=float)
    fixed = inversion.zone_prior().fixed
    assert models.shape[1] == 3 and fixed.sum() > 0
    assert np.allclose(models[fixed, :], 400.0, rtol=1e-5)


def test_smoothness_stops_at_zone_outlines_and_only_there(synthetic_series):
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion.ert_inversion import ERTInversion
    from PyHydroGeophysX.inversion.ert_mesh import mark_zone_interfaces

    files, mesh = synthetic_series
    data = ert.load(files[0])
    marked, edges = mark_zone_interfaces(mesh, [BLOCK])
    assert edges > 0
    empty_rows, responses = [], []
    for candidate in (mesh, marked):
        inversion = ERTInversion(data, mesh=candidate, verbose=False)
        inversion.setup()
        empty_rows.append(int((abs(inversion.Wm_r).sum(axis=1) == 0).sum()))
        fop = inversion.fwd_operator
        responses.append(np.asarray(fop.response(np.full(fop.paraDomain.cellCount(), 100.0))))
    # Exactly the marked edges lose their smoothness rows...
    assert empty_rows == [0, edges]
    # ...while the forward problem does not notice the marks.
    np.testing.assert_allclose(responses[0], responses[1], rtol=1e-10)


@pytest.mark.parametrize("reference_weight", [0.0, 1.0])
def test_depth_of_investigation_sees_the_reference_only_through_smallness(
        synthetic_series, reference_weight):
    from pygimli.physics import ert

    from PyHydroGeophysX.analysis import compute_depth_of_investigation
    from PyHydroGeophysX.inversion.ert_inversion import ERTInversion

    files, mesh = synthetic_series
    data = ert.load(files[0])
    # Both runs go to convergence, so they differ by their reference and not
    # by where each stopped: a run halted at the target misfit keeps its start
    # model wherever the data are weak.
    inversion = ERTInversion(data, mesh=mesh, lambda_val=10.0, max_iterations=8, verbose=False,
                             target_chi_squared=0.0, reference_weight=reference_weight)
    inversion.setup()
    cells = inversion.fwd_operator.paraDomain
    doi, _ = compute_depth_of_investigation(inversion, data, cells, reference_resistivity=100.0)
    # A fully reference-controlled cell scores (1.2 - 0.8) / (1.2 + 0.8).
    index = doi / 0.2
    x, z = np.asarray(cells.cellCenters())[:, :2].T
    under_array = (x > 2) & (x < 21)
    if reference_weight == 0.0:
        # First-order smoothness cancels a homogeneous reference: both runs
        # converge to one model.
        assert index.max() < 0.05
    else:
        assert index.max() > 0.5
        assert (index[under_array & (z < -6)].mean()
                > index[under_array & (z > -1)].mean() + 0.1)


@pytest.mark.parametrize("start,end", [([0, 0], [4, 0]), ([4, 0], [0, 0]), ([0, 0], [4, 2])])
@pytest.mark.parametrize("count", [2, 5, 17])
def test_profile_runs_from_point2_toward_point1(start, end, count):
    # Running it the other way swapped the regolith and bedrock markers of the
    # meshes the examples build, and misplaced their bundled data.
    top = np.zeros((3, 5), dtype=int)
    x, y, distance, _, _ = setup_profile_coordinates(
        start, end, top, origin_x=100., origin_y=200.,
        pixel_width=2., pixel_height=-3., num_points=count)
    p1 = np.array([100. + 2. * start[0], 200. - 3. * start[1]])
    p2 = np.array([100. + 2. * end[0], 200. - 3. * end[1]])
    assert len(x) == len(y) == len(distance) == count - 1
    np.testing.assert_allclose([x[0], y[0]], p2)
    np.testing.assert_allclose([x[-1], y[-1]], p2 + (p1 - p2) * (count - 2) / (count - 1))
    np.testing.assert_allclose(distance, np.linalg.norm(p1 - p2) / (count - 1) * np.arange(count - 1))


def test_example_mesh_keeps_the_regolith_on_top():
    """The EX_SRT_forward mesh: regolith (0) over fractured (3) over fresh bedrock (2)."""
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.core.interpolation import ProfileInterpolator, create_surface_lines
    from PyHydroGeophysX.core.mesh_utils import MeshCreator

    data = Path(__file__).resolve().parents[1] / "examples" / "data"
    top = np.loadtxt(data / "top.txt")
    bot = np.load(data / "bot.npy")
    profile = ProfileInterpolator(point1=[115, 70], point2=[95, 180], surface_data=top,
                                  origin_x=569156.2983333333, origin_y=4842444.17,
                                  pixel_width=1.0, pixel_height=-1.0, num_points=400)
    structure = profile.interpolate_layer_data([top] + bot.tolist())
    surface, line1, line2 = create_surface_lines(L_profile=profile.L_profile, structure=structure,
                                                 top_idx=0, mid_idx=4, bot_idx=13)
    mesh, _ = MeshCreator(quality=32).create_from_layers(
        surface=surface, layers=[line1, line2], bottom_depth=np.min(line2[:, 1]) - 10)
    centers = np.array(mesh.cellCenters())
    markers = np.array(mesh.cellMarkers())
    depth = np.interp(centers[:, 0], surface[:, 0], surface[:, 1]) - centers[:, 1]
    median = {marker: np.median(depth[markers == marker]) for marker in (0, 3, 2)}
    assert median[0] < median[3] < median[2]


def test_a_profile_leaving_the_model_keeps_its_surface_off_the_zero_top():
    # MODFLOW writes top = 0 where a cell is inactive (its bottoms are NaN); a
    # line crossing those cells dropped the ground surface to zero elevation.
    active = np.arange(6) < 4
    top = np.where(active, 10.0, 0.0)[np.newaxis].repeat(3, axis=0)
    bot = np.where(active, 5.0, np.nan)[np.newaxis, np.newaxis].repeat(3, axis=1)
    water = np.where(np.isnan(bot), np.nan, 0.2)
    profile = sample_profile(water, np.full_like(bot, 0.3), top, bot, [0, 1], [5, 1], 12)
    np.testing.assert_allclose(profile["structure"][0], 10.0)
    np.testing.assert_allclose(profile["structure"][1], 5.0)
    np.testing.assert_allclose(profile["interpolator"].surface_profile, 10.0)


@pytest.mark.parametrize("name", ["site", "site.v2"])
def test_an_e4d_mesh_reads_back_into_survey_coordinates(tmp_path, name):
    """One-based numbering, the line E4D appends to the .node, and the .trn and
    .sig found beside the mesh however many dots its name has."""
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.core import e4d_mesh as e4d

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 1, -1]], float)
    (tmp_path / f"{name}.1.node").write_text(
        "5 3 1 1\n" + "".join(f"{i + 1} {x} {y} {z} 1 {1 if z == 0 else 0}\n"
                              for i, (x, y, z) in enumerate(nodes))
        + " THIS NODE FILE WAS MODIFIED BY E4D.\n")
    (tmp_path / f"{name}.1.ele").write_text("2 4 1\n1 1 2 3 4 1\n2 2 3 4 5 2\n# Generated by tetgen\n")
    # An outer face on the surface, and the internal boundary between the zones.
    (tmp_path / f"{name}.1.face").write_text("2 1\n1 1 2 3 1\n2 2 3 4 7\n")
    (tmp_path / f"{name}.trn").write_text("  100.0  200.0  -10.0\n")
    (tmp_path / f"{name}.sig").write_text("2 1\n0.1\n0.02\n")
    mesh = e4d.read_e4d_mesh(tmp_path / f"{name}.1.node")
    assert (mesh.nodeCount(), mesh.cellCount()) == (5, 2)
    assert np.allclose(np.asarray(mesh.positions()), nodes + [100.0, 200.0, -10.0])
    assert list(mesh.cellMarkers()) == [1, 2]
    assert np.allclose(np.asarray(mesh["resistivity"]), [10.0, 50.0])
    # The face between the cells is left unmarked, where PyGIMLi would
    # otherwise cut the smoothness.
    marks = {tuple(sorted(n.id() for n in face.nodes())): face.marker()
             for face in mesh.boundaries() if face.marker()}
    assert marks == {(0, 1, 2): 1}


@pytest.mark.parametrize("engine", ["Auto", "Gmsh (tetrahedral)", "Structured grid"])
def test_a_3d_mesh_from_an_electrode_file_keeps_every_electrode_on_a_node(tmp_path, engine):
    """The 3D builder's file array: the X, Y, Z columns read by header past a
    cable and an electrode number, the surface through the electrodes' own
    elevations, and a column of electrodes read as a borehole. Every node is
    in a cell and no cell is flat (Gmsh duplicated electrodes on the ground
    into no cell), and the outer faces carry the ERT forward's conditions:
    the ground no flow, the rest far-field, around an outer region reaching
    far beyond the electrodes that is never inverted."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.core import mesh_3d

    if engine.startswith("Gmsh") and not mesh_3d.find_gmsh_binary():
        pytest.skip("no Gmsh executable")

    xy = [(x, y) for x in (0.0, 5.0, 10.0) for y in (0.0, 4.0, 8.0)]
    table = tmp_path / "grid.csv"
    table.write_text("Cable,Elec,X,Y,Z\n" + "".join(
        f"1,{i + 1},{x},{y},{100.0 + 0.1 * x}\n" for i, (x, y) in enumerate(xy)))
    positions, _ = mesh_3d.read_sensor_table(table)
    assert np.allclose(positions, [(x, y, 100.0 + 0.1 * x) for x, y in xy])
    assert not mesh_3d.buried_electrodes(positions)
    assert mesh_3d.buried_electrodes(np.vstack([positions, [[5.0, 4.0, 95.0]]]))

    result = mesh_3d.generate_mesh({
        "array_type": mesh_3d.FILE_ARRAY, "electrode_positions": positions,
        "mesh_type": "Surface with topography", "mesh_engine": engine,
        "topography_type": mesh_3d.SENSOR_GROUND, "electrode_refinement": 0.5,
        "attractor_distance": 5.0, "boundary_refinement": 2.0, "para_depth": 4.0,
        "dz_fine": 1.0, "dz_coarse": 2.0, "boundary_extension": 1.4,
        "output_dir": str(tmp_path)})
    assert result["generator"] == {"Auto": "PyGIMLi topography prism",
                                   "Gmsh (tetrahedral)": "Gmsh tetrahedral",
                                   "Structured grid": "PyGIMLi structured grid"}[engine]
    mesh = result["mesh"]
    nodes = np.asarray(mesh.positions())
    gaps = [np.linalg.norm(nodes - p, axis=1).min() for p in positions]
    assert max(gaps) < 1e-6
    assert all(len(node.cellSet()) for node in mesh.nodes())
    assert min(cell.size() for cell in mesh.cells()) > 1e-9
    for face in mesh.boundaries():
        if face.leftCell() is None or face.rightCell() is None:
            outward = face.center() - (face.leftCell() or face.rightCell()).center()
            up = face.norm().z() * np.sign(face.norm().dot(outward)) > 1e-8
            assert face.marker() == (pg.core.MARKER_BOUND_HOMOGEN_NEUMANN if up
                                     else pg.core.MARKER_BOUND_MIXED)
    inverted = np.asarray(mesh.cellMarkers()) > 1
    centres = np.asarray(mesh.cellCenters())
    assert np.ptp(nodes[:, 0]) > 100.0 and nodes[:, 2].min() < 60.0
    assert (~inverted).any() and np.all(np.abs(centres[inverted, 0] - 5.0) < 15.0)


def _prism_survey(tmp_path, **settings):
    """A surface grid of electrodes on the 3D builder's PyGIMLi prism mesh."""
    from PyHydroGeophysX.core import mesh_3d

    return mesh_3d.generate_mesh({
        "mesh_type": "Surface with topography", "array_type": "Surface grid",
        "mesh_engine": "PyGIMLi prism", "dx": 2.0, "dy": 2.0, "x_offset": 0.0,
        "y_offset": 0.0, "topography_type": "Flat", "z_flat": 0.0, "attractor_distance": 5.0,
        "boundary_refinement": 2.0, "boundary_extension": 1.4, "outer_spreads": 4.0,
        "output_dir": str(tmp_path), **settings})


def test_a_3d_forward_over_a_thin_layer_reads_as_the_layered_earth(tmp_path):
    """The 3D builder's prism mesh and forward, Wenner on a line over 2 m of
    10 ohm-m on 100 ohm-m: each reading is the layered earth's 13.80 ohm-m
    (PyGIMLi's 1-D VES) within 3 %. The forward took a value per mesh cell
    for a model of the inverted cells only and put them on the wrong cells
    (11 ohm-m); the prism mesh laid its top layers coarse; and a grid's
    scheme ran on from the end of one row into the next (negative k)."""
    pg = pytest.importorskip("pygimli")
    import pandas as pd
    from pygimli.physics.ves import VESModelling

    from PyHydroGeophysX.core import mesh_3d
    from PyHydroGeophysX.forward.ert3d import run_ert3d_forward

    layer = {"name": "layer", "x": [-1e4, 1e4], "y": [-1e4, 1e4], "z": [-2.0, 0.0],
             "resistivity": 10.0}
    built = _prism_survey(tmp_path, nx=6, ny=1, electrode_refinement=0.5, para_depth=10.0,
                          dz_fine=0.5, dz_coarse=1.0, zones=[layer])
    levels = np.unique(np.round(np.asarray(built["mesh"].positions())[:, 2], 6))
    assert {-0.5, -1.0, -1.5, -2.0} <= set(levels)
    out = run_ert3d_forward(built["mesh"], built["electrodes"], scheme="wa", background_res=100.0,
                            noise=0.0, output_dir=str(tmp_path), zones=[layer])
    # Held in a name and copied: an array taken from a container that is let go
    # at once views freed memory (it came back empty on Linux CI).
    data = pg.load(out["data_file"])
    rhoa = np.array(data["rhoa"], dtype=float)
    exact = VESModelling(ab2=np.array([3.0]), mn2=np.array([1.0])).response(
        pg.Vector([2.0, 10.0, 100.0]))[0]
    assert rhoa.size == 3 and np.allclose(rhoa, exact, rtol=0.03)

    grid = pd.DataFrame([(x, y, 0.0) for y in range(0, 8, 2) for x in range(0, 8, 2)],
                        columns=["x", "y", "z"])
    data = mesh_3d.create_3d_ert_data_container(grid, scheme="wa")
    quads = np.column_stack([np.asarray(data[key], dtype=int) for key in "abmn"])
    on_row = np.ptp(grid["y"].to_numpy()[quads], axis=1) == 0
    on_column = np.ptp(grid["x"].to_numpy()[quads], axis=1) == 0
    assert np.all(np.asarray(data["k"]) > 0) and np.all(on_row | on_column)
    assert on_row.sum() == on_column.sum() == 4


def test_a_3d_forward_over_a_hill_keeps_its_lines_and_reads_a_uniform_ground(tmp_path):
    """A 6 x 4 grid over a 1.5 m hill: the scheme runs along every row and
    column, as on flat ground (a row broke where the ground turned, and lost
    its lines), and a uniform 100 ohm-m ground reads 100 ohm-m (with the
    flat-ground factors the file had, up to 2.3 times that)."""
    pg = pytest.importorskip("pygimli")

    from PyHydroGeophysX.core import mesh_3d
    from PyHydroGeophysX.forward.ert3d import run_ert3d_forward

    sizes = {}
    for topography in ("Flat", "Gaussian hill"):
        built = _prism_survey(tmp_path, nx=6, ny=4, topography_type=topography, hill_base=0.0,
                              hill_amp=1.5, hill_sigma=3.0, hill_cx=5.0, hill_cy=3.0,
                              electrode_refinement=1.0, para_depth=6.0, dz_fine=1.0,
                              dz_coarse=2.0)
        sizes[topography] = mesh_3d.create_3d_ert_data_container(
            built["electrodes"], scheme="dd").size()
    assert sizes["Gaussian hill"] == sizes["Flat"] > 0
    out = run_ert3d_forward(built["mesh"], built["electrodes"], scheme="dd",
                            background_res=100.0, noise=0.0, output_dir=str(tmp_path))
    data = pg.load(out["data_file"])
    np.testing.assert_allclose(np.asarray(data["rhoa"]), 100.0, rtol=1e-6)
    # Held in a name: an array taken from a container that is let go at once
    # views freed memory (it came back empty in one run of the suite in four).
    flat = mesh_3d.create_3d_ert_data_container(built["electrodes"], scheme="dd")
    assert np.ptp(np.asarray(data["k"]) / np.array(flat["k"])) > 0.05


def test_a_3d_surveys_geometric_factors_take_one_run_and_bind_adtlert_on_a_slope(tmp_path,
                                                                                  monkeypatch):
    """A 3-D survey's factors: the analytic half-space ones on flat ground,
    with no forward run; on a 1.5 m bump, one homogeneous run's, which are PyGIMLi's
    numerical ones sign and all (the run returns |kU|). ADTLERT forms apparent
    resistivity with factors of its own: on the bump, data whose factors are
    a flat ground's formula (or missing) get the mesh's although the check is
    off, and data carrying topography-aware factors of their own are taken as
    they are, with nothing computed. Flat ground and the other engines keep
    "off"."""
    pg = pytest.importorskip("pygimli")
    monkeypatch.setattr(pg, "getCachePath", lambda: str(tmp_path))
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion.ert_inversion import _adtlert_factor_check, _mesh_factors
    from PyHydroGeophysX.inversion.ert_mesh import build_inversion_mesh

    # A bump, not a plane: on a planar slope the half-space formula with the
    # distances along the ground is exact, and a file's k may well be it.
    for slope in (0.0, 1.5):
        data = pg.DataContainerERT()
        for x in (0.0, 2.0, 4.0, 6.0):
            for y in (0.0, 2.0, 4.0):
                data.createSensor(pg.Pos(x, y, 50.0 + slope * np.exp(-((x - 3) ** 2 + (y - 2) ** 2) / 4)))
        for quad in ((0, 3, 6, 9), (1, 4, 7, 10), (2, 5, 8, 11), (0, 3, 1, 4), (9, 6, 10, 7)):
            data.createFourPointData(data.size(), *quad)
        mesh = build_inversion_mesh(data, para_depth=4.0, para_boundary=1.0, survey_3d=True)
        factors, how = _mesh_factors(data, mesh)
        if slope:
            expected = np.asarray(ert.createGeometricFactors(data, numerical=True, mesh=mesh))
        else:
            sensors = np.asarray(data.sensorPositions())
            a, b, m, n = (sensors[np.asarray(data[key], dtype=int)] for key in "abmn")
            gap = lambda p, q: 1.0 / np.linalg.norm(p - q, axis=1)  # noqa: E731
            expected = 2.0 * np.pi / (gap(a, m) - gap(a, n) - gap(b, m) + gap(b, n))
        np.testing.assert_allclose(factors, expected, rtol=0.03 if slope else 1e-9)
        assert ("analytic" in how) == (slope == 0.0)
        policy, mesh_factors, _ = _adtlert_factor_check("adtlert", "off", data, mesh)
        assert policy == ("fix" if slope else "off")
        assert (mesh_factors is not None) == bool(slope)
        assert _adtlert_factor_check("pyhydro", "off", data, mesh) == ("off", None, "")
        data["k"] = expected                    # topography-aware factors of its own
        for asked in ("off", "fix"):            # taken as they are, at no cost
            assert _adtlert_factor_check("adtlert", asked, data, mesh) == (
                "off" if slope else asked, None, "")

    # Two boreholes under flat ground: buried electrodes take the numerical
    # factors, signs included (flattened onto the ground, a borehole's
    # electrodes fall on one point and the analytic factors are infinite).
    holes = pg.DataContainerERT()
    for x in (0.0, 4.0):
        for z in (-2.0, -3.0, -4.0, -5.0):
            holes.createSensor(pg.Pos(x, 0.0, z))
    for quad in ((0, 4, 1, 5), (0, 1, 4, 5), (2, 6, 3, 7), (3, 7, 2, 6)):
        holes.createFourPointData(holes.size(), *quad)
    grid = pg.createGrid(x=np.arange(-6.0, 11.0), y=np.arange(-5.0, 6.0), z=np.arange(-10.0, 0.5))
    for cell in grid.cells():
        cell.setMarker(2)
    for face in grid.boundaries():
        if face.outside():
            face.setMarker(pg.core.MARKER_BOUND_HOMOGEN_NEUMANN if abs(face.center().z()) < 1e-9
                           else pg.core.MARKER_BOUND_MIXED)
    factors, how = _mesh_factors(holes, grid)
    expected = np.asarray(ert.createGeometricFactors(holes, numerical=True, mesh=grid))
    assert "numerically" in how and np.all(np.sign(factors) == np.sign(expected))
    np.testing.assert_allclose(factors, expected, rtol=0.1)


def test_a_time_lapse_series_over_a_hill_gets_the_meshs_factors_for_adtlert(tmp_path, monkeypatch):
    """Files that carry flat-ground factors over a hill: for ADTLERT, which
    forms apparent resistivity with factors of its own, each survey's k becomes
    the mesh's, found once for the series and kept on disk, and every transfer
    resistance stays (left alone, a 3-D series came out 1.5x too resistive).
    A series carrying topography-aware factors of its own, the in-house engine
    (which uses each file's k on both sides) and flat ground are left alone."""
    pg = pytest.importorskip("pygimli")
    monkeypatch.setattr(pg, "getCachePath", lambda: str(tmp_path))
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion.ert_inversion import ensure_series_geometric_factors
    from PyHydroGeophysX.inversion.ert_mesh import build_inversion_mesh

    x = np.arange(0.0, 24.0)
    for height in (0.0, 3.0):
        scheme = ert.createData(
            elecs=np.column_stack([x, height * np.exp(-((x - 11.5) / 5.0) ** 2)]),
            schemeName="dd")
        a, b, m, n = (x[np.asarray(scheme[key], dtype=int)] for key in "abmn")
        flat = 2 * np.pi / (1 / abs(a - m) - 1 / abs(a - n) - 1 / abs(b - m) + 1 / abs(b - n))
        series = []
        for step in range(2):
            data = pg.DataContainerERT(scheme)
            data["k"] = flat
            data["rhoa"] = np.full(data.size(), 100.0 + step)
            series.append(data)
        resistances = [np.array(data["rhoa"]) / flat for data in series]
        mesh = build_inversion_mesh(series[0], para_depth=6.0)
        assert not ensure_series_geometric_factors(series, mesh, engine="pyhydro")["checked"]
        report = ensure_series_geometric_factors(series, mesh, engine="adtlert")
        if not height:
            assert not report["checked"]
            assert all(np.array_equal(np.array(data["k"]), flat) for data in series)
            continue
        # A profile's mesh is solved unrefined: within 3 % of PyGIMLi's refined
        # factors for 95 % of the readings (7 % at most), five times faster.
        expected = np.asarray(ert.createGeometricFactors(scheme, numerical=True, mesh=mesh))
        assert report["rebuilt"] == 2
        for data, resistance in zip(series, resistances):
            assert np.percentile(np.abs(np.array(data["k"]) / expected - 1.0), 95) < 0.03
            np.testing.assert_allclose(np.array(data["rhoa"]) / np.array(data["k"]), resistance,
                                       rtol=1e-9)
        own = [np.array(data["k"]) for data in series]
        again = ensure_series_geometric_factors(series, mesh, engine="adtlert")
        assert not again["checked"] and again["own_factors"] == 2
        assert all(np.array_equal(np.array(data["k"]), k) for data, k in zip(series, own))


@pytest.mark.parametrize("changed", [None, "stiffness", "indices", "spd"])
def test_adtlert_terrain_setup_solves_one_discretization_once(changed):
    """Over topography ADTLERT solves unit potentials for its primary field and
    for its geometric factors, by default on one discretization under two
    names; the second then takes the first's (2.9 s of a 5.9 s setup). Two that
    differ in anything the potentials depend on are both solved, and each
    solve's scaffolding is still released once its result is kept."""
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion.ert_inversion import (
        _DISCRETIZATION_ARRAYS,
        _release_adtlert_terrain_setup,
    )

    def discretization(name, change=None):
        arrays = {key: np.arange(12.0).reshape(4, 3) + index
                  for index, key in enumerate(_DISCRETIZATION_ARRAYS)}
        pattern = SimpleNamespace(shape=(4, 4), indptr=np.arange(5), indices=np.arange(4))
        if change in arrays:
            arrays[change][0, 0] += 1e-12
        if change == "indices":
            pattern.indices = np.array([0, 1, 3, 2])
        return SimpleNamespace(name=name, pattern=pattern, spd=change != "spd", **arrays)

    class Forward:          # ADTLERT 0.3's caching of the two solves, in miniature
        def __init__(self):
            self.primary_potential_discretization = discretization("primary_potential")
            self.geometric_discretization = discretization("geometric", changed)
            self._cache, self._solver, self.solved = {}, SimpleNamespace(_plans={}), []

        def _potentials(self, d):
            key = f"{d.name}_sub_potentials"
            if key not in self._cache:
                self.solved.append(d.name)
                self._cache[key] = np.full(3, 2.0)
            return self._cache[key]

        def _unit_primary(self):
            self._cache["auxiliary_sub_potentials"] = self._potentials(
                self.primary_potential_discretization)[:2]

        def _geometric_factors(self):
            self._cache["geometric_factors"] = 1.0 / self._potentials(self.geometric_discretization)

    forward = Forward()
    assert _release_adtlert_terrain_setup(forward)
    assert forward.solved == ["primary_potential"] + ([] if changed is None else ["geometric"])
    np.testing.assert_array_equal(forward._cache["geometric_factors"], np.full(3, 0.5))
    assert sorted(forward._cache) == ["auxiliary_sub_potentials", "geometric_factors"]


def test_a_profile_on_a_3d_mesh_is_laid_along_x_and_read_back_on_the_line(tmp_path):
    """A 2-D profile (elevation in y) laid into a volume at (x, 0, elevation);
    the section reads the volume's cell on the line, and a model handed back
    warm-starts from the exact volume it came from. The imported grid's outer
    faces (its own markers 1-6) become no flow on the ground, far-field
    elsewhere: left as they were, they modelled an insulating box."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion.ert_inversion import ERTRun, _ProfileInVolume
    from PyHydroGeophysX.inversion.ert_mesh import load_inversion_mesh, profile_in_volume

    mesh = pg.createGrid(x=np.arange(-4.0, 15.0), y=np.arange(-5.0, 6.0),
                         z=np.arange(-14.0, 1.0))
    for cell in mesh.cells():
        cell.setMarker(1 if cell.center().z() < -12 else 2)
    mesh.save(str(tmp_path / "volume.bms"))
    data = pg.DataContainerERT()
    for x in range(11):
        data.createSensor(pg.Pos(float(x), -8.0))     # a profile: elevation in y
    data.createFourPointData(0, 0, 1, 2, 3)
    volume = load_inversion_mesh(tmp_path / "volume.bms", data=data, place_profile=True)
    assert np.allclose(np.array(data.sensorPositions()),
                       [(x, 0.0, -8.0) for x in range(11)])
    assert profile_in_volume(data, volume)
    outer = {}
    for face in volume.boundaries():
        if face.leftCell() is None or face.rightCell() is None:
            key = "ground" if abs(face.center().z()) < 1e-9 else "far"
            outer.setdefault(key, set()).add(face.marker())
    assert outer == {"ground": {pg.core.MARKER_BOUND_HOMOGEN_NEUMANN},
                     "far": {pg.core.MARKER_BOUND_MIXED}}

    class Inner:
        name = "pyhydro"
        starts: list = []

        def reference_model(self):
            return None

        def fit(self, *, start_model=None, **_):
            self.starts.append(start_model)
            centres = np.asarray(volume.cellCenters())
            return ERTRun(lam=1.0, chi2=1.0, iterations=1, stop="plateau",
                          convergence=[1.0], model=10.0 + centres[:, 0] - centres[:, 2],
                          response=np.ones(1), mesh=volume)

    inner = Inner()
    engine = _ProfileInVolume(inner, data, volume)
    run = engine.fit(lam=1.0, max_iterations=1, plateau_tolerance=0.01, target_chi2=1.0)
    centres = np.asarray(engine.mesh.cellCenters())
    assert engine.mesh.dim() == 2 and run.model.size == engine.mesh.cellCount()
    assert np.allclose(run.model, 10.0 + centres[:, 0] - centres[:, 1], atol=1.0)
    engine.fit(lam=1.0, max_iterations=1, plateau_tolerance=0.01, target_chi2=1.0,
               start_model=run.model)
    assert inner.starts[-1] is run.volume[1]


def test_a_3d_surveys_mesh_puts_every_electrode_on_its_ground():
    """A grid of electrodes on a slope: each one a node of the generated
    volume, the inverted cells under the array and no deeper than asked, and
    their depths (what the temperature correction reads) below that slope."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.core.section_geometry import cell_depths
    from PyHydroGeophysX.inversion.ert_mesh import build_inversion_mesh

    data = pg.DataContainerERT()
    grid = [(x, y, 50.0 + 0.2 * x) for x in (0.0, 4.0, 8.0, 12.0) for y in (0.0, 3.0, 6.0)]
    for position in grid:
        data.createSensor(pg.Pos(*position))
    data.createFourPointData(0, 0, 3, 6, 9)
    mesh = build_inversion_mesh(data, para_depth=5.0, para_boundary=1.0, survey_3d=True)
    assert mesh.dim() == 3
    nodes = np.asarray(mesh.positions())
    assert max(np.linalg.norm(nodes - p, axis=1).min() for p in grid) < 1e-9
    centres = np.asarray(mesh.cellCenters())
    inverted = np.asarray(mesh.cellMarkers()) > 1
    ground = 50.0 + 0.2 * centres[:, 0]
    assert np.all(ground[inverted] - centres[inverted, 2] < 5.0)
    assert np.all((centres[inverted, 0] > -3.0) & (centres[inverted, 0] < 15.0)
                  & (centres[inverted, 1] > -3.0) & (centres[inverted, 1] < 9.0))
    under = ((centres[:, 0] > 0) & (centres[:, 0] < 12) & (centres[:, 1] > 0)
             & (centres[:, 1] < 6))
    for sensors in (grid, None):
        np.testing.assert_allclose(cell_depths(mesh, sensors=sensors)[under],
                                   (ground - centres[:, 2])[under], atol=1e-9)


def test_prisms_split_into_tetrahedra_that_fill_them_and_fit_together():
    """ADTLERT's 3-D forward takes tetrahedra: each prism's three keep its
    volume and marker, and every face inside the mesh is shared by two of
    them, so no gap or overlap opens where neighbouring prisms meet."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion.ert_mesh import build_inversion_mesh, tetrahedral_mesh

    data = pg.DataContainerERT()
    for position in [(x, y, 50.0 + 0.2 * x) for x in (0.0, 4.0, 8.0) for y in (0.0, 3.0)]:
        data.createSensor(pg.Pos(*position))
    data.createFourPointData(0, 0, 2, 3, 5)
    prisms = build_inversion_mesh(data, para_depth=4.0, para_boundary=1.0, survey_3d=True)
    tets = tetrahedral_mesh(prisms)
    ids = np.array([[n.id() for n in cell.nodes()] for cell in tets.cells()])
    corners = np.asarray(tets.positions())[ids]
    volume = np.einsum("ij,ij->i", np.cross(corners[:, 1] - corners[:, 0],
                                            corners[:, 2] - corners[:, 0]),
                       corners[:, 3] - corners[:, 0]) / 6.0
    assert volume.min() > 0
    np.testing.assert_allclose(volume.reshape(-1, 3).sum(axis=1),
                               [cell.size() for cell in prisms.cells()], rtol=1e-9)
    assert np.all(np.asarray(tets.cellMarkers()).reshape(-1, 3).T
                  == np.asarray(prisms.cellMarkers()))
    faces = np.sort(ids[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
    _, counts = np.unique(faces, axis=0, return_counts=True)
    outer = [b.nodeCount() - 2 for b in prisms.boundaries()
             if b.leftCell() is None or b.rightCell() is None]
    assert counts.max() == 2 and np.sum(counts == 1) == sum(outer)


def _skip_where_torch_meets_another_openmp():
    """Torch beside a second OpenMP runtime aborts the whole test process (OMP
    Error #15), so such an environment skips the tests that load ADTLERT."""
    from PyHydroGeophysX._internal.openmp import openmp_conflict

    reason = openmp_conflict()
    if reason:
        pytest.skip(reason)


def test_adtlert_background_prolongation_built_sparse_matches_adtlerts_own():
    """ADTLERT fills the background cells from the parameter cells through a
    (cells x parameters) map it holds dense, gigabytes on a 3-D mesh; the
    sparse build that replaces it must give the same map."""
    pg = pytest.importorskip("pygimli")
    from types import SimpleNamespace

    from PyHydroGeophysX.inversion import ert_inversion
    from PyHydroGeophysX.inversion.ert_mesh import survey_volume_mesh, tetrahedral_mesh

    ert_inversion._enable_adtlert_float64()  # before adtlert is first imported
    _skip_where_torch_meets_another_openmp()
    pytest.importorskip("adtlert")
    from adtlert.forward import mesh_to_adtlert

    ert_inversion._use_sparse_adtlert_prolongation()
    data = pg.DataContainerERT()
    for x in (0.0, 5.0, 10.0):
        for y in (0.0, 5.0, 10.0):
            data.createSensor(pg.Pos(x, y, 0.0))
    mesh = tetrahedral_mesh(survey_volume_mesh(data))
    inverted = np.asarray(mesh.cellMarkers()) > 1
    forward = SimpleNamespace(
        mesh=mesh_to_adtlert(mesh), cell_count=int(inverted.sum()),
        _active_forward_mask=inverted, _active_forward_cell_ids=np.flatnonzero(inverted),
        _active_parameter_ids=np.arange(inverted.sum()),
        background_cell_ids=np.flatnonzero(~inverted))
    dense = ert_inversion._sparse_adtlert_prolongation.replaced(forward).toarray()
    sparse = ert_inversion._sparse_adtlert_prolongation(forward)
    assert (~inverted).any()
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)


def test_adtlert_3d_forward_matches_a_two_layer_ground():
    """ADTLERT's 3-D forward on a 3-D survey's mesh against the image-series
    answer for 100 ohm-m over 10 ohm-m: linear elements missed it by up to
    6 % (90th percentile) on this mesh, quadratic ones by well under 1 %."""
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion import ert_inversion
    from PyHydroGeophysX.inversion.ert_mesh import survey_volume_mesh

    ert_inversion._enable_adtlert_float64()  # before adtlert is first imported
    _skip_where_torch_meets_another_openmp()
    pytest.importorskip("adtlert")
    if ert_inversion._resolve_ert_engine("adtlert") != "adtlert":
        pytest.skip("the ADTLERT backend needs a CUDA GPU with cuDSS and NVRTC")

    data = pg.DataContainerERT()
    for x in np.arange(0.0, 61.0, 15.0):
        for y in np.arange(0.0, 64.0, 7.0):
            data.createSensor(pg.Pos(x, y, 0.0))
    # Wenner arrays along each line of the grid, both ways.
    lines = [[10 * i + j for j in range(10)] for i in range(5)]
    lines += [[10 * i + j for i in range(5)] for j in range(10)]
    for line in lines:
        for i in range(len(line) - 3):
            a, m, n, b = line[i:i + 4]
            data.createFourPointData(data.size(), a, b, m, n)
    data["k"] = ert.createGeometricFactors(data, numerical=False)
    mesh = survey_volume_mesh(data)
    centres = np.asarray(mesh.cellCenters())
    for cell in mesh.cells():
        cell.setMarker(2)
    deep = centres[:, 2] < -10.0
    depth = -max(max(node.z() for node in mesh.cell(int(i)).nodes())
                 for i in np.flatnonzero(deep))
    forward, _, active, _ = ert_inversion._build_adtlert_forward(data, mesh)
    rhoa = np.asarray(forward.response(np.repeat(np.where(deep, 10.0, 100.0), 3)[active]))
    forward.close()

    kappa = (10.0 - 100.0) / (10.0 + 100.0)
    images = np.arange(1, 400)
    pos = np.asarray(data.sensorPositions())
    ids = {key: np.asarray(data[key], dtype=int) for key in "abmn"}

    def potential(p, q):
        r = np.linalg.norm(pos[ids[p]] - pos[ids[q]], axis=1)[:, None]
        return 100.0 / (2 * np.pi) * (1 / r[:, 0] + 2 * np.sum(
            kappa ** images / np.sqrt(r ** 2 + (2 * images * depth) ** 2), axis=1))

    exact = np.asarray(data["k"]) * (potential("a", "m") - potential("b", "m")
                                     - potential("a", "n") + potential("b", "n"))
    error = np.abs(rhoa / exact - 1.0)
    assert np.percentile(error, 90) < 0.01 and error.max() < 0.02


def test_time_steps_sharing_one_forward_operator_get_their_own_jacobians():
    """A 3-D series' steps take turns on one forward operator; each step's
    Jacobian must be that of its own readings and its own model."""
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert
    from PyHydroGeophysX.inversion.time_lapse import (
        _StepForward, _calculate_forward, _calculate_jacobian)

    first = ert.createData(elecs=np.linspace(0.0, 10.0, 6), schemeName="dd")
    first["k"] = ert.createGeometricFactors(first, numerical=False)
    second = pg.DataContainerERT(first)
    second.remove(np.arange(second.size()) % 3 == 0)
    mesh = pg.meshtools.createParaMesh(first.sensors(), paraDepth=4.0, quality=33.0)
    shared = ert.ERTModelling()
    shared.setData(first)
    shared.setMesh(mesh)
    cells = shared.paraDomain.cellCount()
    models = np.log(np.c_[np.full(cells, 100.0),
                          np.linspace(20.0, 400.0, cells)]).ravel(order="F")
    steps = [_StepForward(shared, first), _StepForward(shared, second)]
    _, responses = _calculate_forward(steps, models, mesh, 2, with_responses=True)
    _, joint = _calculate_jacobian(steps, models, mesh, 2, responses=responses)
    rows = 0
    for index, data in enumerate((first, second)):
        own = ert.ERTModelling()
        own.setData(data)
        own.setMesh(mesh)
        alone = _calculate_jacobian([own], models[index * cells:(index + 1) * cells], mesh, 1)[1]
        block = joint[rows:rows + data.size(), index * cells:(index + 1) * cells]
        # PyGIMLi's threaded sensitivities differ in the last digits run to run.
        np.testing.assert_allclose(block, alone, atol=1e-3 * np.abs(alone).max())
        rows += data.size()
    assert rows == joint.shape[0]


#: E4D's modes 3 and 4 as far as their files go: inputs read the way
#: READ_INP.F90 reads them, refusing what E4D refuses, and E4D's outputs written
#: as it writes them - a sigma.N per update, the simulated data rewritten at
#: every forward run, a time-lapse step starting from the last forward run.
_E4D_STAND_IN = r'''
import sys, time
from pathlib import Path
import numpy as np

def records(name):
    return [line.split() for line in Path(name).read_text().splitlines() if line.strip()]

updates, pause = int(sys.argv[1]), float(sys.argv[2])
inp = records("e4d.inp")
mode, mesh, srv, sig, out, inv = (row[0] for row in inp[:6])
cut = mesh.index(".")
assert mode == ("4" if len(inp) > 7 else "3") and mesh[cut:] == ".1.node"
trn = np.loadtxt(mesh[:cut + 1] + "trn")
node = records(mesh[:cut + 2] + ".node")
nodes = np.array([[float(v) for v in row[1:4]] for row in node[1:]])
assert {row[5] for row in node[1:]} == {"0", "1", "2"}
elements = records(mesh[:cut + 2] + ".ele")
ne = int(elements[0][0])
assert min(int(row[5]) for row in elements[1:]) >= 1
assert int(records(mesh[:cut + 2] + ".neigh")[0][0]) == ne

def survey(name, base=None):
    rows = records(name)
    n = int(rows[0][0])
    where = np.array([[float(v) for v in row[1:4]] for row in rows[1:n + 1]])
    gap = np.linalg.norm(nodes[None] - (where - trn)[:, None], axis=2).min(axis=1)
    assert gap.max() < 1e-3                      # every electrode on a node
    m = int(rows[n + 1][0])
    meas = rows[n + 2:n + 2 + m]
    abmn = np.array([[int(v) for v in row[1:5]] for row in meas])
    assert abmn.min() >= 0 and abmn.max() <= n and len(meas) == m
    if base is not None:                         # get_dobs_tl: same ABMN, in order
        assert np.array_equal(abmn, base)
    data = np.array([[float(v) for v in row[5:7]] for row in meas])
    assert np.all(data[:, 1] > 0)
    return abmn, data[:, 0], data[:, 1]

abmn, dobs, sd = survey(srv)
start = records(sig)
assert int(start[0][0]) == ne
sigma = np.array([float(row[0]) for row in start[1:ne + 1]])
dpd = records(out)[1][0]
options = records(inv)
blocks, line = int(options[0][0]), 1
for _ in range(blocks):
    expected = ("8", "pref") if mode == "4" else ("2", "0.0")
    assert (options[line + 1][0], options[line + 4][0]) == expected
    line += 6
assert float(options[line + 1][0]) > 0 and options[line + 4][0] == "3"
steps = []
if mode == "4":
    assert inp[7][1] == "2"
    listing = records(inp[7][0])
    steps = [(row[0], float(row[1])) for row in listing[1:int(listing[0][0]) + 1]]
log = open("e4d.log", "w")

def report(header, chi2):
    log.write(f"\n {header}\n Chi2 is currently {chi2:10.4g}   Target value is   1.000\n"
              " ****\n")
    log.flush()

def forward(observed, factor):
    predicted = observed * factor
    with open(dpd, "w") as f:
        f.write(f" {len(observed)}\n" + "".join(
            f"{i + 1:8d}{a:8d}{b:8d}{m:8d}{n:8d}{o:15.6g}{p:15.6g}\n"
            for i, ((a, b, m, n), o, p) in enumerate(zip(abmn, observed, predicted))))
    return float(np.mean(((observed - predicted) / sd) ** 2))

def invert(observed, sigma, baseline):
    # A time-lapse step starts from the previous forward run: no new data file.
    chi2 = forward(observed, 1.3) if baseline else 9.0
    report("*** CONVERGENCE STATISTICS AT STARTING MODEL ***", chi2)
    for it in range(1, updates + 1):
        time.sleep(pause)                        # the Jacobian takes a while
        sigma = sigma * 1.1
        chi2 = forward(observed, 1.0 + 0.3 / (it + 1))
        if baseline:
            Path(f"sigma.{it}").write_text(f" {ne} 1 {chi2}\n"
                                           + "".join(f" {v}\n" for v in sigma))
        report(f"*** CONVERGENCE STATISTICS AFTER INVERSE UPDATE # {it:03d} ***", chi2)
    return sigma, chi2

sigma, chi2 = invert(dobs, sigma, True)
for name, t in steps:
    _, observed, sd = survey(name, abmn)
    sigma, chi2 = invert(observed, sigma, False)
    Path(f"tl_sig{t:8.3f}".replace(" ", "")).write_text(
        f" {ne} 1 {chi2}\n" + "".join(f" {v}\n" for v in sigma))
'''


def _tetrahedral_box(nx, ny, nz):
    """A box of unit cubes, each cut into six tetrahedra along one diagonal."""
    import pygimli as pg

    grid = np.stack(np.meshgrid(np.arange(nx + 1.0), np.arange(ny + 1.0),
                                -np.arange(nz + 1.0), indexing="ij"), -1)
    index = np.arange(grid[..., 0].size).reshape(grid.shape[:3])
    mesh = pg.Mesh(3)
    for point in grid.reshape(-1, 3):
        mesh.createNode(pg.Pos(*point))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = {(a, b, c): int(index[i + a, j + b, k + c])
                     for a in (0, 1) for b in (0, 1) for c in (0, 1)}
                inner = abs(i + 0.5 - nx / 2) < nx / 2 - 1 and k == 0
                for path in ((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 1, 0)), \
                        ((0, 1, 0), (0, 1, 1)), ((0, 1, 1), (0, 0, 1)), \
                        ((0, 0, 1), (1, 0, 1)), ((1, 0, 1), (1, 0, 0)):
                    mesh.createCell([v[0, 0, 0], v[path[0]], v[path[1]], v[1, 1, 1]],
                                    marker=2 if inner else 1)
    mesh.createNeighborInfos()
    return mesh


def test_the_e4d_engine_writes_what_e4d_reads_and_reads_back_what_it_writes(tmp_path):
    """E4D is an external program, so a stand-in that reads its inputs the way
    E4D does checks the files; the engine must stop E4D at the iteration limit
    (E4D has none of its own) and keep each time-lapse survey's simulated
    data, which E4D overwrites at the next survey's first forward run."""
    pg = pytest.importorskip("pygimli")
    import sys

    from PyHydroGeophysX.inversion import e4d

    mesh = _tetrahedral_box(6, 2, 2)
    data = pg.DataContainerERT()
    for x in range(1, 6):
        data.createSensor(pg.Pos(float(x), 1.0, 0.0))
    for row, (a, b, m, n) in enumerate([(0, 1, 2, 3), (1, 2, 3, 4), (0, -1, 2, 3)]):
        data.createFourPointData(row, a, b, m, n)
    data["k"] = np.array([10.0, 10.0, -20.0])
    data["rhoa"] = np.array([80.0, 100.0, 120.0])
    data["err"] = np.full(3, 0.05)
    stand_in = tmp_path / "e4d_stand_in.py"
    stand_in.write_text(_E4D_STAND_IN)

    def options(updates, pause):
        return {"command": f'"{sys.executable}" "{stand_in}" {updates} {pause}',
                "workdir": str(tmp_path / f"e4d_{updates}")}

    engine = e4d.E4DEngine(data, mesh, options=options(5, 1.0))
    run = engine.fit(lam=10.0, max_iterations=2, plateau_tolerance=0.01, target_chi2=1.0)
    folder = Path(run.metrics["e4d_run"])
    survey = e4d.read_e4d_survey(folder / e4d.SURVEY_FILE)
    assert survey["abmn"].tolist() == [[1, 2, 3, 4], [2, 3, 4, 5], [1, 0, 3, 4]]
    assert np.allclose(survey["resistance"], [8.0, 10.0, -6.0])
    assert np.allclose(survey["std"], [0.4, 0.5, 0.3])
    assert (run.stop, run.iterations) == ("iteration_cap", 2)
    assert np.allclose(run.model, 100.0 / 1.1 ** 2)          # sigma.2, on the marked cells
    assert len(run.model) == int(np.sum(np.asarray(mesh.cellMarkers()) > 1))
    assert np.allclose(run.response, [80.0, 100.0, 120.0] * np.array([1.1, 1.1, 1.1]), rtol=1e-5)
    assert np.isclose(run.chi2, np.mean((0.1 * np.array([8.0, 10.0, 6.0])
                                         / np.array([0.4, 0.5, 0.3])) ** 2), rtol=1e-4)
    assert len(run.convergence) == 3                          # start and two updates

    later = pg.DataContainerERT(data)
    later["rhoa"] = np.asarray(data["rhoa"]) * 1.2
    missing = pg.DataContainerERT(data)
    missing.markInvalid(pg.core.BVector(np.array([False, True, False])))
    missing.removeInvalid()                                   # one survey lost a reading
    series = e4d.invert_e4d_time_lapse([data, missing, later], mesh, lam=10.0,
                                       options=options(1, 1.5))
    assert series.final_models.shape == (len(run.model), 3)
    assert np.allclose(series.final_models[:, -1], 100.0 / 1.1 ** 3)
    assert series.meta["e4d"]["measurements"] == 2
    assert series.meta["e4d"]["missing_fit"] == []
    assert np.all(np.isfinite(series.iteration_chi2))
    assert np.allclose(series.responses[2], np.asarray(later["rhoa"])[[0, 2]] * 1.15, rtol=1e-5)


_R2_OUT = """
 Processing dataset   1
   Iteration   1
     Initial RMS Misfit:        12.10       Number of data ignored:     0
     Alpha:         968.573   RMS Misfit:        4.72  Roughness:       14.393
     Alpha:         449.572   RMS Misfit:        3.68  Roughness:       15.153
     Final RMS Misfit:        3.68
   Iteration   2
     Initial RMS Misfit:         3.68       Number of data ignored:     0
     Alpha:         208.673   RMS Misfit:        1.00  Roughness:       25.289
     Final RMS Misfit:        1.00
 Solution converged - Outputing results to file
 Processing dataset   2
   Iteration   1
     Initial RMS Misfit:         2.00       Number of data ignored:     0
     Alpha:          96.857   RMS Misfit:        1.50  Roughness:       37.220
     Final RMS Misfit:        1.50
 WARNING: Solution not converged in   1 iterations
"""


def test_r2_and_r3t_hold_zones_land_on_their_cells_and_invert_series_and_3d(
        synthetic_series, tmp_path):
    """R2 and R3t are Binley's external programs, which ResIPy carries. Their
    log is read for the misfit, the weight they chose and why they stopped.
    Where R2 can run, a fixed zone must stay at its value, the model must land
    on the cells R2 reports it for, the prediction handed back must be R2's
    own, lambda must not be reported as if it had been used, and a series -
    R2's difference inversion - must see the shallow layer grow more resistive
    (50, 60, 75 ohm-m over 400). Every apparent resistivity of that short array
    rises by a third or more, so the smoothest change R2 finds fades with depth
    rather than stopping at the layer. Where R3t can run, data it predicts for
    a conductive block on a 3-D mesh must invert back to that block."""
    from PyHydroGeophysX.inversion import r2

    (tmp_path / "R2.out").write_text(_R2_OUT)
    datasets = r2.read_r2_out(tmp_path / "R2.out")["datasets"]
    assert [d["rms"] for d in datasets] == [[12.1, 3.68, 1.0], [2.0, 1.5]]
    assert [d["stop"] for d in datasets] == ["target", "iteration_cap"]
    assert datasets[0]["alpha"] == [449.572, 208.673]

    pytest.importorskip("pygimli")
    launcher = r2.find_r2("r2")
    if not launcher.runs:
        pytest.skip(f"R2 cannot run here: {launcher.reason}")
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion.ert_inversion import run_ert_manager_inversion
    from PyHydroGeophysX.inversion.ert_zones import zone_prior

    files, mesh = synthetic_series
    result = run_ert_manager_inversion(
        files[0], tmp_path / "single", engine="r2", zones=[BLOCK, TOP], auto_lambda=True,
        max_iterations=10, mesh_quality=33, para_depth=8)
    assert result["auto_lambda_status"] == "not_applicable" and result["zones_fixed_held"]
    assert "lambda" not in result["metrics"]
    assert np.isfinite(result["metrics"]["smoothing_alpha"])
    manager = result["mgr"]
    prior = zone_prior(manager.paraDomain, [BLOCK, TOP])
    assert prior.fixed.sum() > 0 and np.allclose(manager.model[prior.fixed], 400.0)
    assert not np.allclose(manager.model[prior.in_zone & ~prior.fixed], 50.0)

    folder = Path(result["r2"]["run_dir"])
    written = np.loadtxt(folder / "f001_res.dat")          # x, z, rho, log10 rho
    order = np.load(folder / "order.npy")
    row = np.empty(len(order), dtype=int)
    row[order] = np.arange(len(order))
    mine = written[row[np.load(folder / "cell_elements.npy")]]
    centres = np.asarray(manager.paraDomain.cellCenters())[:, :2]
    assert np.ptp(centres[:, 0] - mine[:, 0]) < 5e-3     # one shift, to the array's centre
    assert np.allclose(centres[:, 1], mine[:, 1], atol=5e-3)
    assert np.allclose(manager.model, mine[:, 2])
    data = np.load(folder / "data_001.npz")
    errors = r2.read_r2_errors(folder / "f001_err.dat")
    assert np.allclose(np.asarray(manager.response) / data["k"] / data["fitted"],
                       errors["calculated"] / errors["observed"], rtol=1e-4)

    series = r2.invert_r2_time_lapse([ert.load(f) for f in files], mesh, program="r2",
                                     max_iterations=10,
                                     options={"workdir": str(tmp_path / "series")})
    assert series.final_models.shape[1] == 3
    depth = np.asarray(series.mesh.cellCenters())[:, 1]
    change = series.final_models[:, 2] / series.final_models[:, 0]
    shallow, deep = np.median(change[depth > -2.0]), np.median(change[depth < -6.0])
    assert 1.3 < shallow < 1.7 and shallow > deep + 0.1

    # R3t on a 3-D mesh: data R3t itself predicts for a conductive block are
    # inverted back to it, on the marked cells of the mesh.
    three_d = r2.find_r2("r3t")
    if not three_d.runs:
        return
    pg = pytest.importorskip("pygimli")
    box = _tetrahedral_box(10, 4, 3)
    survey = pg.DataContainerERT()
    places = [(x, y) for y in (1, 2, 3) for x in range(1, 10)]
    for x, y in places:
        survey.createSensor(pg.Pos(float(x), float(y), 0.0))
    lines = [[places.index((x, y)) for x in range(1, 10)] for y in (1, 2, 3)]
    quads = [(line[a], line[a + 1], line[a + 1 + s], line[a + 2 + s])
             for line in lines for s in (1, 2, 3) for a in range(len(line) - 2 - s)]
    for row, quad in enumerate(quads):
        survey.createFourPointData(row, *quad)
    survey["k"] = np.asarray(pg.physics.ert.geometricFactors(survey), dtype=float)
    survey["rhoa"] = np.full(len(quads), 100.0)
    survey["err"] = np.full(len(quads), 0.03)
    truth = r2.R2Engine(survey, box, program="r3t", options={"workdir": str(tmp_path / "truth")})
    centres = np.asarray(box.cellCenters())
    block = (np.abs(centres[:, 0] - 5.0) < 1.5) & (centres[:, 2] > -1.0)
    folder = truth._prepare([{"abmn": truth._abmn, "data": truth._resistance, "std": truth._std,
                              "fitted": truth._resistance, "k": truth._k}],
                            start=np.where(block, 20.0, 100.0), tolerance=1.0, max_iterations=1)
    (folder / "f001_res.dat").write_bytes((folder / r2.START_FILE).read_bytes())
    survey["r"] = r2.forward_r2(folder, three_d)
    survey["rhoa"] = np.asarray(survey["r"]) * np.asarray(survey["k"])
    fit = r2.R2Engine(survey, box, program="r3t", options={"workdir": str(tmp_path / "r3t")}).fit(
        lam=0.0, max_iterations=6, plateau_tolerance=0.0, target_chi2=1.0)
    inside = (np.abs(np.asarray(fit.mesh.cellCenters())[:, 0] - 5.0) < 1.0)
    assert len(fit.model) == int(np.sum(np.asarray(box.cellMarkers()) > 1))
    assert np.median(fit.model[inside]) < 0.8 * np.median(fit.model[~inside])
    assert np.allclose(fit.response, np.asarray(survey["rhoa"]), rtol=0.1)


# --------------------------------------------------------------------------
# Magnetotellurics
# --------------------------------------------------------------------------

_MT_RHO, _MT_THICKNESS = np.array([100.0, 10.0, 1000.0]), np.array([500.0, 2000.0])


def _mt_run(rng, sample_rate=64.0, n=2 ** 16, noise=0.03):
    """Natural-field-like H and the E a layered earth makes of it, in field units."""
    from PyHydroGeophysX.data_processing import mt

    def field():
        walk = np.cumsum(rng.standard_normal(n)) * 0.02 + rng.standard_normal(n)
        return walk - walk.mean()

    hx, hy = field(), field()
    f = np.fft.rfftfreq(n, 1.0 / sample_rate)
    z = np.zeros(f.size, complex)
    z[1:] = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, f[1:]) / mt.FIELD_TO_OHM
    ex = np.fft.irfft(z * np.fft.rfft(hy), n=n)
    ey = np.fft.irfft(-z * np.fft.rfft(hx), n=n)
    ex += noise * ex.std() * rng.standard_normal(n)
    ey += noise * ey.std() * rng.standard_normal(n)
    channels = [mt.Channel("ex", ex, "mV/km"), mt.Channel("ey", ey, "mV/km"),
                mt.Channel("hx", hx, "nT"), mt.Channel("hy", hy, "nT")]
    return mt.TimeSeriesRun(channels, sample_rate, "2024-01-01T00:00:00", station="T1",
                            latitude=41.66, longitude=-91.53)


def test_mt_processing_recovers_a_layered_impedance_with_honest_errors(tmp_path):
    """The impedance, its sign convention and its error bars; and EDI / EMTF XML keep them."""
    from PyHydroGeophysX.data_processing import mt

    tf = mt.process_mt(_mt_run(np.random.default_rng(3)))
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
    for (i, j), sign in (((0, 1), 1.0), ((1, 0), -1.0)):
        miss = tf.z[:, i, j] - sign * true
        assert np.median(np.abs(miss) / np.abs(true)) < 0.04
        # Errors neither hide the scatter nor swamp it, and are those of the real and of the
        # imaginary part alike (the EDI's convention), not the complex error, sqrt(2) larger.
        parts = np.r_[miss.real, miss.imag] / np.r_[tf.z_err[:, i, j], tf.z_err[:, i, j]]
        assert 0.9 < np.sqrt(np.mean(parts ** 2)) < 1.5
    for name, write in (("site.edi", mt.write_edi), ("site.xml", mt.write_emtf_xml)):
        back = mt.read_transfer_function(write(tf, tmp_path / name))
        assert np.allclose(back.frequency, tf.frequency, rtol=1e-6)
        assert np.allclose(back.z, tf.z, rtol=1e-4, atol=1e-12 * np.abs(tf.z).max())
        assert np.allclose(back.z_err, tf.z_err, rtol=1e-3)


def test_mt_a_reversed_layout_read_with_its_azimuths_keeps_the_impedance_in_its_quadrants(tmp_path):
    """Ex laid out south, Ey and Hy pointing west: Zyx comes out with the wrong sign
    unless the recording is read with the channels' azimuths."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(5), sample_rate=1.0, n=2 ** 14)
    sign = {"ex": -1.0, "ey": -1.0, "hx": 1.0, "hy": -1.0}
    with open(tmp_path / "site.txt", "w") as handle:   # LEMI-424: one line a second
        for k in range(run["ex"].data.size):
            hx, hy, ex, ey = (sign[c] * run[c].data[k] for c in ("hx", "hy", "ex", "ey"))
            handle.write(f"2024 01 01 {k // 3600:02d} {k // 60 % 60:02d} {k % 60:02d} {hx:.7e} "
                         f"{hy:.7e} 0 20 20 {ex:.7e} {ey:.7e} 0 0 12 250 4139.6 N 9131.8 W 8 1 0\n")
    reader = {"dipole_lengths": {"ex": 1000.0, "ey": 1000.0}, "components": ["hx", "hy", "ex", "ey"]}
    as_laid = mt.process_mt(mt.read_timeseries(tmp_path / "site.txt", **reader))
    turned = mt.process_mt(mt.read_timeseries(tmp_path / "site.txt",
                                              azimuths={"ex": 180, "ey": 270, "hy": 270}, **reader))
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, turned.frequency)
    assert np.median(np.abs(turned.z[:, 0, 1] - true) / np.abs(true)) < 0.05
    assert np.median(np.abs(turned.z[:, 1, 0] + true) / np.abs(true)) < 0.05
    assert np.median(np.abs(as_laid.z[:, 1, 0] - true) / np.abs(true)) < 0.05
    with pytest.raises(ValueError, match="hz"):
        mt.read_timeseries(tmp_path / "site.txt", azimuths={"hz": 0}, **reader)


def test_mt_a_dipole_that_halves_midway_read_with_its_new_length_keeps_the_impedance():
    """An electrode breaks off a line laid out about a ground electrode: from then on the
    receiver measures the other arm, half the line. Read as the whole line, Zyx falls; the
    part after the break read with half the length gives it back."""
    from PyHydroGeophysX.data_processing import mt
    from PyHydroGeophysX.data_processing.mt.timeseries import dipole_stage, unit_stage

    run = _mt_run(np.random.default_rng(8))
    volts = run["ey"].data * 100.0 / 1000.0 * 1e-3            # mV/km on 100 m, in V
    half = volts.size // 2
    volts[half:] *= 0.5
    ey = mt.Channel("ey", volts, "V", response=[dipole_stage(100.0), unit_stage("mV", "V")])
    run = mt.TimeSeriesRun({**run.channels, "ey": ey}, run.sample_rate, run.start)
    before, after = run.slice(0, half), run.slice(half)
    as_laid = mt.process_mt([before, after])
    corrected = mt.process_mt([before, after.with_dipole_length("ey", 50.0)])
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, corrected.frequency)
    assert np.median(np.abs(corrected.z[:, 1, 0] + true) / np.abs(true)) < 0.05
    assert np.median(np.abs(as_laid.z[:, 1, 0]) / np.abs(true)) < 0.9
    assert after.with_dipole_length("ey", 50.0)["ey"].dipole_length == 50.0
    with pytest.raises(ValueError, match="dipole"):
        run.with_dipole_length("hx", 50.0)


def test_mt_interference_on_the_receiver_clock_is_found_and_removed_before_the_impedance():
    """A pulse every 4 s of GPS time in Ey and Hx biases Zyx; found and subtracted, it does not."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    pulse = np.zeros(run.n_samples)
    pulse[10::256] = 1.0                                   # 64 Hz: every 4 s, starting on the minute
    pulse = np.convolve(pulse, [1.0, -0.6, 0.2], mode="same")
    for name in ("ey", "hx"):
        run[name].data = run[name].data + 10 * run[name].data.std() * pulse
    # Folded on 30 s the 4 s pulse still shows; it is not taken for a second interference.
    assert mt.periodic_interference(run, (4.0, 30.0)) == {4.0: ["ey", "hx"]}
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, mt.process_mt(run).frequency)
    for periods, worst in (((), None), ((4.0,), 0.04)):
        tf = mt.process_mt(run, periodic_noise=periods)
        miss = np.median(np.abs(tf.z[:, 1, 0] + true) / np.abs(true))
        assert (miss > 0.3) if worst is None else (miss < worst)
    # A period the run does not hold is left alone (the comb would take the field at its harmonics),
    # unless asked to remove it anyway.
    four = mt.process_mt(run, periodic_noise=(4.0,))
    assert np.allclose(mt.process_mt(run, periodic_noise=(4.0, 30.0)).z, four.z, equal_nan=True)
    forced = mt.process_mt(run, periodic_noise=(4.0, 30.0), periodic_where_found=False)
    assert not np.allclose(forced.z, four.z, equal_nan=True)
    # Removed from a run without it, it changes nothing - below and between its harmonics too. Each
    # cycle's own mean taken off made the field's drift a staircase: up to 27 % off at 0.2 Hz.
    clean = _mt_run(np.random.default_rng(3))
    plain = mt.process_mt(clean)
    tf = mt.process_mt(clean, periodic_noise=(4.0,), periodic_cycles=5)
    assert np.max(np.abs(tf.z[:, 0, 1] - plain.z[:, 0, 1]) / np.abs(plain.z[:, 0, 1])) < 0.1


def test_mt_receiver_interference_in_bursts_too_short_to_fold_is_removed_with_their_neighbours():
    """Bursts of 9.4 s every 24 s with a pulse every 4 s: too short to fold, but each burst holds the
    pulses where its neighbours at the same phase do. They used to be kept as recorded."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    pulse = np.zeros(run.n_samples)
    pulse[10::256] = 1.0
    pulse = np.convolve(pulse, [1.0, -0.6, 0.2], mode="same")
    for name in ("ey", "hx"):
        run[name].data = run[name].data + 10 * run[name].data.std() * pulse
    bursts = [run.slice(i, i + 600) for i in range(0, run.n_samples - 600, 1536)]
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, mt.process_mt(bursts).frequency)
    for periods, worst in (((), None), ((4.0,), 0.06)):
        tf = mt.process_mt(bursts, periodic_noise=periods)
        miss = np.median(np.abs(tf.z[:, 1, 0] + true) / np.abs(true))
        assert (miss > 0.3) if worst is None else (miss < worst)


def test_mt_power_line_hum_below_the_nyquist_is_found_and_notched_before_the_impedance():
    """60 Hz hum in 150 Hz data, its frequency wandering: it leaks into bands far from it and pulls
    the phase towards 0; notched out, it does not."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3), sample_rate=150.0)
    t = np.arange(run.n_samples) / 150.0
    hum = np.cos(2 * np.pi * 60.0 * t + 0.5 * (1 - np.cos(2 * np.pi * t / 80)))   # 60 +- 0.04 Hz
    for name, a in (("ex", 3000), ("ey", -2000), ("hx", 1000), ("hy", 1500)):
        run[name].data = run[name].data + a * run[name].data.std() * hum
    assert mt.powerline_frequency(run) == 60.0
    for hum_off, worst in ((None, None), (60.0, 0.06)):
        tf = mt.process_mt(run, powerline=hum_off)
        true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
        high = tf.frequency > 5.0
        miss = np.median(np.abs(tf.z[high, 0, 1] - true[high]) / np.abs(true[high]))
        assert (miss > 0.5) if worst is None else (miss < worst)


def test_mt_power_line_hum_on_a_two_second_burst_is_fitted_out_where_a_notch_leaves_it():
    """60.07 Hz hum and harmonics, 8000x the field, in a 2 s burst at 2400 Hz: off its 0.5 Hz bins it
    leaks across the spectrum, so zeroing bins left 5-15 % of it; each line fitted, next to nothing."""
    from PyHydroGeophysX.data_processing import mt

    rng = np.random.default_rng(5)
    t = np.arange(4800) / 2400.0
    field = rng.standard_normal(t.size)
    hum = sum(1e4 / k * np.cos(2 * np.pi * 60.07 * k * t + 0.7 * k) for k in range(1, 6))
    run = mt.TimeSeriesRun([mt.Channel("ex", field + hum, "mV/km"), mt.Channel("hx", 0.3 * field - 0.5 * hum, "nT")],
                           2400.0, "2024-01-01T00:00:13")
    out = mt.remove_powerline(run, 60.0)
    assert np.std(out["ex"].data - field) < 1e-3 * np.std(hum)
    assert np.std(out["hx"].data - 0.3 * field) < 1e-3 * np.std(hum)


def test_mt_windows_at_the_recorders_full_scale_are_left_out_of_the_impedance():
    """10 % of the time the field is 10x stronger and Ex clips: those windows pulled rho_a to 2/3 of the
    truth with small errors; marked by the reader's full scale, they are left out."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    rng = np.random.default_rng(11)
    storm = np.zeros(run.n_samples)
    for start in rng.choice(np.arange(0, run.n_samples - 1024, 1024), int(0.1 * run.n_samples / 1024), replace=False):
        storm[start:start + 1024] = 1.0
    for name in ("ex", "ey", "hx", "hy"):
        run[name].data = run[name].data * (1 + 9 * storm)
    full = 3 * np.std(run["ex"].data[storm == 0])
    run["ex"].data = np.clip(run["ex"].data, -full, full)
    run["ex"].metadata["full_scale"] = full
    for drop, ok in ((False, False), (True, True)):
        tf = mt.process_mt(run, drop_saturated=drop)
        true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
        miss = np.median(np.abs(tf.z[:, 0, 1] - true) / np.abs(true))
        assert (miss < 0.03) if ok else (miss > 0.1)


def test_mt_remote_reference_marks_the_elements_whose_input_the_remote_does_not_share():
    """A remote whose Hy is noise leaves Zxy and Zyy a ratio of cross-spectra near zero. Each band reports
    the reference coherence; with min_reference_coherence those elements, and only they, get errors of
    100 % or more, while Zyx (from Hx, which the remote shares) keeps its own."""
    from PyHydroGeophysX.data_processing import mt

    rng = np.random.default_rng(5)
    run = _mt_run(rng)
    remote = mt.TimeSeriesRun([mt.Channel("hx", run["hx"].data + 0.1 * rng.standard_normal(run.n_samples), "nT"),
                               mt.Channel("hy", rng.standard_normal(run.n_samples), "nT")],
                              run.sample_rate, run.start, station="R1")
    plain = mt.process_mt(run, remote=remote)
    coherence = plain.metadata["reference_coherence"]
    assert min(c["hx"] for c in coherence) > 0.8 and max(c["hy"] for c in coherence) < 0.1
    assert not any(plain.metadata["reference_too_weak"])
    marked = mt.process_mt(run, remote=remote, min_reference_coherence=0.3)
    assert all(weak == ["hy"] for weak in marked.metadata["reference_too_weak"])
    assert np.all(marked.z_err[:, :, 1] >= np.abs(marked.z[:, :, 1]) * (1 - 1e-9))
    assert np.allclose(marked.z_err[:, :, 0], plain.z_err[:, :, 0])


def test_mt_multitaper_where_noisy_keeps_the_one_taper_estimate_within_its_errors():
    """Ex as noisy as its signal: the bands where Zxy's error is above 5 % are estimated again with five
    tapers. Which of the two is right is not known, so the errors hold the one-taper estimate; Zyx, clean,
    is left as it was, its errors too (they took the other output's signal power)."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    run["ex"].data = run["ex"].data + run["ex"].data.std() * np.random.default_rng(8).standard_normal(run.n_samples)
    plain = mt.process_mt(run, jackknife=True)
    tf = mt.process_mt(run, jackknife=True, multitaper_above=0.05, multitaper_tapers=5)
    tapered = np.array(["ex" in t for t in tf.metadata["tapered"]])
    clean = np.array(["ey" not in t for t in tf.metadata["tapered"]])
    assert np.allclose(tf.frequency, plain.frequency) and 10 < tapered.sum() < tapered.size
    assert np.all(tf.z_err[tapered, 0, 1] >= np.abs(tf.z[tapered, 0, 1] - plain.z[tapered, 0, 1]))
    assert np.allclose(tf.z[clean, 1, 0], plain.z[clean, 1, 0])
    assert np.allclose(tf.z_err[clean, 1, 0], plain.z_err[clean, 1, 0], rtol=0.01)
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
    miss = {name: np.median(np.abs(x.z[:, 0, 1] - true) / np.abs(true)) for name, x in (("one", plain), ("five", tf))}
    assert miss["five"] < 0.5 * miss["one"]
    parts = np.r_[(tf.z[:, 0, 1] - true).real, (tf.z[:, 0, 1] - true).imag] / np.r_[tf.z_err[:, 0, 1], tf.z_err[:, 0, 1]]
    assert np.sqrt(np.mean(parts ** 2)) < 1.0


def test_mt_rotation_keeps_what_missing_elements_do_not_enter_and_the_jackknife_errors():
    """Zxy and Zyx only (Zxx, Zyy missing): 0 x NaN made every element missing, even rotated by 0. And a
    rotation recomputed jackknife errors from the approximate covariance, changing them by 0.8-1.7x."""
    from PyHydroGeophysX.data_processing import mt

    tf = mt.process_mt(_mt_run(np.random.default_rng(4)), jackknife=True)
    assert np.allclose(tf.rotated(0.0).z_err, tf.z_err)
    assert np.allclose(tf.rotated(30.0).rotated(0.0).z_err, tf.z_err)
    off = tf.copy()
    off.z[:, 0, 0] = off.z[:, 1, 1] = np.nan
    off.z_err[:, 0, 0] = off.z_err[:, 1, 1] = np.nan
    assert np.allclose(off.rotated(0.0).z[:, 0, 1], off.z[:, 0, 1])
    assert np.allclose(off.rotated(90.0).z[:, 0, 1], -off.z[:, 1, 0])
    assert np.isnan(off.rotated(30.0).z[:, 0, 1]).all()


def test_mt_determinant_errors_follow_every_element_to_first_order():
    """The determinant's error used half the off-diagonal errors' rms, which ignores the elements' sizes
    and the diagonal: here 9x too small. It must match a Monte Carlo of the elements' errors."""
    from PyHydroGeophysX.data_processing import mt
    from PyHydroGeophysX.data_processing.mt.inversion1d import sounding_from_tf

    z = np.array([[[0.3 + 0.1j, 2.0 + 1.5j], [-0.5 - 0.4j, 0.2 - 0.3j]]])
    err = np.array([[[0.05, 0.02], [0.08, 0.04]]])
    site = mt.TransferFunction(frequency=np.array([1.0]), z=z, z_err=err, station="D")
    relative = np.radians(sounding_from_tf(site, mode="det", error_floor=1e-6).phase_err[0, 0])
    rng = np.random.default_rng(1)
    draws = z + err * (rng.standard_normal((4000, 2, 2)) + 1j * rng.standard_normal((4000, 2, 2)))
    det = mt.TransferFunction(frequency=np.ones(4000), z=draws, station="D").determinant() - site.determinant()[0]
    monte_carlo = np.sqrt(np.mean(np.r_[det.real, det.imag] ** 2)) / np.abs(site.determinant()[0])
    assert abs(relative / monte_carlo - 1) < 0.1


def test_mt_short_bursts_with_electrode_offsets_keep_the_deepest_levels_unbiased():
    """32 bursts of 2048 samples, E offsets 2000x the field and H offsets too: the decimation filter
    must not ring the offsets' edges into the windows (it used to, by up to 10x)."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    for name, a in (("ex", 2000), ("ey", -1500), ("hx", 300), ("hy", -200)):
        run[name].data = run[name].data + a * run[name].data.std()
    bursts = [run.slice(i, i + 2048) for i in range(0, run.n_samples, 2048)]
    tf = mt.process_mt(bursts)
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
    deepest = tf.frequency < np.sort(tf.frequency)[5]
    assert np.max(np.abs(tf.z[deepest, 0, 1] - true[deepest]) / np.abs(true[deepest])) < 0.05


def test_mt_bursts_of_magnetic_noise_pull_the_m_estimate_but_not_leverage_weights_or_presorting():
    """2 % of the windows with 30x noise in Hx, Hy: large leverage, which only BI or presorting resists."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    rng = np.random.default_rng(7)
    noisy = np.zeros(run.n_samples, bool)
    for start in rng.choice(np.arange(0, run.n_samples - 256, 256), int(0.02 * run.n_samples / 256), replace=False):
        noisy[start:start + 256] = True
    for name in ("hx", "hy"):
        run[name].data = run[name].data + noisy * 30 * run[name].data.std() * rng.standard_normal(run.n_samples)
    for options, worst in (({}, None), ({"bounded_influence": True}, 0.06), ({"min_coherence": 0.5}, 0.06)):
        tf = mt.process_mt(run, **options)
        true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
        miss = np.median(np.abs(tf.z[:, 0, 1] - true) / np.abs(true))
        assert (miss > 0.5) if worst is None else (miss < worst), options
    # 10 % of the windows with 10x noise: leverage weights recomputed afresh each iteration gave a
    # point back its full weight once it was downweighted, and settled nowhere (0.9 off).
    run = _mt_run(np.random.default_rng(3))
    noisy = np.zeros(run.n_samples, bool)
    for start in rng.choice(np.arange(0, run.n_samples - 256, 256), int(0.1 * run.n_samples / 256), replace=False):
        noisy[start:start + 256] = True
    for name in ("hx", "hy"):
        run[name].data = run[name].data + noisy * 10 * run[name].data.std() * rng.standard_normal(run.n_samples)
    tf = mt.process_mt(run, bounded_influence=True)
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
    assert np.median(np.abs(tf.z[:, 0, 1] - true) / np.abs(true)) < 0.06


@pytest.mark.parametrize("options", [{"tapers": 3}, {"multi_window": True}, {"jackknife": True},
                                     {"noise_classes": 10}, {"bands_per_decade": 10}])
def test_mt_estimator_options_keep_the_impedance_and_honest_errors(options):
    """Multitaper, multi-window stacking, jackknife, noise classes, overlapping bands: on 30 % noise."""
    from PyHydroGeophysX.data_processing import mt

    tf = mt.process_mt(_mt_run(np.random.default_rng(3), noise=0.3), **options)
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, tf.frequency)
    miss = np.abs(tf.z[:, 0, 1] - true)
    assert np.median(miss / np.abs(true)) < 0.2
    assert 0.5 < np.median(miss / tf.z_err[:, 0, 1]) < 1.6
    assert np.nanmedian([a["ex"] for a in tf.metadata["residual_alpha"]]) > 1.8   # Gaussian noise: alpha ~ 2


def test_mt_noise_that_grows_with_the_signal_is_normalised_by_noise_classes():
    """E noise following |H|, from two sources: heavy-tailed residuals, which noise classes undo."""
    from PyHydroGeophysX.data_processing import mt

    run = _mt_run(np.random.default_rng(3))
    rng = np.random.default_rng(53)
    envelope = np.convolve(np.abs(run["hx"].data) + np.abs(run["hy"].data), np.ones(256) / 256, mode="same")
    source = np.where((np.arange(run.n_samples) // 4096) % 3 == 0, 3.0, 0.6)
    for name in ("ex", "ey"):
        level = 0.5 * run[name].data.std() / envelope.mean()
        run[name].data = run[name].data + level * source * envelope * rng.standard_normal(run.n_samples)
    fits = {k: mt.process_mt(run, noise_classes=k) for k in (0, 10)}
    true = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, fits[0].frequency)
    miss = {k: np.median(np.abs(tf.z[:, 0, 1] - true) / np.abs(true)) for k, tf in fits.items()}
    alpha = {k: np.nanmedian([a["ex"] for a in tf.metadata["residual_alpha"]]) for k, tf in fits.items()}
    assert alpha[0] < 1.5 and alpha[10] >= 1.8
    assert miss[10] < 0.9 * miss[0]


def test_mt_bursts_are_matched_across_channels_by_time_not_by_order():
    """A segmented recording's runs: each burst of one channel with the same burst of the others."""
    from PyHydroGeophysX.data_processing import mt
    from PyHydroGeophysX.data_processing.mt.timeseries import assemble_runs, shifted

    t0 = np.datetime64("2026-10-11T16:46:43", "ns")
    start = [shifted(t0, 10.0 * k) for k in range(6)]
    burst = lambda k, channel, n=200: np.full(n, 10 * k + channel, dtype=np.float32)  # 2 s at 100 Hz
    # Hy is listed backwards, lacks burst 3, starts burst 4 half a second late,
    # and has burst 5 in two pieces: the longer overlap is the one kept.
    hy = [(start[k], burst(k, 1)) for k in (2, 1, 0)] + [(shifted(start[4], 0.5), burst(4, 1))]
    hy += [(start[5], burst(5, 1, 30)), (shifted(start[5], 0.4), burst(5, 2, 170))]
    runs = assemble_runs({"ex": [(s, burst(k, 0)) for k, s in enumerate(start)], "hy": hy}, 100.0,
                         lambda name, data: mt.Channel(name, data, "V"))
    assert [run.start for run in runs] == [start[0], start[1], start[2], shifted(start[4], 0.5),
                                           shifted(start[5], 0.4)]
    assert [run.n_samples for run in runs] == [200, 200, 200, 150, 160]
    for run, k, hy_value in zip(runs, (0, 1, 2, 4, 5), (1, 11, 21, 41, 52)):
        assert set(run["ex"].data) == {10 * k} and set(run["hy"].data) == {hy_value}


def test_a_phoenix_binary_coil_calibration_reads_as_its_complex_response(tmp_path):
    """Phoenix's binary .scal: per frequency, the response's real then imaginary part, in mV/nT."""
    import struct

    from PyHydroGeophysX.data_processing import mt

    f = np.logspace(-3, 3, 7)
    response = 100 * (1j * f / 0.1) / (1 + 1j * f / 0.1)  # a feedback coil: imaginary below its corner
    header = bytearray(340)
    struct.pack_into("<I", header, 8, f.size)
    header[59:63], header[133:137] = b"4684", b"ANT4"
    records = b"".join(struct.pack("<4f", fk, rk.real, rk.imag, 0.0) + b"ANT4" + bytes(12)
                       for fk, rk in zip(f, response))
    path = tmp_path / "4684_6446B152.scal"
    path.write_bytes(bytes(header) + records)
    cal = mt.read_phoenix_calibration(path)
    stage = cal["channels"]["H"][0]
    assert (cal["kind"], cal["sensor_serial"], cal["model"]) == ("sensor", "4684", "ANT4")
    assert (stage.input_units, stage.output_units) == ("nT", "mV")
    assert np.allclose(stage(f), response.astype(np.complex64), rtol=1e-6)


def test_mt_1d_sensitivity_differentiates_the_forward_model():
    from PyHydroGeophysX.data_processing.mt import forward1d

    f = np.logspace(-3, 3, 13)
    z, d_rho, d_phase = forward1d.sensitivity_1d(_MT_RHO, _MT_THICKNESS, f)
    for k in range(_MT_RHO.size):
        step = _MT_RHO.copy()
        step[k] *= np.exp(1e-6)
        z2 = forward1d.impedance_1d(step, _MT_THICKNESS, f)
        assert np.allclose(d_rho[:, k], 2 * np.log10(np.abs(z2 / z)) / 1e-6, atol=1e-5)
        assert np.allclose(d_phase[:, k], np.angle(z2 / z) / 1e-6, atol=1e-5)


def test_mt_anisotropic_1d_finds_the_strike_and_the_layer_that_conducts_along_it():
    """A layer 10 ohm m along a 30 deg strike and 100 across it: no isotropic model fits both modes."""
    from PyHydroGeophysX.data_processing import mt

    h = np.array([300.0, 1500.0])
    f = np.logspace(-3, 2, 26)
    Z = np.zeros((f.size, 2, 2), complex)
    Z[:, 0, 1] = mt.impedance_1d(np.array([100.0, 10.0, 1000.0]), h, f)
    Z[:, 1, 0] = -mt.impedance_1d(np.array([100.0, 100.0, 1000.0]), h, f)
    tf = mt.TransferFunction(frequency=f, z=Z, z_err=0.02 * np.abs(Z), rotation=np.full(f.size, 30.0),
                             station="A").rotated(0.0)
    model = mt.occam1d_anisotropic(tf, n_layers=30, error_floor=0.02)
    assert abs(model.strike - 30.0) < 1.0 and model.rms < 1.1
    ratio = lambda depth: model.anisotropy[int(np.searchsorted(model.depth, depth)) - 1]
    assert ratio(900.0) > 5.0 and 0.7 < ratio(100.0) < 1.4
    assert mt.occam1d(tf, mode="both", n_layers=30, error_floor=0.02).rms > 4.0


def test_a_tem_sounding_fixes_the_mt_static_shift_that_mt_alone_cannot():
    pytest.importorskip("simpeg")
    from PyHydroGeophysX.data_processing import mt
    from PyHydroGeophysX.inversion.em1d import DEFAULT_INVERSION, build_sounding_block

    f = np.logspace(-1, 3, 25)
    z = mt.impedance_1d(_MT_RHO, _MT_THICKNESS, f)
    Z = np.zeros((f.size, 2, 2), complex)
    Z[:, 0, 1], Z[:, 1, 0] = z, -z
    tf = mt.TransferFunction(frequency=f, z=Z, z_err=0.02 * np.abs(Z) + 1e-30, station="T")
    shifted = mt.apply_static_shift(tf, 1 / 2.0, 1 / 2.0)    # rho_a up by a factor 2
    times = np.logspace(-5.5, -3.0, 20)
    geometry = {"height": 0.0, "source_radius": 20.0}
    block = build_sounding_block({"times": times, "response": np.ones_like(times)}, geometry,
                                 {**DEFAULT_INVERSION, "n_layers": 3, "layer_thicknesses": _MT_THICKNESS},
                                 "TDEM")
    tem = {"data": {"times": times, "response": block.forward(1.0 / _MT_RHO)},
           "geometry": geometry, "inversion": {"rel_error": 0.03}}
    alone = mt.occam1d(shifted, mode="both", static_shift=True, error_floor=0.02, n_layers=30)
    joint = mt.occam1d(shifted, mode="both", static_shift=True, error_floor=0.02, n_layers=30, tem=tem)
    assert all(abs(np.log(v / 2.0)) > abs(np.log(1.5)) for v in alone.static_shift.values())
    assert all(abs(np.log(v / 2.0)) < np.log(1.15) for v in joint.static_shift.values())


# --------------------------------------------------------------------------
# Seismic records (Geometrics DAT / SEG-2)
# --------------------------------------------------------------------------

def _seg2(path, traces, *, formats, intervals, descaling=None):
    """Write a minimal SEG-2 file: one descriptor block and samples per trace."""
    blocks = []
    for values, code, interval in zip(traces, formats, intervals):
        text = "" if interval is None else f"SAMPLE_INTERVAL {interval}\0"
        if descaling is not None:
            text += f"DESCALING_FACTOR {descaling}\0"
        strings = b"".join(struct.pack("<H", len(s) + 3) + s.encode() + b"\0"
                           for s in text.split("\0") if s) + b"\0\0"
        header = bytearray(32)
        struct.pack_into("<HHII", header, 0, 0x4422, 32 + len(strings), values.nbytes, values.size)
        header[12] = code      # the data format code, not a size in bytes
        blocks.append(bytes(header) + strings + values.tobytes())
    head = bytearray(32)
    struct.pack_into("<HHHH", head, 0, 0x3A55, 1, 4 * len(blocks), len(blocks))
    offset = 32 + 4 * len(blocks)
    pointers = b""
    for block in blocks:
        pointers += struct.pack("<I", offset)
        offset += len(block)
    path.write_bytes(bytes(head) + pointers + b"".join(blocks))
    return str(path)


@pytest.mark.parametrize("code, dtype", [(1, "<i2"), (2, "<i4"), (4, "<f4"), (5, "<f8")])
def test_each_seg2_sample_format_decodes_to_its_values(tmp_path, code, dtype):
    from PyHydroGeophysX.data_processing.seismic import read_geometrics_dat

    values = np.array([1, 256, -2, 32767], dtype=dtype)
    record = read_geometrics_dat(_seg2(tmp_path / "shot.dat", [values], formats=[code],
                                       intervals=[0.00025]))
    assert np.array_equal(record.traces[:, 0], values.astype(np.float32))
    assert np.allclose(record.time, [0.0, 0.00025, 0.0005, 0.00075])


def test_integer_seg2_samples_are_descaled(tmp_path):
    from PyHydroGeophysX.data_processing.seismic import read_geometrics_dat

    values = np.array([10, -20, 30], dtype="<i4")
    record = read_geometrics_dat(_seg2(tmp_path / "shot.dat", [values], formats=[2],
                                       intervals=[0.001], descaling=0.5))
    assert np.allclose(record.traces[:, 0], [5.0, -10.0, 15.0])


def test_a_seg2_record_keeps_one_clock(tmp_path):
    from PyHydroGeophysX.data_processing.seismic import read_geometrics_dat

    values = np.arange(4, dtype="<f4")
    # A trace sampled differently from the others is refused...
    with pytest.raises(ValueError, match="sample interval"):
        read_geometrics_dat(_seg2(tmp_path / "two.dat", [values, values], formats=[4, 4],
                                  intervals=[0.001, 0.002]))
    # ...and one that does not say takes the record's.
    record = read_geometrics_dat(_seg2(tmp_path / "one.dat", [values, values], formats=[4, 4],
                                       intervals=[None, 0.000125]))
    assert np.allclose(record.time, np.arange(4) * 0.000125)


def test_the_shared_picker_keeps_the_origin_trace_and_times_traces_on_a_dc_level():
    """pick_and_correct, as the seismic workflow and the studio page use it.

    A shot over the geophone at x = 0 is a real position, not missing
    coordinates (it was moved to x = 3 and 1, a 1.3 ms time between them, and
    took one line's fit from chi-squared 9 to 14); and a trace that starts on a
    DC level, where the threshold picker stops at time zero, is picked again
    along its shot's curve instead of being lost.
    """
    from PyHydroGeophysX.data_processing.seismic import (
        SeismicTraceHeader, pick_and_correct, screen_picks)

    dt, n, xs = 0.0005, 400, np.arange(12.0)
    arrival = 0.004 + 0.003 * xs
    rng = np.random.default_rng(3)
    t = np.arange(n) * dt
    traces = rng.normal(0.0, 0.01, (n, xs.size))
    for r, onset in enumerate(arrival):
        k = int(onset / dt)
        traces[k:, r] += np.sin(np.arange(n - k) * 0.6)
    traces[:, [8, 9]] += 3.0 * np.exp(-t / 0.01)[:, None]
    headers = [SeismicTraceHeader(field_record=1, trace_number=r + 1, energy_source_point=1,
                                  source_x=0.0, source_y=0.0, source_z=0.0, receiver_x=x,
                                  receiver_y=0.0, receiver_z=0.0, offset=x)
               for r, x in enumerate(xs)]

    picks, repicked = pick_and_correct(traces, dt=dt, headers=headers)
    assert (picks[0].source_x, picks[0].receiver_x) == (0.0, 0.0)
    assert {p.receiver_x for p in repicked} >= {8.0, 9.0}
    screen = screen_picks(picks)
    assert not screen.rejected and not screen.dropped
    away = [p for p in screen.kept if p.receiver_x > 0]
    assert np.allclose([p.time_s for p in away], arrival[1:], atol=2 * dt)


def test_a_pick_on_a_later_phase_is_pulled_back_to_where_its_wave_first_rose():
    """A first arrival that grows slowly out of the noise, as one close to the
    shot does beside the surface wave: the threshold picker reads it 7 ms
    late, on the stronger phase behind it (1.5-2 m offsets of a field line
    sat 8 ms late and made the refractor faster and deeper). pick_and_correct
    puts it within 2.5 ms of the arrival and leaves the other picks alone."""
    from PyHydroGeophysX.data_processing.seismic import pick_and_correct

    rng = np.random.default_rng(1)
    dt, n, n_traces = 0.0005, 400, 10
    t = np.arange(n) * dt
    traces = rng.normal(0.0, 1e-4, (n, n_traces))
    arrival = 0.006 + 0.002 * np.arange(n_traces)
    for r, onset in enumerate(arrival):
        s = np.clip(t - onset, 0, None)
        rise = (np.minimum(1.0, 0.01 * np.exp(s / 2.5e-3)) if r == 4
                else 1 - np.exp(-s / 1.5e-3))
        traces[:, r] += rise * np.sin(2 * np.pi * 40 * s) * (t >= onset) * np.exp(-s / 0.05)
    late, _ = pick_and_correct(traces, dt=dt, agc_window=0.0, late_phase_rise=0, repick=False)
    fixed, _ = pick_and_correct(traces, dt=dt, agc_window=0.0, repick=False)
    assert late[4].time_s - arrival[4] > 5e-3
    assert fixed[4].time_s - arrival[4] < 2.5e-3
    assert ([p.time_s for i, p in enumerate(fixed) if i != 4]
            == [p.time_s for i, p in enumerate(late) if i != 4])


def test_the_neighbour_check_corrects_the_stray_pick_and_not_its_neighbour():
    """An off-end shot's far pick 10.5 ms early, inside its own shot's tolerance.

    At the geophone it and the next shot's pick disagree by the same amount
    either way: the curve finds the conflict, not which pick is wrong, and
    taken by curve alone the next shot's right pick was the one changed (as
    on a field line). The shot gathers decide it.
    """
    from PyHydroGeophysX.data_processing.seismic import FirstBreakPick, neighbour_shot_check

    dt, n = 0.00025, 400
    rng = np.random.default_rng(5)
    picks, columns = [], []
    for s in range(-4, 13, 2):
        for r in range(12):
            if s == r:
                continue
            offset = abs(s - r)
            true = min(offset / 300, 0.008 + offset / 500)
            k = int(round(true / dt))
            trace = rng.normal(0.0, 0.01, n)
            trace[k:] += np.sin(np.arange(n - k) * 0.6)
            columns.append(trace)
            picks.append(FirstBreakPick(1, r + 1, true - (0.0105 if (s, r) == (-4, 9) else 0.0),
                                        float(s), 0.0, float(r), 0.0, s + 10, r + 1,
                                        len(columns) - 1, 1.0))
    kept, rejected, repicked = neighbour_shot_check(picks, np.column_stack(columns), dt)
    assert [(p.source_x, p.receiver_x) for p in repicked] == [(-4.0, 9.0)]
    assert not rejected
    time = {(p.source_x, p.receiver_x): p.time_s for p in kept}
    assert abs(time[(-4.0, 9.0)] - 0.034) <= 2 * dt
    assert time[(-2.0, 9.0)] == pytest.approx(0.030)


def test_first_breaks_propagated_between_anchors_follow_the_arrival():
    """Four hand picks on a gather whose automatic picks scatter by 3 ms: the
    path through the other traces lands on the arrival (median within 3
    samples; a back-pointer off by its jump put it 16 samples away)."""
    from PyHydroGeophysX.data_processing.first_break_propagation import propagate_first_breaks

    rng = np.random.default_rng(0)
    dt, n_traces = 2.5e-4, 40
    t = np.arange(800) * dt
    x = np.arange(n_traces) * 2.0
    arrival = np.round((0.004 + np.minimum(x / 600.0, 0.03 + x / 2500.0)) / dt).astype(int)
    traces = 0.02 * rng.standard_normal((t.size, n_traces))
    for j, k in enumerate(arrival):
        ring = np.arange(t.size - k) * dt
        traces[k:, j] += np.exp(-ring / 0.006) * np.sin(2 * np.pi * 80 * ring)
    auto = arrival * dt + rng.normal(0., 0.003, n_traces)
    manual = np.isin(np.arange(n_traces), [1, 14, 27, 38])
    result = propagate_first_breaks(traces, t, np.arange(n_traces, dtype=float),
                                    np.where(manual, arrival * dt, auto), auto, manual,
                                    search_window_s=0.004, max_time_s=0.16,
                                    learning_method="anchors")
    picked = dict(result.updates)
    assert sorted(picked) == list(np.flatnonzero(~manual))
    miss = np.abs([picked[j] - arrival[j] for j in picked])
    assert np.median(miss) <= 3 and miss.max() <= 16


def _ricker(u, f):
    a = (np.pi * f * u) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _hammer_line(trace, shots):
    """A 24-channel, 0.5 m line at 32 kHz, one record per shot: ``trace(t, record, |x|)``."""
    from PyHydroGeophysX.data_processing.seismic_shallow import LineGeometry

    dt = 31.25e-6
    t = np.arange(1600) * dt
    rng = np.random.default_rng(0)
    rec, chan, sx, gx, data = [], [], [], [], []
    for r, s in enumerate(shots):
        for k, g in enumerate(np.arange(24) * 0.5):
            data.append(trace(t, r, abs(g - s)) + 0.01 * rng.standard_normal(t.size))
            rec.append(r + 1); chan.append(k + 1); sx.append(s); gx.append(g)
    return np.array(data).T, dt, LineGeometry(rec, chan, sx, gx, 0.0, 0.0)


def test_a_shallow_stack_puts_a_flat_reflection_at_its_t0_and_fails_a_linear_event():
    """NMO + CMP stack, semblance and the supergather's flatness test on one line.

    A reflection at t0 = 20 ms (600 m/s) and a linear event of the same strength
    (250 m/s) - the stack must put the reflection at 20 ms and keep the linear
    event well under it, semblance must peak on the reflection's (t0, V), and
    the flatness test must pass the reflection and nothing else.
    """
    from PyHydroGeophysX.data_processing.seismic_shallow import (
        VelocityFunction, cmp_stack, nmo_supergather, semblance, semblance_peaks,
        velocity_from_section)

    traces, dt, geometry = _hammer_line(
        lambda t, r, x: _ricker(t - np.hypot(0.02, x / 600.0), 150.0)
        + _ricker(t - 0.004 - x / 250.0, 150.0), np.arange(-1.0, 12.5, 0.5))
    velocity = VelocityFunction.layered(600.0)
    stack = cmp_stack(traces, dt, geometry, velocity, bin_width=0.5, offset_range=(1.0, 8.0),
                      tmax=0.045)
    full = stack.stack[:, stack.traces_per_bin >= 0.6 * stack.traces_per_bin.max()]
    assert np.allclose(stack.t0[np.argmax(np.abs(full), axis=0)], 0.02, atol=1.5e-4)
    near = np.abs(stack.t0 - 0.02) <= 1.5e-3
    assert np.abs(full[~near]).max() < 0.6 * np.abs(full[near]).max()

    used = (geometry.abs_offset >= 1.0) & (geometry.abs_offset <= 8.0)
    t0s, speeds = np.arange(0.004, 0.045, 0.00025), np.linspace(150.0, 800.0, 66)
    panel = semblance(traces[:, used], dt, geometry.abs_offset[used], t0s, speeds)
    best_t0, best_v, _ = semblance_peaks(panel, t0s, speeds, count=1)[0]
    assert abs(best_t0 - 0.02) <= 5e-4 and abs(best_v - 600.0) <= 30.0

    gather = nmo_supergather(traces, dt, geometry, velocity, offset_range=(1.0, 8.0), tmax=0.045)
    assert [round(e["t0"], 3) for e in gather.passing] == [0.02]

    # Live only at 7-9 m offset (what the mutes leave on a short line), even a true
    # reflection is flat after NMO without that proving anything: too little span.
    alone, _, _ = _hammer_line(lambda t, r, x: _ricker(t - np.hypot(0.02, x / 600.0), 150.0),
                               np.arange(-1.0, 12.5, 0.5))
    narrow = dict(offset_range=(6.75, 9.25), tmax=0.045)
    assert not nmo_supergather(alone, dt, geometry, velocity, **narrow).passing
    assert nmo_supergather(alone, dt, geometry, velocity, min_offset_span=0.0, min_moveout=0.0,
                           **narrow).passing

    # Depth from a layered model: 300 m/s for 10 ms, then 1200 m/s.
    layered = VelocityFunction.layered(300.0, 0.010, 1200.0)
    assert layered.depth(0.02) == pytest.approx(0.5 * (300.0 * 0.01 + 1200.0 * 0.01))
    assert layered.rms(0.02) == pytest.approx(np.sqrt((300.0 ** 2 + 1200.0 ** 2) / 2.0))
    # The same model read off a 2-D section (a refraction model): only the cells
    # within the stacked range count, and the two-way times come out the same.
    x, z = np.meshgrid(np.linspace(0.0, 10.0, 21), np.arange(0.05, 8.0, 0.1))
    v = np.where(z < 1.5, 300.0, 1200.0)
    v[:, x[0] < 1.0] = 30.0
    from_section = velocity_from_section(x.ravel(), z.ravel(), v.ravel(), (2.0, 8.0), dz=0.1)
    assert from_section.depth(0.02) == pytest.approx(layered.depth(0.02))


def test_air_wave_statics_recover_each_records_time_zero_with_or_without_a_precursor():
    """Record time-zero errors from the air wave, ``t = tau + |x| / 343``.

    Every other record carries weak energy 1.4 ms ahead of its air wave, which
    the AIC picker alone splits on in some records and not others; the statics
    must still come out consistent (and close to the truth), with c = 343 m/s.
    """
    from PyHydroGeophysX.data_processing.seismic_shallow import airwave_statics

    taus = np.array([-2.2, -1.1, 0.4, 1.5, -0.3, 0.9, -1.7, 0.0]) * 1e-3

    def trace(t, r, x):
        u = t - taus[r] - x / 343.0
        air = np.where(u >= 0, 5.0 * np.sin(2 * np.pi * 700 * u) * (u / 4e-4) * np.exp(-u / 4e-4), 0.0)
        if r % 2 == 0:
            v = u + 1.4e-3
            air += np.where(v >= 0, 0.6 * np.sin(2 * np.pi * 900 * v) * np.exp(-v / 3e-4), 0.0)
        return air + 3.0 * _ricker(t - taus[r] - x / 200.0 - 0.01, 40.0)

    traces, dt, geometry = _hammer_line(trace, np.arange(len(taus)) - 1.0)
    found = airwave_statics(traces, dt, geometry)
    error = np.array([found.statics[r + 1] for r in range(len(taus))]) - taus
    assert np.ptp(error) < 1e-4
    assert abs(error.mean()) < 4e-4
    assert found.velocity == pytest.approx(343.0, rel=0.005)
    shifted = found.shifts(geometry)
    assert np.allclose(shifted, -np.repeat([found.statics[r + 1] for r in range(len(taus))], 24))


@pytest.mark.parametrize("bearing", [99.0, 279.0])
def test_wells_project_onto_a_bent_profile_with_their_distance_and_side(bearing):
    from PyHydroGeophysX.data_processing.boreholes import ProfileLine, Well, project_wells

    # A line from (1000, 2000) on ``bearing`` for 10 m, then 10 m due north.
    b = np.radians(bearing)
    corner = np.array([1000.0 + 10 * np.sin(b), 2000.0 + 10 * np.cos(b)])
    line = ProfileLine(np.array([[1000.0, 2000.0], corner, corner + [0.0, 10.0]]), start_distance=-2.0)
    right = np.array([np.cos(b), -np.sin(b)])      # 90 degrees clockwise of the bearing
    wells = [Well("A", *(np.array([1000.0, 2000.0]) + 4.0 * np.array([np.sin(b), np.cos(b)])
                         + 3.0 * right)),
             Well("B", *(corner + [0.0, 5.0] + [-2.5, 0.0])),
             Well("C", *(corner + [0.0, 40.0])),
             Well("D", 1000.0 + 500.0, 2000.0)]
    placed = {p.well.well_id: p for p in project_wells(wells, line, max_distance=31.0)}
    assert set(placed) == {"A", "B", "C"}
    assert placed["A"].along == pytest.approx(2.0) and placed["A"].offset == pytest.approx(3.0)
    assert placed["B"].along == pytest.approx(13.0) and placed["B"].offset == pytest.approx(-2.5)
    assert placed["B"].side == "W"
    # Past the end: placed along the line extended, 30 m beyond it.
    assert placed["C"].along == pytest.approx(48.0) and placed["C"].distance == pytest.approx(30.0)


def test_borehole_logs_read_in_metres_and_meet_a_section_on_the_map(tmp_path):
    from PyHydroGeophysX.data_processing.boreholes import (
        BoreholeData, LithologyInterval, Well, read_geophysical_logs)

    las = tmp_path / "mw7s.las"
    las.write_text("~Version\n VERS. 2.0 :\n WRAP. NO :\n~Well\n NULL. -999.25 :\n"
                   " WELL. MW-7S : well\n~Curve\n DEPT.F : depth\n GR.API : gamma\n"
                   " COND.MS/M : conductivity\n~A\n 1.0 40.0 12.0\n 2.0 -999.25 15.0\n"
                   " 3.0 55.0 20.0\n")
    gamma, cond = read_geophysical_logs(las)
    assert (gamma.well_id, gamma.name, gamma.unit, cond.unit) == ("MW-7S", "GR", "API", "MS/M")
    np.testing.assert_allclose(gamma.depth, [0.3048, 0.6096, 0.9144])
    assert np.isnan(gamma.values[1]) and cond.values[1] == 15.0

    table = tmp_path / "logs.csv"
    table.write_text("well_id,depth,length_unit,gamma [API],EC (mS/m)\n"
                     "MW-2D,2,ft,30,5\nMW-2D,1,ft,20,4\n")
    logs = {log.name: log for log in read_geophysical_logs(table)}
    assert logs["EC"].unit == "mS/m" and logs["gamma"].unit == "API"
    np.testing.assert_allclose(logs["gamma"].depth, [0.3048, 0.6096])
    np.testing.assert_allclose(logs["gamma"].values, [20.0, 30.0])

    # On the Project Map a well keeps its logs and lithology, and a section
    # beside it is read down the vertical where the well projects onto it.
    from PyHydroGeophysX.qt_apps.project_map import (
        ProjectMapStore, place_profile, profile_at, section_snapshot, wells_data, wells_snapshot)

    data = BoreholeData()
    data.wells["MW-7S"] = Well("MW-7S", 495.0, 1003.0)
    data.lithology = [LithologyInterval(well_id="MW-7S", top=0.0, bottom=2.0, unit="loess",
                                        description="")]
    data.logs = [gamma, cond]
    store = ProjectMapStore(tmp_path / "project")
    meta, arrays = wells_snapshot(data)
    entry = store.add(meta, arrays, arrays["survey_xy"], meta["suggested_crs"], "Wells")
    back, order = wells_data(store.load(entry))
    assert order == ["MW-7S"] and back.intervals("MW-7S")[0].unit == "loess"
    np.testing.assert_allclose(back.well_logs("MW-7S")[0].depth, gamma.depth)
    assert np.isnan(back.well_logs("MW-7S")[0].values[1])

    values = np.array([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]])     # (depth, x) cells
    meta, arrays = section_snapshot([0, 2, 4, 6], [0, 1, 3], values, "Seismic", "m/s")
    xy = place_profile(arrays["distance"], (490.0, 1000.0), 90.0)   # due east from x = 490
    section = store.add(meta, arrays, xy, "LOCAL", "Line")
    read = profile_at(section, store.load(section), (495.0, 1003.0), section["frame"])
    np.testing.assert_allclose(read["top"], [0, 1])
    np.testing.assert_allclose(read["bottom"], [1, 3])
    np.testing.assert_allclose(read["values"], [2, 12])
    assert read["distance"] == pytest.approx(3.0) and read["where"] == "5.0 m along the section"
    assert profile_at(section, store.load(section), (500.0, 1000.0), "local") is None


def test_a_semicolon_wells_table_with_decimal_commas_reads_its_numbers(tmp_path):
    """A European export (semicolons, decimal commas, a byte-order mark) put
    every well at no position, with status ok."""
    from PyHydroGeophysX.data_processing.boreholes import read_wells

    path = tmp_path / "w.csv"
    path.write_text("well_id;easting;northing;ground_elevation\nS1;617700,5;4613690,25;209,5\n",
                    encoding="utf-8-sig")
    well, = read_wells(path)
    assert (well.easting, well.northing, well.ground_elevation) == (617700.5, 4613690.25, 209.5)


@pytest.mark.parametrize("reader,header", [
    ("read_table", True), ("read_point_csv", True), ("table_header", True),
    ("load_xyz_table", True), ("load_xyz_table", False)])
def test_a_european_table_reads_as_its_comma_twin(tmp_path, reader, header):
    """Semicolons, decimal commas and Latin-1 text loaded in Boreholes but failed
    on the gravity/magnetics, seismic and GPR-elevation tables and the map's
    placement, each read with a delimiter of its own."""
    from PyHydroGeophysX.data_processing import table_io
    from PyHydroGeophysX.qt_apps.project_map import read_point_csv

    read = {"read_table": lambda path: table_io.read_table(path).to_numpy(dtype=float),
            "read_point_csv": lambda path: np.column_stack(read_point_csv(path)),
            "table_header": table_io.table_header,
            "load_xyz_table": table_io.load_xyz_table}[reader]
    comma, european = tmp_path / "comma.csv", tmp_path / "european.csv"
    comma.write_text(("x (°),y,value\n" if header else "")
                     + "617700.5,4613690.25,1.5\n2.25,3,4\n", encoding="utf-8")
    european.write_bytes((("x (°);y;value\n" if header else "")
                          + "617.700,5;4613690,25;1,5\n2,25;3;4\n").encode("latin-1"))
    want = read(comma)
    np.testing.assert_array_equal(read(european), want)
    assert want == ["x (°)", "y", "value"] if reader == "table_header" else want[0, 0] == 617700.5


@pytest.mark.parametrize("layout", ["points with x_m", "kmz line"])
def test_a_kml_survey_line_places_a_section_where_the_file_says(tmp_path, layout):
    """Add to Map places a section from Google Earth: points at their own
    distance field whatever their order, or one line measured along the ground
    from its first vertex; a longer section runs on along the end segments."""
    import zipfile

    from PyHydroGeophysX.data_processing.kml import kml_profile
    from PyHydroGeophysX.qt_apps.project_map import place_profile

    lon, lat = -91.586 + np.array([0.0, 6e-5, 1.2e-4]), 41.665
    phi = np.deg2rad(lat)     # 6e-5 degrees of longitude here, on the WGS84 ellipsoid
    step = 6378137 / np.sqrt(1 - 0.00669438 * np.sin(phi) ** 2) * np.cos(phi) * np.deg2rad(6e-5)
    if layout == "kmz line":
        body = ("<Placemark><name>L1</name><LineString><coordinates>"
                + " ".join(f"{x},{lat},0" for x in lon) + "</coordinates></LineString></Placemark>")
        want = [0.0, step, 2 * step]
    else:
        body = "".join(f"<Placemark><ExtendedData><Data name='x_m'><value>{d}</value></Data>"
                       f"</ExtendedData><Point><coordinates>{x},{lat},0</coordinates></Point>"
                       "</Placemark>" for d, x in ((11.5, lon[2]), (0, lon[0]), (5.75, lon[1])))
        want = [0.0, 5.75, 11.5]
    text = ('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2">'
            f"<Document>{body}</Document></kml>")
    path = tmp_path / ("line.kmz" if layout == "kmz line" else "line.kml")
    if layout == "kmz line":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("doc.kml", text)
    else:
        path.write_text(text, encoding="utf-8")

    controls, _how = kml_profile(path)
    np.testing.assert_allclose(controls[:, 0], want, rtol=5e-3)     # 5e-3: the no-pyproj sphere
    np.testing.assert_allclose(controls[:, 1:], np.column_stack([lon, np.full(3, lat)]))
    spacing = controls[1, 0] - controls[0, 0]
    ends = place_profile(controls[[0, -1], 0] + [-spacing, spacing], None, 0, controls, extend=True)
    np.testing.assert_allclose(ends, [[lon[0] - 6e-5, lat], [lon[2] + 6e-5, lat]], atol=1e-12)


def test_a_joint_ert_srt_pair_must_share_its_ground():
    """The joint page checked only the x overlap, so lines a million metres
    apart in elevation went into one inversion as one section."""
    from PyHydroGeophysX.inversion.joint_api import validate_profile_overlap

    x = np.linspace(0, 70, 36)
    validate_profile_overlap((x, np.zeros_like(x)), (x, np.full_like(x, 2.0)))
    with pytest.raises(ValueError):
        validate_profile_overlap((x, np.full_like(x, -1e6)), (x, np.zeros_like(x)))


# --------------------------------------------------------------------------
# Inversion inputs: data errors, smoothness, electrodes, comparisons
# --------------------------------------------------------------------------

@pytest.mark.parametrize("params,velocity,expected", [
    ({}, [3600., 3900., 4200., 4400.], None),       # Hertz-Mindlin with no calibrated inverse
    # Linear, S = (v - 3500) / 1000: the 450 m/s cell has no water content.
    ({"velocity_model": "linear"}, [450., 3900., 4200., 4400.], [np.nan, .12, .21, .27]),
])
def test_an_srt_model_that_cannot_be_converted_keeps_the_other_comparisons(
        params, velocity, expected):
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion.cross_constraints import PetrophysicalCoupling

    water = np.full(4, .15)
    with pytest.warns(UserWarning, match="SRT"):
        out = PetrophysicalCoupling.compare_inversions_to_hydro(
            water, SimpleNamespace(final_model=np.full(4, 300.)),
            SimpleNamespace(final_model=np.array(velocity)),
            SimpleNamespace(recovered_conductivity=np.full(4, 1. / 300.)), petro_params=params)
    for method in ("ert", "em"):
        np.testing.assert_allclose(out[method]["water_content"],
                                   resistivity_to_water_content(300., 100., 2., .3))
    if expected is None:
        assert "error" in out["srt"] and out["summary"]["skipped"] == ["srt"]
        assert out["summary"]["n_methods"] == 2
    else:
        np.testing.assert_allclose(out["srt"]["water_content"], expected)
        assert out["srt"]["stats"]["n_masked"] == 1
        assert out["srt"]["stats"]["rmse"] == pytest.approx(
            np.sqrt(np.mean((np.array(expected[1:]) - .15) ** 2)))


@pytest.mark.parametrize("with_resistance", [True, False])
def test_time_lapse_absolute_u_error_is_a_voltage_on_both_engines(tmp_path, with_resistance):
    pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion.time_lapse import TimeLapseERTInversion
    from PyHydroGeophysX.inversion.windowed import WindowedTimeLapseERTInversion

    data = ert.createData(np.arange(6.) * 2, schemeName="dd")
    data["k"], data["rhoa"] = np.full(data.size(), 10.), np.full(data.size(), 100.)
    data["err"] = np.zeros(data.size())
    tokens = "a b m n rhoa k err"
    if with_resistance:
        data["r"] = np.full(data.size(), 10.)
        tokens += " r"
    data.save(str(tmp_path / "t.dat"), tokens)
    # |R| = 10 ohm, and no current recorded: pyGIMLi's 0.1 A gives U = 1 V, so
    # 0.02 V adds 0.02. An ohm floor of 0.5 adds 0.05; without 'r' the file used
    # to give 5e11. The full inversion's own default floor is 1e-4 ohm.
    for kwargs, windowed_error, full_error in (({}, .05, .05001),
                                               ({"absoluteUError": .02}, .07, .07001),
                                               ({"absoluteError": .5}, .10, .10)):
        windowed = WindowedTimeLapseERTInversion(str(tmp_path), ["t.dat"] * 2, [0, 1],
                                                 window_size=2, **kwargs)
        np.testing.assert_allclose(windowed._load_adtlert_series()[2], windowed_error)
        full = TimeLapseERTInversion([str(tmp_path / "t.dat")] * 2, [0, 1],
                                     verbose=False, **kwargs)
        full.setup()
        np.testing.assert_allclose(np.expm1(1. / full.Wd.diagonal()), full_error)


@pytest.mark.parametrize("case", ["receivers reversed", "terrain setup released"])
def test_adtlert_forward_gives_the_same_solve_two_ways(monkeypatch, case):
    # Two builds that must give the same response and Jacobian: a survey with
    # half its receiver pairs reversed (k changes sign, the measurement does
    # not), and a terrain forward with and without its setup released. The
    # release reaches into ADTLERT's private state, so an ADTLERT that
    # changes it must fail here rather than in a user's run.
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.inversion import ert_inversion
    from PyHydroGeophysX.inversion.ert_mesh import build_inversion_mesh

    ert_inversion._enable_adtlert_float64()  # before adtlert is first imported
    _skip_where_torch_meets_another_openmp()
    pytest.importorskip("adtlert")
    if ert_inversion._resolve_ert_engine("adtlert") != "adtlert":
        pytest.skip("the ADTLERT backend needs a CUDA GPU with cuDSS and NVRTC")
    x = np.linspace(0., 23., 24)
    relief = .6 * np.sin(x / 4.) if case == "terrain setup released" else np.zeros_like(x)
    data = ert.createData(elecs=np.column_stack([x, relief]), schemeName="dd")
    data["k"], data["rhoa"] = ert.createGeometricFactors(data), np.full(data.size(), 100.)
    mesh = build_inversion_mesh(data, mesh_quality=33, para_depth=8)
    if case == "receivers reversed":
        reversed_data, rows = pg.DataContainerERT(data), np.arange(0, data.size(), 2)
        m, n = np.array(data["m"]), np.array(data["n"])
        m[rows], n[rows] = n[rows], m[rows].copy()
        reversed_data["m"], reversed_data["n"] = m, n
        reversed_data["k"] = ert.createGeometricFactors(reversed_data)
        # pyGIMLi's dipole-dipole ordering has negative geometric factors; the reversed rows positive.
        assert np.all(np.array(data["k"]) < 0) and np.all(np.array(reversed_data["k"])[rows] > 0)
        forwards = [ert_inversion._build_adtlert_forward(d, mesh)[0] for d in (reversed_data, data)]
    else:
        forwards = []
        for release in (True, False):
            with monkeypatch.context() as patch:
                if not release:
                    patch.setattr(ert_inversion, "_release_adtlert_terrain_setup", lambda forward: False)
                forwards.append(ert_inversion._build_adtlert_forward(data, mesh)[0])
    model = np.log(100.) + np.linspace(-.5, .5, forwards[0].cell_count)
    (response, jacobian), (expected_response, expected_jacobian) = (
        forward.forward_and_jacobian(model, log_transform=True) for forward in forwards)
    np.testing.assert_allclose(response, expected_response, rtol=1e-9)
    np.testing.assert_allclose(jacobian, expected_jacobian, rtol=1e-7,
                               atol=1e-10 * np.abs(expected_jacobian).max())
    if case == "terrain setup released":
        # The P2 setup systems are gone and no solve brought them back.
        plans = {key[0] for key in forwards[0].forward_operator._solver._plans}
        assert plans and not plans & {"primary_potential", "geometric"}


def test_srt_inversions_penalize_the_smoothness_they_are_given(tmp_path):
    tt = pytest.importorskip("pygimli.physics.traveltime")
    from PyHydroGeophysX.inversion.srt_inversion import SRTInversion
    from PyHydroGeophysX.inversion.srt_time_lapse import TimeLapseSRTInversion

    data = tt.createRAData(np.arange(0., 24., 2.))
    offsets = np.abs(np.asarray(data["g"]) - np.asarray(data["s"])) * 2.
    data["t"] = offsets / 1000. + .001
    mesh = tt.TravelTimeManager().createMesh(data=data, paraMaxCellSize=2., paraDepth=10.,
                                             quality=32)
    # zWeight scales the vertical constraints, as pyGIMLi's constraint weights do.
    weights = {}
    for z_weight in (1., .05):
        single = SRTInversion(data, mesh=mesh, zWeight=z_weight, verbose=False)
        single.setup()
        weights[z_weight] = np.asarray(abs(single.Wm).max(axis=1).todense()).ravel()
    np.testing.assert_allclose(weights[1.], 1.)
    assert weights[.05].min() == pytest.approx(.05, rel=.01) and weights[.05].max() < 1.

    # The time-lapse line search scores the objective run() descends, which
    # penalizes the departure from the start model: zero at the start itself.
    files = []
    for k in range(2):
        files.append(str(tmp_path / f"t{k}.sgt"))
        data.save(files[-1], "s g t")
    series = TimeLapseSRTInversion(files, [0., 1.], mesh=mesh, max_iterations=1)
    series.setup()
    start = np.log(1. / np.tile(series._build_initial_velocity(), 2))
    score, references = series._score, []
    series._score = lambda m, reference=None: (
        references.append(reference) or score(m, reference))
    series.run()
    assert references and all(np.allclose(ref, start) for ref in references)
    assert series._objective_terms(start, start)[1] == 0.


def test_srt_time_lapse_normal_matrix_by_blocks_is_the_whole_one(tmp_path):
    """spd_cholesky solves the time-lapse SRT step block by block, from
    _normal_blocks. Those blocks have to be the normal matrix the other
    methods assemble whole, temporal couplings at uneven intervals included."""
    tt = pytest.importorskip("pygimli.physics.traveltime")
    from PyHydroGeophysX.inversion.srt_time_lapse import TimeLapseSRTInversion
    from PyHydroGeophysX.solvers.linear_solvers import block_tridiagonal_cholesky_solve

    data = tt.createRAData(np.arange(0., 24., 2.))
    offsets = np.abs(np.asarray(data["g"]) - np.asarray(data["s"])) * 2.
    files = []
    for k in range(3):
        data["t"] = offsets / (1000. + 50. * k) + .001
        files.append(str(tmp_path / f"t{k}.sgt"))
        data.save(files[-1], "s g t")
    mesh = tt.TravelTimeManager().createMesh(data=data, paraMaxCellSize=2., paraDepth=10.,
                                             quality=32)
    series = TimeLapseSRTInversion(files, [0., 1., 5.], mesh=mesh)
    series.setup()
    m = np.log(1. / np.tile(series._build_initial_velocity(), 3))
    _, J, raw = series._forward_and_jacobian(m, with_raw=True)
    lam, alpha = 30., 7.
    whole = (J.T @ series.Wd_sq @ J + lam * series.Wm.T @ series.Wm
             + alpha * series.Wt.T @ series.Wt).toarray()
    n = series.n_cells
    rows = np.cumsum([0] + [block.shape[0] for block in raw])
    diagonal, couplings = series._normal_blocks(
        [J[rows[k]:rows[k + 1], k * n:(k + 1) * n] for k in range(3)], lam, alpha)
    blocks = np.zeros_like(whole)
    for k, block in enumerate(diagonal):
        blocks[k * n:(k + 1) * n, k * n:(k + 1) * n] = block
    for k, coupling in enumerate(couplings):
        blocks[(k + 1) * n:(k + 2) * n, k * n:(k + 1) * n] = np.diag(coupling)
        blocks[k * n:(k + 1) * n, (k + 1) * n:(k + 2) * n] = np.diag(coupling)
    np.testing.assert_allclose(blocks, whole, rtol=0., atol=1e-12 * np.abs(whole).max())
    rhs = np.linspace(-1., 1., 3 * n)
    np.testing.assert_allclose(
        block_tridiagonal_cholesky_solve(diagonal, couplings, rhs).ravel(),
        np.linalg.solve(whole, rhs), rtol=1e-9)


def test_electrodes_at_one_position_share_a_sensor_and_keep_their_geometric_factors():
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.data_processing.ert_data_agent import (
        Electrode, Observation, Quadruplet, StandardERT)
    from PyHydroGeophysX.data_processing.ert_io import standard_to_pg

    # Electrode 2 repeats electrode 1's station, as a roll-along overlap does.
    xs = {1: 0., 2: 0., 3: 1., 4: 2., 5: 3., 6: 4.}
    quads = [(3, 4, 5, 6), (1, 3, 4, 5), (2, 3, 4, 5)]
    std = StandardERT(electrodes=[Electrode(i, x) for i, x in xs.items()],
                      observations=[Observation(Quadruplet(*q), 100.) for q in quads],
                      metadata={"app_res_source": "rhoa"})
    data = standard_to_pg(std)
    for row, quad in enumerate(quads):
        assert [data.sensorPosition(int(data[key][row])).x() for key in "abmn"] == \
            [xs[q] for q in quad]
    np.testing.assert_allclose(np.abs(data["k"]), 6. * np.pi)   # dipole-dipole, a = n = 1 m
    # A reading on both of them has no geometric factor, so the table is refused.
    std.observations.append(Observation(Quadruplet(1, 2, 3, 4), 100.))
    with pytest.raises(ValueError, match="no geometric factor"):
        standard_to_pg(std)


def test_the_stacking_spread_error_model_reads_the_spread_back_from_the_saved_input(tmp_path):
    """The optional "stack" error model: each reading's sample spread, in quadrature.

    The spread reaches the inversion in a "stack" token of the saved input, which
    the studio's run reads with PyGIMLi's own reader and its walkthrough script
    with the BERT reader; both must hand it back. It is written for every reading
    or not at all, because a NaN in a saved row ends the data block for ResIPy's
    BERT reader, which then returns only the rows before it.
    """
    pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.data_processing.ert_data_agent import (
        Electrode, Observation, Quadruplet, StandardERT)
    from PyHydroGeophysX.data_processing.ert_io import standard_to_pg
    from PyHydroGeophysX.inversion.ert_inversion import _prepare_ert_data

    scheme = ert.createData(elecs=np.arange(12.), schemeName="dd")
    quads = [tuple(int(scheme[key][row]) + 1 for key in "abmn") for row in range(scheme.size())]
    spread = np.linspace(0.01, 0.4, len(quads))
    std = StandardERT(electrodes=[Electrode(i + 1, float(i)) for i in range(12)],
                      observations=[Observation(Quadruplet(*q), 100., rel_err=.05, stack=s)
                                    for q, s in zip(quads, spread)],
                      metadata={"app_res_source": "rhoa"})
    path = tmp_path / "filtered_ert_data.dat"
    standard_to_pg(std).save(str(path))
    for instrument in (None, "BERT"):
        estimate, _ = _prepare_ert_data(path, relative_error=.05, instrument=instrument,
                                        log=lambda *_: None, error_source="estimate")
        data, info = _prepare_ert_data(path, relative_error=.05, instrument=instrument,
                                       log=lambda *_: None, error_source="stack")
        assert info["source"].startswith("stacking spread"), instrument
        np.testing.assert_allclose(np.asarray(data["err"]),
                                   np.hypot(np.asarray(estimate["err"]), spread), rtol=1e-6)

    std.observations[3].stack = None
    assert not standard_to_pg(std).haveData("stack")


def test_an_electrode_file_keeps_each_measured_resistance(tmp_path):
    """Electrodes placed from a file keep R = rhoa/k; k and rhoa follow them.

    A file that reports apparent resistivity formed it on its own header's
    positions. With an electrode file doubling the spacing, k doubled and rhoa
    did not, so the resistance the data implied halved - whether the file came
    before the data or was laid over them afterwards - and a time-lapse run
    ignored the file altogether. A file listing a different number of electrodes
    is refused, where PyGIMLi's reader used to keep the header's positions.
    """
    pg = pytest.importorskip("pygimli")
    from pygimli.physics import ert

    from PyHydroGeophysX.data_processing import ert_io

    data = ert.createData(elecs=np.arange(12.), schemeName="dd")
    data["k"] = ert.createGeometricFactors(data, numerical=False)
    data["rhoa"] = 100.
    data["err"] = .03
    path = tmp_path / "line.dat"
    data.save(str(path))
    measured = 100. / np.asarray(data["k"])
    doubled, short = tmp_path / "doubled.txt", tmp_path / "short.txt"
    np.savetxt(doubled, np.column_stack([2. * np.arange(12.), np.zeros(12)]),
               header="x z", comments="")
    np.savetxt(short, np.column_stack([np.arange(11.), np.zeros(11)]),
               header="x z", comments="")

    for instrument in (None, "BERT"):          # PyGIMLi's own reader, and a device reader
        placed = ert_io.load_ert_container(str(path), instrument=instrument,
                                           electrode_file=str(doubled))
        assert placed.sensorPosition(1).x() == pytest.approx(2.), instrument
        np.testing.assert_allclose(np.asarray(placed["rhoa"]) / np.asarray(placed["k"]),
                                   measured, rtol=1e-6)
        with pytest.raises(ValueError, match="11 electrodes"):
            ert_io.load_ert_container(str(path), instrument=instrument,
                                      electrode_file=str(short))

    rows = [{"order": i, "label": str(i + 1), "x": 2. * i, "z": 0., "original_index": i}
            for i in range(12)]
    saved = pg.DataContainerERT(
        ert_io.save_edited_ert_container(data, tmp_path / "edited.dat", rows))
    np.testing.assert_allclose(np.asarray(saved["rhoa"]) / np.asarray(saved["k"]),
                               measured, rtol=1e-6)

    _, _, series = ert_io.normalize_for_timelapse(
        [str(path), str(path)], None, str(tmp_path / "tl"), electrode_file=str(doubled))
    assert [step.sensorPosition(1).x() for step in series] == pytest.approx([2., 2.])


def test_timelapse_abmn_union_is_filled_from_the_first_survey_with_each_row():
    """ADTLERT's series is the union of the surveys' quadrupoles, in order of
    first appearance. A survey's missing row takes its fields from the first
    survey that has it, its rhoa from the median of the positive values the
    surveys hold for it (two values: their mean), an error of 1 and r = rhoa / k."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.data_processing.ert_io import align_timelapse_abmn

    A, B, C, D = (0, 1, 2, 3), (1, 2, 3, 4), (0, 2, 4, 5), (2, 3, 4, 5)

    def survey(rows, rhoa, k):
        data = pg.DataContainerERT()
        for i in range(6):
            data.createSensor(pg.Pos(float(i), 0.))
        data.resize(len(rows))
        for j, key in enumerate("abmn"):
            data.set(key, pg.Vector([float(row[j]) for row in rows]))
        data["rhoa"], data["k"], data["err"] = rhoa, k, np.full(len(rows), .02)
        data["r"] = np.asarray(rhoa) / np.asarray(k)
        return data

    steps = align_timelapse_abmn([
        survey([A, B, C], [10., 20., 30.], [1., 2., 3.]),
        survey([B, C, D], [22., -1., 40.], [2.5, 3.5, 4.]),
        survey([D, A], [50., 12.], [4.5, 1.5])])
    for step in steps:
        np.testing.assert_array_equal(
            np.column_stack([np.asarray(step[key]) for key in "abmn"]), [A, B, C, D])
    first, second, third = (np.column_stack([np.asarray(s[key], dtype=float)
                                             for key in ("rhoa", "k", "err", "r")]) for s in steps)
    # Survey 1 lacks D: k from survey 2, rhoa the mean of 40 and 50.
    np.testing.assert_allclose(first[3], [45., 4., 1., 45. / 4.])
    # Survey 2 lacks A: from survey 1, rhoa the mean of 10 and 12.
    np.testing.assert_allclose(second[0], [11., 1., 1., 11. / 1.])
    np.testing.assert_allclose(second[2, :3], [-1., 3.5, .02])
    # Survey 3 lacks B (20, 22) and C (30 alone; survey 2's -1 is not a value).
    np.testing.assert_allclose(third[1], [21., 2., 1., 21. / 2.])
    np.testing.assert_allclose(third[2], [30., 3., 1., 30. / 3.])
    np.testing.assert_allclose(third[[0, 3], 0], [12., 50.])
    with pytest.raises(ValueError, match="Duplicate ABMN measurements in step 1"):
        align_timelapse_abmn([survey([A], [1.], [1.]), survey([A, A], [1., 1.], [1., 1.])])


@pytest.mark.parametrize("rows,expected,kept", [
    # One quadrupole twice the same way round is a stack, not a reciprocal pair.
    ([(1, 2, 3, 4, 1.00), (1, 2, 3, 4, 1.08)], [np.nan, np.nan], 2),
    # The stack is averaged, then compared with its reciprocal: 1.04 against 1.04.
    ([(1, 2, 3, 4, 1.00), (1, 2, 3, 4, 1.08), (3, 4, 1, 2, 1.04)], [0., 0., 0.], 3),
    # Exchanged dipoles still pair, and 7.7 % fails a 5 % cut.
    ([(1, 2, 3, 4, 1.00), (3, 4, 1, 2, 1.08)], [.08 / 1.04] * 2, 0),
])
def test_same_direction_repeats_are_stacks_not_reciprocals(rows, expected, kept):
    import pandas as pd

    from PyHydroGeophysX.data_processing.ert_formats import reciprocal_errors

    frame = pd.DataFrame(rows, columns=["a", "b", "m", "n", "resist"])
    np.testing.assert_allclose(
        reciprocal_errors(frame, drop_failed=False)["reciprocalErrRel"], expected)
    assert len(reciprocal_errors(frame, max_reciprocal_error=.05)) == kept


def test_time_lapse_step_vtks_are_the_files_pygimli_writes(tmp_path):
    """Per-step VTKs come from a template cut from pyGIMLi's first file. Each must
    still be the file pyGIMLi itself writes - a step whose coverage pyGIMLi drops
    for a NaN included - and the run's mesh must come back without the fields."""
    pg = pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion._time_lapse_workflow import _export_vtks

    mesh = pg.createGrid(x=np.linspace(0., 6., 7), y=np.linspace(-3., 0., 4))
    rng = np.random.default_rng(0)
    models = np.exp(rng.normal(4.6, 0.5, size=(mesh.cellCount(), 4)))
    coverage = rng.normal(-1., 1., size=(4, mesh.cellCount()))
    coverage[2, 3] = np.nan
    steps, combined = _export_vtks(tmp_path, mesh, models, coverage, list("abcd"),
                                   lambda message: None)
    assert len(steps) == 4 and Path(combined).is_file()
    for i, path in enumerate(steps):
        reference = pg.Mesh(mesh)
        reference["resistivity"] = models[:, i]
        reference["coverage"] = coverage[i]
        reference.exportVTK(str(tmp_path / "reference.vtk"))
        assert Path(path).read_bytes() == (tmp_path / "reference.vtk").read_bytes()
    assert not list(mesh.dataMap().keys())


# --------------------------------------------------------------------------
# Forward geometry, profile-to-mesh transfer, petrophysics and imports
# --------------------------------------------------------------------------

_RX12, _RX20 = [12., 0., 0.], [20., 0., 0.]


@pytest.mark.parametrize("survey,references", [
    # The same survey spelled as earlier releases accepted it.
    (dict(receiver_location=[_RX12]), [dict(receiver_location=_RX12)]),
    (dict(source_location=[[0., 0., 0.]], receiver_location=_RX12), [dict(receiver_location=_RX12)]),
    (dict(receiver_location=_RX12, waveform_type="magdipole"), [dict(receiver_location=_RX12)]),
    (dict(receiver_location=_RX12, waveform_type="VMD"), [dict(receiver_location=_RX12)]),
    # An omitted receiver sits at the origin wherever that is finite...
    (dict(source_location=[-5., 0., 0.]),
     [dict(source_location=[-5., 0., 0.], receiver_location=[0., 0., 0.])]),
    (dict(source_location=[0., 0., 1.5], waveform_type="loop"),
     [dict(source_location=[0., 0., 1.5], receiver_location=[0., 0., 0.], waveform_type="loop")]),
    # ...and 10 m out when the origin is below the dipole (a NaN response).
    (dict(), [dict(receiver_location=[10., 0., 0.])]),
    # Several receivers each keep their own real and imaginary parts.
    (dict(receiver_location=[_RX12, _RX20]),
     [dict(receiver_location=_RX12), dict(receiver_location=_RX20)]),
    (dict(receiver_location=[_RX12, _RX20], receiver_component="both"),
     [dict(receiver_location=_RX12, receiver_component="both"),
      dict(receiver_location=_RX20, receiver_component="both")]),
])
def test_fdem_survey_spellings_give_the_same_numbers(survey, references):
    pytest.importorskip("simpeg")
    from PyHydroGeophysX.forward.fdem_forward import FDEMForwardModeling, FDEMSurveyConfig
    from PyHydroGeophysX.inversion.fdem_inversion import FDEMInversion

    sigma, freqs = np.array([.01, .05, .02]), np.logspace(2, 4, 3)

    def run(config):
        model = FDEMForwardModeling(np.array([5., 10.]),
                                    FDEMSurveyConfig(frequencies=freqs, **config))
        return model, model.forward(sigma)

    model, actual = run(survey)
    singles = [run(config)[1].reshape(freqs.size, -1) for config in references]
    # One value per frequency, field and receiver, in that order.
    np.testing.assert_allclose(actual, np.stack(singles, axis=2).ravel(), rtol=1e-12, atol=0.)
    # The inversion writes such data back in SimPEG's own layout.
    np.testing.assert_allclose(FDEMInversion._to_simpeg_vector(actual, len(references)),
                               model.simulation.dpred(sigma), rtol=1e-12, atol=0.)


@pytest.mark.parametrize("layers", [5, 14, 20])
def test_profile_to_mesh_interpolation_takes_any_layer_count(layers):
    from PyHydroGeophysX.core.interpolation import interpolate_to_mesh

    # Layer k has value k; its top surface is at -k (top plus one bottom per layer).
    values = np.repeat(np.arange(layers, dtype=float)[:, None], 2, axis=1)
    surfaces = -np.repeat(np.arange(layers + 1, dtype=float)[:, None], 2, axis=1)
    y = np.array([-.5, 1.5 - layers])
    args = (np.array([0., 1.]), np.full(2, .5), y, np.zeros(2, dtype=int), np.zeros_like(values), [0])
    np.testing.assert_allclose(interpolate_to_mesh(values, args[0], surfaces, *args[1:]), -y)
    with pytest.raises(ValueError, match="depth_values"):
        interpolate_to_mesh(values, args[0], surfaces[:layers - 1], *args[1:])


def test_mesh_interpolation_keeps_no_geometry_from_a_different_call():
    """interpolate_to_mesh keeps the triangulation and nearest points of a
    geometry for the next time step, and the gravity/magnetic map grids for
    the next field on the same stations. A call on other points, cells or
    layers has to triangulate afresh and give griddata's own numbers."""
    from scipy.interpolate import griddata

    from PyHydroGeophysX.core.interpolation import interpolate_to_mesh
    from PyHydroGeophysX.data_processing.gravmag import grid_data

    rng = np.random.default_rng(4)
    distance = np.linspace(0., 50., 26)
    surfaces = np.vstack([np.full(26, 10.), np.full(26, 4.), np.full(26, -6.)]) + np.sin(distance / 8.)
    ID = np.vstack([np.zeros(26), np.full(26, 3.)])
    x, y = rng.uniform(-2., 52., 400), rng.uniform(-6., 10., 400)
    markers = np.where(y > 4., 0, 3)

    def expected(values, depth, cells_y):
        out = np.zeros(400)
        for marker in (0, 3):
            here = ID == marker
            points = (np.tile(distance, (2, 1))[here], depth[:2][here])
            cells = (x[markers == marker], cells_y[markers == marker])
            linear = griddata(points, values[here], cells, method="linear")
            nearest = griddata(points, values[here], cells, method="nearest")
            out[markers == marker] = np.where(np.isnan(linear), nearest, linear)
        return out

    for step, (depth, cells_y) in enumerate([(surfaces, y), (surfaces, y), (surfaces + .7, y),
                                             (surfaces, y - .3)]):
        values = rng.uniform(.05, .4, (2, 26))
        got = interpolate_to_mesh(values, distance, depth, x, cells_y, markers, ID, [0, 3])
        np.testing.assert_array_equal(got, expected(values, depth, cells_y), err_msg=f"call {step}")

    stations = rng.uniform(0., 100., (2, 300))
    for step, (sx, sy) in enumerate([stations, stations, stations[:, ::-1], stations + 1.]):
        values = rng.normal(size=300)
        grid = grid_data(sx, sy, values, nx=30, ny=20)
        cells = (grid["xx"].ravel(), grid["yy"].ravel())
        linear = griddata((sx, sy), values, cells, method="linear")
        want = np.where(np.isnan(linear), griddata((sx, sy), values, cells, method="nearest"), linear)
        np.testing.assert_array_equal(grid["zz"].ravel(), want, err_msg=f"map {step}")


@pytest.mark.parametrize("route,args,expected", [
    # No bulk conduction (rhos = inf): S = (C / B)**(1 / (n - 1)), not 1.
    (resistivity_to_saturation2, (1000., np.inf, 2., .005), .2),
    (resistivity_to_water_content, (1000., np.inf, 2., 1., .005), .2),
    (resistivity_to_saturation2, (100., np.inf, 3., .005), 1.),     # C >= B: saturated
    # A 2-D resistivity keeps its shape; rhos = 100 gives S = sqrt(100 / rho).
    (resistivity_to_saturation, (np.array([[400., 900.], [1600., 2500.]]), .25, 2., 6.25, 2.),
     np.array([[.5, 1. / 3.], [.25, .2]])),
    # A negative surface conductivity was answered as if it were zero.
    (resistivity_to_saturation2, (1000., 100., 2., -.001), ValueError),
    (resistivity_to_saturation, (1000., .25, 2., 6.25, 2., -.001), ValueError),
])
def test_waxman_smits_inverse_edge_cases(route, args, expected):
    if expected is ValueError:
        with pytest.raises(ValueError, match="sigma_sur"):
            route(*args)
    else:
        assert route(*args) == pytest.approx(expected, rel=1e-12, abs=0.)


@pytest.mark.parametrize("rho,variance,transform", [
    ([100.], [100.], lambda r: .3 * (50. / r) ** .5),                        # one cell
    ([100., 200.], [100., 400.], lambda r: np.mean(.3 * (50. / r) ** .5)),   # a summary
])
def test_a_single_output_uncertainty_keeps_a_covariance_matrix(rho, variance, transform):
    from PyHydroGeophysX.uncertainty import propagate_petro_uncertainty

    out = propagate_petro_uncertainty(np.array(rho), np.array(variance), transform,
                                      n_samples=200, seed=0)
    assert out["cov"].shape == (1, 1)
    np.testing.assert_allclose(np.diag(out["cov"]), np.var(out["samples"], axis=0, ddof=1))


# --------------------------------------------------------------------------
# Hydrological model outputs: ATS and PFLOTRAN (HDF5)
# --------------------------------------------------------------------------

def test_ats_output_reads_cycles_volumetric_water_content_and_its_own_mesh(tmp_path):
    """ATS names the subsurface's variables "domain-<name>" and writes cycles
    in any order; water content is porosity times saturation (ATS's own
    water_content is extensive); the cell centres come from the mesh file ATS
    writes beside the data, in the data's cell order, and map the state onto a
    geophysical section."""
    h5py = pytest.importorskip("h5py")
    from PyHydroGeophysX import ATSPorosity, ATSSaturation, ATSWaterContent
    from PyHydroGeophysX.petrophysics.resistivity_models import water_content_to_resistivity

    # Four cells along x in two layers, saturation rising along x.
    saturation = np.tile(0.2 + 0.1 * np.arange(4), 2)[:, None]
    with h5py.File(tmp_path / "ats_vis_data.h5", "w") as handle:
        handle.attrs["time unit"] = "d"
        for cycle, time in ((10, 2.0), (2, 1.0)):
            for name, values in (("saturation_liquid", saturation),
                                 ("porosity", np.full((8, 1), 0.4))):
                handle.create_dataset(f"domain-{name}.cell.0/{cycle}",
                                      data=values).attrs["Time"] = time
        handle.create_dataset("domain-water_content.cell.0/2", data=np.full((8, 1), 1000.0))

    def node(x, y, level):
        return x + 5 * y + 10 * level

    nodes = [(x, y, -level) for level in range(3) for y in range(2) for x in range(5)]
    hexes = [[9] + [node(i + dx, dy, level + dz) for dz in (0, 1)
                    for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
             for level in range(2) for i in range(4)]
    with h5py.File(tmp_path / "ats_vis_mesh.h5", "w") as handle:   # a fixed mesh, written once
        handle.create_dataset("2/Mesh/Nodes", data=np.asarray(nodes, dtype=float))
        handle.create_dataset("2/Mesh/MixedElements", data=np.asarray(hexes).reshape(-1, 1))

    reader = ATSSaturation(tmp_path)
    assert reader.get_timestep_info() == [(2, 1.0), (10, 2.0)] and reader.time_unit == "d"
    np.testing.assert_allclose(reader.load_timestep(0), saturation[:, 0])
    assert reader.load_time_range(1, 1).shape == (0, 8)
    np.testing.assert_allclose(reader.load_time_range(0, -1), reader.load_time_range()[:1])
    water = ATSWaterContent(tmp_path)
    np.testing.assert_allclose(water.load_timestep(1), 0.4 * saturation[:, 0])
    np.testing.assert_allclose(ATSPorosity(tmp_path).load_timestep(0), 0.4)
    with pytest.raises(ValueError, match="Porosity shape"):
        water.get_water_content(0, porosity=np.ones((8, 1)))
    with pytest.raises(ValueError, match="between 0 and 1"):
        water.get_water_content(0, porosity=1.1)
    np.testing.assert_allclose(reader.output_cell_centers(1),
                               [[i + 0.5, 0.5, -level - 0.5] for level in range(2) for i in range(4)])
    # On a section in x and z: half way between the second and third cells.
    theta = water.interpolate_timestep(0, np.array([[2.0, -1.0], [9.0, -1.0]]), axes="xz")
    np.testing.assert_allclose(theta[0], 0.4 * 0.35)
    assert np.isnan(theta[1])                                # outside the model
    assert np.isfinite(water_content_to_resistivity(theta[:1], rhos=100.0, n=2.0, porosity=0.4)).all()

    # A file under another name: no mesh beside it, names that must be chosen.
    with h5py.File(tmp_path / "custom_data.h5", "w") as handle:
        handle.create_dataset("saturation_liquid/0", data=np.ones((4, 1)))
        handle.create_dataset("domain-saturation_liquid/0", data=np.ones((4, 1)))
        handle.create_dataset("vector/0", data=np.ones((4, 3)))
    with pytest.raises(KeyError, match="uniquely"):
        ATSSaturation(tmp_path, "custom_data.h5")
    custom = ATSSaturation(tmp_path, "custom_data.h5",
                           variable_map={"saturation": "domain-saturation_liquid"})
    assert custom.time_unit is None and np.isnan(custom.times[0])
    with pytest.raises(ValueError, match="scalar cell"):
        custom.read_field("vector", 0)
    with pytest.raises(FileNotFoundError, match="custom_mesh.h5"):
        custom.output_cell_centers(0)


def test_pflotran_output_keeps_runs_apart_and_finds_its_cell_centres(tmp_path):
    """PFLOTRAN's numbered files make one run, in time order, and a run whose
    name merely starts with it is not joined in. A structured grid's fields are
    (nx, ny, nz) and its Coordinates hold the cell edges; an unstructured
    grid's Domain holds XDMF cells. Either way the centres line up with the
    values."""
    h5py = pytest.importorskip("h5py")
    from PyHydroGeophysX import PFLOTRANPorosity, PFLOTRANSaturation, PFLOTRANWaterContent

    edges = {"X": [0.0, 1.0, 3.0, 6.0], "Y": [0.0, 1.0], "Z": [-2.0, -1.0, 0.0]}
    x, _, z = np.meshgrid([0.5, 2.0, 4.5], [0.5], [-1.5, -0.5], indexing="ij")   # (nx, ny, nz)

    def write(path, times, unit="y"):
        with h5py.File(path, "w") as handle:
            for axis, values in edges.items():
                handle.create_dataset(f"Coordinates/{axis} [m]", data=values)
            for time in times:
                group = handle.create_group(f"Time:  {time:.5E} {unit}")
                group.create_dataset("Liquid_Saturation", data=x / 10 - z / 100 + time / 1000)
                group.create_dataset("Porosity", data=np.full(x.shape, 0.4))

    write(tmp_path / "run-001.h5", [10.0])
    write(tmp_path / "run-002.h5", [2.0, 0.0])
    write(tmp_path / "run-hires.h5", [0.5])
    reader = PFLOTRANSaturation(tmp_path, "run")
    assert reader.times.tolist() == [0.0, 2.0, 10.0] and reader.time_unit == "y"
    assert reader.load_time_range().shape == (3, 3, 1, 2)
    np.testing.assert_allclose(PFLOTRANWaterContent(tmp_path, "run").load_timestep(2),
                               0.4 * (x / 10 - z / 100 + 0.01))
    np.testing.assert_allclose(PFLOTRANPorosity(tmp_path, "run").load_timestep(0), 0.4)
    assert PFLOTRANSaturation(tmp_path, filename="run-hires.h5").times.tolist() == [0.5]
    centres = reader.output_cell_centers(0)
    np.testing.assert_allclose(reader.load_timestep(0).ravel(),
                               centres[:, 0] / 10 - centres[:, 2] / 100)
    np.testing.assert_allclose(reader.interpolate_timestep(0, np.array([[1.25, -1.0]]), axes="xz"),
                               [0.125 + 0.01])

    write(tmp_path / "dup-1.h5", [0.0])
    write(tmp_path / "dup-2.h5", [0.0])
    with pytest.raises(ValueError, match="Duplicate"):
        PFLOTRANSaturation(tmp_path, "dup")
    write(tmp_path / "dup-2.h5", [2.0], unit="d")
    with pytest.raises(ValueError, match="Mixed"):
        PFLOTRANSaturation(tmp_path, "dup")

    # An unstructured grid of a tetrahedron and a wedge.
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                (2, 0, 0), (3, 0, 0), (2, 1, 0), (2, 0, 1), (3, 0, 1), (2, 1, 1)]
    with h5py.File(tmp_path / "unstructured.h5", "w") as handle:
        handle.create_dataset("Domain/Vertices", data=np.asarray(vertices, dtype=float))
        handle.create_dataset("Domain/Cells", data=[6, 0, 1, 2, 3, 8, 4, 5, 6, 7, 8, 9])
        handle.create_group("Time:  0.00000E+00 d").create_dataset("Liquid_Saturation", data=[0.3, 0.6])
    np.testing.assert_allclose(
        PFLOTRANSaturation(tmp_path, filename="unstructured.h5").output_cell_centers(),
        [[0.25, 0.25, 0.25], [7 / 3, 1 / 3, 0.5]])


# --------------------------------------------------------------------------
# Code written for 0.3.0, the last release before 0.5.0
# --------------------------------------------------------------------------

#: 0.3.0 modules that are shims now. They warn once, as they are imported, so
#: their cases import them afresh.
_V030_SHIMS = ("model_output.modflow_output", "qt_apps.ert_timelapse", "agents.fetch_climate_data",
               "qt_apps.em_pipeline")


@pytest.mark.parametrize("statement, needs, error, says", [
    # Names 0.3.0 modules held, some of them only imported from elsewhere.
    ("from PyHydroGeophysX.Geophy_modular.ERT_to_WC import resistivity_to_saturation", (), None,
     "resistivity_models.resistivity_to_saturation2"),     # not petrophysics.resistivity_to_saturation
    ("from PyHydroGeophysX.model_output.modflow_output import HydroModelOutput", (), None,
     "use model_output.water_content"),
    ("from PyHydroGeophysX.qt_apps.ert_timelapse import DEFAULT_TL, INVERSION_TYPES, ert_load",
     ("pygimli",), None, "use inversion.time_lapse"),
    ("from PyHydroGeophysX.solvers.solver import gpu_available", (), None, "use_gpu=True"),
    ("from PyHydroGeophysX.qt_apps.em_pipeline import io_utils", (), None, "use workflows.em1d"),
    # A page module's helper that is now a module elsewhere.
    ("from PyHydroGeophysX.qt_apps.modules.gravmag_processing import gmp", ("PySide6", "pyqtgraph"), None,
     "use PyHydroGeophysX.workflows.gravmag"),
    ("from PyHydroGeophysX.agents.fetch_climate_data import DEFAULT_VARIABLES", (), None,
     "ClimateDataAgent.execute()"),
    # Removed with no drop-in replacement: the error names it, even through
    # "from ... import", which reports a module __getattr__'s AttributeError
    # only as "cannot import name".
    ("from PyHydroGeophysX.Geophy_modular.structure_integration import create_ert_mesh_with_structure",
     (), ImportError, "core.mesh_utils.add_velocity_interface"),
    ("from PyHydroGeophysX.Geophy_modular import create_joint_inversion_mesh", (), ImportError,
     "process_seismic_tomography"),
])
def test_a_030_import_warns_once_or_names_the_replacement(statement, needs, error, says, monkeypatch):
    import sys
    import warnings

    from PyHydroGeophysX.solvers import linear_solvers

    for package in needs:
        pytest.importorskip(package)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    # Asking for gpu_available imports CuPy; whether it is here is not the question.
    monkeypatch.setattr(linear_solvers, "_load_gpu_backend", lambda: False)
    module = statement.split()[1]
    if module.split(".", 1)[1] in _V030_SHIMS:
        monkeypatch.delitem(sys.modules, module, raising=False)
    if error is not None:
        with pytest.raises(error, match=f"was removed in PyHydroGeophysX 0.5.0: .*{says}"):
            exec(statement, {})
        return
    namespace = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(statement, namespace)
    ours = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
            and "PyHydroGeophysX 0.5.0" in str(w.message)]
    # "will be removed in 0.6.0", or "was removed in PyHydroGeophysX 0.5.0".
    assert len(ours) == 1 and says in ours[0] and "removed in" in ours[0], ours
    assert all(namespace[name.strip(",")] is not None for name in statement.split(" import ")[1].split())


@pytest.mark.parametrize("case", ["sim_ws", "sim_ws_attribute", "nlay_uzf", "file_obj", "binaryread_record",
                                  "both_names", "tdem_positional", "conda_climate", "cgls"])
def test_a_030_call_still_runs_as_it_did(case, tmp_path, monkeypatch, request):
    """Renamed keywords and attributes warn once and work; a field order,
    binaryread's record and the cgls iteration cap are as 0.3.0 had them, with
    no warning at all."""
    import json
    import warnings

    from PyHydroGeophysX.model_output.water_content import MODFLOWWaterContent, binaryread

    # A UZF WaterContent file of one record: two cells, one layer.
    idomain = np.ones((1, 2))
    header = np.zeros(1, MODFLOWWaterContent._RECORD_HEADER)
    header["maxbound"], header["1"] = 2, 1
    (tmp_path / "WaterContent").write_bytes(header.tobytes() + np.array([.1, .2]).tobytes())
    says, check = None, lambda value: value is not None

    if case == "sim_ws":
        says = "use MODFLOWWaterContent(model_directory=...)"
        call = lambda: MODFLOWWaterContent(sim_ws=str(tmp_path), idomain=idomain)   # noqa: E731
        check = lambda reader: reader.model_directory == str(tmp_path)              # noqa: E731
    elif case == "sim_ws_attribute":
        says = "use MODFLOWWaterContent.model_directory"
        call = lambda: MODFLOWWaterContent(str(tmp_path), idomain).sim_ws          # noqa: E731
        check = lambda folder: folder == str(tmp_path)                              # noqa: E731
    elif case == "nlay_uzf":
        says = "use MODFLOWWaterContent.load_timestep(nlay=...)"
        call = lambda: MODFLOWWaterContent(str(tmp_path), idomain).load_timestep(0, nlay_uzf=1)  # noqa: E731
        check = lambda values: values.tolist() == [[[.1, .2]]]                      # noqa: E731
    elif case == "file_obj":
        handle = (tmp_path / "WaterContent").open("rb")
        request.addfinalizer(handle.close)
        says = "use binaryread(file=...)"
        call = lambda: binaryread(file_obj=handle, vartype=header.dtype)           # noqa: E731
        check = lambda record: int(record[0]["maxbound"]) == 2                      # noqa: E731
    elif case == "binaryread_record":
        handle = (tmp_path / "WaterContent").open("rb")
        request.addfinalizer(handle.close)
        fields = [(name, header.dtype[name].str) for name in header.dtype.names]

        def call():
            record = binaryread(handle, fields)
            with pytest.raises(EOFError):   # 16 bytes left, less than a header
                binaryread(handle, fields)
            return record

        # 0.3.0 gave the record itself, fields by name, not a one-record array.
        check = lambda record: isinstance(record, np.void) and int(record["maxbound"]) == 2  # noqa: E731
    elif case == "both_names":
        with pytest.raises(TypeError, match="got both 'model_directory' and 'sim_ws'"):
            MODFLOWWaterContent(str(tmp_path), idomain, sim_ws=str(tmp_path))
        return
    elif case == "tdem_positional":
        pytest.importorskip("simpeg")
        from PyHydroGeophysX.forward.tdem_forward import TDEMSurveyConfig

        times = np.logspace(-5, -3, 5)
        # source_location, source_radius, source_current, receiver_location,
        # receiver_orientation, times, waveform_type: 0.3.0's order.
        call = lambda: TDEMSurveyConfig(np.zeros(3), 12., 2., np.ones(3), "x", times, "step_off")  # noqa: E731
        check = lambda cfg: (cfg.receiver_orientation, cfg.times is times, cfg.source_turns) == (  # noqa: E731
            "x", True, 1) and cfg.waveform_type == "step_off" and cfg.receiver_location.tolist() == [1.] * 3
    elif case == "conda_climate":
        import pandas as pd

        from PyHydroGeophysX.agents.climate_data_agent import ClimateDataAgent

        def open_meteo(self, lat, lon, start, end):     # no network
            days = pd.date_range(start, end, name="time")
            return pd.DataFrame({"prcp": 1., "tmin": 2., "tmax": 9., "pet": .5}, index=days), {}

        monkeypatch.setattr(ClimateDataAgent, "_fetch", open_meteo)
        monkeypatch.chdir(tmp_path)          # 0.3.0 saved the series under ./data/climate
        (tmp_path / "climate.json").write_text(json.dumps(
            {"coords": [-105.3, 40.], "dates": ["2021-09-01", "2021-09-05"], "variables": ["prcp", "srad"]}))
        says = "use ClimateDataAgent.execute("
        call = lambda: ClimateDataAgent().fetch_climate_data_with_conda("climate.json")  # noqa: E731
        check = lambda result: result["success"] and Path(result["csv_path"]).resolve() == (  # noqa: E731
            tmp_path / "data" / "climate" / "climate_data.csv").resolve() and "srad" in result["message"]
    else:   # cgls
        pytest.importorskip("pygimli")
        from PyHydroGeophysX.inversion import time_lapse

        files, mesh = request.getfixturevalue("synthetic_series")
        caps = []
        monkeypatch.setattr(time_lapse, "generalized_solver", lambda A, b, **options: (
            caps.append(options.get("maxiter")) or np.zeros(len(b))))
        call = lambda: time_lapse.TimeLapseERTInversion(                            # noqa: E731
            files[:2], [0., 1.], mesh=mesh, max_iterations=1, method="cgls", verbose=False).run()
        check = lambda result: caps == [2000]       # 0.3.0's cap, not generalized_solver's 200  # noqa: E731

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    ours = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
            and "PyHydroGeophysX 0.5.0" in str(w.message)]
    assert len(ours) == (0 if says is None else 1) and all(says in message for message in ours), ours
    assert check(value)


def _gpr_files(tmp_path, truth, kind):
    """``truth`` (samples x traces) written as a GSSI, pulseEKKO or MALA line."""
    ns, nt = truth.shape
    if kind == "dzt":
        # Two channels, 16-bit offset binary: the second channel interleaved
        # scan by scan must not leak into the first.
        header = bytearray(2048)
        struct.pack_into("<4H", header, 0, 0x00FF, 2048, ns, 16)
        struct.pack_into("<5f", header, 10, 64.0, 20.0, 0.0, 0.0, 2.0 * ns)
        struct.pack_into("<H", header, 52, 2)
        header[98:104] = b"5103A\0"
        scans = np.stack([truth.T, -truth.T], axis=1) + 32768
        path = tmp_path / "line.DZT"
        path.write_bytes(bytes(header) + scans.astype("<u2").tobytes())
        return path
    if kind == "dt1":
        (tmp_path / "ek.HD").write_text(
            f"1234\nNUMBER OF TRACES   = {nt}\nNUMBER OF PTS/TRC  = {ns}\n"
            "TIMEZERO AT POINT  = 11\nTOTAL TIME WINDOW  = 128\nNOMINAL FREQUENCY  = 250\n")
        body = b"".join(struct.pack("<25f", j + 1, 0.1 * j, ns, 0, 0, 2, *[0] * 19) + b" " * 28
                        + truth[:, j].astype("<i2").tobytes() for j in range(nt))
        (tmp_path / "ek.DT1").write_bytes(body)
        return tmp_path / "ek.HD"
    (tmp_path / "m.rad").write_text(f"SAMPLES:{ns}\nFREQUENCY:500.0\nDISTANCE INTERVAL:0.05\n"
                                    "ANTENNAS:500MHz Shielded\n")
    (tmp_path / "m.rd3").write_bytes(truth.T.astype("<i2").tobytes())
    return tmp_path / "m.rd3"


@pytest.mark.parametrize("kind, dt, spacing, t_start, frequency", [
    ("dzt", 2.0, 0.05, 0.0, 400.0),
    ("dt1", 2.0, 0.1, -20.0, 250.0),
    ("mala", 2.0, 0.05, 0.0, 500.0),
])
def test_gpr_readers_return_the_samples_and_axes_written(tmp_path, kind, dt, spacing, t_start,
                                                         frequency):
    from PyHydroGeophysX.data_processing import gpr

    truth = np.random.default_rng(3).integers(-3000, 3000, size=(64, 9))
    line = gpr.read_gpr(_gpr_files(tmp_path, truth, kind))
    # A GSSI scan's first two samples are its number and marks, not radar data.
    first = 2 if kind == "dzt" else 0
    np.testing.assert_array_equal(line.data[first:], truth[first:])
    assert (line.dt_ns, line.trace_spacing, line.t_start_ns, line.frequency_mhz) == \
        pytest.approx((dt, spacing, t_start, frequency))


@pytest.mark.parametrize("value, expected", [(6.0, 6.0), (1.0, None), (90.0, None),
                                             (float("nan"), None), (np.full((2, 2), 6.0), None)])
def test_gpr_header_permittivity_is_used_only_when_it_is_a_ground_value(value, expected):
    """A DZT's header permittivity (6.0: 0.122 m/ns) sets the line's starting
    velocity, and with it every depth; it was ignored for 0.1 m/ns. Air, water
    and a simulated line's permittivity map are not a header value."""
    from PyHydroGeophysX.data_processing import gpr

    line = gpr.GPRProfile(np.zeros((8, 2)), 0.5, np.arange(2.0), frequency_mhz=400.0,
                          metadata={"permittivity": value})
    assert gpr.header_permittivity(line) == expected


def test_gpr_migration_collapses_a_diffraction_onto_its_apex_at_the_right_velocity():
    from PyHydroGeophysX.data_processing import gpr

    x, t = np.arange(300) * 0.05, np.arange(400) * 0.4
    apex_x, apex_t, v = 7.5, 60.0, 0.1
    arrival = gpr.hyperbola_time(x, apex_x, apex_t, v)
    line = gpr.GPRProfile(gpr.ricker(t[:, None] - arrival[None, :], 100.0), 0.4, x)

    def near_apex(data):
        energy = (data ** 2).sum(axis=0)
        return energy[np.abs(x - apex_x) <= 0.5].sum() / energy.sum()

    right = gpr.migrate(line, v).data
    i, j = np.unravel_index(np.argmax(np.abs(right)), right.shape)
    assert x[j] == pytest.approx(apex_x) and t[i] == pytest.approx(apex_t, abs=2.0)
    # Focused at the right velocity; a velocity 30 % slow leaves most of it spread.
    assert near_apex(line.data) < 0.2
    assert near_apex(gpr.migrate(line, 0.07).data) < 0.5
    assert near_apex(right) > 0.95
    # Depth is half the two-way path at the radar velocity.
    assert gpr.time_to_depth(apex_t, v) == pytest.approx(3.0)


def test_gpr_migration_leaves_no_offset_under_a_record_that_starts_mid_arrival():
    from PyHydroGeophysX.data_processing import gpr

    # Between 20 and 30 m the record starts 2 ns before a strong arrival's
    # peak, as when time zero is set on the direct wave's peak.
    x, t = np.arange(200) * 0.25, np.arange(500) * 0.2
    cut = (x > 20) & (x < 30)
    line = gpr.GPRProfile(gpr.ricker(t[:, None] - 2.0, 100.0) * cut, 0.2, x)
    migrated = gpr.migrate(line, 0.1).data
    # The migration drops each trace's mean; behind zero padding that left a
    # constant offset (0.6 % of the arrival) down every cut trace.
    under = migrated[t > 40][:, (x > 22) & (x < 28)]
    assert np.abs(under).max() < 1e-3


def test_gpr_migration_keeps_the_amplitude_of_a_diffraction_late_in_the_record():
    from PyHydroGeophysX.data_processing import gpr

    x, t = np.arange(200) * 0.25, np.arange(500) * 0.2
    arrival = gpr.hyperbola_time(x, 25.0, 90.0, 0.1)
    data = gpr.ricker(t[:, None] - arrival[None, :], 100.0)
    short = gpr.migrate(gpr.GPRProfile(data, 0.2, x), 0.1).data
    # The same line with empty record after it: the Stolt mapping then reads
    # the spectrum between more finely spaced frequencies. Linear interpolation
    # left the focused apex 14 % low in the short record.
    padded = np.vstack([data, np.zeros((1500, x.size))])
    long = gpr.migrate(gpr.GPRProfile(padded, 0.2, x), 0.1).data[:t.size]
    assert np.abs(short).max() == pytest.approx(np.abs(long).max(), rel=0.01)
    assert np.sqrt(np.mean((short - long) ** 2) / np.mean(long ** 2)) < 0.01


def test_gpr_bandpass_does_not_ring_on_the_edge_time_zero_cuts():
    from PyHydroGeophysX.data_processing import gpr

    # Time zero on the direct wave's peak cuts each trace at 95 % of it.
    x, t = np.arange(8) * 0.25, np.arange(600) * 0.2
    line = gpr.GPRProfile(gpr.ricker(t[:, None] - 12.0, 100.0) * np.ones(x.size), 0.2, x)
    out = gpr.process(line, [{"name": "time_zero", "threshold": 0.9},
                             {"name": "bandpass", "low_mhz": 25, "high_mhz": 250}])
    cut = gpr.set_time_zero(line, threshold=0.9)
    np.testing.assert_allclose(out.time_ns, cut.time_ns)
    # Filtered after the cut, the 25 MHz corner rang on it at 6 % of the
    # arrival from 30 to 80 ns; filtered before, nothing is left there.
    late = (out.time_ns > 30) & (out.time_ns < 80)
    assert np.abs(out.data[late]).max() < 0.01


@pytest.mark.parametrize("pressure", [0., 5e6])
@pytest.mark.parametrize("liquid_modulus", [0., 1e-14, 2.26])
def test_hertz_mindlin_standard_formula_and_compatible_api(pressure, liquid_modulus):
    from PyHydroGeophysX.petrophysics import HertzMindlinModel, vel_porous

    model = HertzMindlinModel()
    # Intended results after the Hertz-Mindlin bug fix, NOT bit-identical
    # compatibility with affected revisions before 962a9ced. Independently
    # checked against RPHtools/hertzmind.m and rockphypy 0.0.2 (f=1).
    # Quartz: Km=36.6, Gm=45 GPa, rho=2650, C=4, phi_c=.4, default fluids.
    phi_ref = np.array([.2, .3, .4, .2])
    sat_ref = np.array([1., .5, 1., 1.])
    depths = np.array([5., 5., 5., 400.])
    legacy = model.calculate_velocity(phi_ref, sat_ref, 36.6, 45., 2650., depths)
    np.testing.assert_allclose(legacy, [
        [4004.83975270249, 2788.399322345962, 1603.677381031068, 4079.6984866535813],
        [2039.1734393581035, 939.1684843219479, 1603.677381031068, 2466.9918013350843],
    ], rtol=2e-13)
    historical_low = [2109.7315454692184, 1038.908250448596,
                      1636.8309897354773, 2683.2702221921813]
    np.testing.assert_allclose(100 * (legacy[1] / historical_low - 1),
                               [-3.34441158, -9.60044028, -2.02547538, -8.06025495],
                               atol=1e-8)
    rich = model.calculate_velocity(
        phi_ref, sat_ref, 36.6, 45., 2650., depths, return_moduli=True)
    np.testing.assert_array_equal(legacy, rich[:2])
    np.testing.assert_array_equal(
        vel_porous(phi_ref, 36.6, 45., 2650., sat_ref, depths), legacy)

    # dt_framework notebook 01, section 7.2, x=2.51 m, supplied by owner.
    # Full-precision reference values independently reproduced with rockphypy
    # GM.softsand + Gassmann. Pin the physics, not a copy of our formula.
    baseline_model = HertzMindlinModel(coordination_number=9)
    baseline = dict(porosity=.2, saturation=1., bulk_modulus=40.39369,
                    shear_modulus=43.10014, mineral_density=2657.5,
                    effective_pressure=6.5502e6, fluid_modulus=2.260256,
                    fluid_density=998.4548)
    _, vp, elastic = baseline_model.calculate_velocity(**baseline, return_moduli=True)
    np.testing.assert_allclose([
        elastic["K_dry_low"], elastic["G_dry_low"], elastic["K_sat_low"],
        elastic["density"], vp, elastic["Vs_low"],
    ], [4.663967066344563, 5.103209777668758, 12.084908654648709,
        2325.69096, 2849.9067257295933, 1481.3091594506275], rtol=2e-12)
    # At critical porosity the dry bounds equal the independently evaluated
    # contact moduli; this isolates the shear equation from the HS extension.
    _, _, contacts = baseline_model.calculate_velocity(
        **dict(baseline, porosity=.4), return_moduli=True)
    np.testing.assert_allclose(
        [contacts["K_dry_low"], contacts["G_dry_low"]],
        [1.357485099804175, 1.9675340552180711], rtol=2e-13)
    depth_equivalent = 6.5502e6 / ((2657.5-1000)*9.8)
    by_depth = dict(baseline)
    del by_depth["effective_pressure"]
    np.testing.assert_allclose(
        baseline_model.calculate_velocity(**by_depth, depth=depth_equivalent),
        baseline_model.calculate_velocity(**baseline), rtol=2e-13)
    phi = np.array([[0.], [.2], [.4], [.6], [1.]])
    sat = np.array([0., .5, 1.])
    high, low, moduli = model.calculate_velocity(
        phi, sat, 36.6, 45., 2650., depth=-999., effective_pressure=pressure,
        fluid_modulus=liquid_modulus, fluid_density=1030., return_moduli=True)
    assert set(moduli) == {"Vs_low", "Vs_high", "K_dry_low", "K_dry_high",
                           "G_dry_low", "G_dry_high", "K_sat_low", "K_sat_high", "density"}
    density = 2650 * (1-phi) + (sat*1030 + (1-sat)*1.225)*phi
    np.testing.assert_allclose(moduli["density"], density)
    for bound, vp in (("high", high), ("low", low)):
        k_dry, g_dry = moduli["K_dry_" + bound], moduli["G_dry_" + bound]
        k_sat = moduli["K_sat_" + bound]
        assert vp.shape == (5, 3) and np.isfinite(vp).all()
        np.testing.assert_allclose(vp**2 * density / 1e9, k_sat + 4/3*g_dry)
        np.testing.assert_allclose(moduli["Vs_" + bound]**2 * density / 1e9, g_dry)
        if liquid_modulus <= 1e-12:
            np.testing.assert_array_equal(k_sat, k_dry)
        else:
            # Independent reciprocal Gassmann relation at positive porosity.
            kf = (liquid_modulus-.01)*sat**3 + .01
            expected = k_dry[1:] + (1-k_dry[1:]/36.6)**2 / (
                phi[1:]/kf + (1-phi[1:])/36.6 - k_dry[1:]/36.6**2)
            np.testing.assert_allclose(k_sat[1:], expected, rtol=2e-13)
    # Per-cell pressure broadcasting must agree with independent scalar calls.
    pressures = np.array([0., 1e5, 5e6])
    vector = model.calculate_velocity(.2, 1., 36.6, 45., 2650.,
                                      effective_pressure=pressures)
    scalar = [model.calculate_velocity(.2, 1., 36.6, 45., 2650.,
                                        effective_pressure=p) for p in pressures]
    np.testing.assert_allclose(vector, np.array(scalar).T)


def test_batzle_wang_brine_reference_and_broadcast_units():
    from PyHydroGeophysX.petrophysics import batzle_wang_brine

    # Batzle-Wang (1992), density polynomial and water-velocity coefficients.
    # The empirical density is ~998.20, rather than an independent water EOS.
    water = batzle_wang_brine(5e6, 25., 0.)
    assert water.bulk_modulus == pytest.approx(2.25843, rel=3e-6)
    assert water.density == pytest.approx(998.19925, abs=1e-5)
    brine = batzle_wang_brine(np.array([[5e6], [10e6]]), 25., [0., .035, .1])
    assert brine.density.shape == (2, 3)
    np.testing.assert_allclose(brine.density[0], [998.199253125, 1022.1409375, 1068.888003125])
    assert np.all(np.diff(brine.bulk_modulus, axis=1) > 0)
    assert np.all(np.diff(brine.density, axis=0) > 0)
    for args in ((-1., 25., 0.), (5e6, 25., -.1), (5e6, np.nan, 0.)):
        with pytest.raises(ValueError):
            batzle_wang_brine(*args)


@pytest.mark.parametrize("composition, expected, measured, tolerance", [
    ({"Na+": .01, "Cl-": .01}, .12639, None, 0.),
    ({"Ca++": .005, "Cl-": .01}, .13578, .1279, .065),
    ({"Na+": .02, "CO3--": .01}, .23876, None, 0.),
])
def test_ionic_conductivity_equivalent_convention(composition, expected, measured, tolerance):
    from PyHydroGeophysX.petrophysics import pore_fluid_conductivity, ion_charge

    sigma, terms = pore_fluid_conductivity(composition)
    assert sigma == pytest.approx(expected)
    assert sum(terms.values()) == pytest.approx(sigma)
    assert pore_fluid_conductivity(composition, return_contributions=False) == sigma
    # Girault (2004), Analytical and Physical Electrochemistry, CaCl2
    # conductometry exercise: 0.005 M at 25 C, Lambda=255.8 S cm2/mol.
    # https://www.epflpress.org/open_access_download/2223/1116
    # Limiting-ion model overestimates finite-concentration conductivity by
    # ~6.2%; double-counting Ca charge would overestimate by ~53%.
    if measured is not None:
        assert sigma == pytest.approx(measured, rel=tolerance)
        assert terms["Ca++"] == pytest.approx(.05947)
    assert [ion_charge(x) for x in ("H+", "OH-", "Ca++", "CO3--", "NH4+")] == [1, -1, 2, -2, 1]
    for invalid in ("Ca", "Ca+-", ""):
        with pytest.raises(ValueError):
            ion_charge(invalid)
    custom = pore_fluid_conductivity({"X++": .01}, {"X++": .005}, False)
    assert custom == pytest.approx(.1)
    with pytest.raises(ValueError):
        pore_fluid_conductivity({"X++": .01})
    with pytest.raises(ValueError):
        pore_fluid_conductivity({"Na+": -.01})


def test_kohlrausch_correction_uses_ionic_strength_and_preserves_contributions():
    from PyHydroGeophysX.petrophysics import pore_fluid_conductivity

    # Deliberately specified calibration coefficient; it is not a universal fit.
    c = np.array([0., .001, .005])
    conc = {"Ca++": c, "Cl-": 2*c}
    uncorrected, _ = pore_fluid_conductivity(conc)
    corrected, terms = pore_fluid_conductivity(
        conc, ionic_strength_correction=True, kohlrausch_coefficient=.5)
    # CaCl2: I = 3*c, not c. Using salt concentration here gives a plausible error.
    expected = uncorrected * np.array([1., .9726138721247417, .9387627564304205])
    np.testing.assert_allclose(corrected, expected)
    np.testing.assert_allclose(sum(terms.values()), corrected)
    assert np.all(corrected[1:] < uncorrected[1:])
    assert pore_fluid_conductivity({}) == (0., {})
    for kwargs in ({"ionic_strength_correction": True},
                   {"kohlrausch_coefficient": .5},
                   {"ionic_strength_correction": True, "kohlrausch_coefficient": 100.}):
        with pytest.raises(ValueError):
            pore_fluid_conductivity(conc, **kwargs)


def test_bulk_cec_surface_conduction_units_and_formation_factor():
    from PyHydroGeophysX.petrophysics import (
        bulk_cec_to_qv, waxman_smits_surface_conductivity, WS_Model,
    )

    qv = bulk_cec_to_qv(10., .2)
    assert qv == pytest.approx(.05)
    surface = waxman_smits_surface_conductivity(np.array([0., 1.3, 100.]), qv)
    np.testing.assert_allclose(surface, [.092, .17923263711854097, .23])
    # At Sw=1 the entire fluid+surface coefficient must be scaled by 1/F.
    rho = WS_Model(1., .2, 1.3, 2., 2., surface[1])
    assert 1/rho == pytest.approx(.04 * (1.3 + surface[1]))
    with pytest.raises(ValueError):
        bulk_cec_to_qv(10., 0.)
    with pytest.raises(ValueError):
        waxman_smits_surface_conductivity(1., -1.)


@pytest.mark.parametrize("saturation,sigma_w,expected", [
    (-.1, 1., 1e6), (2., 1., 25.), (.5, 1e-12, 1e6),
    (1., 1e4, .1), (.5, 1., 100.),
])
def test_ws_clipping_warning_preserves_resistivity(saturation, sigma_w, expected):
    import warnings
    from PyHydroGeophysX.petrophysics import WS_Model

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = WS_Model(np.full(3, saturation), .2, sigma_w, 2., 2.)
    np.testing.assert_allclose(actual, expected)
    expected_warnings = 0 if (saturation, sigma_w) == (.5, 1.) else 1
    assert len(caught) == expected_warnings
    if caught:
        assert caught[0].category is RuntimeWarning


@pytest.mark.parametrize("angle", [0., 35., 90.])
def test_cross_gradient_geometry_is_independent_of_cell_numbering(angle):
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion.cross_constraints import StructuralConstraint

    xy = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    a, b = xy @ [2., 3.] + 5, xy @ [-1., 4.] + 7
    radians = np.radians(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)],
                         [np.sin(radians), np.cos(radians)]])
    for order in (np.arange(4), np.array([2, 0, 3, 1])):
        boundaries = [SimpleNamespace(
            leftCell=lambda i=i: SimpleNamespace(id=lambda: i),
            rightCell=lambda j=j: SimpleNamespace(id=lambda: j))
            for i in range(4) for j in range(i + 1, 4)]
        mesh = SimpleNamespace(cellCenters=lambda: (xy @ rotation.T)[order],
                               cellCount=lambda: 4, boundaries=lambda: boundaries)
        result = StructuralConstraint.build_cross_gradient_operator(mesh, a[order], b[order])
        # Each corner's signed edge projection has determinant 2; multiply
        # the analytic plane cross-gradient (11). Rotating/relabeling is inert.
        np.testing.assert_allclose(result.diagonal(), 22., atol=2e-11)


@pytest.mark.parametrize("layout", ["scalar_y", "scalar_x", "grid", "scalar"])
def test_potential_field_observation_coordinates_broadcast(layout):
    from PyHydroGeophysX.forward.gravmag import gravity_prism, magnetic_dipole

    x, y = {
        "scalar_y": (np.array([0., 3., 10.]), 0.),
        "scalar_x": (0., np.array([0., 3., 10.])),
        "grid": (np.array([0., 3., 10.]), np.array([[0.], [2.]])),
        "scalar": (3., 2.),
    }[layout]
    xx, yy = np.broadcast_arrays(x, y)
    body = dict(x1=-1., x2=1., y1=-1., y2=1., z1=9., z2=11., density_contrast=300.)
    # Independent volume integration of Newton's law, not the prism formula.
    nodes, weights = np.polynomial.legendre.leggauss(12)
    X, Y, Z = np.meshgrid(nodes, nodes, nodes + 10., indexing="ij")
    W = np.einsum("i,j,k->ijk", weights, weights, weights)
    expected = np.array([6.67430e-11 * 300. * 1e5 * np.sum(
        W * Z / ((X - xo)**2 + (Y - yo)**2 + Z**2)**1.5)
        for xo, yo in zip(xx.ravel(), yy.ravel())]).reshape(xx.shape)
    actual = gravity_prism(x, y, body)
    assert actual.shape == xx.shape
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-14)
    # On a vertical ambient field: induced sphere anomaly is B0*chi*R^3/3
    # times (3*z0^2-r^2)/r^5 (the exterior dipole solution).
    radius, depth, chi, B0 = 2., 10., .05, 50000.
    squared = xx**2 + yy**2 + depth**2
    expected_magnetic = B0 * chi * radius**3 / 3 * (3*depth**2-squared) / squared**2.5
    actual_magnetic = magnetic_dipole(x, y, dict(radius=radius, z0=depth, susceptibility=chi),
                                       dict(strength=B0, inclination=90.))
    assert actual_magnetic.shape == xx.shape
    np.testing.assert_allclose(actual_magnetic, expected_magnetic, atol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
def test_profile_interpolation_is_translation_invariant(reverse):
    from PyHydroGeophysX.core.interpolation import interpolate_to_profile

    x, y = np.meshgrid(np.arange(4.), np.arange(4.))
    # Affine values on a sheared grid: the answer at (1.6,1.5) is 7.7.
    x = x + .4*y
    values = 2*x + 3*y
    if reverse:
        x, y, values = (a[::-1, ::-1] for a in (x, y, values))
    for origin in ([0., 0.], [500000., 4500000.]):
        got = interpolate_to_profile(values, x+origin[0], y+origin[1],
                                      [1.6+origin[0]], [1.5+origin[1]])
        np.testing.assert_allclose(got, [7.7], atol=1e-8)
    # Truly regular grids still take the fast path, in either axis direction.
    xx, yy = np.meshgrid(np.arange(4.), np.arange(4.))
    if reverse:
        xx, yy = xx[::-1, ::-1], yy[::-1, ::-1]
    got = interpolate_to_profile(2*xx+3*yy, xx+500000, yy+4500000,
                                  [500001.6], [4500001.5])
    np.testing.assert_allclose(got, [7.7], atol=1e-8)


@pytest.mark.parametrize("variance", [1e-6, 1e-16])
def test_covariance_diagonals_preserve_units_and_zero_variance(variance):
    from PyHydroGeophysX.uncertainty.posterior import propagate_petro_uncertainty

    # Scalar Gaussian conditioning has exact variance c/(1+c).
    for covariance in ([variance], [[variance]]):
        result = linearized_posterior([[1.]], covariance, [[1.]])
        np.testing.assert_allclose(result, [[variance/(1+variance)]], rtol=1e-13, atol=0)
    # Changing the observation's unit scales both J and C, not the posterior.
    result = linearized_posterior([[1e-3]], [variance*1e-6], [[1.]])
    np.testing.assert_allclose(result, [[variance/(1+variance)]], rtol=1e-13, atol=0)
    diagonal = np.array([0., variance])
    a = propagate_petro_uncertainty([0., 0.], diagonal, lambda v: v, n_samples=200, seed=9)
    b = propagate_petro_uncertainty([0., 0.], np.diag(diagonal), lambda v: v, n_samples=200, seed=9)
    np.testing.assert_array_equal(a["samples"], b["samples"])
    np.testing.assert_array_equal(a["samples"][:, 0], 0.)
    # Hundreds of cells: each spreads by its own sigma, and a zero variance stays
    # exact (an SVD of the diagonal leaked 4e-8 of other cells into it).
    spread = np.where(np.arange(400) % 7 == 0, 0., np.linspace(variance, 1., 400))
    many = propagate_petro_uncertainty(np.ones(400), spread, lambda v: v, n_samples=4000, seed=3)["samples"]
    np.testing.assert_array_equal(many[:, spread == 0], 1.)
    np.testing.assert_allclose(many[:, spread > 0].std(axis=0) / np.sqrt(spread[spread > 0]), 1., atol=.08)
    for invalid in ([0.], [-variance], [np.nan]):
        with pytest.raises(ValueError):
            linearized_posterior([[1.]], invalid, [[1.]])


@pytest.mark.parametrize("phi,kdry,kfluid", [
    (0., 36., 2.), (.2, 36., 2.), (.2, 8., 0.), (.2, 8., 36.), (.2, 8., 2.),
])
def test_gassmann_routes_share_endpoint_limits(phi, kdry, kfluid):
    from PyHydroGeophysX.petrophysics.velocity_models import BrieModel, satK

    if phi == 0 or kdry == 36.:
        expected = 36.
    elif kfluid == 0:
        expected = kdry
    else:
        expected = kdry + (1-kdry/36.)**2 / (phi/kfluid+(1-phi)/36.-kdry/36.**2)
    with np.errstate(all="raise"):
        result = BrieModel().calculate_saturated_modulus(kdry, 36., phi, 1.,
                                                         water_modulus=kfluid)
        np.testing.assert_allclose(result, expected, rtol=1e-14)
        if kfluid == 2.:
            np.testing.assert_allclose(satK(kdry, 36., phi, 1.), expected, rtol=1e-14)


def test_srt_pygimli_pipeline_applies_requested_regularization(tmp_path, monkeypatch):
    pytest.importorskip("pygimli")
    from PyHydroGeophysX.inversion import srt_inversion as srt

    class RecordingManager:
        def __init__(self, data):
            self.paraDomain = {}
            self.velocity = np.array([1500., 1700.])
            self.used = {}

        def invert(self, data, **kwargs):
            self.used = kwargs

    data = SimpleNamespace(size=lambda: 2)
    mesh = object()
    monkeypatch.setattr(srt.tt, "load", lambda path: data)
    monkeypatch.setattr(srt.tt, "TravelTimeManager", RecordingManager)
    monkeypatch.setattr(srt, "build_srt_mesh", lambda *args, **kwargs: mesh)
    result = srt.run_srt_manager_inversion(tmp_path / "picks.sgt", tmp_path / "out",
                                   engine="pygimli", lam=73., max_iterations=7,
                                   secondary_nodes=2)
    assert result["mgr"].used["lam"] == result["lambda_used"] == 73.
    assert result["mgr"].used["maxIter"] == 7
    assert result["mgr"].used["mesh"] is mesh


def _names_read_but_never_bound(source):
    """Module-level reads of a name the script never binds (builtins aside)."""
    import ast
    import builtins

    bound, read = set(dir(builtins)) | {"__file__"}, set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return read - bound


@pytest.mark.parametrize("case", ["joint", "seismic3d", "ert_settings", "mt2d_seed"])
def test_a_generated_walkthrough_runs_what_its_recipe_ran(tmp_path, case):
    """The walkthrough defines every name it reads and passes the engine's settings.

    The joint and seismic 3D scripts read inputs they never defined, the ERT
    script dropped the reciprocal error model, its floor and an external
    engine's settings, and a stochastic script drew with the function's default
    seed instead of the recipe's.
    """
    from PyHydroGeophysX.workflows import WorkflowSpec, generate_walkthrough
    from PyHydroGeophysX.workflows.models import ArtifactRef

    def ref(name, **metadata):
        path = tmp_path / "inputs" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("x")
        return ArtifactRef.from_path(path, artifact_id=name, kind="input", base_dir=tmp_path,
                                     metadata=metadata)

    if case == "joint":
        spec = WorkflowSpec("joint_inversion.run", inputs={"data": {"ERT": ref("ert.dat"),
                                                                     "SRT": ref("srt.dat")}},
                            parameters={"method_a": "ERT", "method_b": "SRT",
                                        "strategy": "sequential_structure", "run_baseline": False})
        expected = ['data_a = DATA_DIR / "inputs/ert.dat"', 'data_b = DATA_DIR / "inputs/srt.dat"']
    elif case == "seismic3d":
        line = {"name": "L1", "x0": 0.0, "y0": 0.0, "x1": 50.0, "y1": 0.0,
                "mesh": "line_1_mesh.bms", "velocity": "line_1_velocity.npy"}
        spec = WorkflowSpec("seismic3d.build", inputs={"line_bundle": ref("lines.npz"),
                                                       "lines": [line], "context": {}},
                            parameters={"threshold": 1200.0})
        expected = ["str(LINES_DIR / line[key])", "'line_1_mesh.bms'"]
    elif case == "ert_settings":
        pytest.importorskip("pygimli")
        spec = WorkflowSpec("ert.single_inversion",
                            inputs={"data": ref("filtered_ert_data.dat", qc_filtered=True)},
                            parameters={"instrument": "BERT", "engine": "e4d", "error_floor": 0.02,
                                        "error_model": {"a": 0.01, "b": 0.03, "floor": 0.02},
                                        "e4d": {"mpi_ranks": 4}})
        expected = ["INSTRUMENT = None", "ERROR_FLOOR = 0.02", "error_model=ERROR_MODEL",
                    "OTHER_OPTIONS = {'e4d': {'mpi_ranks': 4}}", "**OTHER_OPTIONS"]
    else:
        spec = WorkflowSpec("mt.invert_profile", seed=123,
                            inputs={"transfer_functions": [ref("a.edi"), ref("b.edi")]},
                            parameters={"modes": ["te", "tm"]})
        expected = ["SEED = 123", "seed=SEED"]
    source = generate_walkthrough(spec, tmp_path / "walkthrough.py").read_text(encoding="utf-8")
    assert not _names_read_but_never_bound(source)
    for snippet in expected:
        assert snippet in source
