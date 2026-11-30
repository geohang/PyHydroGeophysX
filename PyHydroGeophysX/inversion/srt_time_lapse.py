"""
Time-lapse Seismic Refraction Tomography (SRT) inversion functionality.

Jointly inverts multiple travel-time datasets with spatial and temporal
regularization using log-slowness parameterization.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pygimli as pg
from pygimli.physics import TravelTimeManager
from scipy.sparse import block_diag as sparse_block_diag
from scipy.sparse import csr_matrix, diags, eye, issparse, kron

from ..solvers.linear_solvers import block_tridiagonal_cholesky_solve, generalized_solver
from .base import InversionBase, TimeLapseInversionResult
from .temporal_weights import DEFAULT_LIMIT as DEFAULT_TEMPORAL_LIMIT
from .temporal_weights import temporal_weights


# ---------------------------------------------------------------------------
# Time Lapse SRTInversion
# ---------------------------------------------------------------------------
class TimeLapseSRTInversion(InversionBase):
    """
    Time-lapse Seismic Refraction Tomography inversion.

    Follows the structure of TimeLapseERTInversion, using
    TravelTimeManager and log-slowness model parameters.
    """

    def __init__(
        self,
        data_files: List[str],
        measurement_times: List[float],
        mesh: Optional[pg.Mesh] = None,
        **kwargs: Any,
    ):
        if len(data_files) != len(measurement_times):
            raise ValueError("Number of data_files must match measurement_times.")
        if len(data_files) < 2:
            raise ValueError("TimeLapseSRTInversion requires at least two datasets.")

        first_data = pg.load(data_files[0])
        if not isinstance(first_data, pg.DataContainer):
            raise TypeError("Loaded SRT data must be a PyGIMLi DataContainer.")

        super().__init__(first_data, mesh, **kwargs)

        defaults = {
            "lambda_val": 50.0,
            "alpha": 10.0,
            # Weight each adjacent pair by the interval between the two surveys,
            # so the temporal constraint penalizes the rate of change rather than
            # the raw difference. Normalized by the median interval, so an evenly
            # sampled series is unaffected; 'uniform' weights every pair alike.
            "temporal_weighting": "interval",
            "temporal_weight_limit": DEFAULT_TEMPORAL_LIMIT,
            # 'H' below is the Gauss-Newton normal matrix, which needs a
            # symmetric solver; a least-squares method such as 'cgls' works
            # with the square of its condition number.
            "method": "spd_cholesky",
            "zWeight": 0.2,
            "vTop": 500.0,
            "vBottom": 5000.0,
            "model_constraints": (100.0, 10000.0),
            "max_iterations": 20,
            "relativeError": 0.03,
            "absoluteError": 0.001,
            "paraMaxCellSize": 2.0,
            "paraDepth": 40.0,
            "quality": 32,
            "line_search_maxiter": 12,
            "line_search_c": 1e-4,
            "solver_maxiter": 300,
            "solver_tol": 1e-8,
            "lambda_rate": 1.0,
            "lambda_min": 1.0,
            # The convergence test has a minimum-iteration guard, so a flat
            # second iteration does not end the inversion early;
            # 'min_iterations' matches the guard TimeLapseERTInversion uses.
            # The names are the ones time_lapse.py and srt_inversion.py use.
            "target_chi_squared": 1.5,
            "convergence_tolerance": 0.01,
            "min_iterations": 5,
        }
        for key, value in defaults.items():
            if key not in self.parameters:
                self.parameters[key] = value

        self.data_files = list(data_files)
        self.measurement_times = np.asarray(measurement_times, dtype=float)
        self.n_times = len(self.data_files)

        self.datasets: List[pg.DataContainer] = []
        self.managers: List[TravelTimeManager] = []
        self.fops = []

        self.t_obs: Optional[np.ndarray] = None
        self.Wd_diag: Optional[np.ndarray] = None
        self.Wd = None
        self.Wd_sq = None
        self.Wm = None
        self.Wt = None
        self.temporal_weight_report: Dict[str, Any] = {}
        self.n_cells: Optional[int] = None
        self._Wm_single = None
        self._WmTWm_block = None
        self._pair_weights = None
        self._setup_complete = False

    @staticmethod
    def _to_col(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=float)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    @staticmethod
    def _cell_centers_xy(mesh: pg.Mesh) -> np.ndarray:
        centers_raw = np.asarray(mesh.cellCenters())
        if centers_raw.ndim == 2 and centers_raw.shape[1] >= 2:
            return centers_raw[:, :2].astype(float)

        centers = np.zeros((mesh.cellCount(), 2), dtype=float)
        for i, center in enumerate(mesh.cellCenters()):
            if hasattr(center, "x") and hasattr(center, "y"):
                centers[i, 0] = float(center.x())
                centers[i, 1] = float(center.y())
            else:
                centers[i, 0] = float(center[0])
                centers[i, 1] = float(center[1])
        return centers

    def _estimate_errors(self, data: pg.DataContainer, t_obs: np.ndarray) -> np.ndarray:
        rel = float(self.parameters["relativeError"])
        abs_err = float(self.parameters["absoluteError"])
        fallback = np.sqrt((rel * np.abs(t_obs)) ** 2 + abs_err**2)
        if "err" in data.dataMap():
            err = np.asarray(data["err"].array(), dtype=float).ravel()
            if err.size == t_obs.size:
                valid = np.isfinite(err) & (err > 0)
                return np.maximum(np.where(valid, err, fallback), 1e-12)
        return np.maximum(fallback, 1e-12)

    def _apply_vertical_weighting(self, Wm):
        if self.mesh is None:
            return Wm

        z_weight = float(self.parameters["zWeight"])
        if z_weight <= 0:
            return Wm

        Wm_coo = Wm.tocoo()
        n_rows = Wm_coo.shape[0]
        row_to_cols: Dict[int, list] = {}
        for row, col in zip(Wm_coo.row, Wm_coo.col):
            row_to_cols.setdefault(int(row), []).append(int(col))

        centers = self._cell_centers_xy(self.mesh)
        n_cells = centers.shape[0]
        row_scale = np.ones(n_rows, dtype=float)

        for row, cols in row_to_cols.items():
            unique_cols = list(dict.fromkeys(cols))
            if len(unique_cols) != 2:
                continue
            c0, c1 = unique_cols
            if c0 >= n_cells or c1 >= n_cells:
                continue
            dx = abs(centers[c0, 0] - centers[c1, 0])
            dz = abs(centers[c0, 1] - centers[c1, 1])
            if dz > dx:
                row_scale[row] = z_weight

        return diags(row_scale).dot(Wm).tocsr()

    def _build_initial_velocity(self) -> np.ndarray:
        if self.n_cells is None:
            raise RuntimeError("n_cells is undefined. Call setup() first.")

        min_v, max_v = self.parameters["model_constraints"]
        min_v = max(float(min_v), 1e-6)
        max_v = max(float(max_v), min_v + 1e-6)

        if self.mesh is None:
            v = np.full(self.n_cells, float(self.parameters["vTop"]), dtype=float)
            return np.clip(v, min_v, max_v)

        centers = self._cell_centers_xy(self.mesh)
        depth = centers[:, 1].max() - centers[:, 1]
        depth_span = np.ptp(depth)
        if depth_span <= 0:
            depth_norm = np.zeros_like(depth)
        else:
            depth_norm = depth / depth_span

        v_top = float(self.parameters["vTop"])
        v_bottom = float(self.parameters["vBottom"])
        velocity = v_top + depth_norm * (v_bottom - v_top)
        return np.clip(velocity, min_v, max_v)

    @staticmethod
    def _jacobian_to_csr(jacobian: Any):
        """Keep ray-path sensitivities sparse across pyGIMLi matrix versions."""
        if issparse(jacobian):
            return jacobian.tocsr()
        try:
            return pg.utils.sparseMatrix2coo(jacobian).tocsr()
        except (TypeError, AttributeError, ValueError):
            return csr_matrix(np.asarray(pg.utils.gmat2numpy(jacobian), dtype=float))

    def _forward(self, model_log_slowness: np.ndarray) -> np.ndarray:
        """Predicted travel times of every survey, stacked, without Jacobians."""
        if self.n_cells is None:
            raise RuntimeError("n_cells is undefined. Call setup() first.")
        m2d = np.reshape(model_log_slowness, (self.n_cells, self.n_times), order="F")
        return np.vstack([
            np.asarray(fop.response(pg.Vector(np.exp(m2d[:, it]))), dtype=float).reshape(-1, 1)
            for it, fop in enumerate(self.fops)])

    def _forward_and_jacobian(self, model_log_slowness: np.ndarray,
                              pred: Optional[np.ndarray] = None,
                              with_raw: bool = False) -> Tuple[np.ndarray, Any]:
        """Predicted travel times and the log-slowness Jacobian of one model.

        ``pred``, the travel times of this very model when the caller has them
        (the line-search trial it accepted), saves the forward runs: a
        Dijkstra Jacobian is built from the slowness alone. ``with_raw`` also
        returns each survey's Jacobian with respect to slowness, from which
        the ray coverage is summed.
        """
        if self.n_cells is None:
            raise RuntimeError("n_cells is undefined. Call setup() first.")

        m2d = np.reshape(model_log_slowness, (self.n_cells, self.n_times), order="F")
        if pred is None:
            pred = self._forward(model_log_slowness)

        jac_blocks = []
        raw_blocks = []

        for it, fop in enumerate(self.fops):
            s_it = np.exp(m2d[:, it])
            fop.createJacobian(pg.Vector(s_it))
            J_it = self._jacobian_to_csr(fop.jacobian())
            jac_blocks.append(J_it.multiply(s_it.reshape(1, -1)).tocsr())
            if with_raw:
                raw_blocks.append(J_it)

        J = sparse_block_diag(jac_blocks, format="csr")
        if with_raw:
            return pred, J, raw_blocks
        return pred, J

    def _normal_blocks(self, jacobian_blocks, lam: float, alpha: float):
        """The Gauss-Newton normal matrix as its blocks: ``(diagonal, couplings)``.

        ``H = J^T Wd^2 J + lam Wm^T Wm + alpha Wt^T Wt``. ``J`` and ``Wm`` are
        block diagonal, one survey per block, and ``Wt`` differences adjacent
        surveys cell by cell, so ``H`` is block tridiagonal: ``diagonal[k]`` is
        ``H[k, k]`` and ``couplings[k]`` the diagonal of ``H[k + 1, k]``, as
        :func:`block_tridiagonal_cholesky_solve` takes them.
        """
        if self._WmTWm_block is None:
            self._WmTWm_block = (self._Wm_single.T @ self._Wm_single).toarray()
        pair = np.asarray(self._pair_weights, dtype=float) ** 2
        idx = np.arange(self.n_cells)
        diagonal, rows = [], 0
        for k, J_k in enumerate(jacobian_blocks):
            w2 = self.Wd_diag[rows:rows + J_k.shape[0]] ** 2
            rows += J_k.shape[0]
            A = np.asarray((J_k.T @ diags(w2) @ J_k).toarray(), dtype=float)
            A += lam * self._WmTWm_block
            if k:
                A[idx, idx] += alpha * pair[k - 1]
            if k < self.n_times - 1:
                A[idx, idx] += alpha * pair[k]
            diagonal.append(A)
        couplings = [np.full(self.n_cells, -alpha * pair[k]) for k in range(self.n_times - 1)]
        return diagonal, couplings

    def _score(self, model_log_slowness: np.ndarray, reference: Optional[np.ndarray] = None
               ) -> Tuple[Tuple[float, float, float, float], np.ndarray]:
        """:meth:`_objective_terms` and the predicted travel times they came from."""
        pred = self._forward(model_log_slowness)
        residual = self.t_obs - pred

        wd = self.Wd_diag.reshape(-1, 1)
        phi_d = float((wd * residual).T.dot(wd * residual).item())

        m_col = self._to_col(model_log_slowness)
        delta_m = m_col if reference is None else m_col - self._to_col(reference)
        reg_spatial = self.Wm.dot(delta_m)
        reg_temporal = self.Wt.dot(m_col)

        phi_m = float(reg_spatial.T.dot(reg_spatial).item())
        phi_t = float(reg_temporal.T.dot(reg_temporal).item())
        return (phi_d, phi_m, phi_t, float(phi_d / max(self.t_obs.size, 1))), pred

    def _objective_terms(self, model_log_slowness: np.ndarray,
                         reference: Optional[np.ndarray] = None) -> Tuple[float, float, float, float]:
        """``(phi_d, phi_m, phi_t, chi2)`` of one stacked log-slowness model.

        ``phi_m`` is the spatial roughness of the departure from ``reference``
        (``None`` is a zero reference). ``run`` passes its starting model, the
        reference its gradient and its acceptance test use: scored against a
        zero reference instead, the line search charged every trial for the
        roughness of the start model itself and stopped the descent early.
        """
        return self._score(model_log_slowness, reference)[0]

    def setup(self) -> None:
        if self.mesh is None:
            temp_data = pg.load(self.data_files[0])
            temp_mgr = TravelTimeManager()
            self.mesh = temp_mgr.createMesh(
                temp_data,
                paraMaxCellSize=float(self.parameters["paraMaxCellSize"]),
                quality=int(self.parameters["quality"]),
                paraDepth=float(self.parameters["paraDepth"]),
            )

        self.datasets = []
        self.managers = []
        self.fops = []

        obs_blocks = []
        wd_blocks = []

        for data_file in self.data_files:
            data = pg.load(data_file)
            if not isinstance(data, pg.DataContainer):
                raise TypeError(f"Loaded SRT data is not a DataContainer: {data_file}")
            self.datasets.append(data)

            mgr = TravelTimeManager()
            mgr.setData(data)
            mgr.setMesh(self.mesh)
            self.managers.append(mgr)
            self.fops.append(mgr.fop)

            t_obs = np.asarray(data["t"], dtype=float).ravel()
            obs_blocks.append(self._to_col(t_obs))

            err = self._estimate_errors(data, t_obs)
            wd_blocks.append(1.0 / np.clip(err, 1e-12, None))

        self.t_obs = np.vstack(obs_blocks)
        self.Wd_diag = np.hstack(wd_blocks)
        self.Wd = diags(self.Wd_diag)
        self.Wd_sq = diags(self.Wd_diag**2)

        rm = self.fops[0].regionManager()
        Ctmp = pg.matrix.RSparseMapMatrix()
        rm.setConstraintType(1)
        rm.fillConstraints(Ctmp)

        Wm_single = pg.utils.sparseMatrix2coo(Ctmp)
        cw = np.asarray(rm.constraintWeights().array(), dtype=float)
        Wm_single = diags(cw).dot(Wm_single).tocsr()
        Wm_single = self._apply_vertical_weighting(Wm_single)

        self.n_cells = int(Wm_single.shape[1])
        self._Wm_single = Wm_single
        self._WmTWm_block = None
        self.Wm = sparse_block_diag([Wm_single] * self.n_times, format="csr")

        # Adjacent-time differences without allocating dense cell-by-cell
        # identity matrices just to insert diagonals into a sparse array. Each
        # difference is weighted by the interval it spans, so the constraint is
        # on the rate of change rather than on the raw difference - the only form
        # that means the same thing when the surveys are unevenly spaced.
        differences = diags([np.ones(self.n_times - 1), -np.ones(self.n_times - 1)],
                            [0, 1], shape=(self.n_times - 1, self.n_times))
        pair_weights, self.temporal_weight_report = temporal_weights(
            self.measurement_times,
            mode=str(self.parameters.get("temporal_weighting", "interval")),
            limit=self.parameters.get("temporal_weight_limit", DEFAULT_TEMPORAL_LIMIT),
        )
        self._pair_weights = np.asarray(pair_weights, dtype=float)
        self.Wt = kron(diags(pair_weights).dot(differences),
                       eye(self.n_cells), format="csr")
        self._setup_complete = True

    def run(self, initial_model: Optional[np.ndarray] = None) -> TimeLapseInversionResult:
        if not self._setup_complete:
            self.setup()

        if (
            self.t_obs is None
            or self.Wd_diag is None
            or self.Wm is None
            or self.Wt is None
            or self.n_cells is None
        ):
            raise RuntimeError("Time-lapse SRT inversion setup is incomplete.")

        min_v, max_v = self.parameters["model_constraints"]
        min_v = max(float(min_v), 1e-6)
        max_v = max(float(max_v), min_v + 1e-6)
        min_m = np.log(1.0 / max_v)
        max_m = np.log(1.0 / min_v)

        if initial_model is None:
            v0_single = self._build_initial_velocity()
            v0 = np.tile(v0_single, self.n_times)
        else:
            v0 = np.asarray(initial_model, dtype=float).ravel()
            if v0.size == self.n_cells:
                v0 = np.tile(v0, self.n_times)
            elif v0.size != self.n_cells * self.n_times:
                raise ValueError(
                    f"initial_model must have {self.n_cells} or {self.n_cells * self.n_times} values, "
                    f"got {v0.size}."
                )

        v0 = np.clip(v0, min_v, max_v)
        m = np.log(1.0 / np.clip(v0, 1e-12, None))
        m = np.clip(m, min_m, max_m)
        m_ref = m.copy()

        lam = float(self.parameters["lambda_val"])
        alpha = float(self.parameters["alpha"])
        lam_rate = float(self.parameters.get("lambda_rate", 1.0))
        lam_min = float(self.parameters.get("lambda_min", lam))

        chi2_history: List[float] = []
        target_chi2 = float(self.parameters.get("target_chi_squared", 1.5))
        dphi_tol = float(self.parameters.get("convergence_tolerance", 0.01))
        min_iterations = int(self.parameters.get("min_iterations", 5))

        # spd_cholesky factors the block-tridiagonal normal matrix block by
        # block, as TimeLapseERTInversion does: the same exact factorization
        # without forming the (surveys x cells)^2 dense matrix, which was
        # 1 GB for four surveys of 2870 cells. Other methods take it whole.
        block_cholesky = str(self.parameters["method"]).lower().strip() == "spd_cholesky"
        # Geometry stays fixed during the run; only the scalar weights change.
        spatial_gram = None if block_cholesky else self.Wm.T.dot(self.Wm)
        temporal_gram = None if block_cholesky else self.Wt.T.dot(self.Wt)

        model_moved = False
        # The travel times of the current model, once known: the line search
        # solved them for the trial it accepted, so the next iteration needs
        # only the Jacobian. ``raw_at_m``: the slowness Jacobians of the
        # current model, when they were built for it.
        pred_m: Optional[np.ndarray] = None
        raw_at_m = None
        for iteration in range(int(self.parameters["max_iterations"])):
            pred, J, raw = self._forward_and_jacobian(m, pred=pred_m, with_raw=True)
            pred_m, raw_at_m = pred, raw
            residual = self.t_obs - pred

            wd = self.Wd_diag.reshape(-1, 1)
            wd2 = wd**2

            phi_d = float((wd * residual).T.dot(wd * residual).item())
            delta_m = self._to_col(m - m_ref)
            reg_spatial = self.Wm.dot(delta_m)
            reg_temporal = self.Wt.dot(self._to_col(m))

            phi_m = float(reg_spatial.T.dot(reg_spatial).item())
            phi_t = float(reg_temporal.T.dot(reg_temporal).item())
            chi2 = phi_d / max(self.t_obs.size, 1)
            chi2_history.append(float(chi2))
            model_moved = False

            if len(chi2_history) > 1:
                d_phi = abs(chi2_history[-1] - chi2_history[-2]) / max(abs(chi2_history[-2]), 1e-12)
            else:
                d_phi = 1.0

            # Reaching the target ends the inversion at once. A flat misfit
            # only counts as convergence after 'min_iterations', because the
            # first couple of Gauss-Newton steps are routinely flat while the
            # line search finds its scale, and stopping there hides whatever
            # the regularization would have done.
            if chi2 < target_chi2:
                break
            if d_phi < dphi_tol and iteration > min_iterations:
                break

            g_data = -J.T.dot(wd2 * residual)
            g_reg = lam * self.Wm.T.dot(reg_spatial) + alpha * self.Wt.T.dot(reg_temporal)
            g = g_data + g_reg

            if block_cholesky:
                rows = np.cumsum([0] + [int(block.shape[0]) for block in raw])
                cols = np.arange(self.n_times + 1) * self.n_cells
                J_blocks = [J[rows[k]:rows[k + 1], cols[k]:cols[k + 1]]
                            for k in range(self.n_times)]
                diagonal, couplings = self._normal_blocks(J_blocks, lam, alpha)
                del J_blocks
                dm = block_tridiagonal_cholesky_solve(diagonal, couplings, -g, overwrite=True)
                del diagonal
            else:
                H_data = J.T.dot(self.Wd_sq.dot(J))
                H = H_data + lam * spatial_gram + alpha * temporal_gram
                # np.asarray returns a view, so H_solve and H would share one
                # buffer and overwrite_a below would destroy both. Copy instead,
                # so the ownership question has one answer rather than two.
                H_solve = H.toarray() if issparse(H) else np.array(H, dtype=float)
                del H
                # 'H_solve' is the Gauss-Newton normal matrix, so it needs a
                # symmetric solver. A least-squares method such as 'cgls' would
                # work on 'H^T H dm = H^T (-g)' instead, squaring the condition
                # number. overwrite_a=True lets the factorization run in
                # H_solve's own buffer; nothing reads it after this call.
                dm = generalized_solver(
                    H_solve,
                    -g,
                    method=str(self.parameters["method"]),
                    maxiter=int(self.parameters.get("solver_maxiter", 300)),
                    tol=float(self.parameters.get("solver_tol", 1e-8)),
                    overwrite_a=True,
                )
                del H_solve
            dm = self._to_col(dm)

            current_obj = phi_d + lam * phi_m + alpha * phi_t
            directional = float(dm.T.dot(g).item())
            step = 1.0
            accepted = False
            # Armijo: f(m + s dm) <= f(m) + c s (dm . g), with dm . g < 0 for a
            # descent step. With the sign reversed, steps that do not lower the
            # objective would pass; see SRTInversion.run.
            best_m, best_obj, best_pred = None, current_obj, None

            for _ in range(int(self.parameters.get("line_search_maxiter", 12))):
                m_trial = np.clip(self._to_col(m) + step * dm, min_m, max_m).ravel()
                (phi_d_trial, phi_m_trial, phi_t_trial, _), pred_trial = self._score(m_trial, m_ref)
                obj_trial = phi_d_trial + lam * phi_m_trial + alpha * phi_t_trial
                armijo = current_obj + float(self.parameters.get("line_search_c", 1e-4)) * step * directional
                if obj_trial < best_obj:
                    best_m, best_obj, best_pred = m_trial, obj_trial, pred_trial

                if obj_trial <= armijo and obj_trial < current_obj:
                    m, pred_m, raw_at_m = m_trial, pred_trial, None
                    accepted = True
                    break
                step *= 0.5

            if not accepted and best_m is not None:
                # Never step uphill: keep the best trial that lowered the
                # objective, or stay.
                m, pred_m, raw_at_m = best_m, best_pred, None
            model_moved = True

            if lam_rate > 0:
                lam = max(lam_min, lam * lam_rate)

        pred_final = pred_m if pred_m is not None else self._forward(m)
        if model_moved:
            # chi2_history is scored before each update, so a run that ends on
            # its iteration cap would otherwise report the model from before
            # the final step, not the one returned.
            wd_final = self.Wd_diag.reshape(-1, 1)
            res_final = self.t_obs - self._to_col(pred_final)
            chi2_history.append(float(
                (wd_final * res_final).T.dot(wd_final * res_final).item())
                / max(self.t_obs.size, 1))
        final_models = np.exp(-np.reshape(m, (self.n_cells, self.n_times), order="F"))

        # A run that stopped at the top of an iteration built the Jacobians of
        # the model it returns already.
        if raw_at_m is None:
            _, _, raw_at_m = self._forward_and_jacobian(m, pred=pred_final, with_raw=True)
        all_coverage = [np.asarray(abs(J_it).sum(axis=0)).ravel() for J_it in raw_at_m]

        result = TimeLapseInversionResult()
        result.timesteps = self.measurement_times
        result.final_models = final_models
        result.final_model = final_models[:, -1].copy()
        result.predicted_data = pred_final.ravel()
        result.mesh = self.fops[0].paraDomain if hasattr(self.fops[0], "paraDomain") else self.mesh
        result.all_coverage = all_coverage
        result.coverage = all_coverage[-1].copy() if all_coverage else None
        result.all_chi2 = chi2_history
        result.iteration_chi2 = chi2_history.copy()
        result.meta["inversion_parameters"] = dict(self.parameters)
        result.meta["final_lambda"] = lam

        return result
