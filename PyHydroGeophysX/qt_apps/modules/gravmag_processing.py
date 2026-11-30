"""Gravity / Magnetics module: 3D potential-field inversion.

Load station data (x, y, value) and run a SimPEG 3D inversion for a subsurface
model: gravity → density contrast (g/cc), magnetics → susceptibility (SI). A
polynomial regional trend is removed first (the "Detrend degree" control) so a raw
field is inverted on its residual anomaly. The result is shown as a 3D model you
can slice at different depths and positions. The numerics live in the Qt-free
``PyHydroGeophysX.qt_apps.gravmag_pipeline``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from PySide6.QtCore import QRectF, Qt

from PyHydroGeophysX.data_processing.gravmag import (
    extract_profile,
    missing_station_message,
    qc_products,
)
from PyHydroGeophysX.forward.gravmag import forward_bodies
from PyHydroGeophysX.qt_apps import io_utils, theme
from PyHydroGeophysX.qt_apps.modules.base import BaseModule, LogFn
from PyHydroGeophysX.qt_apps.qt_utils import (
    BusyStateController,
    ReproduceBar,
    make_double_spinbox,
    merged_row,
    select_directory,
    set_in_range,
    set_rows_enabled,
)
from PyHydroGeophysX.qt_apps.widgets import colormaps as cmaps
from PyHydroGeophysX.qt_apps.widgets import length_units
from PyHydroGeophysX.qt_apps.widgets.color_range import ColorRange
from PyHydroGeophysX.qt_apps.widgets.model3d_view import Model3DView
from PyHydroGeophysX.qt_apps.widgets.quality_view import InversionQualityView
from PyHydroGeophysX.qt_apps.widgets.run_controls import progress_with_stop
from PyHydroGeophysX.qt_apps.workers import ProcessProbeWorker, ProcessWorkflowWorker
from PyHydroGeophysX.visualization.axis_units import to_display_length
from PyHydroGeophysX.workflows import (
    ArtifactRef,
    WorkflowRunResult,
    WorkflowSpec,
    export_workflow_bundle,
)

_FILE_FILTER = "Station data (*.csv *.txt *.dat);;All files (*)"


class GravMagProcessingModule(BaseModule):
    module_key = "gravmag_processing"
    module_title = "Gravity / Magnetics"

    def __init__(self, state: Any, log: LogFn, parent=None) -> None:
        super().__init__(state, log, parent)
        self._x: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._z: Optional[np.ndarray] = None
        self._fields: Dict[str, np.ndarray] = {}
        self._source_path: Optional[Path] = None
        self._inv_result: Optional[Dict[str, Any]] = None
        self._inv_worker: Optional[ProcessWorkflowWorker] = None
        #: Whether the inversion backend can be imported, once a separate
        #: process has tried (_refresh_backend_state); None until then.
        self._backend: Optional[Dict[str, Any]] = None
        self._backend_probe: Optional[ProcessProbeWorker] = None
        self._inv_busy: Optional[BusyStateController] = None
        self._gravmag_recipe_path: str = ""
        # The anomaly maps' colour map, chosen beside the QC map and kept for the
        # session. The QC map and the station map both open in viridis.
        self._qc_colormap = cmaps.ColormapChooser(
            cmaps.GRAVMAG, "viridis", shared=cmaps.colormap_settings(self.state))
        self._qc_colormap.colormapChanged.connect(self._on_anomaly_colormap_changed)
        self._cmap = cmaps.to_pyqtgraph(self._qc_colormap.colormap())
        self._qc: Optional[Dict[str, Any]] = None
        self._qc_picks = []

        root = QHBoxLayout(self)
        self._tabs = QTabWidget()
        self._plot_widget = pg.PlotWidget(); self._plot_widget.setBackground("w")
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._scatter = pg.ScatterPlotItem(size=13)
        self._plot_widget.getPlotItem().addItem(self._scatter)
        self._station_tab = self._build_station_tab()
        self._qc_tab = self._build_qc_tab()
        # Density and susceptibility each keep their own colour map; the one in
        # use is named when a model is shown.
        self._model_view = Model3DView(colormaps=cmaps.colormap_settings(self.state),
                                       colormap_key=cmaps.DENSITY)
        self._quality_view = InversionQualityView()
        self._tabs.addTab(self._station_tab, "Station map")
        self._tabs.addTab(self._qc_tab, "Data QC")
        self._tabs.addTab(self._model_view, "Inversion model")
        self._tabs.addTab(self._quality_view, "Inversion quality")
        self._reproduce = ReproduceBar()
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.addWidget(self._tabs, stretch=1)
        center_layout.addWidget(self._reproduce)
        root.addWidget(center, stretch=1)
        root.addWidget(self._build_controls())
        self._on_kind_changed()
        self._label_length_axes()
        # View > Length Units: the station coordinates stay in metres; only the
        # axes of the maps and the profile retick.
        length_units.notifier().changed.connect(self._on_length_unit_changed)

    def _label_length_axes(self) -> None:
        """Label the station map, QC map and profile in the studio's length unit."""
        for plot in (self._plot_widget, self._qc_plot):
            length_units.pyqtgraph_axis(plot, "bottom", "x")
            length_units.pyqtgraph_axis(plot, "left", "y")
        length_units.pyqtgraph_axis(self._profile_plot, "bottom", "Distance")

    def _on_length_unit_changed(self, _unit: str) -> None:
        """Relabel the length axes in the studio's new unit."""
        self._label_length_axes()

    @staticmethod
    def _dspin(value, lo, hi, step, dec) -> QDoubleSpinBox:
        return make_double_spinbox(value, lo, hi, step, dec)

    @staticmethod
    def _ispin(value, lo, hi) -> QSpinBox:
        s = QSpinBox(); s.setRange(lo, hi); s.setValue(value)
        return s

    def _build_controls(self) -> QScrollArea:
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        # Wide enough to fit the controls without a horizontal scrollbar.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(450); scroll.setMaximumWidth(500)
        panel = QWidget(); scroll.setWidget(panel)
        layout = QVBoxLayout(panel)

        layout.addWidget(self._build_loader_group())
        layout.addWidget(self._build_field_group())
        layout.addWidget(self._build_inversion_group())
        layout.addWidget(self._build_errors_group())
        layout.addWidget(self._build_assist_group())
        layout.addWidget(self._build_run_group())
        layout.addStretch(1)
        return scroll

    def _build_loader_group(self) -> QGroupBox:
        box = QGroupBox("Load station data"); v = QVBoxLayout(box)
        row = QHBoxLayout()
        load_btn = QPushButton("Load stations…")
        load_btn.setProperty("primary", True)
        load_btn.setIcon(theme.icon("fa5s.folder-open", color="#ffffff"))
        load_btn.clicked.connect(self._load)
        example_btn = QPushButton("Use example")
        example_btn.setIcon(theme.icon("fa5s.box-open"))
        example_btn.setToolTip(
            "Load the bundled example for the field type chosen below: the Bushveld "
            "gravity disturbance, or the Britain aeromagnetic anomaly.")
        example_btn.clicked.connect(lambda _checked=False: self._load_example())
        fmt_btn = QPushButton("Data format")
        fmt_btn.setIcon(theme.icon("fa5s.file-alt"))
        fmt_btn.clicked.connect(self._show_format_help)
        row.addWidget(load_btn); row.addWidget(example_btn); row.addWidget(fmt_btn)
        v.addLayout(row)

        krow = QFormLayout()
        self._kind = QComboBox(); self._kind.addItems(["gravity", "magnetics"])
        self._kind.currentTextChanged.connect(self._on_kind_changed)
        krow.addRow("Field type", self._kind)
        v.addLayout(krow)

        hint = QLabel("Upload x, y, value and optionally z_m (positive-up station elevation). "
                       "Gravity is mGal; magnetics is nT. Use Data QC before inversion.")
        hint.setWordWrap(True); theme.set_tone(hint, "hint")
        v.addWidget(hint)
        self._info = QLabel("No data loaded."); self._info.setWordWrap(True)
        v.addWidget(self._info)
        return box

    def _build_field_group(self) -> QGroupBox:
        # Ambient field for magnetics; hidden in gravity mode by _on_kind_changed.
        self._field_box = QGroupBox("Ambient field (magnetics)")
        ff = QFormLayout(self._field_box)
        self._B0 = self._dspin(50000.0, 100.0, 100000.0, 100.0, 0)
        self._inc = self._dspin(60.0, -90.0, 90.0, 1.0, 1)
        self._dec = self._dspin(0.0, -180.0, 180.0, 1.0, 1)
        ff.addRow("Strength (nT)", self._B0)
        ff.addRow("Inclination (°)", self._inc)
        ff.addRow("Declination (°)", self._dec)
        return self._field_box

    def _build_inversion_group(self) -> QGroupBox:
        # Grouped the ERT way: what defines the run, how the data are weighted,
        # and what the software may change on its own. Potential fields differ in
        # one respect worth showing rather than hiding: the sensitivities do not
        # depend on the model, so the linear solver reaches the minimum in one
        # step and there is no iteration count to set.
        box = QGroupBox("3D inversion"); form = QFormLayout(box)
        hint = QLabel("Inverts the uploaded field for a subsurface model: gravity → density "
                      "contrast (g/cc), magnetics → susceptibility (SI). Slice the result at "
                      "different depths and positions in the Inversion model tab.")
        hint.setWordWrap(True); theme.set_tone(hint, "hint")
        form.addRow(hint)

        self._solver = QComboBox()
        for label, value in (("Linear (one solve per β)", "linear"),
                             ("SimPEG directives", "simpeg")):
            self._solver.addItem(label, value)
        self._solver.setToolTip(
            "Gravity and magnetic sensitivities do not depend on the model, so the "
            "objective is quadratic and one linear solve is the exact minimizer for "
            "a given β. That is the Linear solver: no Gauss-Newton loop, no line "
            "search, and a β sweep costs one solve per trial. SimPEG directives "
            "runs the iterative inverse problem with β cooling, kept as a "
            "cross-check and for properly bound-constrained work.")
        self._solver.currentIndexChanged.connect(self._sync_solver)
        form.addRow("Solver", self._solver)

        self._detrend = self._ispin(1, 0, 3)
        self._detrend.setToolTip("Remove a polynomial regional trend before inverting "
                                 "(0 = none, 1 = linear, 2 = quadratic, 3 = cubic). Inversion "
                                 "works on the residual anomaly.")
        self._inv_nxy = self._ispin(22, 8, 40)
        self._inv_nz = self._ispin(12, 4, 30)
        # The mesh sets how many stations fit in memory, which the line
        # beside Run states.
        for spin in (self._inv_nxy, self._inv_nz):
            spin.valueChanged.connect(lambda _value: self._update_run_scope())
        self._inv_iter = self._ispin(20, 3, 60)
        self._inv_iter.setToolTip(
            "Gauss-Newton iterations. Used by the SimPEG solver only; the linear "
            "solver reaches the minimum in a single step.")
        self._sens_power = self._dspin(1.0, 0.0, 3.0, 0.25, 2)
        self._sens_power.setToolTip(
            "Depth weighting exponent applied to the model term as "
            "sqrt(diag(JᵀWᵀWJ)) raised to this power. Without it the recovered body "
            "plasters against the top of the mesh, because shallow cells buy misfit "
            "reduction most cheaply. 0 turns the weighting off.")
        self._station_z = self._dspin(1.0, -10000.0, 100000.0, 1.0, 1)
        self._station_z.setToolTip("Used only when the loaded table has no fourth z_m column.")
        self._rel_error = self._dspin(0.03, 0.0, 1.0, 0.01, 3)
        self._noise_floor = self._dspin(0.5, 0.0, 1e6, 0.1, 3)
        # "all" by default: a default cap would invert only part of a large
        # survey with only a log line saying so. A number is for a quick test,
        # and the Run group says how many stations it leaves out.
        self._max_stations = self._ispin(0, 0, 1_000_000)
        self._max_stations.setSpecialValueText("all")
        self._max_stations.setToolTip(
            "How many stations the inversion uses. \"all\" uses every station "
            "with a value. A number thins a larger survey to an evenly spread "
            "subset, for a quicker test run; the Run group says how many it "
            "leaves out.")
        self._max_stations.valueChanged.connect(lambda _value: self._update_run_scope())
        self._elevation_source = QLabel("Using global station elevation.")
        self._elevation_source.setWordWrap(True)
        theme.set_tone(self._elevation_source, "hint")
        form.addRow("Detrend degree", self._detrend)
        form.addRow("Station elevation (m)", self._station_z)
        form.addRow("Elevation source", self._elevation_source)
        # Mesh size is two ends of one setting, so it reads as one row.
        self._mesh_row = merged_row(self._inv_nxy, "lateral ×", self._inv_nz, "deep")
        form.addRow("Mesh cells", self._mesh_row)
        form.addRow("Depth weighting", self._sens_power)
        form.addRow("Max iterations", self._inv_iter)
        self._detrend.valueChanged.connect(lambda _value: self._refresh_qc())
        return box

    def _build_errors_group(self) -> QGroupBox:
        box = QGroupBox("Data errors"); form = QFormLayout(box)
        self._rel_error.setToolTip(
            "Assumed relative data error, applied to each station's own value.")
        self._noise_floor.setToolTip(
            "Absolute error added to every station. It sets the error bar where the "
            "anomaly is near zero, which is where a flat percentage is meaningless.")
        self._err_row = merged_row(self._rel_error, "× |value| +", self._noise_floor)
        form.addRow("Estimate", self._err_row)
        form.addRow("Max stations", self._max_stations)
        return box

    def _build_assist_group(self) -> QGroupBox:
        box = QGroupBox("Fit assistance"); form = QFormLayout(box)
        self._auto_beta = QCheckBox("Auto-β: re-solve to reach target χ²")
        self._auto_beta.setChecked(True)
        self._auto_beta.setToolTip(
            "β is not λ: it carries the data units and the mesh scale, so a sensible "
            "value cannot be guessed and is estimated from the problem instead. The "
            "search brackets and bisects it. Each trial is one linear solve, which is "
            "why this is affordable here in a way it is not for a nonlinear method.")
        self._auto_beta.toggled.connect(self._sync_solver)
        form.addRow(self._auto_beta)

        self._gm_target_chi2 = self._dspin(1.0, 0.1, 100.0, 0.1, 2)
        self._gm_target_chi2.setToolTip(
            "χ² = 1 means the model explains the field to within the assumed error.")
        self._gm_chi2_tol = self._dspin(0.2, 0.01, 10.0, 0.05, 2)
        self._gm_chi2_tol.setToolTip(
            "Half-width of the accepted band. The search stops as soon as a trial "
            "lands inside target ± tolerance.")
        self._gm_chi2_row = merged_row(self._gm_target_chi2, "±", self._gm_chi2_tol)
        form.addRow("Target χ²", self._gm_chi2_row)

        self._beta_trials = self._ispin(8, 1, 20)
        self._beta_trials.setToolTip(
            "Upper bound on the extra solves the β search may run, on top of the "
            "one at the estimated starting β.")
        form.addRow("Max β trials", self._beta_trials)
        self._sync_solver()  # establish the interlock before the page shows
        return box

    def _build_run_group(self) -> QGroupBox:
        box = QGroupBox("Run"); form = QFormLayout(box)
        self._inv_btn = QPushButton("Run 3D inversion")
        self._inv_btn.setProperty("primary", True)
        self._inv_btn.setIcon(theme.icon("fa5s.cubes", color="#ffffff"))
        self._inv_btn.clicked.connect(self._run_inversion)
        form.addRow(self._inv_btn)
        # How much of the survey the next run takes, said where Run is pressed.
        self._run_scope = QLabel("")
        self._run_scope.setWordWrap(True)
        self._run_scope.setVisible(False)
        form.addRow(self._run_scope)
        self._export_btn = QPushButton("Export model…")
        self._export_btn.setIcon(theme.icon("fa5s.file-csv"))
        self._export_btn.setToolTip(
            "Save the recovered 3D model as CSV (one row per voxel, with its "
            "centre and extent) plus the raw .npz, to a folder you choose."
        )
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._export_model)
        form.addRow(self._export_btn)
        form.addRow(self.map_export_button())
        self._backend_label = QLabel()
        self._backend_label.setWordWrap(True)
        self._backend_label.setStyleSheet("font-size:8pt;")
        form.addRow("Backend", self._backend_label)
        self._inv_progress = QProgressBar(); self._inv_progress.setVisible(False)
        self._inv_stop = self.stop_button("The 3D inversion")
        form.addRow(progress_with_stop(self._inv_progress, self._inv_stop))
        return box

    def _export_model(self) -> None:
        """Write the recovered voxel model where someone else can read it.

        The module's own output is a rectilinear grid rather than a PyGIMLi
        mesh, so the table carries each voxel's extent as well as its centre.
        """
        result = self._inv_result
        if not result:
            self.log("Run the 3D inversion first.", "warn")
            return
        folder = select_directory(
            self, "Export 3D model to folder", self.state.output_dir or Path.cwd()
        )
        if not folder:
            return
        try:
            from PyHydroGeophysX.data_processing.model_csv import write_grid_model_csv

            out = io_utils.ensure_dir(folder)
            kind = str(result.get("kind") or self._kind.currentText()).lower()
            if kind.startswith("grav"):
                value_name, units = "density_contrast", "g/cc"
            else:
                value_name, units = "susceptibility", "SI"
            edges = [np.asarray(edge, dtype=float) for edge in result["edges"]]
            model = np.asarray(result["model3d"], dtype=float)
            csv_path = write_grid_model_csv(
                out / "model_cells.csv", edges, model,
                value_name=value_name, units=units,
            )
            np.savez(
                out / "model3d.npz",
                model3d=model, x_edges=edges[0], y_edges=edges[1], z_edges=edges[2],
            )
            self.log(
                f"Exported {model.size} model cells to {csv_path.name} and model3d.npz "
                f"in {out}", "success",
            )
        except Exception as exc:  # noqa: BLE001
            self.log(f"3D model export failed: {exc}", "error")

    def export_actions(self):
        if not self._inv_result:
            return [("Add product to Project Map…", self.add_to_map)] if self._fields else []
        return [("Add model to Project Map…", self.add_to_map),
                ("3D model (CSV + npz)", self._export_model)]

    def _set_solver(self, value: str) -> None:
        index = self._solver.findData(str(value).strip().lower())
        if index < 0:
            raise ValueError(f"solver must be linear or simpeg; got {value!r}.")
        self._solver.setCurrentIndex(index)

    def _sync_solver(self) -> None:
        """Show which knobs the chosen solver actually reads.

        The linear solver has no Gauss-Newton loop, so its iteration count is
        meaningless; the SimPEG path cools β through its own directives, so the
        β search does not drive it.
        """
        linear = str(self._solver.currentData()) == "linear"
        set_rows_enabled([self._inv_iter], not linear)
        self._auto_beta.setEnabled(linear)
        searching = linear and self._auto_beta.isChecked()
        set_rows_enabled([self._gm_chi2_row, self._beta_trials], searching)

    # -- kind ----------------------------------------------------------------
    def _on_kind_changed(self) -> None:
        self._field_box.setVisible(self._kind.currentText() == "magnetics")
        if hasattr(self, "_noise_floor"):
            self._noise_floor.setValue(2.0 if self._kind.currentText() == "magnetics" else 0.5)
        # mGal and nT are not one scale: typed colour limits go with the field.
        self._station_range_label.setText(f"Colour scale ({self._field_unit()})")
        for limits in (self._station_range, self._qc_range):
            limits.unlock()
        if hasattr(self, "_qc_field"):
            self._refresh_qc()
        if hasattr(self, "_backend_label"):
            self._refresh_backend_state()

    def _field_unit(self) -> str:
        return "mGal" if self._kind.currentText() == "gravity" else "nT"

    # -- station map ---------------------------------------------------------
    def _build_station_tab(self) -> QWidget:
        """The station map, with the limits its colours run between under it.

        The map has no colour bar; the two boxes say what its colours span and,
        locked, keep two surveys on one scale.
        """
        page = QWidget(); layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._plot_widget, stretch=1)
        self._station_range_label = QLabel("Colour scale (mGal)")
        self._station_range = ColorRange(what="the station colours")
        self._station_range.changed.connect(lambda: self._refresh_scatter(show=False))
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 4)
        row.addStretch(1)
        row.addWidget(self._station_range_label)
        row.addWidget(self._station_range)
        layout.addLayout(row)
        return page

    # -- data QC -------------------------------------------------------------
    def _build_qc_tab(self) -> QWidget:
        """Build the gridded observed/regional/residual map and profile picker."""
        page = QWidget(); layout = QVBoxLayout(page)
        row = QHBoxLayout()
        row.addWidget(QLabel("Map field:"))
        self._qc_field = QComboBox(); self._qc_field.addItems(["Observed", "Regional", "Residual"])
        self._qc_field.currentTextChanged.connect(lambda _name: self._draw_qc())
        row.addWidget(self._qc_field)
        self._profile_pick = QCheckBox("Pick profile endpoints")
        self._profile_pick.setToolTip("Click two points on the map to extract a profile.")
        self._profile_pick.toggled.connect(lambda checked: self._clear_qc_profile() if not checked else None)
        row.addWidget(self._profile_pick)
        reset = QPushButton("Reset profile")
        reset.clicked.connect(self._clear_qc_profile)
        row.addWidget(reset); row.addStretch(1)
        layout.addLayout(row)

        self._qc_graphics = pg.GraphicsLayoutWidget()
        self._qc_plot = self._qc_graphics.addPlot(row=0, col=0)
        self._qc_plot.showGrid(x=True, y=True, alpha=0.25)
        self._qc_image = pg.ImageItem()
        self._qc_image.setColorMap(self._cmap)
        self._qc_plot.addItem(self._qc_image)
        self._qc_stations = pg.ScatterPlotItem(size=4, pen=pg.mkPen("#222", width=0.5),
                                                brush=pg.mkBrush(255, 255, 255, 120))
        self._qc_picks_item = pg.ScatterPlotItem(size=11, symbol="o", pen=pg.mkPen("#b51f1f", width=2),
                                                  brush=pg.mkBrush(255, 255, 255, 180))
        self._qc_plot.addItem(self._qc_stations); self._qc_plot.addItem(self._qc_picks_item)
        self._qc_hist = pg.HistogramLUTItem()
        self._qc_hist.setImageItem(self._qc_image)
        # Attaching the histogram recolours the image with the histogram's own grey
        # gradient, so the map in use is set on the histogram after that.
        self._apply_qc_colormap(self._qc_colormap.colormap())
        self._qc_graphics.addItem(self._qc_hist, row=0, col=1)
        # Set while the page moves the levels itself, so the colour bar's level
        # signals are not read back as the user dragging them.
        self._qc_levels_busy = False
        self._qc_hist.sigLevelsChanged.connect(lambda *_: self._on_qc_hist_levels(False))
        self._qc_hist.sigLevelChangeFinished.connect(lambda *_: self._on_qc_hist_levels(True))
        layout.addWidget(self._qc_graphics, stretch=3)

        # The colour map and the limits it spans, together under the colour bar
        # they change. The row above is the widest on the page, so they have a
        # line of their own rather than joining it.
        self._qc_range = ColorRange(what="the map's colours")
        self._qc_range.changed.connect(self._on_qc_range_changed)
        colour_row = QHBoxLayout()
        colour_row.addStretch(1)
        colour_row.addWidget(self._qc_colormap)
        colour_row.addWidget(self._qc_range)
        layout.addLayout(colour_row)
        self._qc_stats = QLabel("Load station data to calculate QC maps.")
        self._qc_stats.setWordWrap(True)
        layout.addWidget(self._qc_stats)
        self._profile_plot = pg.PlotWidget(); self._profile_plot.setBackground("w")
        self._profile_plot.showGrid(x=True, y=True, alpha=0.3)
        self._profile_plot.setLabel("left", "Anomaly")
        self._profile_plot.setMinimumHeight(180)
        layout.addWidget(self._profile_plot, stretch=1)
        self._qc_plot.scene().sigMouseClicked.connect(self._on_qc_map_click)
        return page

    def _refresh_qc(self) -> None:
        vals = self._fields.get("Observed")
        if vals is None or self._x is None or self._y is None:
            return
        try:
            self._qc = qc_products(self._x, self._y, vals, detrend=self._detrend.value())
        except Exception as exc:  # noqa: BLE001
            self._qc = None
            self._qc_stats.setText(f"QC unavailable: {exc}")
            return
        self._clear_qc_profile()
        self._draw_qc(auto_range=True)
        self._write_processing_recipe()

    def _workflow_input_refs(
        self, out_dir: Path, *, base_dir: Optional[Path] = None
    ) -> Dict[str, ArtifactRef]:
        if self._x is None or self._y is None or self._fields.get("Observed") is None:
            raise ValueError("No station data is loaded.")
        source = out_dir / "gravmag_station_data.npz"
        np.savez(
            source,
            x=np.asarray(self._x, dtype=float),
            y=np.asarray(self._y, dtype=float),
            z=np.asarray(self._effective_z(), dtype=float),
            values=np.asarray(self._fields["Observed"], dtype=float),
        )
        project_root = (base_dir or out_dir).resolve()

        def ref(name: str) -> ArtifactRef:
            return ArtifactRef.from_path(
                source,
                artifact_id=f"gravmag:stations:{name}",
                kind="station_array",
                format="npz",
                base_dir=project_root,
                metadata={"array_key": name},
            )

        return {"x": ref("x"), "y": ref("y"), "z": ref("z"), "values": ref("values")}

    def _write_processing_recipe(self) -> None:
        try:
            out_dir = self.state.ensure_results_store().scratch_dir(self.module_key)
            spec = WorkflowSpec(
                workflow_id="gravmag.process",
                inputs=self._workflow_input_refs(out_dir),
                parameters={"detrend": int(self._detrend.value())},
                metadata={
                    "source_file": str(self._source_path or ""),
                    "field_kind": self._kind.currentText(),
                },
            )
            recipe_path, script_path = export_workflow_bundle(
                spec, out_dir, stem="gravmag_process"
            )
            self._reproduce.set_bundle(recipe_path, script_path)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not export GravMag processing recipe: {exc}", "warn")

    def _draw_qc_line(self) -> None:
        """Stations on one line have no map: draw the three fields as a profile."""
        profile = self._qc["profile"]
        distance = np.asarray(profile["distance"], dtype=float)
        unit = self._field_unit()
        self._qc_image.clear()
        self._qc_stations.setData([], [])
        self._qc_picks_item.setData([], [])
        self._qc_plot.setTitle("The stations lie on one line: there is no map")
        self._profile_plot.clear()
        for name, colour, style in (("Observed", "#222222", Qt.SolidLine),
                                    ("Regional", "#8e8e93", Qt.DashLine),
                                    ("Residual", "#007aff", Qt.SolidLine)):
            # Metres: the axis ticks them in the studio's length unit.
            self._profile_plot.plot(
                distance, profile["fields"][name],
                pen=pg.mkPen(colour, width=2, style=style))
        self._profile_plot.setLabel("left", f"Anomaly ({unit})")
        self._profile_plot.setTitle(
            "<span style='color:#222222'>Observed</span> · "
            "<span style='color:#8e8e93'>Regional (dashed)</span> · "
            "<span style='color:#007aff'>Residual</span>")
        stats = self._qc["stats"]["Residual"]
        span = to_display_length(float(distance[-1]))
        self._qc_stats.setText(
            f"{distance.size} stations on one line {span:,.0f} {length_units.current()} "
            f"long, so there is no map: the profile below shows the observed field, its "
            f"degree-{self._qc['detrend']} regional trend and the residual along the line. "
            f"Residual: min {stats['min']:.4g}, max {stats['max']:.4g}, "
            f"std {stats['std']:.4g} {unit}.")

    def _draw_qc(self, auto_range: bool = False) -> None:
        if self._qc is None:
            return
        if self._qc.get("line"):
            self._draw_qc_line()
            return
        self._profile_plot.setTitle(None)
        field_name = self._qc_field.currentText()
        grid = self._qc["grids"][field_name]
        xx, yy, zz = grid["xx"], grid["yy"], grid["zz"]
        image = np.asarray(zz, dtype=float).T
        finite = image[np.isfinite(image)]
        # The grid's own extremes, unless typed limits are locked.
        auto = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        if not auto[1] > auto[0]:
            auto = (auto[0] - 0.5, auto[0] + 0.5)
        lo, hi = self._qc_range.limits(*auto)
        self._qc_levels_busy = True
        try:
            self._qc_image.setImage(image, autoLevels=False, levels=(lo, hi))
            self._qc_hist.setLevels(lo, hi)
        finally:
            self._qc_levels_busy = False
        self._qc_image.setRect(QRectF(float(xx.min()), float(yy.min()),
                                      max(float(np.ptp(xx)), 1.0), max(float(np.ptp(yy)), 1.0)))
        self._qc_stations.setData(self._qc["x"], self._qc["y"])
        stats = self._qc["stats"][field_name]
        unit = "mGal" if self._kind.currentText() == "gravity" else "nT"
        self._qc_plot.setTitle(f"{field_name} anomaly ({unit})")
        self._profile_plot.setLabel("left", f"Anomaly ({unit})")
        self._qc_stats.setText(
            f"Degree-{self._qc['detrend']} detrend · {field_name}: "
            f"min {stats['min']:.4g}, max {stats['max']:.4g}, mean {stats['mean']:.4g}, "
            f"std {stats['std']:.4g} {unit}.")
        if auto_range:
            self._qc_plot.autoRange()

    def _on_qc_range_changed(self) -> None:
        """Locked, unlocked or a limit typed: recolour the map, keeping the view."""
        if not self._qc_levels_busy:
            self._draw_qc()

    def _on_qc_hist_levels(self, finished: bool) -> None:
        """The user dragged the colour bar's levels: the typed limits follow."""
        if self._qc_levels_busy or self._qc is None:
            return
        lo, hi = self._qc_hist.getLevels()
        if not self._qc_range.is_locked():
            self._qc_range.track(lo, hi)
        elif finished:
            self._qc_range.set_range(lo, hi, lock=True)

    def _apply_qc_colormap(self, name: str) -> None:
        """Colour the QC map through its histogram, which drives the image.

        Grey is loaded as the histogram's own grey preset, the gradient this map
        showed before it had a chooser.
        """
        cmaps.apply_to_histogram(self._qc_hist, name, preset="grey" if name == "gray" else None)

    def _on_anomaly_colormap_changed(self, name: str) -> None:
        """Recolour the QC map and the station map from what is already loaded."""
        self._apply_qc_colormap(name)
        self._cmap = cmaps.to_pyqtgraph(name)
        self._refresh_scatter(show=False)

    def _clear_qc_profile(self) -> None:
        self._qc_picks = []
        if hasattr(self, "_qc_picks_item"):
            self._qc_picks_item.setData([], [])
        if hasattr(self, "_profile_plot"):
            self._profile_plot.clear()

    def _on_qc_map_click(self, event) -> None:
        if not self._profile_pick.isChecked() or self._qc is None or self._qc.get("line"):
            return
        if event.button() != Qt.LeftButton or not self._qc_plot.sceneBoundingRect().contains(event.scenePos()):
            return
        point = self._qc_plot.vb.mapSceneToView(event.scenePos())
        if len(self._qc_picks) >= 2:
            self._clear_qc_profile()
        self._qc_picks.append((float(point.x()), float(point.y())))
        self._qc_picks_item.setData([p[0] for p in self._qc_picks], [p[1] for p in self._qc_picks])
        if len(self._qc_picks) == 2:
            self._update_qc_profile()

    def _update_qc_profile(self) -> Optional[Dict[str, np.ndarray]]:
        if self._qc is None or self._qc.get("line") or len(self._qc_picks) != 2:
            return None
        try:
            profile = extract_profile(self._qc["grids"][self._qc_field.currentText()],
                                      self._qc_picks[0], self._qc_picks[1])
        except ValueError as exc:
            # Both ends picked off the map: said, and the picks cleared.
            self.log(str(exc), "warn")
            self._clear_qc_profile()
            return None
        self._profile_plot.clear()
        self._profile_plot.plot(profile["distance"], profile["value"], pen=pg.mkPen("#007aff", width=2))
        return profile

    def _backend_status(self) -> Dict[str, Any]:
        if self._backend is None:
            return {"available": False, "pending": True,
                    "error": "Checking SimPEG in a separate process; retry when the check finishes."}
        return self._backend

    def _backend_checked(self, result) -> None:
        self._backend = {"available": bool(result.get("available")),
                         "error": str(result.get("error") or "")}
        self._refresh_backend_state()

    def _backend_check_failed(self, error: str) -> None:
        self._backend = {"available": False, "error": str(error)}
        self._refresh_backend_state()

    def _refresh_backend_state(self) -> bool:
        """Check the inversion backend outside the GUI process, once per page.

        Importing SimPEG to see whether it is there held the window for a second
        when the page was first opened, and several on a cold disk; the
        inversion itself runs in a process of its own and never needed it here.
        """
        if self._backend is None and self._backend_probe is None:
            worker = ProcessProbeWorker("PyHydroGeophysX.qt_apps.gravmag_probe", parent=self)
            self._backend_probe = worker
            worker.succeeded.connect(self._backend_checked)
            worker.failed.connect(self._backend_check_failed)
            self.register_worker(worker, "Checking the inversion backend").start()
        status = self._backend_status()
        available = bool(status["available"])
        if status.get("pending"):
            self._backend_label.setText("Checking SimPEG backend… You can keep using the studio.")
            theme.set_tone(self._backend_label, None)
        elif available:
            self._backend_label.setText("Ready: SimPEG potential-field backend available.")
            theme.set_tone(self._backend_label, "ok")
        else:
            self._backend_label.setText(
                "Unavailable: install the geophysics extra (SimPEG + pymatsolver). "
                f"{status['error']}")
            self._backend_label.setStyleSheet("color:#9b5a00; font-size:8pt;")
        if not self._inv_progress.isVisible():
            self._inv_btn.setEnabled(available)
        return available

    # -- station map ---------------------------------------------------------
    def _refresh_scatter(self, show: bool = True) -> None:
        """Colour the stations by the observed field; ``show`` brings the map up."""
        vals = self._fields.get("Observed")
        if vals is None or self._x is None:
            return
        # A station without a value has no colour to give; drawing it would
        # colour it by whatever NaN casts to, as if it had been measured.
        shown = np.flatnonzero(np.isfinite(vals) & np.isfinite(self._x) & np.isfinite(self._y))
        if not shown.size:
            self._scatter.setData([])
            return
        vmin, vmax = float(np.min(vals[shown])), float(np.max(vals[shown]))
        if vmax > vmin or self._station_range.is_locked():
            vmin, vmax = self._station_range.limits(vmin, vmax)
        rng = vmax - vmin if vmax > vmin else 1.0
        norm = np.clip((vals[shown] - vmin) / rng, 0.0, 1.0)
        lut = self._cmap.map(norm, mode="byte")
        spots = [{"pos": (float(self._x[i]), float(self._y[i])),
                  "brush": pg.mkBrush(int(lut[k, 0]), int(lut[k, 1]), int(lut[k, 2])),
                  "size": 13, "pen": pg.mkPen("#333333", width=0.5)}
                 for k, i in enumerate(shown)]
        self._scatter.setData(spots)
        if show:
            self._tabs.setCurrentWidget(self._station_tab)

    # -- data ----------------------------------------------------------------
    def _load(self) -> None:
        from PyHydroGeophysX.qt_apps.widgets.project_dialogs import confirm_project_for_data
        if not confirm_project_for_data(self):   # name a Project before the first data
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load station file", "", _FILE_FILTER)
        if not path:
            return
        try:
            table = io_utils.load_xyz_table(path, min_cols=3)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not load data: {exc}", "error")
            self._info.setText(f"Load failed: {exc}")
            return
        self._set_station_data(table, Path(path))

    def _load_example(self) -> Dict[str, Any]:
        """Load the gravity or magnetic demo selected by the current field type."""
        kind = self._kind.currentText()
        relative = "data/Gravity_Magnetics/" + (
            "bushveld_gravity_disturbance.csv" if kind == "gravity"
            else "britain_aeromagnetic_anomaly.csv")
        path = io_utils.find_example(relative, self.state.project_root)
        if path is None:
            message = io_utils.missing_example_message(f"The {kind} example", relative)
            self.log(message, "warn")
            return {"status": "failed", "error": message}
        try:
            table = io_utils.load_xyz_table(path, min_cols=3)
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not load the {kind} example: {exc}", "error")
            return {"status": "failed", "error": f"Could not load example: {exc}"}
        if not self._set_station_data(table, path):
            return {"status": "failed", "error": "Wait for the current inversion before replacing station data."}
        self.log(f"Loaded {kind} example: {path.name}", "success")
        return {"status": "ok", "example": kind, "stations": int(table.shape[0]),
                "path": str(path)}

    def _set_station_data(self, table: np.ndarray, path: Path) -> bool:
        """Store a three- or four-column station table and update all previews."""
        if self._inv_worker is not None and self._inv_worker.isRunning():
            self.log("Wait for the current inversion before replacing station data.", "warn")
            return False
        self._inv_result = None
        self._export_btn.setEnabled(False)
        self._quality_view.clear()
        for view in (self._model_view, self._quality_view):
            self._tabs.setTabEnabled(self._tabs.indexOf(view), False)
        self._x = np.asarray(table[:, 0], dtype=float)
        self._y = np.asarray(table[:, 1], dtype=float)
        self._z = np.asarray(table[:, 3], dtype=float) if table.shape[1] >= 4 else None
        self._fields = {"Observed": np.asarray(table[:, 2], dtype=float)}
        self._source_path = Path(path)
        elevation = "per-station z_m" if self._z is not None else "global elevation fallback"
        self._elevation_source.setText(f"Using {elevation}.")
        self._info.setText(f"{self._source_path.name}<br>{self._x.size} stations · {elevation}")
        self.log(f"Loaded {self._x.size} stations from {self._source_path.name}", "success")
        loaded, usable, _used = self._station_counts()
        if usable < loaded:
            # The maps and the inversion drop them; said once here, and again
            # in the run's warnings.
            self.log(missing_station_message(
                loaded - usable, loaded, "the maps and the inversion"), "warn")
        self._update_run_scope()
        self._refresh_scatter()
        self._refresh_qc()
        if hasattr(self.state, "register_geophysical_resource"):
            method = "Gravity" if self._kind.currentText() == "gravity" else "Magnetics"
            payload = {
                "x": self._x,
                "y": self._y,
                "z": self._effective_z(),
                "value": self._fields["Observed"],
            }
            metadata = {}
            if method == "Magnetics":
                metadata["field"] = {
                    "strength_nT": self._B0.value(),
                    "inclination": self._inc.value(),
                    "declination": self._dec.value(),
                }
            self.state.register_geophysical_resource(
                method,
                "observed_data",
                payload,
                label=f"{method} observations · {self._source_path.name}",
                path=str(self._source_path),
                metadata=metadata,
                resource_id=f"{method.lower()}:observed_data:gravmag",
            )
        self._publish()
        return True

    def _station_counts(self) -> Optional[Tuple[int, int, int]]:
        """``(loaded, usable, to invert)``: stations in the file, those with every
        coordinate and the value, and how many of those the next run uses."""
        values = self._fields.get("Observed")
        if values is None or self._x is None or self._y is None:
            return None
        usable = (np.isfinite(self._x) & np.isfinite(self._y)
                  & np.isfinite(values) & np.isfinite(self._effective_z()))
        n_usable = int(np.count_nonzero(usable))
        cap = int(self._max_stations.value())
        if cap <= 0:
            # "all" stops where the sensitivities would not fit in memory.
            from PyHydroGeophysX.inversion.gravmag import sensitivity_station_limit

            cap = sensitivity_station_limit(int(self._inv_nxy.value()),
                                            int(self._inv_nz.value()))
        return int(usable.size), n_usable, min(cap, n_usable)

    def _scope_text(self) -> str:
        counts = self._station_counts()
        if counts is None:
            return ""
        loaded, usable, used = counts
        if used >= usable:
            text = f"Inverting all {usable:,} stations."
        elif int(self._max_stations.value()) > 0:
            text = (f"Inverting {used:,} of {usable:,} stations: Max stations is "
                    f"set to {used:,}, so an evenly spread subset is used.")
        else:
            text = (f"Inverting {used:,} of {usable:,} stations: that many fit in "
                    "memory on this mesh, so an evenly spread subset is used.")
        if usable < loaded:
            text += " " + missing_station_message(loaded - usable, loaded, "the run")
        return text

    def _update_run_scope(self) -> None:
        """Say beside Run how much of the survey the next run inverts."""
        if not hasattr(self, "_run_scope"):
            return   # the errors group is built before the Run group
        counts = self._station_counts()
        if counts is None:
            self._run_scope.setVisible(False)
            return
        loaded, usable, used = counts
        self._run_scope.setText(self._scope_text())
        theme.set_tone(self._run_scope,
                       "hint" if used >= usable and usable == loaded else "warn")
        self._run_scope.setVisible(True)

    def _effective_z(self) -> np.ndarray:
        """Return per-station elevation, preferring the optional z_m column."""
        if self._x is None:
            return np.asarray([], dtype=float)
        if self._z is not None:
            return np.asarray(self._z, dtype=float)
        return np.full(self._x.size, self._station_z.value(), dtype=float)

    # -- 3D inversion --------------------------------------------------------
    def _run_inversion(self) -> None:
        vals = self._fields.get("Observed")
        if vals is None or self._x is None:
            self.log("Load station data first.", "warn")
            return
        status = self._backend_status()
        if not status["available"]:
            self.log(f"3D inversion unavailable: {status['error']}", "warn")
            self._refresh_backend_state()
            return
        if self._rel_error.value() <= 0 and self._noise_floor.value() <= 0:
            # Every datum's error would be 0 wherever the anomaly is: the run died
            # with the reason only in its log file.
            self.log("Set a relative error or a noise floor above 0: the data errors "
                     "cannot all be 0.", "warn")
            return
        kind = self._kind.currentText()
        field = None
        if kind != "gravity":
            field = {"strength_nT": self._B0.value(), "inclination": self._inc.value(),
                     "declination": self._dec.value()}
        try:
            from PyHydroGeophysX.qt_apps.results_store import run_label_from_files
            run = self.begin_persisted_run(
                "gravmag.invert", "gravmag.invert",
                label=run_label_from_files([getattr(self, "_source_path", None)]))
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not prepare Project run: {exc}", "error")
            return
        project_root = run.run_dir
        parameters = {
            "kind": kind,
            "field": field,
            "detrend": int(self._detrend.value()),
            "n_xy": int(self._inv_nxy.value()),
            "n_z": int(self._inv_nz.value()),
            "max_iterations": int(self._inv_iter.value()),
            "max_stations": int(self._max_stations.value()),
            "relative_error": float(self._rel_error.value()),
            "noise_floor": float(self._noise_floor.value()),
            "solver": str(self._solver.currentData()),
            "sensitivity_power": float(self._sens_power.value()),
            "auto_beta": bool(self._auto_beta.isChecked()),
            "target_chi2": float(self._gm_target_chi2.value()),
            "chi2_tolerance": float(self._gm_chi2_tol.value()),
            "max_beta_trials": int(self._beta_trials.value()),
        }
        spec = WorkflowSpec(
            workflow_id="gravmag.invert",
            inputs=self._workflow_input_refs(run.inputs_dir, base_dir=run.run_dir),
            parameters=parameters,
            seed=42,
            metadata={"source_file": str(self._source_path or "")},
        )
        recipe_path, script_path = export_workflow_bundle(
            spec, run.run_dir, stem="gravmag_inversion"
        )
        self._reproduce.set_bundle(recipe_path, script_path)
        self._gravmag_recipe_path = str(recipe_path)
        self._inv_busy = BusyStateController([self._inv_btn])
        self._inv_busy.start()
        self._inv_btn.setText("Inverting…")
        self._inv_progress.setVisible(True); self._inv_progress.setRange(0, 0)
        self.log(f"Running SimPEG 3D {kind} inversion (detrend "
                 f"{self._detrend.value()})… {self._scope_text()}", "info")
        # In a process of its own: SimPEG's solves would otherwise hold the
        # window still. The model grid and its cell edges come back with it.
        worker = ProcessWorkflowWorker(recipe_path, project_root, run.outputs_dir,
                                       run.result_path, objects=("edges", "model3d"))
        worker.logged.connect(lambda message: self.log(message, "info"))
        worker.succeeded.connect(self._on_gravmag_workflow_ok)
        worker.failed.connect(
            lambda message, w=worker: self._on_inversion_failed(message, w.missing_backend))
        worker.finished.connect(self._reset_inv_button)
        self._inv_worker = self.register_worker(worker, activity="Running the 3D inversion")
        worker.start()
        self._inv_stop.attach(worker, "gravmag.invert")

    def _on_gravmag_workflow_ok(self, result: WorkflowRunResult) -> None:
        payload = dict(result.summary)
        payload.update(result.objects)
        payload["chi2"] = result.metrics.get("chi2", payload.get("chi2"))
        # Stations left out or thinned; the workflow keeps them beside the summary.
        payload["warnings"] = list(result.warnings)
        vtk_ref = next((item for item in result.artifacts if item.format == "vtk"), None)
        if vtk_ref is not None:
            path = Path(vtk_ref.path)
            payload["vtk"] = str(
                path if path.is_absolute()
                else Path(self._gravmag_recipe_path).resolve().parent / path
            )
        try:
            self._on_inversion_ok(payload)
        finally:
            if hasattr(self.state, "update_workflow_result"):
                self.state.update_workflow_result(
                    self.module_key,
                    "gravmag.invert",
                    result.to_dict(),
                    recipe_path=self._gravmag_recipe_path,
                )

    def _on_inversion_ok(self, result: dict) -> None:
        self._inv_result = result
        self._export_btn.setEnabled(True)
        for view in (self._model_view, self._quality_view):
            self._tabs.setTabEnabled(self._tabs.indexOf(view), True)
        gravity = str(result.get("kind", "")).lower().startswith("grav")
        self._model_view.show_model(result["edges"], result["model3d"],
                                    label=result["label"], cmap=result["cmap"],
                                    log_scale=result.get("log_scale", False),
                                    colormap_key=cmaps.DENSITY if gravity
                                    else cmaps.SUSCEPTIBILITY)
        self._tabs.setCurrentWidget(self._model_view)
        rng = result.get("model_range", [0.0, 0.0]); chi2 = result.get("chi2")
        chi_txt = f", chi2={chi2:.1f}" if isinstance(chi2, float) and chi2 == chi2 else ""
        status = dict(result.get("beta") or {}).get("status")
        # A β search that did not reach its χ² target (56.8 for 1 on the example)
        # is not a success: say so where the run says it is done.
        missed = status == "best_effort"
        self.log(f"3D {result['kind']} inversion complete: {result['n_cells']} cells, "
                 f"model {rng[0]:.3g}..{rng[1]:.3g}{chi_txt}"
                 + (f" - the β search did not reach the χ² target "
                    f"({dict(result.get('beta') or {}).get('reason') or 'trials used up'})"
                    if missed else "") + ".", "warn" if missed else "success")
        for warning in result.get("warnings") or []:
            self.log(str(warning), "warn")
        beta = dict(result.get("beta") or {})
        linear = str(self._solver.currentData()) == "linear"
        used, loaded = result.get("n_data"), result.get("n_loaded")
        extra = {"cells": result.get("n_cells"),
                 "stations used": (f"{used} of {loaded}" if loaded and used != loaded
                                   else used),
                 "detrend degree": self._detrend.value()}
        if linear:
            # One solve per beta, so a trial count says more than an iteration count.
            extra["beta trials"] = len(beta.get("trials") or [])
        else:
            extra["iterations"] = len(result.get("convergence") or [])
        self._quality_view.show_quality(
            {"chi2": float(chi2) if isinstance(chi2, float) else float("nan"),
             "n_data": result.get("n_data"),
             "lambda": beta.get("beta"),
             "method": (f"{result['kind']} 3D "
                        + ("linear solve" if linear else "SimPEG directives")),
             "extra": extra,
             "note": (
                 "The sensitivities do not depend on the model, so each β is one "
                 "exact solve rather than a Gauss-Newton run; χ² is the normalized "
                 "data misfit."
                 if linear else
                 "3D potential-field inversion (χ² is the normalized data misfit).")},
            convergence=result.get("convergence"), title="Gravity/Magnetics inversion")
        if linear and beta.get("beta"):
            trials = len(beta.get("trials") or [])
            self.log(f"β = {float(beta['beta']):.4g}"
                     + (f" after {trials} trials" if trials > 1 else " (estimated)")
                     + (f", from β₀ {float(beta['beta0']):.4g}" if beta.get("beta0")
                        else "") + ".", "info")
        vtk = result.get("vtk")
        if vtk:
            self.log(f"Saved model VTK to {vtk}", "info")
        if hasattr(self.state, "register_geophysical_resource"):
            method = "Gravity" if str(result["kind"]).lower().startswith("grav") else "Magnetics"
            self.state.register_geophysical_resource(
                method,
                "model",
                result["model3d"],
                label=f"{method} 3-D SimPEG model",
                path=str(vtk or result.get("output_dir", "")),
                metadata={"edges": result["edges"], "chi2": chi2},
                resource_id=f"{method.lower()}:model:gravmag",
            )
        self.report_result({"inversion_kind": result["kind"], "chi2": chi2,
                            "model_vtk": vtk, "n_cells": result["n_cells"]})
        self.offer_map_export()

    def _on_inversion_failed(self, message: str, missing_backend: bool = False) -> None:
        self.fail_persisted_run(message, "gravmag.invert")
        # Told by the exception the run ended on, not by words in its message:
        # a SimPEG error about a shape or a solve names SimPEG too, and would
        # be reported as SimPEG not being installed.
        if missing_backend:
            self.log(f"SimPEG 3D inversion needs SimPEG + pymatsolver: {message}", "warn")
        else:
            self.log(f"3D inversion failed: {message}", "error")

    def _reset_inv_button(self) -> None:
        if self._inv_busy is not None:
            self._inv_busy.finish()
            self._inv_busy = None
        self._inv_btn.setText("Run 3D inversion")
        self._inv_progress.setVisible(False)
        self._refresh_backend_state()

    # -- publish -------------------------------------------------------------
    def _publish(self) -> None:
        self.report_result({
            "kind": self._kind.currentText(),
            "source_file": str(self._source_path) if self._source_path else "",
            "num_stations": int(self._x.size) if self._x is not None else 0,
        })

    # -- AQUAH agent interface ----------------------------------------------
    def agent_describe(self) -> Dict[str, Any]:
        return {
            "module": self.module_key,
            "title": self.module_title,
            "state": self._agent_status(),
            "actions": [
                {"name": "use_example_data", "args": {"kind": ["gravity", "magnetics"]},
                 "desc": "Load the bundled gravity or magnetic example (default: current field type)."},
                {"name": "load_data", "args": {"path": "str"},
                 "desc": "Load station data (x, y, value, optional z_m) for gravity or magnetics."},
                {"name": "set_field_type", "args": {"kind": ["gravity", "magnetics"]},
                 "desc": "Set the field type (gravity or magnetics)."},
                {"name": "set_params", "args": {"params": {"<key>": "value"}},
                  "desc": ("Set parameters. Inversion: solver (linear/simpeg), detrend (0..3), "
                           "lateral_cells, depth_cells, sensitivity_power (depth weighting), "
                           "max_iterations (simpeg solver only), station_elevation. "
                           "Data errors: relative_error, noise_floor, max_stations (0 = all stations). "
                           "Fit assistance (linear solver only): auto_beta, target_chi2, "
                           "chi2_tolerance, max_beta_trials. "
                           "Magnetics ambient field: field_strength, field_inclination, field_declination.")},
                {"name": "run_qc", "args": {},
                 "desc": "Calculate observed/regional/residual QC products and report their statistics."},
                {"name": "extract_profile", "args": {"point1": "[x, y]", "point2": "[x, y]"},
                 "desc": "Extract a profile through the current QC map between two map points."},
                {"name": "run_forward_bodies", "args": {"bodies": "list[object]"},
                 "desc": ("Agent-only analytic forward model: gravity sphere/prism or magnetic sphere "
                          "bodies. A gravity body takes density_contrast in kg/m^3 (or density in "
                          "g/cc); a magnetic one takes susceptibility (SI).")},
                {"name": "run_inversion", "args": {},
                 "desc": ("Run a SimPEG 3D inversion of the uploaded field (gravity → density, "
                          "magnetics → susceptibility). A regional trend of the chosen degree is "
                          "removed first. Result shows in the Inversion model tab.")},
                {"name": "get_status", "args": {},
                 "desc": "Report loaded data and the field type."},
            ],
        }

    def agent_apply(self, action: str, args: Dict[str, Any]) -> Dict[str, Any]:
        args = args or {}
        handlers = {
            "use_example_data": lambda: self._agent_use_example(args.get("kind")),
            "load_data": lambda: self._agent_load(args.get("path")),
            "set_field_type": lambda: self._agent_set_field_type(args.get("kind")),
            "set_params": lambda: self._agent_set_params(args.get("params", args)),
            "run_qc": lambda: self._agent_run_qc(),
            "extract_profile": lambda: self._agent_extract_profile(args.get("point1"), args.get("point2")),
            "run_forward_bodies": lambda: self._agent_forward_bodies(args.get("bodies")),
            "run_inversion": lambda: self._agent_run_inversion(),
            "get_status": lambda: self._agent_status(),
        }
        handler = handlers.get(action)
        if handler is None:
            return {"status": "failed", "error": f"Unknown action '{action}'.",
                    "valid_actions": list(handlers.keys())}
        return handler()

    def _agent_status(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "kind": self._kind.currentText(),
            "data_loaded": self._x is not None,
            "source": str(self._source_path or ""),
            "stations": int(self._x.size) if self._x is not None else 0,
            "has_station_elevation": self._z is not None,
            "backend": self._backend_status(),
        }

    def _agent_load(self, path: Any) -> Dict[str, Any]:
        if not path:
            return {"status": "failed", "error": "Provide 'path' to a station file."}
        p = Path(str(path))
        if not p.exists():
            return {"status": "failed", "error": f"File not found: {p}"}
        try:
            table = io_utils.load_xyz_table(str(p), min_cols=3)
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error": f"Could not load data: {exc}"}
        if not self._set_station_data(table, Path(p)):
            return {"status": "failed", "error": "Wait for the current inversion before replacing station data."}
        return {"status": "ok", "stations": int(self._x.size), "has_station_elevation": self._z is not None}

    def _agent_use_example(self, kind: Any) -> Dict[str, Any]:
        selected = self._kind.currentText() if kind in (None, "") else str(kind)
        if selected not in ("gravity", "magnetics"):
            return {"status": "failed", "error": "kind must be 'gravity' or 'magnetics'."}
        self._kind.setCurrentText(selected)
        return self._load_example()

    def _agent_set_field_type(self, kind: Any) -> Dict[str, Any]:
        if kind not in ("gravity", "magnetics"):
            return {"status": "failed", "error": "kind must be 'gravity' or 'magnetics'."}
        self._kind.setCurrentText(kind)
        return {"status": "ok", "kind": self._kind.currentText()}

    def _agent_run_inversion(self) -> Dict[str, Any]:
        if self._x is None or self._fields.get("Observed") is None:
            return {"status": "failed", "error": "Load station data first."}
        backend = self._backend_status()
        if not backend["available"]:
            self._refresh_backend_state()
            return {"status": "failed", "error": f"Gravity/magnetics backend unavailable: {backend['error']}",
                    "backend": backend}
        self._run_inversion()
        return {"status": "started", "message": "SimPEG 3D inversion started. Ask for status shortly.",
                "kind": self._kind.currentText(), "detrend": self._detrend.value()}

    def _agent_set_params(self, params: Any) -> Dict[str, Any]:
        if not isinstance(params, dict):
            return {"status": "failed", "error": "Provide 'params' as a JSON object."}
        handlers = {
            "detrend": lambda v: set_in_range(self._detrend, v, int),
            "lateral_cells": lambda v: set_in_range(self._inv_nxy, v, int),
            "depth_cells": lambda v: set_in_range(self._inv_nz, v, int),
            "max_iterations": lambda v: set_in_range(self._inv_iter, v, int),
            "station_elevation": lambda v: set_in_range(self._station_z, v),
            "relative_error": lambda v: set_in_range(self._rel_error, v),
            "noise_floor": lambda v: set_in_range(self._noise_floor, v),
            "max_stations": lambda v: set_in_range(self._max_stations, v, int),
            "field_strength": lambda v: set_in_range(self._B0, v),
            "field_inclination": lambda v: set_in_range(self._inc, v),
            "field_declination": lambda v: set_in_range(self._dec, v),
            "solver": lambda v: self._set_solver(str(v)),
            "sensitivity_power": lambda v: set_in_range(self._sens_power, v),
            "auto_beta": lambda v: self._auto_beta.setChecked(bool(v)),
            "target_chi2": lambda v: set_in_range(self._gm_target_chi2, v),
            "chi2_tolerance": lambda v: set_in_range(self._gm_chi2_tol, v),
            "max_beta_trials": lambda v: set_in_range(self._beta_trials, v, int),
        }
        applied: Dict[str, Any] = {}
        ignored: Dict[str, str] = {}
        for key, value in params.items():
            handler = handlers.get(key)
            if handler is None:
                ignored[key] = "unknown parameter"
                continue
            try:
                handler(value)
                applied[key] = value
            except Exception as exc:  # noqa: BLE001
                ignored[key] = str(exc)
        return {"status": "ok" if applied else "failed", "applied": applied, "ignored": ignored}

    def _agent_run_qc(self) -> Dict[str, Any]:
        if self._x is None or self._fields.get("Observed") is None:
            return {"status": "failed", "error": "Load station data first."}
        self._refresh_qc()
        if self._qc is None:
            return {"status": "failed", "error": "Could not calculate QC products."}
        return {"status": "ok", "detrend": self._qc["detrend"], "stats": self._qc["stats"]}

    def _agent_extract_profile(self, point1: Any, point2: Any) -> Dict[str, Any]:
        if self._x is None or self._fields.get("Observed") is None:
            return {"status": "failed", "error": "Load station data first."}
        try:
            p1 = np.asarray(point1, dtype=float).ravel()
            p2 = np.asarray(point2, dtype=float).ravel()
            if p1.size != 2 or p2.size != 2:
                raise ValueError("point1 and point2 must each be [x, y].")
            self._refresh_qc()
            if self._qc is None:
                raise ValueError("QC products are unavailable.")
            if self._qc.get("line"):
                raise ValueError(
                    "The stations lie on one line, so there is no map to cut a profile "
                    "through; the Data QC tab already shows the profile along the line.")
            profile = extract_profile(self._qc["grids"][self._qc_field.currentText()], p1, p2)
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error": str(exc)}
        finite = np.asarray(profile["value"], dtype=float)
        # A line only partly on the map has NaN samples beyond its edge.
        return {"status": "ok", "n_samples": int(finite.size),
                "n_on_map": int(np.count_nonzero(np.isfinite(finite))),
                "min": float(np.nanmin(finite)), "max": float(np.nanmax(finite))}

    def _agent_forward_bodies(self, bodies: Any) -> Dict[str, Any]:
        if self._x is None or self._y is None:
            return {"status": "failed", "error": "Load station data first."}
        if not isinstance(bodies, list) or not all(isinstance(body, dict) for body in bodies):
            return {"status": "failed", "error": "bodies must be a list of body objects."}
        field = None
        if self._kind.currentText() == "magnetics":
            field = {"strength": self._B0.value(), "inclination": self._inc.value(),
                     "declination": self._dec.value()}
        try:
            anomaly = forward_bodies(self._x, self._y, self._kind.currentText(), bodies, field=field)
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "error": str(exc)}
        return {"status": "ok", "kind": self._kind.currentText(), "bodies": len(bodies),
                "min": float(np.nanmin(anomaly)), "max": float(np.nanmax(anomaly))}

    def _show_format_help(self) -> None:
        doc_path = Path(__file__).with_name("gravmag_input_format.md")
        try:
            text = doc_path.read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            text = "Station file: three columns x, y, value (gravity mGal / magnetics nT)."
        dlg = QDialog(self); dlg.setWindowTitle("Gravity / Magnetics input format")
        dlg.resize(720, 600); lay = QVBoxLayout(dlg)
        browser = QTextBrowser(); browser.setOpenExternalLinks(True)
        try:
            browser.setMarkdown(text)
        except Exception:  # noqa: BLE001
            browser.setPlainText(text)
        lay.addWidget(browser)
        close = QPushButton("Close"); close.clicked.connect(dlg.accept); lay.addWidget(close)
        dlg.exec()


# Redirects names that 0.3.0 scripts imported from this page to where they live.
from PyHydroGeophysX._internal.deprecations import legacy_names as _legacy_names  # noqa: E402

__getattr__ = _legacy_names(__name__, {
    "gmp": "PyHydroGeophysX.workflows.gravmag",
    "TaskWorker": "PyHydroGeophysX.qt_apps.workers.TaskWorker",
})
