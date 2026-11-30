"""Map + section overview of an EM line inversion.

This is the panel a reader looks at first: where the soundings are, and what the
earth under the selected survey line looks like. It deliberately shows no
observed curves — those live in the Sounding tab — so the result reads as an
interpretation product rather than a QC plot.

The layout answers the two questions a reader has, in order: where the data were
collected, and what they imply about the ground. A plan map carries every
sounding with the current line picked out, and below it sits the position x depth
resistivity section for that line, with the per-sounding data misfit drawn over
it so a feature can be checked against the fit that produced it. A survey with several survey lines is
plotted one line at a time, because chaining the lines end to end puts an
artificial jump in the middle of the section.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from PyHydroGeophysX.inversion.em1d_lci import DOI_SENSITIVITY_THRESHOLD
from PyHydroGeophysX.qt_apps.widgets import colormaps as cmaps
from PyHydroGeophysX.qt_apps.widgets.color_range import ColorRange
from PyHydroGeophysX.qt_apps.widgets.flow_layout import FlowLayout, group
from PyHydroGeophysX.qt_apps.widgets import length_units
from PyHydroGeophysX.qt_apps.widgets.readout import toolbar_row
from PyHydroGeophysX.visualization.axis_units import set_length_axis, to_display_length
from PyHydroGeophysX.visualization.basemap import (
    TILE_SOURCES,
    basemap_image,
    fit_local_transform,
)

#: Colours shared with the acquisition-software convention: every sounding in
#: black, the line being sectioned in red, its zero-distance end in blue.
#: Smallest map extent along one axis, as a fraction of the other, so a survey
#: run along a single easting or northing still draws as a map.
_MAP_SPAN_FLOOR = 0.08
_ALL_COLOR = "#111111"
_LINE_COLOR = "#d62728"
_START_COLOR = "#007aff"


def doi_basis(threshold: float, by_rule: int, total: int) -> str:
    """What a quoted depth of investigation rests on, for its label.

    ``by_rule`` of the ``total`` soundings came with no sensitivity, so their
    depth is the diffusion-depth rule's rather than the threshold's.
    """
    if by_rule <= 0:
        return f"S ≥ {float(threshold):g}"
    if by_rule >= total:
        return "diffusion depth"
    return f"S ≥ {float(threshold):g}; diffusion depth at {by_rule} soundings"


def doi_rule_count(result: Dict[str, Any]) -> int:
    """Soundings of ``result`` with a reported depth but no sensitivity behind it."""
    doi = np.asarray(result.get("doi", []), dtype=float).ravel()
    sensitivity = np.asarray(result.get("sensitivity", []), dtype=float)
    if sensitivity.ndim != 2 or sensitivity.shape[0] != doi.size:
        return int(np.isfinite(doi).sum())
    return int((np.isfinite(doi) & ~np.isfinite(sensitivity).any(axis=1)).sum())


class EMOverviewView(QWidget):
    """Plan map plus resistivity section for one line-inversion result.

    ``colormaps`` is the studio state's shared colormap dict: the section's
    colour map is the one chosen for EM sections anywhere in the studio.
    """

    def __init__(self, parent=None, *, section_only=False, colormaps=None) -> None:
        super().__init__(parent)
        self._section_only = bool(section_only)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self._fig = Figure(figsize=(11.0, 7.4))
        self._canvas = FigureCanvasQTAgg(self._fig)
        # The map box is sized from the figure's own aspect, so a resized window
        # needs the layout worked out again or the map letterboxes inside a box
        # cut for a different shape. Coalesced, because a drag emits one event
        # per pixel and each redraw would otherwise be thrown away by the next.
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(120)
        self._resize_timer.timeout.connect(self._redraw)
        self._canvas.mpl_connect("resize_event", self._on_canvas_resized)
        #: Figure size the current layout was computed for, so a resize event
        #: that carries no change does not schedule the work again. Drawing can
        #: itself emit a resize event, and without this the two feed each other.
        self._laid_out_for: Optional[tuple] = None
        self._rendering = False
        # Imagery is fetched for the extent on screen, so a new extent needs new
        # tiles. Waited out rather than done per notch: a wheel turn is a burst
        # of events and every fetch but the last would be thrown away.
        self._tile_timer = QTimer(self)
        self._tile_timer.setSingleShot(True)
        self._tile_timer.setInterval(400)
        self._tile_timer.timeout.connect(self._refresh_tiles)
        for event_name, handler in (("scroll_event", self._on_scroll),
                                    ("button_press_event", self._on_press),
                                    ("motion_notify_event", self._on_motion),
                                    ("button_release_event", self._on_release)):
            self._canvas.mpl_connect(event_name, handler)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # Wraps in a narrow panel instead of widening the page (widgets.flow_layout).
        row = FlowLayout(spacing=6)
        row.setContentsMargins(6, 2, 6, 2)
        self._line = QComboBox()
        self._line.setToolTip(
            "Which survey line to section. Lines are sectioned one at a time "
            "because their along-line distances are not continuous with each "
            "other; 'All lines' chains them and marks the joins.")
        self._line.currentIndexChanged.connect(self._redraw)
        row.addWidget(self._line)
        self._basemap = QCheckBox("Basemap")
        self._basemap.setToolTip(
            "Draw map tiles under the soundings. Tiles are fetched once and cached "
            "on disk, so a line already looked at stays available offline. Needs "
            "the survey's longitude/latitude, which a TEMcompany project carries; "
            "the axes stay in projected metres, so distances are unaffected.")
        self._basemap.toggled.connect(self._on_basemap_toggled)
        self._basemap_source = QComboBox()
        self._basemap_source.addItems(list(TILE_SOURCES))
        self._basemap_source.setEnabled(False)
        self._basemap_source.currentIndexChanged.connect(self._on_basemap_toggled)
        row.addWidget(self._basemap)
        row.addWidget(self._basemap_source)
        self._map_share = QSlider(Qt.Horizontal)
        self._map_share.setRange(12, 55)
        self._map_share.setValue(30)
        self._map_share.setFixedWidth(88)
        self._map_share.setToolTip(
            "Width of the map column, against the section beside it. Scrolling "
            "over either panel zooms it about the cursor, dragging pans, and a "
            "double-click returns to the whole survey.")
        map_group = group("Map", self._map_share)
        row.addWidget(map_group)
        if self._section_only:
            for control in (self._basemap, self._basemap_source, map_group):
                control.hide()
        # Through the timer, and not straight to it: QTimer.start takes an
        # interval, so the slider's own value would become the delay.
        self._map_share.valueChanged.connect(lambda _v: self._resize_timer.start())
        # Same idea as the ERT view's coverage cut: how far down the data reach
        # is a judgement, so it is a dial on the picture rather than something
        # frozen into the result.
        self._below_doi = QComboBox()
        for label, key in (("fade", "fade"), ("hide", "hide"), ("show", "show")):
            self._below_doi.addItem(f"DOI: {label}", key)
        self._below_doi.setToolTip(
            "How the cells below the depth of investigation are drawn. Below that "
            "depth, changing the whole remaining column by one decade in "
            "resistivity moves the predicted response by less than the threshold "
            "beside this control, measured in the gates' own error bars.\n\n"
            "Fade draws them washed out, so the section stays continuous and the "
            "regularized part is still distinguishable. Hide leaves them blank. "
            "Show draws them at full strength, with the depth-of-investigation "
            "line marking where they begin.")
        self._below_doi.currentIndexChanged.connect(self._redraw)
        self._style = QComboBox()
        for label, key in (("Smooth", "smooth"), ("Layer cells", "cells")):
            self._style.addItem(label, key)
        self._style.setToolTip(
            "Smooth interpolates the recovered models between soundings and down "
            "each layer stack, so the section reads continuously rather than as a "
            "grid of blocks. It adds no resolution, and the exported model is "
            "unchanged.\n\n"
            "Layer cells draws one rectangle per layer per sounding, which is what "
            "the inversion solved for.")
        self._style.currentIndexChanged.connect(self._redraw)
        self._vertical = QComboBox()
        for label, key in (("Depth", "depth"), ("Elevation", "elevation")):
            self._vertical.addItem(label, key)
        self._vertical.setToolTip(
            "Depth measures from each sounding's own ground surface, so the "
            "section is flat-topped and layers line up by burial depth.\n\n"
            "Elevation hangs every sounding from its recorded ground level, so "
            "the top of the section is the topography and a flat-lying unit reads "
            "as flat. Available when the survey carries elevations. The inversion "
            "is unchanged either way, since each 1D model is solved under its own "
            "station.")
        self._vertical.currentIndexChanged.connect(self._redraw)
        self._doi_threshold = QDoubleSpinBox()
        self._doi_threshold.setRange(0.02, 50.0)
        self._doi_threshold.setDecimals(2)
        self._doi_threshold.setSingleStep(0.1)
        self._doi_threshold.setValue(float(DOI_SENSITIVITY_THRESHOLD))
        self._doi_threshold.setPrefix("S ≥ ")
        self._doi_threshold.setToolTip(
            "Cumulated sensitivity a depth must carry to count as investigated. S "
            "is the sum, over every layer at and below that depth, of how far the "
            "predicted response moves when the layer changes by one e-fold in "
            "resistivity, measured in error bars. The definition follows "
            "Christiansen and Auken (2012).\n\n"
            "Higher values put the depth of investigation shallower and shorten "
            "the section; lower values extend it deeper. The value carries no "
            "units, so one setting applies across systems.")
        self._doi_threshold.valueChanged.connect(self._redraw)
        # The section's colour map: the result's own (turbo) until one is chosen.
        self._colormap = cmaps.ColormapChooser(cmaps.EM_SECTION, "turbo", shared=colormaps)
        self._colormap.colormapChanged.connect(self._redraw)
        # The colour limits beside the colour map. Locked, they hold while the
        # reader steps through the lines and across surveys of the same
        # quantity, so two sections are compared on one scale.
        self._range = ColorRange(positive=True, what="the section's colours")
        self._range.changed.connect(self._redraw)
        self._quantity: Optional[tuple] = None   # what the range was set for
        row.addWidget(self._style)
        row.addWidget(self._vertical)
        row.addWidget(group(self._below_doi, self._doi_threshold))
        row.addWidget(self._colormap)
        row.addWidget(self._range)
        self._row = QWidget()
        self._row.setLayout(row)
        layout.addWidget(self._row)
        # Zoom, pan, Home and Save, as on every plot in the studio, with the
        # cursor position beside them (see widgets.readout).
        bar, self._toolbar = toolbar_row(self._canvas, self)
        layout.addWidget(bar)
        layout.addWidget(self._canvas, stretch=1)
        self._map_before = None     # the map's view when a toolbar drag began

        self._result: Optional[Dict[str, Any]] = None
        self._res: Optional[np.ndarray] = None      # (n_pos, n_layers) surface-ordered
        self._x: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._sensitivity: Optional[np.ndarray] = None
        self._doi_reported: Optional[np.ndarray] = None
        self._transform = None      # projected metres -> Web Mercator, or None
        self._tiles: Optional[Dict[str, Any]] = None
        self._map_ax = None
        self._map_limits = None     # map view the reader set, in axes metres
        self._drag = None           # (axes, x, y) held under the cursor
        # View > Length Units: the axes and the lengths quoted change; the
        # models, the map view and the imagery fetched for it do not.
        length_units.notifier().changed.connect(self._on_length_unit_changed)

    def _on_length_unit_changed(self, _unit: str) -> None:
        """Redraw the map and the section in the studio's new length unit."""
        self._redraw()

    # -- public --------------------------------------------------------------
    def show_result(self, result: Dict[str, Any], *, x=None, y=None,
                    lon=None, lat=None) -> None:
        """Display an :func:`PyHydroGeophysX.inversion.em1d_line.invert_line` result.

        ``x`` / ``y`` are the per-sounding map coordinates (easting/northing).
        Without them the map panel is dropped and the section uses the full
        figure, so a data file that carries no coordinates still gets a section.
        ``lon`` / ``lat`` for the same soundings enable the tile basemap; without
        them the basemap control is disabled and the map is drawn on its grid.
        """
        # A locked range carries over to another survey of the same quantity,
        # which is what it is for; one in other units starts on its own scale.
        quantity = (str(result.get("label", "")), bool(result.get("log_scale", True)))
        if quantity != self._quantity:
            self._quantity = quantity
            self._range.blockSignals(True)      # drawn once, below
            self._range.unlock()
            self._range.blockSignals(False)
        self._result = dict(result)
        model = np.asarray(result["model3d"], dtype=float)[:, 0, :]
        self._res = model[:, ::-1]                  # surface-ordered in depth
        n_pos = self._res.shape[0]
        sensitivity = np.asarray(result.get("sensitivity", []), dtype=float)
        self._sensitivity = (sensitivity if sensitivity.shape == self._res.shape
                             and np.isfinite(sensitivity).any() else None)
        # The depth the inversion reported per sounding: for one that came with
        # no sensitivity, the diffusion-depth rule's.
        reported = np.asarray(result.get("doi", []), dtype=float).ravel()
        self._doi_reported = reported if reported.size == n_pos else None
        self._below_doi.setEnabled(self._sensitivity is not None or (
            self._doi_reported is not None and bool(np.isfinite(self._doi_reported).any())))
        self._doi_threshold.setEnabled(self._sensitivity is not None)
        elevation = np.asarray(result.get("surface_elevation", []), dtype=float).ravel()
        has_relief = (elevation.size >= n_pos and np.isfinite(elevation[:n_pos]).all()
                      and float(np.ptp(elevation[:n_pos])) > 0.05)
        self._vertical.setEnabled(bool(has_relief))
        # Open on elevation whenever the survey has any: a section drawn from a
        # flat top over ground that is not flat puts every layer at the wrong
        # place relative to its neighbours, and the reader has no way to see that
        # from the picture. Depth stays one click away.
        self._vertical.blockSignals(True)
        self._vertical.setCurrentIndex(1 if has_relief else 0)
        self._vertical.blockSignals(False)
        if not has_relief:
            self._vertical.setToolTip(
                "No ground elevations for these soundings, or the survey is flat "
                "to within 5 cm, so depth and elevation would draw the same "
                "section. A TEM project records an elevation per station.")
        if self._sensitivity is not None and "doi_threshold" in result:
            self._doi_threshold.blockSignals(True)
            self._doi_threshold.setValue(float(result["doi_threshold"]))
            self._doi_threshold.blockSignals(False)
        self._x = self._coordinate(x, n_pos)
        self._y = self._coordinate(y, n_pos)
        self._tiles = None
        self._transform = None
        self._map_limits = None     # a new survey is somewhere else entirely
        has_geographic = False
        if self._x is not None and self._y is not None:
            longitude = self._coordinate(lon, n_pos)
            latitude = self._coordinate(lat, n_pos)
            has_geographic = longitude is not None and latitude is not None
            if has_geographic:  # noqa: SIM102 - the transform can still fail
                self._transform = fit_local_transform(
                    self._x, self._y, longitude, latitude)
        available = self._transform is not None
        self._basemap.setEnabled(available)
        if not available:
            self._basemap.blockSignals(True)
            self._basemap.setChecked(False)
            self._basemap.blockSignals(False)
            # Say which of the two it is. A project that carries coordinates
            # which disagree is a different problem from one that carries none,
            # and the first message sends the reader looking for the wrong thing.
            self._basemap.setToolTip(
                "This project's longitude/latitude and its projected coordinates "
                "do not place the soundings in the same spot, so imagery cannot "
                "be registered to the survey. The section is unaffected: it is "
                "drawn from the projected coordinates alone."
                if has_geographic else
                "No longitude/latitude for these soundings, so map tiles cannot "
                "be placed. A TEMcompany project folder carries them.")

        lines = np.asarray(result.get("line_numbers", []), dtype=int).ravel()
        if lines.size < n_pos:
            lines = np.zeros(n_pos, dtype=int)
        self._result["line_numbers"] = lines[:n_pos]
        unique = np.unique(self._result["line_numbers"])

        self._line.blockSignals(True)
        self._line.clear()
        for value in unique:
            self._line.addItem(f"Line {int(value)}", int(value))
        if unique.size > 1:
            self._line.addItem("All lines", -1)
        self._line.setCurrentIndex(0)
        self._line.blockSignals(False)
        self._line.setVisible(unique.size > 1)
        self._row.setVisible(self._section_only or unique.size > 1 or available)
        self._redraw()

    def _on_basemap_toggled(self, *_) -> None:
        """Fetching tiles blocks, so only do it when the map is actually wanted."""
        self._basemap_source.setEnabled(self._basemap.isChecked())
        self._tiles = None
        self._redraw()

    @property
    def colormap_chooser(self) -> "cmaps.ColormapChooser":
        return self._colormap

    def save_figure(self, path) -> Optional[str]:
        """Write the current figure to *path*; return the path, or None.

        It is the figure on screen, so it carries the colour map chosen for it.
        """
        if self._result is None:
            return None
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            self._fig.savefig(target, dpi=160)
            return str(target)
        except Exception:  # noqa: BLE001 - export is a convenience, not the result
            return None

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _coordinate(values, n_pos: int) -> Optional[np.ndarray]:
        if values is None:
            return None
        array = np.asarray(values, dtype=float).ravel()
        if array.size < n_pos or not np.isfinite(array[:n_pos]).all():
            return None
        return array[:n_pos]

    def _selection(self) -> np.ndarray:
        lines = self._result["line_numbers"]
        chosen = self._line.currentData()
        if chosen is None or int(chosen) < 0:
            return np.ones(lines.size, dtype=bool)
        return lines == int(chosen)

    def _surface(self, selected: np.ndarray) -> Optional[np.ndarray]:
        """Ground level of the selected soundings, or None to draw from a flat top.

        Returns None whenever the section is being measured in depth, or when the
        survey carries no elevations, so every renderer can treat "no surface" as
        the ordinary flat-topped case.
        """
        if str(self._vertical.currentData()) != "elevation":
            return None
        elevation = np.asarray(
            (self._result or {}).get("surface_elevation", []), dtype=float).ravel()
        if elevation.size < selected.size:
            return None
        here = elevation[:selected.size][selected]
        if not np.isfinite(here).all():
            return None
        return here

    @staticmethod
    def _cell_grid(edges: np.ndarray, depth_edges: np.ndarray,
                   surface: Optional[np.ndarray], distance: np.ndarray):
        """Coordinate arrays for one cell per layer per sounding.

        Always full 2D coordinates, so the caller passes the model the same way
        round either way. With a surface each column hangs from its own ground
        level, which is what drapes the section over the topography rather than
        drawing it flat and relabelling the axis; without one the column runs
        downward from zero and the axis is inverted instead.
        """
        base = (np.zeros(edges.size) if surface is None
                else np.interp(edges, distance, surface))
        sign = 1.0 if surface is None else -1.0
        x = np.repeat(edges[:, None], depth_edges.size, axis=1)
        y = base[:, None] + sign * depth_edges[None, :]
        return x, y

    @staticmethod
    def _cell_edges(distance: np.ndarray) -> np.ndarray:
        """Cell boundaries midway between soundings, half a step at each end."""
        if distance.size == 1:
            return np.array([distance[0] - 0.5, distance[0] + 0.5])
        step = float(np.median(np.diff(distance)))
        return np.concatenate([[distance[0] - step / 2.0],
                               0.5 * (distance[:-1] + distance[1:]),
                               [distance[-1] + step / 2.0]])

    # -- panning and zooming --------------------------------------------------
    def _on_canvas_resized(self, _event) -> None:
        """Re-lay the figure, but only for a size it has not been laid out for.

        The layout is computed from the figure's own aspect, so a genuine resize
        has to redo it. A redraw can emit this event itself, though, and acting
        on that would put the widget in a loop that never settles.
        """
        if self._result is None or self._rendering:
            return
        if self._figure_size() != self._laid_out_for:
            self._resize_timer.start()

    def _figure_size(self) -> tuple:
        """The figure's size, rounded so sub-pixel jitter is not a change."""
        width, height = self._fig.get_size_inches()
        return round(float(width), 3), round(float(height), 3)

    def _on_scroll(self, event) -> None:
        """Wheel over a panel zooms it about the cursor."""
        ax = event.inaxes
        if ax is None or event.xdata is None or event.ydata is None:
            return
        factor = 1.0 / 1.2 if event.button == "up" else 1.2
        # Both axes by the same factor. The map holds equal scales, so anything
        # else reshapes its box and letterboxes the imagery inside it.
        for (lo, hi), setter, anchor in (
                (ax.get_xlim(), ax.set_xlim, event.xdata),
                (ax.get_ylim(), ax.set_ylim, event.ydata)):
            setter(anchor + (lo - anchor) * factor,
                   anchor + (hi - anchor) * factor)
        self._view_moved(ax)

    def _on_press(self, event) -> None:
        if self._toolbar.mode:
            # The toolbar's pan or zoom has the mouse; a drag here as well would
            # move the axes twice. Note the map's view, to see if it moves.
            self._map_before = self._map_view()
            return
        if event.inaxes is None or event.button != 1:
            return
        if event.dblclick:
            self._drag = None
            if event.inaxes is self._map_ax:
                self._map_limits = None
                self._tiles = None
            self._redraw()
            return
        self._drag = (event.inaxes, event.xdata, event.ydata)

    def _on_motion(self, event) -> None:
        if self._drag is None or event.xdata is None or event.ydata is None:
            return
        ax, held_x, held_y = self._drag
        if event.inaxes is not ax:
            return
        # Shift the limits so the point grabbed stays under the cursor.
        ax.set_xlim(*(np.asarray(ax.get_xlim()) + (held_x - event.xdata)))
        ax.set_ylim(*(np.asarray(ax.get_ylim()) + (held_y - event.ydata)))
        self._canvas.draw_idle()

    def _on_release(self, event) -> None:
        if self._toolbar.mode:
            # The toolbar applies its pan or zoom after this handler has run.
            QTimer.singleShot(0, self._after_toolbar_move)
            return
        if self._drag is None:
            return
        ax, self._drag = self._drag[0], None
        self._view_moved(ax)

    def _map_view(self) -> Optional[tuple]:
        ax = self._map_ax
        return None if ax is None else (tuple(ax.get_xlim()), tuple(ax.get_ylim()))

    def _after_toolbar_move(self) -> None:
        """Keep a map view set with the toolbar, and fetch imagery for it."""
        before, self._map_before = self._map_before, None
        if before is not None and self._map_ax is not None and self._map_view() != before:
            self._view_moved(self._map_ax)

    def _view_moved(self, ax) -> None:
        """Keep a map view the reader set, and get imagery for it."""
        if ax is self._map_ax:
            self._map_limits = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))
            if self._basemap.isChecked():
                self._tile_timer.start()
        self._canvas.draw_idle()

    def _refresh_tiles(self) -> None:
        self._tiles = None
        self._redraw()

    # -- rendering -----------------------------------------------------------
    def _redraw(self, *_) -> None:
        if self._rendering:     # a draw can emit the events that land back here
            return
        self._rendering = True
        try:
            self._render()
        finally:
            self._rendering = False
            self._laid_out_for = self._figure_size()

    def _render(self) -> None:
        from matplotlib.colors import LogNorm, Normalize
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

        if self._result is None or self._res is None:
            return
        result = self._result
        selected = self._selection()
        if not selected.any():
            return
        res = self._masked_resistivity()[selected]
        lines = result["line_numbers"][selected]
        depth_edges = np.asarray(result["depth_edges"], dtype=float).ravel()
        depth_centre = 0.5 * (depth_edges[:-1] + depth_edges[1:])
        chi2 = np.asarray(result.get("chi2_list", []), dtype=float).ravel()
        chi2 = chi2[:selected.size][selected] if chi2.size >= selected.size else None
        positions = np.asarray(result["positions"], dtype=float).ravel()[:selected.size]
        distance = positions[selected] - float(positions[selected][0])
        edges = self._cell_edges(distance)
        has_map = not self._section_only and self._x is not None and self._y is not None

        log_scale = bool(result.get("log_scale", True))
        # The limits typed in while "Lock range" is ticked, or the survey's own.
        vmin, vmax = self._range.limits(*self._colour_range(log_scale))
        norm = LogNorm(vmin, vmax) if log_scale else Normalize(vmin, vmax)

        self._fig.clear()
        # Margins in inches, not fractions: the figure follows the canvas, and in
        # a narrow pane a fixed fraction left the axis label and the colour bar's
        # label outside the figure. These are the old fractions at 11 x 7.4 in.
        fig_w, fig_h = self._fig.get_size_inches()
        left, right = 0.83 / fig_w, 1.0 - 1.49 / fig_w
        top, bottom = 1.0 - 0.41 / fig_h, 0.85 / fig_h
        self._map_ax = None
        attribution = ""
        if has_map:
            # Explicit rectangles rather than a gridspec: the map keeps equal
            # axis scales, so only a box that matches the survey's own shape
            # draws it at full size, and a gridspec column cannot know that
            # shape. The map takes a column on the left, the section the rest.
            gap = 0.085                    # map ylabel and section labels share it
            column = 0.01 * self._map_share.value() * (right - left)
            # A survey longer than it is wide fills the column's height and stops;
            # a wide one runs out of height first and would leave the rest of the
            # column blank, so the column shrinks to what the map actually needs.
            map_h = min(top - bottom, self._map_height(column))
            map_w = min(column, self._map_width(map_h, right - left))
            self._map_ax = self._fig.add_axes([left, top - map_h, map_w, map_h])
            attribution = self._draw_map(self._map_ax, selected)
            section_left = left + map_w + gap
            ax = self._fig.add_axes([section_left, bottom,
                                     right - section_left, top - bottom])
        else:
            ax = self._fig.add_axes([left + 0.01, bottom + 0.03,
                                     right - left, top - bottom - 0.03])

        # The map chosen for EM sections, or the result's own when none has been.
        cmap = cmaps.to_matplotlib(
            self._colormap.set_target(cmaps.EM_SECTION, str(result.get("cmap", "turbo"))))
        doi = self._doi_depths()
        here = doi[:selected.size][selected] if doi is not None else None
        mode = self._below_doi_mode()
        fading = mode == "fade" and here is not None
        bottom = self._depth_limit(res if np.isfinite(res).any() else self._res[selected],
                                   depth_centre, depth_edges,
                                   margin=2.5 if fading else 1.3)
        # Ground level per sounding, or None to measure from a flat surface.
        surface = self._surface(selected)
        if str(self._style.currentData()) == "smooth":
            self._draw_smooth(ax, distance, depth_centre, self._res[selected],
                              here if mode != "show" else None,
                              norm, cmap, bottom, hide=(mode == "hide"),
                              groups=lines, surface=surface)
        else:
            grids = self._cell_grid(edges, depth_edges, surface, distance)
            if fading:
                ax.pcolormesh(*grids, self._res[selected], cmap=cmap,
                              norm=norm, shading="auto", alpha=0.22, zorder=1)
            ax.pcolormesh(*grids, res, cmap=cmap, norm=norm,
                          shading="auto", zorder=2)
        from matplotlib.cm import ScalarMappable
        mesh = ScalarMappable(norm=norm, cmap=cmap)
        ax.set_xlim(edges[0], edges[-1])
        if here is not None and mode != "hide":
            self._draw_doi_line(ax, distance, here, surface)
        if surface is None:
            # The data are already depths here, drawn downward.
            ax.set_ylim(bottom, 0.0)
            set_length_axis(ax, "y", "Depth")
        else:
            ax.plot(distance, surface, "-", color="#444444", lw=1.0, zorder=6)
            ax.set_ylim(float(np.nanmin(surface)) - bottom,
                        float(np.nanmax(surface)) + 0.06 * bottom)
            set_length_axis(ax, "y", "Elevation")
        set_length_axis(ax, "x", "Distance along line")
        ax.set_title(self._section_title(selected, lines, distance), fontsize=11)
        for boundary in np.flatnonzero(np.diff(lines)) + 1:
            ax.axvline(0.5 * (distance[boundary - 1] + distance[boundary]),
                       color="white", lw=1.4, ls="--", alpha=0.9)
        self._hatch_unconstrained(ax, selected, edges, surface)

        box = ax.get_position()
        cax = self._fig.add_axes([right + 0.33 / fig_w, box.y0, 0.2 / fig_w, box.height])
        bar = self._fig.colorbar(mesh, cax=cax, extend="both", ax=ax)
        bar.set_label(result.get("label", "resistivity (Ω·m)"))
        if log_scale:
            bar.ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 3.0)))
            bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            bar.ax.yaxis.set_minor_formatter(NullFormatter())
        self._draw_footer(selected, chi2, attribution, left, right)

        self._canvas.draw_idle()
        # New axes: Home and Back go to this drawing, not to the one replaced.
        self._toolbar.update()

    def _draw_footer(self, selected: np.ndarray, chi2, attribution: str,
                     left: float, right: float) -> None:
        """One small line under the panels: what the picture cannot say itself.

        A caption rather than a block beside the map. The map and the section
        get the whole figure, and the few numbers that are nowhere else in the
        drawing stay with it when it is saved.
        """
        edge = right + 0.66 / self._fig.get_size_inches()[0]   # 0.66 in past the section
        self._fig.text(edge, 0.015, " · ".join(self._facts(selected, chi2)),
                       fontsize=7.5, color="#666666", ha="right", va="bottom")
        if self._map_ax is not None:
            handles, labels = self._map_ax.get_legend_handles_labels()
            if handles:
                self._fig.legend(handles, labels, loc="lower left",
                                 bbox_to_anchor=(left, 0.004), ncol=len(handles),
                                 frameon=False, fontsize=7.5, handlelength=1.5,
                                 handletextpad=0.5, columnspacing=1.5,
                                 borderpad=0.0, borderaxespad=0.0)
        if attribution:
            # Across from the map rather than on it: the map box is only as wide
            # as the survey, and a tile provider's credit line is routinely
            # wider than that, so on the map it would run off the edge.
            self._fig.text(edge, 0.985, attribution, fontsize=6.5,
                           color="#999999", ha="right", va="top")

    def _draw_basemap(self, ax, x0: float, y0: float) -> str:
        """Put map tiles under the survey; return the attribution to display.

        The axes limits are settled first (a margin around the soundings) so the
        imagery is fetched for the extent that will actually be shown, and the
        limits are then pinned: ``imshow`` would otherwise widen them and leave
        the map floating in a larger frame on the next draw.
        """
        if not self._basemap.isChecked() or self._transform is None:
            return ""
        x, y = self._x - x0, self._y - y0
        if self._map_limits is not None:
            x_limits, y_limits = self._map_limits
        else:
            pad = 0.12 * max(float(np.ptp(x)), float(np.ptp(y)), 1.0)
            x_limits = (float(x.min()) - pad, float(x.max()) + pad)
            y_limits = (float(y.min()) - pad, float(y.max()) + pad)
        a, b = self._transform
        # The fit was made in absolute projected metres; the axes are offset.
        shifted = (a, b + a * complex(x0, y0))
        if self._tiles is None:
            self._tiles = basemap_image(
                x_limits, y_limits, transform=shifted,
                source=self._basemap_source.currentText())
        if not self._tiles:
            return ""
        ax.imshow(self._tiles["image"], extent=self._tiles["extent"],
                  origin="upper", interpolation="bilinear", zorder=0)
        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)
        return str(self._tiles.get("attribution", ""))

    def _hatch_unconstrained(self, ax, selected: np.ndarray, edges: np.ndarray,
                             surface: Optional[np.ndarray] = None) -> None:
        """Hatch the soundings that contributed no data of their own.

        Outlier rejection can take every gate of a station, and a station can
        arrive with too few gates to fit. Its column is still drawn, because the
        lateral constraint gives it a model, but that model came from its
        neighbours and not from a measurement under it. Colour alone would not
        say so.
        """
        from matplotlib.patches import Rectangle

        # Not ``or []``: a result carrying numpy arrays, as one read back from
        # the saved section does, makes that an ambiguous truth test.
        counts = np.asarray(self._result.get("data_count_list", []), dtype=float)
        if counts.size < selected.size:
            return
        empty = counts[:selected.size][selected] <= 0
        if not empty.any():
            return
        low, high = sorted(ax.get_ylim())
        for index in np.flatnonzero(empty):
            # In elevation the hatch stops at that column's own ground level,
            # so it does not run up into the air above a low-lying station.
            ceiling = high if surface is None else float(surface[index])
            ax.add_patch(Rectangle(
                (edges[index], low), edges[index + 1] - edges[index],
                max(ceiling - low, 0.0),
                facecolor="none", edgecolor="white", hatch="///",
                lw=0.0, alpha=0.55, zorder=4))

    def _below_doi_mode(self) -> str:
        return str(self._below_doi.currentData() or "fade")

    def _masked_resistivity(self) -> np.ndarray:
        """The model with the poorly constrained cells taken out.

        The inversion hands back the whole model plus the cumulated sensitivity
        behind it, so the cut is applied here and can be moved without solving
        again. A sounding that came with no sensitivity is cut below the depth
        the inversion reported for it instead.
        """
        doi = self._doi_depths()
        if doi is None or self._below_doi_mode() == "show":
            return self._res
        masked = self._res.copy()
        if self._sensitivity is not None:
            masked[self._sensitivity < float(self._doi_threshold.value())] = np.nan
        edges = np.asarray(self._result["depth_edges"], dtype=float).ravel()
        centre = 0.5 * (edges[:-1] + edges[1:])
        if centre.size == masked.shape[1]:
            for index in np.flatnonzero(self._rule_rows()):
                masked[index, centre > doi[index]] = np.nan
        return masked

    def _rule_rows(self) -> np.ndarray:
        """Soundings with no sensitivity, whose depth is the diffusion-depth rule's."""
        if self._sensitivity is None:
            return np.ones(self._res.shape[0], dtype=bool)
        return ~np.isfinite(self._sensitivity).any(axis=1)

    def _doi_depths(self) -> Optional[np.ndarray]:
        """Per-sounding depth of investigation at the threshold now selected.

        Read from the cumulated sensitivity where the sounding has one; a
        sounding without it keeps the depth the inversion reported, and 0 means
        no depth at all.
        """
        if self._result is None or (self._sensitivity is None and self._doi_reported is None):
            return None
        edges = np.asarray(self._result["depth_edges"], dtype=float).ravel()
        threshold = float(self._doi_threshold.value())
        rule = self._rule_rows()
        depths = np.zeros(self._res.shape[0], dtype=float)
        for index in range(depths.size):
            if rule[index]:
                reported = (self._doi_reported[index] if self._doi_reported is not None
                            else np.nan)
                depths[index] = float(reported) if np.isfinite(reported) else 0.0
                continue
            resolved = np.flatnonzero(self._sensitivity[index] >= threshold)
            depths[index] = (float(edges[min(resolved[-1] + 1, edges.size - 1)])
                             if resolved.size else 0.0)
        return depths

    def _colour_range(self, log_scale: bool) -> "tuple[float, float]":
        """One colour scale for the whole survey, robust to railed cells.

        Every line is drawn on the same scale, so a section that looks
        conductive really is more conductive than its neighbour rather than
        merely autoscaled differently. Percentiles keep a handful of cells stuck
        at the resistivity bound from flattening everything else, and the span is
        capped at four decades for the same reason.

        Taken from the cells that are actually drawn: an unconstrained deep cell
        railed at the resistivity bound would otherwise set the top of a scale
        nothing on the picture reaches.
        """
        shown = self._masked_resistivity()
        finite_mask = np.isfinite(shown)
        if log_scale:
            finite_mask &= shown > 0
        finite = shown[finite_mask]
        if not finite.size:
            return (1.0, 100.0)
        vmin = float(np.percentile(finite, 5))
        vmax = float(np.percentile(finite, 95))
        if log_scale:
            vmin = max(vmin, 1e-3)
            vmax = min(max(vmax, vmin * 1.5), vmin * 1e4)
        else:
            vmax = max(vmax, vmin + 1.0)
        return (vmin, vmax)

    #: Opacity of the part of the model the data do not resolve.
    _FADE_ALPHA = 0.30

    @staticmethod
    def _draw_smooth(ax, distance: np.ndarray, depth_centre: np.ndarray,
                     res: np.ndarray, doi: Optional[np.ndarray],
                     norm, cmap, bottom: float, *, hide: bool = False,
                     groups: Optional[np.ndarray] = None,
                     surface: Optional[np.ndarray] = None) -> None:
        """Draw the section as a continuous image rather than a wall of blocks.

        Resistivity is interpolated in log10, which is the quantity the inversion
        solves for and the scale the colours use, first down each sounding's
        layer stack and then across the line. Adding no resolution, only removing
        the staircase that the fixed layer grid and the station spacing put on
        the picture.

        Building the image as RGBA rather than drawing two meshes lets the part
        below the depth of investigation fade out smoothly with everything else,
        instead of showing a hard edge where one mesh stops and the other starts.
        """
        if distance.size < 1 or not np.isfinite(res).any():
            return
        width, height = 700, 420
        # Out to the cell boundaries, not just to the end stations: the axes are
        # set to the same edges, so stopping at the stations leaves a white band
        # half a station wide at each end that the cells drawing does not have.
        half = 0.5 * (float(np.median(np.diff(distance))) if distance.size > 1 else 1.0)
        xs = np.linspace(float(distance[0]) - half, float(distance[-1]) + half, width)
        zs = np.linspace(float(depth_centre[0]), float(bottom), height)

        # Down each sounding first: only its own finite layers take part, so a
        # blanked cell does not drag its neighbours towards it.
        columns = np.full((res.shape[0], height), np.nan, dtype=float)
        for index, row in enumerate(res):
            finite = np.isfinite(row) & (row > 0)
            if finite.sum() >= 2:
                columns[index] = np.interp(zs, depth_centre[finite],
                                           np.log10(row[finite]))
            elif finite.sum() == 1:
                columns[index] = np.log10(row[finite][0])
        usable = np.flatnonzero(np.isfinite(columns).any(axis=1))
        if usable.size < 1:
            return
        # Then across the line, one survey line at a time. Interpolating over a
        # join would draw a smooth transition between two places that are not
        # next to each other, which is the one thing a continuous fill must not
        # invent. The gap between lines stays empty.
        if groups is None or np.size(groups) != distance.size:
            groups = np.zeros(distance.size, dtype=int)
        groups = np.asarray(groups).ravel()
        grid = np.full((height, width), np.nan, dtype=float)
        for value in np.unique(groups[usable]):
            members = usable[groups[usable] == value]
            if not members.size:
                continue
            positions = distance[members]
            pad = (0.5 * float(np.median(np.diff(positions)))
                   if positions.size > 1 else 0.5)
            span = ((xs >= positions[0] - pad) & (xs <= positions[-1] + pad))
            if not span.any():
                continue
            for level in range(height):
                values = columns[members, level]
                good = np.isfinite(values)
                if good.sum() >= 2:
                    grid[level, span] = np.interp(
                        xs[span], positions[good], values[good])
                elif good.sum() == 1:
                    grid[level, span] = float(values[good][0])

        # Nearest sounding rather than a ramp between two, so the edge of the
        # faded band sits exactly under the stepped depth-of-investigation line
        # instead of cutting diagonally across it.
        nearest = np.abs(xs[:, None] - distance[None, :]).argmin(axis=1)
        depth_of = zs[:, None] * np.ones(width)[None, :]
        vertical = (zs[-1], zs[0])
        if surface is not None:
            # Resample from depth to elevation: every output pixel asks its own
            # column how deep it is under that column's ground, so the section
            # follows the topography instead of being drawn flat and relabelled.
            ground = np.interp(xs, distance, surface)
            top = float(np.nanmax(surface))
            base = float(np.nanmin(surface)) - float(bottom)
            zs_out = np.linspace(top, base, height)
            depth_of = ground[None, :] - zs_out[:, None]
            vertical = (base, top)
            rows = np.clip(np.rint((depth_of - zs[0]) / (zs[1] - zs[0])).astype(int),
                           0, height - 1)
            grid = np.take_along_axis(grid, rows, axis=0)
            grid[depth_of < zs[0]] = np.nan     # above the ground surface
        rgba = cmaps.matplotlib_colormap(cmap)(norm(np.power(10.0, grid)))
        rgba[..., 3] = np.where(np.isfinite(grid), 1.0, 0.0)
        if doi is not None and np.isfinite(doi).any():
            reach = np.nan_to_num(doi)[nearest]
            below = depth_of > reach[None, :]
            rgba[..., 3] *= np.where(
                below, 0.0 if hide else EMOverviewView._FADE_ALPHA, 1.0)
        ax.imshow(rgba, extent=(xs[0], xs[-1], vertical[0], vertical[1]),
                  origin="upper", aspect="auto", interpolation="bilinear", zorder=1)

    @staticmethod
    def _draw_doi_line(ax, distance: np.ndarray, doi: np.ndarray,
                       surface: Optional[np.ndarray] = None) -> None:
        """Where the data stop constraining the model, as a step per sounding.

        Drawn as a step rather than a smooth curve because the depth of
        investigation belongs to a sounding, not to the distance between two.
        """
        from matplotlib import patheffects

        if not np.isfinite(doi).any():
            return
        values = doi if surface is None else surface - doi
        ax.step(distance, values, where="mid", color="black", lw=1.2, zorder=5,
                path_effects=[patheffects.withStroke(linewidth=2.8,
                                                     foreground="white", alpha=0.85)])

    @staticmethod
    def _depth_limit(res: np.ndarray, depth_centre: np.ndarray,
                     depth_edges: np.ndarray, *, margin: float = 1.3) -> float:
        """Crop the depth axis to a little past where the soundings resolve.

        The layer grid runs far deeper than a ground TDEM system sees, so drawing
        all of it would leave most of the panel empty. The margin is larger when
        the unresolved part is being faded rather than blanked, to leave that
        band something to occupy, and there is a floor so a line that resolves
        almost nothing still gets a readable axis instead of collapsing to a
        centimetre scale.
        """
        reach = [float(depth_centre[np.isfinite(row)].max())
                 for row in res if np.isfinite(row).any()]
        if not reach:
            return float(depth_edges[-1])
        limit = float(np.percentile(reach, 90)) * float(margin)
        return float(min(float(depth_edges[-1]), max(limit, 10.0)))

    def _section_title(self, selected: np.ndarray, lines: np.ndarray,
                       distance: np.ndarray) -> str:
        chosen = self._line.currentData()
        which = ("all lines" if chosen is None or int(chosen) < 0
                 else f"Line {int(chosen)}")
        return (f"Resistivity section — {which}   "
                f"({to_display_length(float(distance[-1])):.0f} {length_units.current()})")

    def _map_spans(self) -> tuple:
        """Extent the map will cover in metres, east-west and north-south."""
        if self._map_limits is not None:
            # Zoom and pan move the view by the same factor on both axes, so a
            # view the reader set keeps the box shape the survey started with.
            (x_lo, x_hi), (y_lo, y_hi) = self._map_limits
            return x_hi - x_lo, y_hi - y_lo
        dx, dy = float(np.ptp(self._x)), float(np.ptp(self._y))
        # A survey run along a single easting leaves that axis no span at all,
        # and equal scales would then collapse the map to a stroke.
        floor = _MAP_SPAN_FLOOR * max(dx, dy, 1.0)
        dx, dy = max(dx, floor), max(dy, floor)
        if self._basemap.isChecked() and self._transform is not None:
            pad = 0.24 * max(dx, dy)    # _draw_basemap adds 0.12 on each side
            dx, dy = dx + pad, dy + pad
        return dx, dy

    def _map_width(self, height: float, available: float) -> float:
        """Figure-fraction width the survey map needs to fill ``height``.

        Equal axis scales mean the drawn map is as tall as its box and only as
        wide as the survey is wide. A box wider than that only pads it with
        blank paper; a narrower one costs height, which is why a survey wider
        than it is tall is allowed most of the row.
        """
        dx, dy = self._map_spans()
        fig_w, fig_h = self._fig.get_size_inches()
        want = 1.08 * height * (fig_h / fig_w) * dx / dy
        return float(np.clip(want, 0.05 * available, 0.72 * available))

    def _map_height(self, width: float) -> float:
        """Figure-fraction height the map fills at ``width``, at equal scales."""
        dx, dy = self._map_spans()
        fig_w, fig_h = self._fig.get_size_inches()
        return float(1.06 * width * (fig_w / fig_h) * dy / dx)

    def _draw_map(self, ax, selected: np.ndarray) -> str:
        """Draw the plan view; return the imagery credit for the caller to place."""
        x, y = self._x, self._y
        x0, y0 = float(np.nanmin(x)), float(np.nanmin(y))
        # Equal scales, and whatever slack is left in the box falls below the
        # map rather than being split, so the map stays under its own title.
        ax.set_aspect("equal", "box")
        ax.set_anchor("N")
        # Imagery first: it sets the extent the markers are then drawn into, and
        # it decides how the markers have to be styled to stay readable.
        attribution = self._draw_basemap(ax, x0, y0)
        # The sectioned line is a wide translucent band under the markers, so
        # every sounding stays visible even when the whole survey is sectioned.
        ax.plot(x[selected] - x0, y[selected] - y0, "-",
                color=_LINE_COLOR, lw=6.0, alpha=0.55 if attribution else 0.40,
                solid_capstyle="round", zorder=2, label="Sectioned")
        # A survey of a few dozen stations reads best as outlined dots; several
        # hundred of them at the same size merge into a white ribbon that hides
        # the ground underneath, so the marker shrinks as the line fills up.
        dense = max(1.0, x.size / 120.0)
        ax.plot(x - x0, y - y0, "o", color=_ALL_COLOR,
                ms=float(np.clip(3.4 / np.sqrt(dense), 1.2, 3.4)),
                mec="white" if attribution else "none",
                mew=float(np.clip(0.7 / dense, 0.0, 0.7)) if attribution else 0.0,
                label="Soundings", zorder=3, ls="none")
        unit = length_units.current()
        ax.plot(x[selected][0] - x0, y[selected][0] - y0, "s", color=_START_COLOR,
                ms=9, mec="white", mew=0.8, label=f"Start (0 {unit})", zorder=4)
        from matplotlib.ticker import MaxNLocator

        floor = _MAP_SPAN_FLOOR * max(float(np.ptp(x)), float(np.ptp(y)), 1.0)
        for index, (which, axis, setter, values) in enumerate(
                (("x", ax.xaxis, ax.set_xlim, x - x0), ("y", ax.yaxis, ax.set_ylim, y - y0))):
            span = float(np.ptp(values))
            if self._map_limits is not None:
                setter(*self._map_limits[index])
            elif not attribution:
                # Imagery pins its own limits, and those are padded already.
                # Bare axes autoscale instead, which leaves a survey run along
                # one easting with nothing to scale and collapses the map.
                middle = 0.5 * (float(values.min()) + float(values.max()))
                want = max(span, floor)
                setter(middle - 0.55 * want, middle + 0.55 * want)
            # Equal scales make the box for that axis a sliver, with no room for
            # ticks, and a single coordinate is what the axis label already says.
            # In feet the ticks come from the unit's own locator, which places
            # round numbers of feet; the offset label below is set by hand.
            if span < floor:
                axis.set_ticks([])
            elif unit == "m":
                axis.set_major_locator(MaxNLocator(nbins=4))
            else:
                set_length_axis(ax, which, labelled=False)
        # A survey much wider than it is tall leaves a box too short to hold a
        # rotated axis label, which would then run off the top of the figure.
        # The origin it carries still has to be readable, so it moves alongside
        # the easting instead of being dropped.
        upright = ax.get_position().height < 0.14
        east, north = to_display_length(x0), to_display_length(y0)
        ax.set_xlabel(f"Easting − {east:,.0f} {unit}"
                      + (f",   Northing − {north:,.0f} {unit}" if upright else ""),
                      fontsize=9)
        ax.set_ylabel("" if upright else f"Northing − {north:,.0f} {unit}", fontsize=9)
        ax.set_title("Survey map", fontsize=11)
        ax.tick_params(labelsize=8)
        # Grid lines help on a plain background and only clutter imagery.
        ax.grid(False) if attribution else ax.grid(True, alpha=0.3)
        return attribution

    def _facts(self, selected: np.ndarray, chi2) -> list:
        """The few numbers that are nowhere else in the picture.

        Anything the figure already states is left out. The colour range is on
        the colourbar, the depth range on the axis, and how the misfit varies
        along the survey is on the Inversion quality page, where it can be read
        against the convergence history.
        """
        result = self._result
        report = str((result.get("lci_report") or {}).get("mode", ""))
        rows = [" · ".join(part for part in (
            str(result.get("method", "EM")),
            "LM+HM" if result.get("joint_moments") else "",
            {"simultaneous": "LCI", "sequential": "LCI (sequential)"}.get(
                report, "independent 1D"),
        ) if part)]
        rows.append(f"{int(selected.sum())} soundings · "
                    f"{int(result.get('n_layers', self._res.shape[1]))} layers")
        if chi2 is not None and np.isfinite(chi2).any():
            rows.append(f"median χ² {np.nanmedian(chi2):.1f}")
        outliers = dict(result.get("outliers") or {})
        if outliers.get("enabled"):
            rows.append(f"gates {outliers.get('kept')} of {outliers.get('n_start')}")
        doi = self._doi_depths()
        if doi is not None and self._below_doi_mode() != "show":
            # Quote the depth over the soundings that have one. Averaging in the
            # stations that were left with no data would report a shallow survey
            # when what actually happened is that some columns hold nothing.
            here = doi[:selected.size][selected]
            resolved = here[here > 0]
            if resolved.size:
                by_rule = int((self._rule_rows()[:selected.size][selected] & (here > 0)).sum())
                rows.append(f"DOI {to_display_length(float(np.median(resolved))):.0f} "
                            f"{length_units.current()} "
                            f"({doi_basis(self._doi_threshold.value(), by_rule, resolved.size)})")
            blank = int((here <= 0).sum())
            if blank:
                rows.append(f"⚠ {blank} column(s) unresolved at S ≥ "
                            f"{self._doi_threshold.value():g}")
        counts = np.asarray(result.get("data_count_list", []), dtype=float)
        if counts.size >= selected.size:
            empty = int((counts[:selected.size][selected] <= 0).sum())
            if empty:
                rows.append(f"⚠ {empty} sounding(s) with no data (hatched)")
        return rows
