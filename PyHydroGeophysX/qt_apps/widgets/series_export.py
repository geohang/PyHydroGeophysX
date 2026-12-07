"""Save every step of a time-lapse series as PNG images, drawn as the page shows them.

Stepping through a series and saving each picture from the plot toolbar is how
one gets figures for a report or an animation, and for a monitoring series of
hundreds of surveys that is an afternoon of clicking. This writes them all at
once: each survey's resistivity section and its percentage change from the
baseline, drawn by the same section view the page uses, with the page's display
settings - mesh lines, smoothing, coverage cut, clean cut, colour maps, zoom and
colour range - so each image is the picture one would have saved by hand.

Each kind of image goes into a folder of its own, numbered in survey order, at
one pixel size and on one colour scale, so the images can go into slides or be
strung into an animation as they are.

The images are drawn one per turn of the event loop on the GUI thread, which is
the only thread matplotlib and pyGIMLi draw on safely, by a second section view
that is never shown: the page stays usable meanwhile and its own section is not
touched. The page's status bar counts the images, and the button that started
the job stops it.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QPushButton, QWidget

__all__ = [
    "IMAGE_KINDS",
    "SeriesSnapshot",
    "StepImageExport",
    "SaveStepImagesButton",
    "image_name",
    "save_step_images",
    "step_images_status",
]

#: (display mode, sub-folder, what the log calls it), in the order written.
IMAGE_KINDS: Tuple[Tuple[str, str, str], ...] = (
    ("model", "resistivity", "resistivity"),
    ("change", "percent_change", "% change"),
)
DEFAULT_DPI = 200
#: Narrower than this the section's labels crowd; a narrow panel is scaled up.
_MIN_WIDTH_IN = 8.0


def image_name(index: int, n_steps: int, label: str) -> str:
    """File name of step ``index``: its number, then its survey label if it has one.

    The number is zero-padded so the files sort in survey order everywhere;
    the label is made safe for any file system. A label that only repeats the
    number ("Time step 3") is left out.

    >>> image_name(0, 420, "2026-01-12 05:50:38")
    'step_001_2026-01-12_05-50-38.png'
    >>> image_name(11, 12, "Time step 12")
    'step_012.png'
    """
    width = max(3, len(str(int(n_steps))))
    stem = f"step_{int(index) + 1:0{width}d}"
    text = re.sub(r"[:/\\]", "-", str(label or "")).strip()
    text = re.sub(r"[^\w.\-]+", "_", text, flags=re.ASCII).strip("._-")[:60]
    if text and not re.fullmatch(r"(?i)time_step_\d+", text):
        stem += "_" + text
    return stem + ".png"


@dataclass
class SeriesSnapshot:
    """The series as it was when Save was pressed.

    Taken once, so a temperature correction applied or a new run started while
    the images are written cannot reach half of them. ``models`` and
    ``coverage`` are ``(cells, steps)``; ``titles`` head each step as the page
    heads it, and ``suffix`` (a temperature correction) follows every title.
    """

    mesh: Any
    models: np.ndarray
    titles: List[str]
    coverage: Optional[np.ndarray] = None
    suffix: str = ""
    kind: str = "ert"
    labels: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        from PyHydroGeophysX.qt_apps.widgets.series_view import series_coverage

        values = np.asarray(self.models, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        self.models = values
        self.coverage = series_coverage(self.coverage, values.shape)
        n_steps = values.shape[1]
        titles = [str(t) for t in (self.titles or [])][:n_steps]
        while len(titles) < n_steps:
            titles.append(f"Time step {len(titles) + 1}")
        self.titles = titles
        if not self.labels:
            self.labels = list(titles)

    @property
    def n_steps(self) -> int:
        return int(self.models.shape[1])

    def frame(self, index: int, mode: str) -> Tuple[np.ndarray, str, Optional[np.ndarray], str]:
        """``(values, kind, coverage, title)`` of step ``index`` in display ``mode``."""
        from PyHydroGeophysX.qt_apps.widgets.series_view import percent_change, step_title

        if mode == "change":
            values, kind = percent_change(self.models, index), "change"
        else:
            values, kind = self.models[:, index], self.kind
        coverage = None
        if self.coverage is not None:
            coverage = self.coverage[:, min(int(index), self.coverage.shape[1] - 1)]
        return values, kind, coverage, step_title(self.titles, index, mode) + self.suffix


def _image_size(size: Optional[Sequence[float]]) -> Tuple[float, float]:
    """The figure size the images are drawn at: the panel's, scaled up if narrow."""
    try:
        width, height = (float(v) for v in size)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        width, height = 10.0, 4.5
    if not (width > 0.0 and height > 0.0):
        width, height = 10.0, 4.5
    if width < _MIN_WIDTH_IN:
        width, height = _MIN_WIDTH_IN, height * _MIN_WIDTH_IN / width
    return width, height


class StepImageExport(QObject):
    """Write every step's images, one per turn of the event loop.

    It has the parts of a worker thread a page's :meth:`register_worker` and
    :meth:`stop_workers` use - ``progressed(int, int, str)``, ``finished``,
    ``isRunning``, ``cancel`` - so the status bar counts the images and closing
    the window stops them, as for any other job of the page.
    """

    progressed = Signal(int, int, str)
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, snapshot: SeriesSnapshot, folder: Any, *,
                 settings: Optional[Dict[str, Any]] = None,
                 limits: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
                 modes: Sequence[str] = ("model", "change"),
                 dpi: int = DEFAULT_DPI,
                 colormaps: Any = None,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._snapshot = snapshot
        self._folder = Path(folder)
        self._settings = dict(settings or {})
        self._limits = dict(limits or {})
        self._dpi = int(dpi)
        self._colormaps = colormaps
        self._kinds = [kind for kind in IMAGE_KINDS if kind[0] in tuple(modes)]
        self._jobs = [(kind, index) for kind in self._kinds
                      for index in range(snapshot.n_steps)]
        self._done = 0
        self._pending = -1      # the image drawn and waiting to be written
        self._written: Dict[str, int] = {kind[0]: 0 for kind in self._kinds}
        self._view = None
        self._drawn_mode: Optional[str] = None
        self._bbox = None
        self._running = False
        self._cancelled = False
        self._started = 0.0
        self.summary: Dict[str, Any] = {}
        # Owned by this object, so a turn still queued when it goes never fires.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._step)

    # -- what the page and its status bar ask --------------------------------

    @property
    def total(self) -> int:
        return len(self._jobs)

    @property
    def done(self) -> int:
        return self._done

    @property
    def folder(self) -> Path:
        return self._folder

    def isRunning(self) -> bool:  # noqa: N802 - the worker threads' name
        return self._running

    def cancel(self) -> None:
        """Stop after the image being written; what is written stays."""
        self._cancelled = True

    def quit(self) -> None:
        self.cancel()

    def wait(self, _msecs: int = 0) -> bool:
        # Nothing to join: the job runs on the GUI thread and stops at its next turn.
        return True

    # -- the job --------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._started = time.monotonic()
        try:
            for _mode, folder, _name in self._kinds:
                (self._folder / folder).mkdir(parents=True, exist_ok=True)
            self._view = self._make_view()
        except Exception as exc:  # noqa: BLE001 - reported, never raised into the page
            self._end(error=str(exc))
            return
        self._running = True
        self.progressed.emit(0, self.total, f"Saving time-step images 0/{self.total}")
        self._timer.start()

    def _make_view(self):
        """A section view like the page's, never shown, to draw the images on."""
        from PyHydroGeophysX.qt_apps.widgets.mesh_view import MeshResultView

        view = MeshResultView(colormaps=self._colormaps)
        view.setAttribute(Qt.WA_DontShowOnScreen, True)
        view.apply_display_settings(self._settings)
        width, height = _image_size(self._settings.get("size"))
        view.figure.set_size_inches(width, height, forward=False)
        return view

    def _step(self) -> None:
        """One turn: draw the next image, or write the one drawn.

        Two turns per image, so the window is held for the longer of the two
        (writing, about 0.15 s for a 2000-cell section with its mesh lines)
        rather than for both.
        """
        if self._cancelled or self._done >= self.total:
            self._end()
            return
        (mode, folder, _name), index = self._jobs[self._done]
        drawn = self._pending == self._done
        try:
            if not drawn:
                self._draw(mode, index)
                self._pending = self._done
                self._timer.start()
                return
            self._write(folder, index)
        except Exception as exc:  # noqa: BLE001 - stop and say where
            label = self._snapshot.labels[index] if index < len(self._snapshot.labels) else ""
            self._end(error=f"step {index + 1}{f' ({label})' if label else ''}: {exc}")
            return
        self._done += 1
        self._written[mode] += 1
        self.progressed.emit(self._done, self.total,
                             f"Saving time-step images {self._done}/{self.total}")
        self._timer.start()

    def _draw(self, mode: str, index: int) -> None:
        snapshot, view = self._snapshot, self._view
        values, kind, coverage, title = snapshot.frame(index, mode)
        first = mode != self._drawn_mode
        if first:
            # One scale for every image of this kind: the page's for the kind
            # on screen, the series' own for the other (see save_step_images).
            limits = self._limits.get(mode)
            if limits is not None:
                view.set_color_range(*limits, lock=True)
            else:
                view.apply_display_settings({"lock": False})
        view.show_field(snapshot.mesh, values, kind=kind, coverage=coverage, title=title)
        view.flush_redraw()
        figure = view.figure
        if first:
            # The crop of the first image, kept for the rest: a tight crop per
            # image would change the pixel size by a few pixels with the title.
            figure.draw_without_rendering()
            self._bbox = figure.get_tightbbox().padded(0.1)
            self._drawn_mode = mode

    def _write(self, folder: str, index: int) -> None:
        snapshot = self._snapshot
        path = self._folder / folder / image_name(index, snapshot.n_steps,
                                                  snapshot.labels[index])
        self._view.figure.savefig(path, dpi=self._dpi, bbox_inches=self._bbox,
                                  facecolor="white")

    def _end(self, error: str = "") -> None:
        self._running = False
        self._timer.stop()
        view, self._view = self._view, None
        if view is not None:
            view.deleteLater()
        self.summary = {
            "folder": str(self._folder),
            "folders": {mode: str(self._folder / folder) for mode, folder, _ in self._kinds},
            "written": dict(self._written),
            "images": self._done,
            "total": self.total,
            "steps": self._snapshot.n_steps,
            "stopped": bool(self._cancelled and self._done < self.total),
            "seconds": round(time.monotonic() - self._started, 1),
            "error": error,
        }
        if error:
            self.failed.emit(error)
        else:
            self.succeeded.emit(self.summary)
        self.finished.emit()


class SaveStepImagesButton(QPushButton):
    """Starts the export; while it runs, counts the images and stops it."""

    IDLE_TEXT = "Save all steps as PNG…"
    IDLE_TIP = (
        "Save every time step as a PNG image: the resistivity section and its % "
        "change from the baseline, each drawn as the section here is drawn (colour "
        "scale, colour map, mesh lines, coverage cut, zoom), one image per step in a "
        "folder for each.")

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(self.IDLE_TEXT, parent)
        from PyHydroGeophysX.qt_apps import theme

        self.setIcon(theme.icon("fa5s.images"))
        self.setToolTip(self.IDLE_TIP)
        self._job: Optional[StepImageExport] = None

    def attach(self, job: StepImageExport) -> None:
        """Show ``job`` running on the button until it ends."""
        self._job = job
        # As wide as the widest count will be, so the row does not shift as it counts.
        widest = f"Stop saving ({job.total}/{job.total})"
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance(widest) + 48)
        self.setText(f"Stop saving (0/{job.total})")
        self.setToolTip("Stop writing the images; the ones already written stay.")
        # Bound methods, not lambdas: Qt drops them with the button, so a job
        # that outlives a closed view does not write to a deleted widget.
        job.progressed.connect(self._on_progress)
        job.finished.connect(self._on_finished)

    def _on_progress(self, done: int, total: int, _text: str) -> None:
        self.setText(f"Stop saving ({done}/{total})")

    def _on_finished(self) -> None:
        self._job = None
        self.setMinimumWidth(0)
        self.setText(self.IDLE_TEXT)
        self.setToolTip(self.IDLE_TIP)


def save_step_images(page: Any, *, source: Any, snapshot: Optional[SeriesSnapshot],
                     current_mode: str, initial: Any = None, folder: Any = None,
                     button: Optional[SaveStepImagesButton] = None,
                     colormaps: Any = None) -> Optional[StepImageExport]:
    """Ask for a folder (unless ``folder`` is given) and start writing the images.

    What the ERT page and Saved Results both call, so the two write the same
    images. ``source`` is the page's section view: its display settings are
    copied. The kind of image on screen keeps the page's colour range (locked,
    or each image scaled to itself if the reader unlocked it); the other kind
    gets the series-wide range the page gives it when switched to.

    Pressed again while images are being written, it stops them instead.
    Returns the job started, or None.
    """
    running = getattr(page, "_step_images_job", None)
    if running is not None and running.isRunning():
        running.cancel()
        return None
    if snapshot is None or snapshot.mesh is None or snapshot.n_steps < 1:
        page.log("Run or open a time-lapse result first.", "warn")
        return None
    if int(snapshot.mesh.dim()) == 3:
        page.log("Saving every step as PNG is for 2-D sections. Each step of a 3-D "
                 "series is in the per-step VTK files (Export time-lapse results…).",
                 "warn")
        return None
    if folder is None:
        from PyHydroGeophysX.qt_apps.qt_utils import select_directory

        chosen = select_directory(page, "Save every time step as PNG, into folder",
                                  initial or Path.cwd())
        if not chosen:
            return None
        folder = chosen
    from PyHydroGeophysX.qt_apps.widgets.series_view import series_color_limits

    settings = source.display_settings(snapshot.mesh)
    limits: Dict[str, Optional[Tuple[float, float]]] = {
        mode: series_color_limits(snapshot.models, mode) for mode, _f, _n in IMAGE_KINDS}
    if current_mode in limits:
        limits[current_mode] = tuple(settings["limits"]) if settings.get("lock") else None
    job = StepImageExport(snapshot, folder, settings=settings, limits=limits,
                          colormaps=colormaps, parent=page)
    page._step_images_job = job
    job.succeeded.connect(lambda summary: _log_finished(page, summary))
    job.failed.connect(lambda message: page.log(
        f"Saving the time-step images stopped after {job.done} of {job.total}: "
        f"{message}", "error"))
    if button is not None:
        button.attach(job)
    page.register_worker(job, activity="Saving time-step images")
    kinds = " and ".join(name for _m, _f, name in IMAGE_KINDS)
    page.log(f"Saving {job.total} images ({snapshot.n_steps} steps, {kinds}) to "
             f"{job.folder}…", "info")
    job.start()
    return job


def _log_finished(page: Any, summary: Dict[str, Any]) -> None:
    written = summary.get("written") or {}
    counts = ", ".join(f"{written.get(mode, 0)} {name}" for mode, _f, name in IMAGE_KINDS
                       if mode in written)
    if summary.get("stopped"):
        page.log(f"Stopped saving the time-step images: {summary['images']} of "
                 f"{summary['total']} written ({counts}) to {summary['folder']}.", "warn")
        return
    folders = " and ".join(Path(path).name for path in (summary.get("folders") or {}).values())
    page.log(f"Saved {summary['images']} time-step images ({counts}) in "
             f"{summary.get('seconds', 0):.0f} s to {summary['folder']} "
             f"(folders {folders}).", "success")


def step_images_status(page: Any) -> Optional[Dict[str, Any]]:
    """Where the page's last image export stands, for the assistant's status."""
    job = getattr(page, "_step_images_job", None)
    if job is None:
        return None
    if job.isRunning():
        return {"running": True, "images": job.done, "total": job.total,
                "folder": str(job.folder)}
    return {"running": False, **job.summary}
