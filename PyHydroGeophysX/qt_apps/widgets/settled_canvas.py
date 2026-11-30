"""A matplotlib canvas that draws once a resize has settled, not at every step.

Matplotlib's Qt canvas renders the whole figure again for every resize event,
and dragging a window edge or a splitter sends one per mouse move. A section
on a few thousand cells takes a tenth of a second to render, so the drag runs
at a handful of frames a second and the window lags behind the pointer.

:class:`SettledCanvas` keeps the last rendering while its size is changing and
paints that, stretched to the new size, which costs about a millisecond. Once
no resize has arrived for :data:`SETTLE_MS` it gives the figure its new size
and renders it once. A canvas that is hidden, or has rendered nothing yet, is
resized the way matplotlib does it, since there is no picture to keep.
"""

from __future__ import annotations

from matplotlib.backend_bases import ResizeEvent
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

__all__ = ["SETTLE_MS", "SettledCanvas"]

#: How long after the last resize event the figure is rendered at its new size.
SETTLE_MS = 120


class SettledCanvas(FigureCanvasQTAgg):
    """``FigureCanvasQTAgg`` that renders once per resize, when it has settled.

    ``settled`` is emitted when the figure has taken the canvas's size - after
    a resize has settled, and at once for a resize that was not deferred. A
    view that lays its figure out for the canvas size connects to it rather
    than to Qt's resize events, which arrive while the size is still changing.
    """

    settled = Signal()

    def __init__(self, figure=None) -> None:
        super().__init__(figure)
        self._stale: QImage | None = None     # the last rendering, while resizing
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._finish_resize)

    @property
    def resizing(self) -> bool:
        """Whether a resize is under way and the picture on screen is stretched."""
        return self._stale is not None

    def _snapshot(self) -> QImage | None:
        """A copy of what the renderer holds, or None when it holds nothing."""
        try:
            buffer = memoryview(self.renderer.buffer_rgba())
            height, width = buffer.shape[0], buffer.shape[1]
            if width <= 1 or height <= 1:
                return None
            image = QImage(buffer, width, height, 4 * width,
                           QImage.Format.Format_RGBA8888).copy()
        except Exception:  # noqa: BLE001 - no picture to keep: resize as matplotlib does
            return None
        return image

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        deferred = (self.figure is not None and self.isVisible()
                    and hasattr(self, "renderer")
                    and event.size().width() > 1 and event.size().height() > 1)
        if deferred and self._stale is None:
            self._stale = self._snapshot()
        if not deferred or self._stale is None:
            self._settle.stop()
            self._stale = None
            super().resizeEvent(event)
            self.settled.emit()
            return
        QWidget.resizeEvent(self, event)
        self._settle.start()
        self.update()

    def _finish_resize(self) -> None:
        self._stale = None
        if self.figure is None or self.width() <= 0 or self.height() <= 0:
            return
        # What matplotlib's resizeEvent does, for the size the canvas ended at.
        ratio = self.device_pixel_ratio
        dpi = self.figure.dpi
        self.figure.set_size_inches(self.width() * ratio / dpi,
                                    self.height() * ratio / dpi, forward=False)
        ResizeEvent("resize_event", self)._process()
        self.settled.emit()
        self.draw_idle()

    def draw(self) -> None:
        super().draw()
        if self._stale is not None:
            # Something changed the figure during the resize: stretch that.
            self._stale = self._snapshot()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self._stale is None:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.rect(), self._stale)
        finally:
            painter.end()
