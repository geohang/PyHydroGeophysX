"""Open a view in a window of its own, and put it back.

A plot inside a page shares the window with the page's settings, the project
tree, the assistant and the log, so it is seldom as large as one would like,
and it is gone as soon as another page is opened. :class:`PopOutHost` holds a
view where the page has it and can move it into a separate window: to enlarge
it, to put it on a second screen, or to keep it in sight while working on
another page. Closing that window, or "Back to page", puts the view back where
it was. The view is the same widget throughout, so it keeps drawing whatever
the page gives it.

The window belongs to the studio's main window: it stays in front of it and
goes when the page that owns the view goes.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from PyHydroGeophysX.qt_apps import theme

__all__ = ["PopOutHost"]

#: The smallest a window opens at, and the share of the screen it opens to
#: when that is larger: a view taken out of a narrow panel should come out
#: larger than it was, which is the point of taking it out.
_MIN_OPEN_SIZE = (960, 640)
_OPEN_SHARE = 0.75


class _Window(QWidget):
    """The separate window; closing it hands the view back first."""

    closing = Signal()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.closing.emit()
        event.accept()


class PopOutHost(QWidget):
    """Holds ``content`` in the page, or a note in its place while it is out.

    Parameters
    ----------
    content : QWidget
        The view. It is reparented into the window and back, never rebuilt.
    title : str
        What the view is, for the window's title and the note left behind.
    settings_key : str
        Under which the window's size and place are remembered between
        sessions; "" remembers nothing.

    ``button()`` gives the control that opens the window and brings the view
    back, for the view to place among its own controls. ``changed(bool)`` says
    whether the view is out.
    """

    changed = Signal(bool)

    def __init__(self, content: QWidget, *, title: str = "View", settings_key: str = "",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._content = content
        self._title = str(title)
        self._settings_key = str(settings_key)
        self._window: Optional[_Window] = None
        self._button: Optional[QToolButton] = None

        self._slots = QStackedLayout(self)
        self._slots.setContentsMargins(0, 0, 0, 0)
        self._slots.addWidget(content)
        # What the page shows in the view's place while it is out; made the
        # first time it is needed, so a view that never leaves pays nothing.
        self._placeholder: Optional[QWidget] = None
        self._note: Optional[QLabel] = None

    def _note_in_page(self) -> QWidget:
        if self._placeholder is None:
            self._placeholder = QWidget()
            column = QVBoxLayout(self._placeholder)
            column.addStretch(1)
            self._note = QLabel()
            self._note.setAlignment(Qt.AlignCenter)
            self._note.setWordWrap(True)
            column.addWidget(self._note)
            row = QHBoxLayout()
            row.addStretch(1)
            show = QPushButton("Show the window")
            show.clicked.connect(self._raise_window)
            row.addWidget(show)
            back = QPushButton("Back to page")
            back.clicked.connect(self.dock)
            row.addWidget(back)
            row.addStretch(1)
            column.addLayout(row)
            column.addStretch(1)
            self._slots.addWidget(self._placeholder)
        return self._placeholder

    # -- what the view places among its controls -----------------------------
    def button(self) -> QToolButton:
        """The control that opens the window, and brings the view back.

        A flat tool button with its words beside its icon: it sits in a row
        of a view's controls without making that row taller.
        """
        if self._button is None:
            self._button = QToolButton()
            self._button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            self._button.setAutoRaise(True)
            self._button.clicked.connect(self.toggle)
            self._sync()
        return self._button

    def is_out(self) -> bool:
        """Whether the view is in its own window now."""
        return self._window is not None

    def set_title(self, title: str) -> None:
        """Name what is shown, in the window's title and the note in the page."""
        title = str(title or "View")
        if title != self._title:
            self._title = title
            self._sync()

    def toggle(self) -> None:
        if self.is_out():
            self.dock()
        else:
            self.pop_out()

    # -- out and back --------------------------------------------------------
    def pop_out(self) -> None:
        """Move the view into a window of its own."""
        if self._window is not None:
            self._raise_window()
            return
        size = self._content.size()
        # A child of this host, so it goes when the page does; as a window it
        # stays in front of the studio's main window, which it belongs to.
        window = _Window(self, Qt.Window)
        window.setWindowIcon(self.window().windowIcon())
        box = QVBoxLayout(window)
        box.setContentsMargins(8, 8, 8, 8)
        self._slots.removeWidget(self._content)
        box.addWidget(self._content)
        self._content.show()
        self._slots.setCurrentWidget(self._note_in_page())
        window.closing.connect(self.dock)
        self._window = window
        self._sync()
        if not self._restore_geometry(window):
            self._open_large(window, size)
        window.show()
        window.raise_()
        window.activateWindow()
        self.changed.emit(True)

    def dock(self) -> None:
        """Put the view back where the page has it."""
        window, self._window = self._window, None
        if window is None:
            return
        self._save_geometry(window)
        self._slots.insertWidget(0, self._content)
        self._slots.setCurrentWidget(self._content)
        window.hide()
        window.deleteLater()
        self._sync()
        self.changed.emit(False)

    # -- internals -----------------------------------------------------------
    def _raise_window(self) -> None:
        if self._window is not None:
            if self._window.isMinimized():
                self._window.showNormal()
            self._window.raise_()
            self._window.activateWindow()

    def _sync(self) -> None:
        out = self.is_out()
        if self._note is not None:
            self._note.setText(f"{self._title} is open in its own window.")
        if self._window is not None:
            self._window.setWindowTitle(f"{self._title} — PyHydroGeophysX Studio")
        if self._button is not None:
            self._button.setText("Back to page" if out else "Open in window")
            self._button.setIcon(theme.icon("fa5s.compress-alt" if out
                                            else "fa5s.external-link-alt"))
            self._button.setToolTip(
                "Put this view back in the page. Closing its window does the same."
                if out else
                "Open this view in a window of its own: to enlarge it, to put it on "
                "another screen, or to keep it in sight while you work on another page.")

    def _open_large(self, window: QWidget, was) -> None:
        """Size the window for its first opening and centre it on the studio's screen.

        Three quarters of the screen, never smaller than the view was in the
        page: the panels a view carries with it take their share of the window
        too, and one opened at a fixed modest size showed a section hardly
        larger than the page had.
        """
        width = max(was.width() + 16, _MIN_OPEN_SIZE[0])
        height = max(was.height() + 16, _MIN_OPEN_SIZE[1])
        screen = self.window().screen() or QGuiApplication.primaryScreen()
        if screen is None:
            window.resize(width, height)
            return
        area = screen.availableGeometry()
        frame = 40                       # room for the window's own title bar
        width = min(max(width, int(area.width() * _OPEN_SHARE)), area.width())
        height = min(max(height, int(area.height() * _OPEN_SHARE)), area.height() - frame)
        window.resize(width, height)
        window.move(area.left() + (area.width() - width) // 2,
                    area.top() + max(0, (area.height() - height - frame) // 2))

    def _settings_name(self) -> str:
        return f"popout/{self._settings_key}"

    def _restore_geometry(self, window: QWidget) -> bool:
        if not self._settings_key:
            return False
        saved = QSettings("PyHydroGeophysX", "Studio").value(self._settings_name())
        try:
            return bool(saved is not None and window.restoreGeometry(saved))
        except (TypeError, RuntimeError):
            return False

    def _save_geometry(self, window: QWidget) -> None:
        if self._settings_key:
            QSettings("PyHydroGeophysX", "Studio").setValue(
                self._settings_name(), window.saveGeometry())
