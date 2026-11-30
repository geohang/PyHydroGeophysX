"""Launch the PyHydroGeophysX professional desktop studio.

Usage::

    python -m PyHydroGeophysX.qt_apps.launcher --context <context.json> --module <key>

``--self-test`` constructs the window and exits immediately; combined with
``QT_QPA_PLATFORM=offscreen`` it provides a headless smoke test that catches
import/wiring errors without needing a display.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

_DIAGNOSTIC_STREAM = None


def _install_native_diagnostics():
    """Retain native crash traces even when pythonw has no console streams."""
    global _DIAGNOSTIC_STREAM
    if _DIAGNOSTIC_STREAM is not None:
        return
    import faulthandler
    import os
    from datetime import datetime
    from pathlib import Path
    import tempfile

    try:
        root = Path(tempfile.gettempdir()) / 'PyHydroGeophysX' / 'diagnostics'
        root.mkdir(parents=True, exist_ok=True)
        path = root / f'studio-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log'
        stream = path.open('a', encoding='utf-8', buffering=1)
        _DIAGNOSTIC_STREAM = stream
        stream.write(f'Studio process {os.getpid()} started\nPython: {sys.version}\n')
        # Keep the stream open for the lifetime of the process, including
        # native-library teardown after the Qt event loop has stopped.
        faulthandler.enable(file=stream, all_threads=True)
    except (OSError, RuntimeError, ValueError):
        pass  # Diagnostics must never prevent starting the application.


def _write_diagnostic(text):
    for stream in (sys.stderr, _DIAGNOSTIC_STREAM):
        if stream is not None:
            try:
                stream.write(text)
                stream.flush()
            except (OSError, ValueError, AttributeError):
                pass


def _install_excepthook(show_dialog: bool) -> None:
    """Route uncaught exceptions to stderr plus an error dialog.

    Without this, an exception escaping a Qt slot or worker callback kills the
    process with a console traceback that windowed users never see.
    """
    import traceback

    def _hook(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        _write_diagnostic(text)
        # The assistant hears of it too, to work out what went wrong with the
        # user (qt_apps.agent.controller.StudioController.watch_page_errors).
        try:
            from pathlib import Path

            from PyHydroGeophysX.qt_apps.modules.base import report_error

            frames = traceback.extract_tb(exc_tb)
            where = (f" in {Path(frames[-1].filename).name}:{frames[-1].lineno} "
                     f"({frames[-1].name})" if frames else "")
            report_error(None, f"Unexpected error{where}: {exc_type.__name__}: {exc_value}")
        except Exception:
            pass
        if show_dialog:
            try:
                from PySide6.QtWidgets import QApplication, QMessageBox

                if QApplication.instance() is not None:
                    box = QMessageBox()
                    box.setIcon(QMessageBox.Icon.Critical)
                    box.setWindowTitle("PyHydroGeophysX Studio: unexpected error")
                    box.setText(
                        "An unexpected error occurred. The application will try to "
                        "keep running; details are below."
                    )
                    box.setDetailedText(text)
                    box.exec()
            except Exception:
                pass

    sys.excepthook = _hook


def _skip_pyside_source_scan() -> None:
    """Stop PySide6 reading the source of every module imported after it.

    PySide6 lets a module choose snake_case names (``from __feature__ import
    snake_case``), and to know which modules to switch for it reads the whole
    source of each module imported once PySide6 is loaded, looking for the
    word "PySide6". The studio imports over a thousand modules after it: each
    costs a second file read - the compiled module would have been enough -
    and its source text is then kept in memory, 25 MB of it with the 3-D
    libraries loaded. No module of the studio or of the libraries it uses asks
    for those names, so every module is given the default the scan would give a
    PySide6 module, the ordinary names, without being read.

    A PySide6 without this hook, or with it shaped differently, is left as it is.
    """
    feature = sys.modules.get("PySide6.support.feature")
    if callable(getattr(feature, "_mod_uses_pyside", None)):
        feature._mod_uses_pyside = lambda _module: True


def _close_pyplot_figures() -> None:
    """Let the process end once the window has closed.

    PyGIMLi draws its colour bars through pyplot, which leaves a hidden figure
    behind even when the plot itself goes into one of the studio's canvases.
    At exit PyGIMLi shows every figure pyplot still holds and waits for each
    to be closed, so the studio would linger behind an empty window. With the
    window gone none of them is on screen, so close them all.
    """
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyHydroGeophysX Professional Studio")
    parser.add_argument("--context", default=None, help="Path to the bridge context JSON.")
    parser.add_argument("--module", default="home", help="Initial module key to open.")
    parser.add_argument(
        "--em-data",
        default=None,
        help="Open the EM module and preload a sounding file or TEMcompany project folder.",
    )
    parser.add_argument(
        "--tem-moment",
        choices=("LM+HM", "HM", "LM"),
        default="LM+HM",
        help="TEMcompany moment(s) to preload with --em-data (default: LM+HM).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Construct the window and exit (headless smoke test).",
    )
    parser.add_argument(
        "--maximized",
        action="store_true",
        help="Open the window maximized, as the cloud desktop starts it.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, *, assistant: Optional[str] = None) -> int:
    args = _parse_args(argv)
    _install_native_diagnostics()

    # This is a PySide6 app; tell qtpy-based libraries (e.g. pyvistaqt) to use
    # PySide6 too, so they do not bind to a PyQt5 install and clash with our
    # widgets. Must be set before anything imports qtpy.
    import os
    os.environ["QT_API"] = "pyside6"

    # Heavy GUI imports happen only here, inside the dedicated desktop process.
    from PySide6.QtWidgets import QApplication

    _skip_pyside_source_scan()
    from PyHydroGeophysX.qt_apps import theme
    from PyHydroGeophysX.qt_apps.main_window import PyHydroGeophysXStudio

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("PyHydroGeophysX Professional Studio")
    _install_excepthook(show_dialog=not args.self_test)
    # Apply the brand theme before building widgets (also sets pyqtgraph colors).
    theme.apply_theme(app)

    window = PyHydroGeophysXStudio(
        context_path=args.context,
        initial_module=("em" if args.em_data else (args.module or "home")),
    )
    # A domain launcher can explicitly choose its assistant without relying on
    # writable QSettings or replacing the user's defaults before construction.
    if assistant:
        window.set_assistant(assistant)
    window.setWindowIcon(theme.window_icon())
    if not getattr(window, "_geometry_restored", False):
        window.resize(1500, 900)
    if args.maximized:
        window.showMaximized()
    else:
        window.show()
    _write_diagnostic('Studio window shown\n')

    if args.em_data:
        from PySide6.QtCore import QTimer

        def load_em_data() -> None:
            page = window.current_module()
            if page is None or not hasattr(page, "agent_apply"):
                window.log("Could not open the EM data loader.", "error")
                return
            result = page.agent_apply(
                "load_data",
                {"path": args.em_data, "moment": args.tem_moment},
            )
            if result.get("status") != "ok":
                window.log(f"Could not preload EM data: {result.get('error', result)}", "error")

        QTimer.singleShot(0, load_em_data)

    if args.self_test:
        # Build, pump the event loop briefly, then quit cleanly.
        from PySide6.QtCore import QTimer

        QTimer.singleShot(300, app.quit)

    code = int(app.exec())
    _write_diagnostic(f'Qt event loop exited: {code}\n')
    _close_pyplot_figures()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
