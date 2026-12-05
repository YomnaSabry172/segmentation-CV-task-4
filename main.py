# Owner: Lead — main.py
# Starts the app: python main.py
from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication

from ui import MainWindow, apply_theme


def main() -> int:
    """Create the app, apply the theme, show the main window.

    Returns:
        The Qt exit code.
    """
    app = QApplication(sys.argv)
    apply_theme(app)
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
