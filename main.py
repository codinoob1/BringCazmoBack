import os

# Keep the window positionable on this Wayland session (the overlay is moved
# programmatically, which needs XWayland).
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import sys
import threading

from PyQt6.QtWidgets import QApplication

from core.events import Bus
from ui.overlay import Overlay
from voice.listener import run_voice_loop


def main():
    app = QApplication(sys.argv)
    bus = Bus()
    overlay = Overlay(bus)
    overlay.show()

    # Voice, STT, TTS and the LLM all run off the Qt thread and report back
    # only through the bus signals.

    print("Cazmo is ready. Say 'Cazmo' to start; say 'Cazmo, go to sleep' to stop.")
    threading.Thread(
        target=run_voice_loop,
        args=(bus,),
        name="cazmo-voice",
        daemon=True,
    ).start()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
