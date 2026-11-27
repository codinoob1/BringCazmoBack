"""The transparent, frameless, always-on-top window that holds the eyes.

The window is a fixed-size dark card that is 12% larger than the eye canvas,
so the eyes have room for their reactions (scale, glance, glow). It cannot be
resized; it can only be dragged anywhere on the desktop.
"""

from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QWidget , QLabel

from core.events import State
from ui.eye import EyesWidget

# Dev shortcuts: click the eyes once, then press a key.
KEYMAP = {
    Qt.Key.Key_1: State.IDLE,
    Qt.Key.Key_2: State.LISTENING,
    Qt.Key.Key_3: State.THINKING,
    Qt.Key.Key_4: State.SPEAKING,
    Qt.Key.Key_5: State.HAPPY,
    Qt.Key.Key_6: State.SLEEPY,
    Qt.Key.Key_7: State.SAD,
}

BOX_GROWTH = 1.12
BOX_RADIUS = 34
SCREEN_MARGIN = 40


class Overlay(QWidget):
    def __init__(self, bus):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool  # no taskbar entry
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.eyes = EyesWidget(self)
        # Clicks land on the overlay, not the child, so dragging works from
        # anywhere on the card, including directly on an eye.
        self.eyes.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        label = QLabel("Cazmo", self)
        label.setStyleSheet("color: white; font-size: 12px;")


        box_w = round(self.eyes.width() * BOX_GROWTH)
        box_h = round(self.eyes.height() * BOX_GROWTH)
        self.setFixedSize(box_w, box_h)
        self.eyes.move((box_w - self.eyes.width()) // 2, (box_h - self.eyes.height()) // 2)

        bus.state_changed.connect(self.eyes.set_state)  # thread-safe via Qt
        self._drag = None  # None = "not dragging right now" (this is normal)
        QTimer.singleShot(0, self._place_bottom_right)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # dark card with a faint vertical gradient...
        grad = QLinearGradient(0, 0, 0, self.height())
        grad.setColorAt(0.0, QColor(22, 27, 40))
        grad.setColorAt(1.0, QColor(7, 9, 15))
        inset = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(inset, BOX_RADIUS, BOX_RADIUS)

        # ...and a hairline border so the edge looks crisp on any wallpaper
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 28), 1))
        p.drawRoundedRect(inset, BOX_RADIUS, BOX_RADIUS)
        p.end()

    def _place_bottom_right(self):
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        self.move(
            geo.right() - self.width() - SCREEN_MARGIN + 1,
            geo.bottom() - self.height() - SCREEN_MARGIN + 1,
        )

    # ---- drag the card anywhere with the left mouse button --------------

    def mouseReleaseEvent(self, e):
        self._drag = None  # <- this was `True` before: the actual bug
        e.accept()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = e.globalPosition().toPoint() - self.pos()
            e.accept()

    def keyPressEvent(self, e):
        if e.key() in KEYMAP:
            self.eyes.set_state(KEYMAP[e.key()].value)
        elif e.key() == Qt.Key.Key_Escape:
            QApplication.quit()