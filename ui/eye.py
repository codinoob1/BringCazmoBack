import math
import random
import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (QBrush, QColor, QLinearGradient, QPainter, QPainterPath,
                         QPen, QPolygonF)
from PyQt6.QtWidgets import QWidget
from core.events import State

EYE_COLOR = QColor(0, 220, 255)

# open  : 0 shut .. 1 fully open        scale : overall eye size
# look  : (x, y) gaze, -1..1 (y>0 = down)
# smile : 0 round eyes .. 1 happy ^ ^
# tilt  : eyelid slant, -0.5..0.5
#         > 0  outer corners droop (sad / puppy)     0  flat
#         < 0  inner corners droop (angry / smug)
PRESETS = {
    State.IDLE:      dict(open=1.00, scale=1.00, look=(0.0, 0.0),  smile=0.0, tilt=0.0),
    State.LISTENING: dict(open=1.00, scale=1.18, look=(0.0, 0.0),  smile=0.0, tilt=0.0),
    State.THINKING:  dict(open=0.75, scale=0.95, look=(0.6, -0.7), smile=0.0, tilt=0.0),
    State.SPEAKING:  dict(open=0.95, scale=1.00, look=(0.0, 0.0),  smile=0.0, tilt=0.0),
    State.HAPPY:     dict(open=1.00, scale=1.00, look=(0.0, 0.0),  smile=1.0, tilt=0.0),
    State.SLEEPY:    dict(open=0.25, scale=0.95, look=(0.0, 0.35), smile=0.0, tilt=0.0),
    # Cozmo-style sad: eyes mostly open, a little lower, outer corners droop
    State.SAD:       dict(open=0.85, scale=0.95, look=(0.0, 0.25), smile=0.0, tilt=0.35),
}

KEYS = ("open", "scale", "lx", "ly", "smile", "tilt")


class EyesWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(360, 200)
        self.state = State.IDLE
        self.cur = dict(open=1.0, scale=1.0, lx=0.0, ly=0.0, smile=0.0, tilt=0.0)
        self.tgt = dict(self.cur)
        self._glance_at = time.monotonic() + 2
        self._blink_at = time.monotonic() + 3
        self._blink_start = None
        self._last = time.monotonic()
        self._t = 0.0

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)  # ~60 fps

    def set_state(self, name: str):
        self.state = State(name)
        p = PRESETS[self.state]
        self.tgt.update(
            open=p["open"],
            scale=p["scale"],
            smile=p["smile"],
            tilt=p.get("tilt", 0.0),
            lx=p["look"][0],
            ly=p["look"][1],
        )
        if self.state is State.HAPPY:  # happy is a moment, not a mode
            QTimer.singleShot(
                2500,
                lambda: self.state is State.HAPPY
                and self.set_state(State.IDLE.value),
            )

    def _tick(self):
        now = time.monotonic()
        dt = min(now - self._last, 0.05)
        self._last = now
        self._t += dt

        # idle/speaking: look around now and then
        if self.state in (State.IDLE, State.SPEAKING) and now >= self._glance_at:
            self.tgt["lx"] = random.uniform(-0.8, 0.8)
            self.tgt["ly"] = random.uniform(-0.4, 0.4)
            self._glance_at = now + random.uniform(2, 5)
            if random.random() < 0.4:  # sometimes glance back to center soon
                self._glance_at = now + 1.0

        # blink
        if (
            self._blink_start is None
            and now >= self._blink_at
            and self.state is not State.SLEEPY
        ):
            self._blink_start = now
        if self._blink_start is not None and now - self._blink_start > 0.18:
            self._blink_start = None
            self._blink_at = now + random.uniform(3, 6)

        # ease current values toward targets
        k = 1 - math.exp(-12 * dt)
        for key in KEYS:
            self.cur[key] += (self.tgt[key] - self.cur[key]) * k
        self.update()

    def _blink_factor(self):
        if self._blink_start is None:
            return 1.0
        phase = (time.monotonic() - self._blink_start) / 0.18
        return 1.0 - math.sin(math.pi * min(phase, 1.0))

    # ---- drawing ------------------------------------------------------
    def _lid_clip(self, x, y_top, w, drop, side):
        """Everything of the widget EXCEPT the area above a slanted eyelid line.
        drop > 0: outer end of the lid is lower; drop < 0: inner end is lower."""
        outward = side  # +1 for the right eye, -1 for the left eye
        low_dir = outward if drop > 0 else -outward  # x-direction toward the low end
        x_high = x - low_dir * w / 2
        slope = abs(drop) / w

        def line_y(xp):
            return y_top + slope * (xp - x_high) * low_dir

        far = w * 1.2
        xa, xb = x - far, x + far
        poly = QPolygonF([
            QPointF(xa, line_y(xa)), QPointF(xb, line_y(xb)),
            QPointF(xb, y_top - 400), QPointF(xa, y_top - 400),
        ])

        # painting the eyes that are being cliped a bit fucking trciky for my fish brain but here i am !
        full = QPainterPath()
        full.addRect(QRectF(self.rect()))
        cut = QPainterPath()
        cut.addPolygon(poly)
        cut.closeSubpath()
        return full.subtracted(cut), line_y

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        scale = self.cur["scale"]
        if self.state is State.SPEAKING:
            scale += 0.03 * math.sin(self._t * 10)
        scale *= 1 + 0.012 * math.sin(self._t * 1.6)  # slow "breathing"

        w = 90 * scale
        h = 120 * scale * max(self.cur["open"] * self._blink_factor(), 0.06)
        gap = 95
        cx, cy = self.width() / 2, self.height() / 2
        ox, oy = self.cur["lx"] * 22, self.cur["ly"] * 16
        smile = self.cur["smile"]
        tilt = self.cur["tilt"]
        drop = tilt * h  # how far the low end of the lid sits below the high end
        radius = min(w * 0.34, h / 2)  # stays a clean pill while blinking

        for side in (-1, 1):
            x = cx + side * gap + ox
            y = cy + oy
            y_top = y - h / 2

            # slanted eyelid: clip away everything above the lid line
            line_y = None
            if abs(drop) > 0.5 and smile < 0.99:
                clip, line_y = self._lid_clip(x, y_top, w, drop, side)
                p.setClipPath(clip)

            # ---- round eye (fades out as the smile comes in) -----------
            if smile < 0.99:
                p.setOpacity(1 - smile)
                p.setPen(Qt.PenStyle.NoPen)

                # soft layered glow
                for grow, alpha in ((38, 12), (28, 20), (18, 32), (8, 55)):
                    c = QColor(EYE_COLOR)
                    c.setAlpha(alpha)
                    p.setBrush(c)
                    p.drawRoundedRect(
                        QRectF(x - w / 2 - grow / 2, y - h / 2 - grow / 2,
                               w + grow, h + grow),
                        radius + grow / 2,
                        radius + grow / 2,
                    )

                # body: light on top, deeper cyan at the bottom
                grad = QLinearGradient(0, y - h / 2, 0, y + h / 2)
                grad.setColorAt(0.0, QColor(170, 248, 255))
                grad.setColorAt(0.45, EYE_COLOR)
                grad.setColorAt(1.0, QColor(0, 160, 235))
                p.setBrush(QBrush(grad))
                p.drawRoundedRect(QRectF(x - w / 2, y - h / 2, w, h), radius, radius)

                # little shine; slides down so the eyelid never cuts it off
                if h > 40:
                    sx = x - w * 0.32
                    sy = y - h * 0.38
                    if line_y is not None:
                        sy = max(sy, line_y(sx) + 6)
                    p.setBrush(QColor(255, 255, 255, 190))
                    p.drawRoundedRect(QRectF(sx, sy, w * 0.26, h * 0.13), 6, 6)

            p.setClipping(False)

            # ---- happy ^ ^ arc ----------------------------------------
            if smile > 0.01:
                p.setOpacity(smile)
                p.setBrush(Qt.BrushStyle.NoBrush)
                arc = QRectF(x - 42, y - 22, 84, 70)
                for width, alpha in ((34, 25), (24, 50), (16, 255)):
                    c = QColor(EYE_COLOR)
                    c.setAlpha(alpha)
                    p.setPen(QPen(c, width, cap=Qt.PenCapStyle.RoundCap))
                    p.drawArc(arc, 0, 180 * 16)
        p.end()