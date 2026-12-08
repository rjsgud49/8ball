"""PyQt6 투명 오버레이: 프레임리스, 항상 위, 클릭 통과, 화면 캡처에서 제외(자기 선이 다시 검출되지 않게)."""
from __future__ import annotations

import ctypes
import sys

import numpy as np

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from balls import Ball
from planner import Shot
from table import Table

IS_WIN = sys.platform == "win32"
GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = -20, 0x80000, 0x20, 0x80
WDA_EXCLUDEFROMCAPTURE = 0x11
VK = {"F8": 0x77, "F9": 0x78, "F10": 0x79, "Esc": 0x1B}
KIND_QCOLOR = {"cue": QColor(255, 255, 255), "eight": QColor(150, 150, 150),
               "solid": QColor(255, 200, 0), "stripe": QColor(255, 0, 255)}


class HotkeyPoller:
    """오버레이는 입력을 통과시켜 포커스가 없으므로 전역 키 상태를 폴링 (눌리는 순간만 True)."""

    def __init__(self) -> None:
        self.prev = {k: False for k in VK}

    def pressed(self) -> list[str]:
        if not IS_WIN:
            return []
        out = []
        for name, vk in VK.items():
            down = bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
            if down and not self.prev[name]:
                out.append(name)
            self.prev[name] = down
        return out


class Overlay(QWidget):
    def __init__(self, region: list[int], cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg["overlay"]
        self.region = region
        self.table: Table | None = None
        self.balls: list[Ball] = []
        self.shots: list[Shot] = []
        self.status = ""
        self.advice: dict | None = None  # 스핀 시뮬 추천 (sim/search.py): 큐볼이 멈출 자리 표시
        self.enabled, self.debug = True, self.cfg["debug_default"]
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        x, y, w, h = region
        # shortcut: 주 모니터 배율 기준. 배율이 다른 보조 모니터에 걸치면 어긋날 수 있음 → 그땐 모니터별 dpr 로
        dpr = self.screen().devicePixelRatio() if self.screen() else 1.0
        self.setGeometry(round(x / dpr), round(y / dpr), round(w / dpr), round(h / dpr))

    def show(self) -> None:
        super().show()
        if not IS_WIN:
            return
        u = ctypes.windll.user32
        hwnd = int(self.winId())
        u.SetWindowLongW(hwnd, GWL_EXSTYLE, u.GetWindowLongW(hwnd, GWL_EXSTYLE) | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW)
        # 캡처에서 제외 필수: 안 하면 자기 선을 공으로 재검출하고, 같은 프로세스의 GDI 캡처가
        # 레이어드 창 갱신과 엉켜 프로세스가 멈춤(실측). 부작용: 녹화 프로그램에도 오버레이가 안 보임
        if not u.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            print("경고: 오버레이 캡처 제외 실패 (Windows 10 2004 이상 필요). 화면 모드가 멈출 수 있음")

    def set_state(self, table: Table | None, balls: list[Ball], shots: list[Shot], status: str) -> None:
        self.table, self.balls, self.shots, self.status = table, balls, shots, status
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        if not self.enabled:
            return
        c = self.cfg
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # 위젯 좌표(논리) ← 프레임 좌표(물리): 실제 위젯 크기 / 캡처 크기
        p.scale(self.width() / self.region[2], self.height() / self.region[3])
        r = self.balls[0].r if self.balls else 10.0
        for rank, s in reversed(list(enumerate(self.shots))):
            first = rank == 0
            col = QColor(*c["best_color"]) if first else QColor(*c["alt_color"])
            p.setBrush(Qt.BrushStyle.NoBrush)
            segs = [s.cue_path] + list(zip(s.obj_path, s.obj_path[1:]))
            if first and c["band_alpha"]:  # 공 굵기(지름) 띠: 지나가는 길에 다른 공/쿠션과 얼마나 여유가 있는지
                band = QColor(col)
                band.setAlpha(c["band_alpha"])
                p.setPen(QPen(band, 2 * r, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                for a, b in segs:
                    p.drawLine(QPointF(*a), QPointF(*b))
            p.setPen(QPen(col, c["best_width"] if first else c["alt_width"]))
            for a, b in segs:
                p.drawLine(QPointF(*a), QPointF(*b))
            p.drawEllipse(QPointF(*s.ghost), r, r)
            if first:
                p.setFont(QFont("Segoe UI", c["font_size"], QFont.Weight.Bold))
                p.drawText(QPointF(s.ghost[0] + r + 4, s.ghost[1] - r - 4), f"{s.number}  {s.cut:.0f}°  power {s.power:.0%}")
        a = self.advice
        if a and a["number"] is not None:  # 시뮬 추천: 그 샷의 진행선 + 큐볼이 멈출 자리(점선 원) + 당점/파워
            col = QColor(0, 220, 255, 230)
            p.setPen(QPen(col, 2, Qt.PenStyle.DashLine))
            cue = next((b for b in self.balls if b.kind == "cue"), None)
            if cue is not None:
                d = np.asarray(a["direction"], float)
                d = d / max(float(np.linalg.norm(d)), 1e-9)
                p.drawLine(QPointF(cue.x, cue.y), QPointF(cue.x + d[0] * 6 * r, cue.y + d[1] * 6 * r))
            ex, ey = a["cue_end"]
            p.drawEllipse(QPointF(ex, ey), r, r)
            p.setFont(QFont("Segoe UI", c["font_size"], QFont.Weight.Bold))
            p.drawText(QPointF(ex + r + 4, ey + r + 12), f"{a['number']}번 {a['label']} {a['power']:.0%}")
        if self.debug:
            p.setFont(QFont("Segoe UI", max(7, c["font_size"] - 3)))
            for b in self.balls:
                p.setPen(QPen(KIND_QCOLOR[b.kind], 1))
                p.drawEllipse(QPointF(b.x, b.y), b.r + 2, b.r + 2)
                p.drawText(QPointF(b.x - b.r, b.y - b.r - 3), str(b.number))
            if self.table is not None:
                p.setPen(QPen(QColor(255, 0, 0), 2))
                for x, y in self.table.pockets:
                    p.drawEllipse(QPointF(x, y), 6, 6)
            p.setPen(QPen(QColor(255, 255, 0), 1))
            p.setFont(QFont("Segoe UI", c["font_size"]))
            p.drawText(QPointF(8, 20), self.status)
        p.end()
