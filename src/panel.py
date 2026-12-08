"""컨트롤 패널: 오버레이 옵션/그룹/상태를 창으로. 단축키(F8/F9/F10/Esc)와 같은 상태를 공유하고, 창을 닫으면 종료."""
from __future__ import annotations

import ctypes
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QButtonGroup, QCheckBox, QGroupBox, QHBoxLayout, QLabel, QPushButton, QRadioButton,
                             QVBoxLayout, QWidget)

from overlay import WDA_EXCLUDEFROMCAPTURE, Overlay
from planner import GROUPS

GROUP_LABELS = {"solid": "솔리드 (1~7)", "stripe": "스트라이프 (9~15)", "any": "미정 (전부)"}


class Panel(QWidget):
    def __init__(self, ov: Overlay, state: dict, cfg: dict, refind) -> None:
        super().__init__()
        self.ov, self.state, self.cfg = ov, state, cfg
        self.band_alpha = cfg["overlay"]["band_alpha"] or 45
        self.setWindowTitle("8볼 어시스턴트")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        lay = QVBoxLayout(self)

        self.status = QLabel()
        self.shot = QLabel()
        self.shot.setStyleSheet("font-weight: bold")
        lay.addWidget(self.status)
        lay.addWidget(self.shot)

        box = QGroupBox("내 공 그룹 (F9)")
        row = QHBoxLayout(box)
        self.groups = QButtonGroup(self)
        for g in GROUPS:
            rb = QRadioButton(GROUP_LABELS[g])
            rb.toggled.connect(lambda on, g=g: on and state.__setitem__("group", g))
            self.groups.addButton(rb)
            row.addWidget(rb)
        lay.addWidget(box)

        self.show_cb = QCheckBox("오버레이 표시 (F8)")
        self.show_cb.toggled.connect(lambda on: setattr(ov, "enabled", on))
        self.debug_cb = QCheckBox("디버그: 공 번호 / 포켓 / FPS (F10)")
        self.debug_cb.toggled.connect(lambda on: setattr(ov, "debug", on))
        self.bank_cb = QCheckBox("뱅크샷 (쿠션 1~2번)")
        self.bank_cb.setChecked(cfg["planner"]["bank_shots"])
        self.bank_cb.toggled.connect(lambda on: cfg["planner"].__setitem__("bank_shots", on))
        self.band_cb = QCheckBox("공 굵기 띠")
        self.band_cb.setChecked(cfg["overlay"]["band_alpha"] > 0)
        self.band_cb.toggled.connect(lambda on: cfg["overlay"].__setitem__("band_alpha", self.band_alpha if on else 0))
        for cb in (self.show_cb, self.debug_cb, self.bank_cb, self.band_cb):
            lay.addWidget(cb)

        btns = QHBoxLayout()
        again = QPushButton("테이블 다시 찾기")
        again.clicked.connect(refind)
        quit_btn = QPushButton("종료 (Esc)")
        quit_btn.clicked.connect(self.close)
        btns.addWidget(again)
        btns.addWidget(quit_btn)
        lay.addLayout(btns)
        self.advice = QLabel()
        lay.insertWidget(2, self.advice)
        self.sync([], None, "")

    def show(self) -> None:
        super().show()
        if sys.platform == "win32":  # 패널이 테이블 위에 있어도 캡처/검출에 안 섞이게
            ctypes.windll.user32.SetWindowDisplayAffinity(int(self.winId()), WDA_EXCLUDEFROMCAPTURE)

    def sync(self, shots: list, advice: dict | None, status: str) -> None:
        """단축키로 바뀐 상태를 반영 + 상태 표시. 매 프레임 호출. advice: 스핀 시뮬 검색 결과 (sim/search.py)."""
        self.advice.setText(f"시뮬 추천: {advice['number']}번 → 포켓 {advice['pocket']}  {advice['label']}  파워 {advice['power']:.0%}"
                            if advice and advice["number"] is not None else
                            "시뮬 추천: 들어가는 샷 없음" if advice else "시뮬 추천: 공이 멈추면 계산")
        self.status.setText(status or "시작 중…")
        s = shots[0] if shots else None
        bank = f" · {len(s.obj_path) - 2}뱅크" if s is not None and len(s.obj_path) > 2 else ""
        self.shot.setText(f"추천: {s.number}번 → 포켓 {s.pocket_index}  커트 {s.cut:.0f}°  파워 {s.power:.0%}{bank}"
                          if s else "추천 샷 없음")
        for rb, g in zip(self.groups.buttons(), GROUPS):
            if g == self.state["group"] and not rb.isChecked():
                rb.setChecked(True)
        if self.show_cb.isChecked() != self.ov.enabled:
            self.show_cb.setChecked(self.ov.enabled)
        if self.debug_cb.isChecked() != self.ov.debug:
            self.debug_cb.setChecked(self.ov.debug)
