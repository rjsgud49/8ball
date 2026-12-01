"""게임 없이 오버레이를 시험하는 테이블 창 (PyQt6).
  python sim/viewer.py --set-region     # samples/ 이미지 표시 + 이 창 위치를 캡처 영역으로 config 에 저장
  python sim/viewer.py --play           # 시뮬레이터: 1순위 샷을 계속 자동으로 쳐서 공이 움직이는 화면
키: ←/→ 이미지 넘기기, Space 다음 샷(--play), Esc 종료.  그 다음 다른 터미널에서  python src/main.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PyQt6.QtCore import Qt, QTimer  # noqa: E402
from PyQt6.QtGui import QImage, QPainter  # noqa: E402
from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

import capture  # noqa: E402,F401  (DPI 인식 설정)
from capture import FileSource, save_region  # noqa: E402
from config import load_config  # noqa: E402
from pipeline import analyze  # noqa: E402
from sim.physics import PoolSim  # noqa: E402
from sim.render import Layout, random_balls, render  # noqa: E402


class Viewer(QWidget):
    def __init__(self, pos: tuple[int, int], play: bool, cfg: dict) -> None:
        super().__init__()
        self.cfg, self.lay, self.play = cfg, Layout(), play
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)  # 터미널에 가려지지 않게
        self.files = [] if play else [img for _, img in FileSource(ROOT / "samples")]
        self.idx = next((i for i, f in enumerate(self.files) if analyze(f, cfg, "any")[2]), 0)  # 칠 샷이 있는 첫 샘플
        self.rng, self.wait = np.random.default_rng(), 0
        self.sim: PoolSim | None = None
        self.frame = self.files[self.idx] if self.files else self._new_rack()
        h, w = self.frame.shape[:2]
        dpr = self.screen().devicePixelRatio()  # Qt 는 논리 좌표 → 물리 픽셀 기준 위치/크기가 캡처 영역과 1:1 이 되도록 환산
        self.setGeometry(round(pos[0] / dpr), round(pos[1] / dpr), round(w / dpr), round(h / dpr))
        if play:
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._tick)
            self.timer.start(16)

    def _new_rack(self) -> np.ndarray:
        self.sim = PoolSim(random_balls(self.rng, self.lay), self.lay, self.cfg)
        return render(self.sim.specs(), self.lay, noise=0, ss=1)

    def _shoot(self) -> None:
        img = render(self.sim.specs(), self.lay, noise=0, ss=1)
        _, _, shots = analyze(img, self.cfg, "any")
        if not shots or 0 not in self.sim.bodies or len(self.sim.bodies) < 2:
            self.frame = self._new_rack()
            return
        s = shots[0]
        self.sim.strike(s.cue_path[1] - s.cue_path[0], s.power, self.cfg)

    def _tick(self) -> None:
        if self.sim.moving():
            self.sim.step(8)  # 8 × 1/480s = 실시간
            self.frame = render(self.sim.specs(), self.lay, noise=0, ss=1)
            self.wait = 0
        else:
            self.wait += 1
            if self.wait == 120:  # 멈춘 뒤 ~2초 동안 오버레이 확인할 시간
                self._shoot()
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        p = QPainter(self)
        p.drawImage(self.rect(), QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888))
        p.end()

    def keyPressEvent(self, e) -> None:  # noqa: N802
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self.close()
        elif self.files and k in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            self.idx = (self.idx + (1 if k == Qt.Key.Key_Right else -1)) % len(self.files)
            self.frame = self.files[self.idx]
            self.update()
        elif self.play and k == Qt.Key.Key_Space and not self.sim.moving():
            self._shoot()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--play", action="store_true", help="시뮬레이터 모드")
    ap.add_argument("--pos", type=int, nargs=2, default=[100, 100], metavar=("X", "Y"), help="창 위치 (물리 픽셀)")
    ap.add_argument("--set-region", action="store_true", help="이 창 영역을 config.yaml capture.region 으로 저장")
    args = ap.parse_args()
    cfg = load_config()
    app = QApplication(sys.argv)
    v = Viewer(tuple(args.pos), args.play, cfg)
    if args.set_region:
        h, w = v.frame.shape[:2]
        save_region([args.pos[0], args.pos[1], w, h])
        print(f"capture.region = {[args.pos[0], args.pos[1], w, h]} 저장")
    v.show()
    app.exec()
