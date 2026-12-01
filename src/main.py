"""파이프라인 루프: capture → table → balls → planner → overlay.
  python src/main.py --source screen      # 실시간 오버레이 (F8 on/off, F9 그룹 전환, F10 디버그, Esc 종료)
  python src/main.py --source samples/    # 파일 모드: 결과를 cv2 창 / --save 폴더로
"""
from __future__ import annotations

import argparse
import sys
import time

from balls import BallSmoother
from capture import FpsMeter, open_source
from config import load_config
from pipeline import analyze
from planner import GROUPS


def run_screen(cfg: dict, group: str) -> None:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    from overlay import HotkeyPoller, Overlay

    src = open_source("screen", cfg)
    app = QApplication(sys.argv)
    ov = Overlay(src.region, cfg)
    ov.show()
    keys, fps, smoother = HotkeyPoller(), FpsMeter(), BallSmoother(cfg["balls"]["smooth_frames"])
    state = {"group": group, "last_log": time.perf_counter(), "ms": 0.0, "n": 0, "table": None}

    def tick() -> None:
        for k in keys.pressed():
            if k == "Esc":
                app.quit()
                return
            if k == "F8":
                ov.enabled = not ov.enabled
            elif k == "F9":
                state["group"] = GROUPS[(GROUPS.index(state["group"]) + 1) % len(GROUPS)]
                print(f"내 그룹: {state['group']}")
            elif k == "F10":
                ov.debug = not ov.debug
        frame = src.read(wait=False)
        if frame is None:
            return
        t0 = time.perf_counter()
        state["n"] += 1
        cached = state["table"] if state["n"] % cfg["table"]["refresh_frames"] else None
        table, balls, shots = analyze(frame, cfg, state["group"], smoother, cached)
        state["table"] = table
        state["ms"] = 0.9 * state["ms"] + 0.1 * (time.perf_counter() - t0) * 1000
        f = fps.tick()
        status = f"group={state['group']}  {f:.0f}fps  {state['ms']:.0f}ms  balls={len(balls)}" + ("" if table else "  NO TABLE")
        ov.set_state(table, balls, shots, status)
        if time.perf_counter() - state["last_log"] > 2:
            state["last_log"] = time.perf_counter()
            print(status)

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(2)
    print("오버레이 실행 중: F8 표시 on/off, F9 그룹 전환, F10 디버그, Esc 종료")
    app.exec()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="screen", help="'screen' 또는 이미지 폴더/파일")
    ap.add_argument("--group", choices=GROUPS)
    ap.add_argument("--reselect", action="store_true", help="캡처 영역 다시 선택")
    ap.add_argument("--save", metavar="DIR", help="파일 모드 결과 저장")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    group = args.group or cfg["planner"]["group"]
    if args.reselect:
        cfg["capture"]["region"] = None
    if args.source == "screen":
        run_screen(cfg, group)
    else:
        from debug_view import run

        run(args.source, cfg, group, args.save, not args.no_gui)


if __name__ == "__main__":
    main()
