"""파이프라인 루프: capture → table → balls → planner → overlay.
  python src/main.py --source screen      # 실시간 오버레이 (F8 on/off, F9 그룹 전환, F10 디버그, Esc 종료)
  python src/main.py --source samples/    # 파일 모드: 결과를 cv2 창 / --save 폴더로
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # sim 패키지 (검색 작업 프로세스도 이 줄로 찾음)

from balls import BallSmoother
from capture import FpsMeter, find_cloth, open_source
from config import load_config
from pipeline import analyze
from planner import GROUPS


def run_screen(cfg: dict, group: str) -> None:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    from overlay import HotkeyPoller, Overlay
    from panel import Panel
    from shotlog import ShotRecorder, summary
    from hud import my_turn, read_group

    import traceback
    # PyQt6 는 슬롯/paintEvent 예외에 트레이스백 없이 프로세스를 죽임 → 출력만 하고 계속 실행
    sys.excepthook = lambda *exc: traceback.print_exception(*exc)
    src = open_source("screen", cfg)
    app = QApplication(sys.argv)
    ov = Overlay(src.region, cfg)
    ov.show()
    keys, fps, smoother = HotkeyPoller(), FpsMeter(), BallSmoother(cfg["balls"]["smooth_frames"])
    state = {"group": group, "last_log": time.perf_counter(), "ms": 0.0, "n": 0, "table": None}
    cloth0 = (list(cfg["table"]["cloth_hsv_lower"]), list(cfg["table"]["cloth_hsv_upper"]))

    def refind() -> None:  # 엉뚱한 색을 천으로 잡았을 때: config 색부터 다시
        cfg["table"]["cloth_hsv_lower"], cfg["table"]["cloth_hsv_upper"] = list(cloth0[0]), list(cloth0[1])
        state["table"], state["n"] = None, 0
        print("테이블 다시 찾는 중")

    recorder = ShotRecorder(cfg) if cfg["learn"]["enabled"] else None
    pool = None
    if cfg["search"]["enabled"]:  # 스핀 시뮬 검색은 별도 프로세스 (몇 초 걸림, 오버레이 FPS 유지)
        from concurrent.futures import ProcessPoolExecutor

        from sim.search import advise
        pool = ProcessPoolExecutor(1)
    adv = {"shots": None, "still": 0, "job": None}
    panel = Panel(ov, state, cfg, refind)
    panel.show()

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
        if table is None and cfg["capture"].get("auto") and state["n"] % cfg["table"]["refresh_frames"] == 0:
            found = find_cloth(frame, cfg)  # 테이블이 안 보이면 천 색을 다시 추정 (게임 화면이 늦게 떠도 됨)
            if found and found[1] != cfg["table"]["cloth_hsv_lower"]:
                cfg["table"]["cloth_hsv_lower"], cfg["table"]["cloth_hsv_upper"] = found[1], found[2]
                print(f"천 색 자동 설정: HSV {found[1]} ~ {found[2]}")
        state["table"] = table
        if table is not None and balls and cfg["hud"]["auto_group"] and state["n"] % cfg["table"]["refresh_frames"] == 0:
            g = read_group(frame, table, float(np.median([b.r for b in balls])), cfg)
            if g and g != state.get("hud_group"):  # HUD 가 바뀔 때만 → 패널/F9 수동 선택은 그 사이 유지
                state["hud_group"] = state["group"] = g
                print(f"내 그룹 자동 인식: {g}")
        if recorder is not None:
            turn = my_turn(frame, table, cfg) if table is not None else None
            rec = recorder.update(balls, shots, turn) if table is not None else recorder.reset()
            if rec:
                s, res = rec["shot"], rec["result"]
                verdict = "상대 차례" if rec["my_turn"] is False else                     "추천 안 따름" if not res["followed"] else ("성공" if res["potted"] else "실패")
                print(f"샷 기록: 추천 {s['number']}번→포켓{s['pocket']} 커트 {s['cut']:.0f}° → {verdict}"
                      + (" (스크래치)" if res["scratch"] else "") + f"  | {summary(cfg)}")
        state["ms"] = 0.9 * state["ms"] + 0.1 * (time.perf_counter() - t0) * 1000
        f = fps.tick()
        status = f"group={state['group']}  {f:.0f}fps  {state['ms']:.0f}ms  balls={len(balls)}" + ("" if table else "  NO TABLE")
        if pool is not None:
            adv["still"] = adv["still"] + 1 if shots is adv["shots"] else 0  # 계획 캐시가 같은 리스트를 돌려주는 동안 = 공이 멈춤
            if adv["still"] == 0:
                adv["shots"], ov.advice = shots, None
            elif adv["still"] == cfg["learn"]["stable_frames"] and table is not None and shots:
                data = [(b.x, b.y, b.r, b.kind, b.number) for b in balls]
                adv["job"] = (shots, pool.submit(advise, data, table.corners.tolist(), table.pockets.tolist(),
                                                 table.pocket_dirs.tolist(), state["group"], cfg))
            if adv["job"] and adv["job"][1].done():
                job_shots, fut = adv["job"]
                adv["job"] = None
                if job_shots is adv["shots"]:  # 그 사이 공이 움직였으면 버림
                    ov.advice = fut.result()
        if ov.advice and ov.advice["dead"] and adv["shots"] is shots:  # 시뮬에서 안 들어간 샷은 숨김
            dead = {tuple(d) for d in ov.advice["dead"]}
            shown = [s for s in shots if (s.number, s.pocket_index, len(s.obj_path)) not in dead]
            if recorder is not None and shown[:1] != shots[:1]:
                recorder.set_top(shown[0] if shown else None)
            shots = shown
        ov.set_state(table, balls, shots, status)
        panel.sync(shots, ov.advice, f"테이블 {'찾음' if table else '못 찾음'} · 공 {len(balls)}개 · {f:.0f}fps · {state['ms']:.0f}ms"
                   + (f"\n학습: {summary(cfg)}" if recorder is not None else ""))
        if time.perf_counter() - state["last_log"] > 2:
            state["last_log"] = time.perf_counter()
            print(status)

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(2)
    print("오버레이 실행 중: F8 표시 on/off, F9 그룹 전환, F10 디버그, Esc 종료")
    app.exec()
    if pool is not None:
        pool.shutdown(cancel_futures=True)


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
        cfg["capture"]["region"] = "drag"
    if args.source == "screen":
        run_screen(cfg, group)
    else:
        from debug_view import run

        run(args.source, cfg, group, args.save, not args.no_gui)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # exe 에서 검색 작업 프로세스가 main 을 다시 실행하지 않게
    main()
