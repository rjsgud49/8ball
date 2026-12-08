"""자가 학습 장면 보기: selfplay 와 같은 규칙(오픈 테이블, 1순위 샷 + 조준/파워 실수)으로 스핀 시뮬을 실시간 재생.
  python sim/watch.py            # 현재 config.yaml 설정
  python sim/watch.py --tuned    # out/tuned.json 의 학습된 값 적용
  Space 일시정지, N 다음 판, +/- 속도, Esc 종료
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from balls import Ball  # noqa: E402
from config import load_config  # noqa: E402
from planner import plan  # noqa: E402
from sim.render import Layout, random_balls, render  # noqa: E402
from sim.selfplay import _kind, lay_table  # noqa: E402
from sim.spin import Params, SpinSim  # noqa: E402

WIN = "self-play (Space pause, N next, +/- speed, Esc quit)"


def draw(lay: Layout, pos: dict, shot, text: list[str]) -> np.ndarray:
    W, H = lay.size  # 포켓 입구를 지나 테이블 밖으로 나간 공은 그리지 않음 (곧 포켓 판정)
    img = render([(x, y, n) for n, (x, y) in pos.items() if 2 * lay.r < x < W - 2 * lay.r and 2 * lay.r < y < H - 2 * lay.r],
                 lay, seed=0, noise=0, ss=1)
    if shot is not None:
        pts = [shot.cue_path[0], shot.cue_path[1]]
        cv2.line(img, tuple(map(int, pts[0])), tuple(map(int, pts[1])), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(map(int, shot.ghost)), int(lay.r), (255, 255, 255), 1, cv2.LINE_AA)
        for a, b in zip(shot.obj_path, shot.obj_path[1:]):
            cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (0, 255, 255), 2, cv2.LINE_AA)
    for i, t in enumerate(text):
        cv2.putText(img, t, (20, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuned", action="store_true")
    ap.add_argument("--noise", type=float, default=0.3, help="조준 실수 (도)")
    args = ap.parse_args()
    cfg = load_config()
    tuned = ROOT / "out" / "tuned.json"
    if args.tuned and tuned.exists():
        cfg["planner"].update(json.loads(tuned.read_text(encoding="utf-8"))["changed"])
    lay, table, prm = Layout(), lay_table(Layout()), Params.from_cfg(cfg)
    rng = np.random.default_rng()
    speed, games, total = 1.0, 0, 0
    cv2.namedWindow(WIN)
    cv2.imshow(WIN, draw(lay, {}, None, []))
    cv2.waitKey(1)
    if sys.platform == "win32":  # 오버레이가 이 창을 진짜 게임 테이블로 보고 샷 기록에 섞지 않게 캡처에서 제외
        import ctypes

        hwnd = ctypes.windll.user32.FindWindowW(None, WIN)
        if hwnd:
            ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)  # WDA_EXCLUDEFROMCAPTURE
    while True:
        pos = {n: (x, y) for x, y, n in random_balls(rng, lay)}
        made, end = 0, ""
        games += 1
        while not end:
            balls = [Ball(x, y, lay.r, _kind(n), n, 1.0) for n, (x, y) in pos.items()]
            shots = plan(balls, table, "any", cfg)
            if 0 not in pos or not shots:
                end = "칠 샷 없음" if 0 in pos else "스크래치"
                break
            s = shots[0]
            head = [f"game {games}  run {made}  avg {(total + made) / games:.2f}",
                    f"shot: {s.number} -> pocket {s.pocket_index}  cut {s.cut:.0f}  power {s.power:.0%}"
                    + (f"  {len(s.obj_path) - 2}-bank" if len(s.obj_path) > 2 else "")]
            for _ in range(int(40 / speed)):  # 조준선 잠깐 보여 주기
                cv2.imshow(WIN, draw(lay, pos, s, head))
                if cv2.waitKey(16) == 27:
                    return
            d = s.cue_path[1] - s.cue_path[0]
            a = np.radians(rng.normal(0, args.noise))
            d = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)])
            sim = SpinSim(dict(pos), table.corners, table.pockets, lay.r, prm)
            sim.strike(d, float(np.clip(s.power * (1 + rng.normal(0, 0.05)), 0.02, 1.0)))
            paused = False
            while sim.moving() and sim.t < 30:
                if not paused:
                    t_next = sim.t + speed / 60
                    while sim.moving() and sim.t < t_next:
                        sim.step()
                cv2.imshow(WIN, draw(lay, {n: tuple(p) for n, p in sim.positions().items()}, None, head))
                k = cv2.waitKey(16)
                if k == 27:
                    return
                if k == ord(" "):
                    paused = not paused
                elif k in (ord("+"), ord("=")):
                    speed = min(speed * 1.5, 8)
                elif k == ord("-"):
                    speed = max(speed / 1.5, 0.25)
                elif k in (ord("n"), ord("N")):
                    end = "skip"
                    break
            if end:
                break
            pos = {n: tuple(p) for n, p in sim.positions().items()}
            if sim.first_hit != s.number:
                end = "다른 공 먼저 맞음"
            elif 0 in sim.potted:
                end = "스크래치"
            elif s.number not in sim.potted:
                end = "안 들어감"
            else:
                made += 1
        total += made
        print(f"판 {games}: {made}개 연속 ({end})  평균 {total / games:.2f}", flush=True)
        for _ in range(45):
            cv2.imshow(WIN, draw(lay, pos, None, [f"game {games} end: run {made}", f"avg {total / games:.2f}"]))
            if cv2.waitKey(16) == 27:
                return


if __name__ == "__main__":
    main()
