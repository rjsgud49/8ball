"""로컬 8볼 대전: 나 vs AI (스핀 시뮬, 인터넷/외부 게임 없음).
  python sim/match.py                 # 보통 난이도
  python sim/match.py --level hard    # easy / normal / hard (AI 조준 실수 2° / 0.8° / 0.3°)
조작: 마우스 = 조준, 왼쪽 클릭 = 치기, 휠 또는 1~9,0 = 파워 10~100%, W/S = 밀어/끌어, A/D = 왼쪽/오른쪽 당점,
     공 프리(ball in hand)일 때 왼쪽 클릭 = 큐볼 놓기, R = 새 게임, Esc = 종료
규칙(간이 8볼): 브레이크 뒤 오픈 테이블, 처음 넣은 공으로 그룹 결정. 파울(스크래치, 아무것도 못 맞힘, 남의 공/8번 먼저 맞힘)
→ 상대 공 프리. 내 그룹 공을 넣으면 계속. 내 공을 다 넣은 뒤 8번을 파울 없이 넣으면 승리, 그 전에 넣거나 파울과 함께 넣으면 패배.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from balls import Ball  # noqa: E402
from config import load_config  # noqa: E402
from planner import plan  # noqa: E402
from sim.render import Layout, rack_balls, render  # noqa: E402
from sim.selfplay import _kind, lay_table  # noqa: E402
from sim.spin import Params, SpinSim  # noqa: E402

WIN = "8-ball vs AI (click shoot, wheel/1-0 power, W/S A/D spin, R new, Esc quit)"
LEVELS = {"easy": 2.0, "normal": 0.8, "hard": 0.3}
NAMES = ("YOU", "AI")


def group_of(n: int) -> str:
    return "solid" if 1 <= n <= 7 else "stripe" if 9 <= n <= 15 else ""


@dataclass
class State:
    turn: int = 0                                  # 0 = 나, 1 = AI
    groups: list = field(default_factory=lambda: [None, None])
    ball_in_hand: bool = False
    is_break: bool = True
    winner: int | None = None
    msg: str = ""


def judge(st: State, first_hit: int | None, potted: list[int], left: set[int]) -> State:
    """샷 결과 → 다음 상태. potted = 이번에 들어간 번호(들어간 순서), left = 샷 뒤 테이블에 남은 번호."""
    me, opp = st.turn, 1 - st.turn
    g = st.groups[me]
    before = left | set(potted)
    cleared = g is not None and not any(group_of(n) == g for n in before)  # 치기 전에 내 공을 다 넣었었음
    scratch = 0 in potted
    if st.is_break:
        bad_first = False
    elif first_hit is None:
        bad_first = True
    elif g is None:
        bad_first = first_hit == 8
    else:
        bad_first = (first_hit == 8) != cleared or (first_hit != 8 and group_of(first_hit) != g)
    foul = scratch or bad_first
    nxt = State(turn=me, groups=list(st.groups), is_break=False)
    if 8 in potted:
        win = cleared and not foul
        nxt.winner = me if win else opp
        nxt.msg = f"{NAMES[nxt.winner]} WINS" + ("" if win else f" ({NAMES[me]} potted the 8 {'with a foul' if cleared else 'early'})")
        return nxt
    objs = [n for n in potted if n not in (0, 8)]
    if g is None and objs and not st.is_break and not foul:
        g = group_of(objs[0])
        nxt.groups[me], nxt.groups[opp] = g, "stripe" if g == "solid" else "solid"
    if foul:
        nxt.turn, nxt.ball_in_hand = opp, True
        nxt.msg = f"FOUL by {NAMES[me]} ({'scratch' if scratch else 'no hit' if first_hit is None else 'wrong ball first'}) - ball in hand"
    elif any(g is None or group_of(n) == g for n in objs):
        nxt.msg = f"{NAMES[me]} continues"
    else:
        nxt.turn = opp
        nxt.msg = f"{NAMES[opp]}'s turn"
    return nxt


def plan_group(st: State) -> str:
    g = st.groups[st.turn]
    return "any" if g is None else g


def balls_of(pos: dict, r: float) -> list[Ball]:
    return [Ball(x, y, r, _kind(n), n, 1.0) for n, (x, y) in pos.items()]


def free_spot(pos: dict, xy, lay: Layout) -> bool:
    x0, y0, x1, y1 = lay.play
    x, y = xy
    if not (x0 + lay.r <= x <= x1 - lay.r and y0 + lay.r <= y <= y1 - lay.r):
        return False
    return all(np.hypot(x - bx, y - by) > 2.05 * lay.r for n, (bx, by) in pos.items() if n != 0)


def ai_place(pos: dict, st: State, lay: Layout, table, cfg: dict, rng: np.random.Generator) -> tuple[float, float]:
    """공 프리: 무작위 자리 중 1순위 샷 점수가 가장 높은 곳."""
    x0, y0, x1, y1 = lay.play
    best, best_sc = None, -1e9
    for _ in range(60):
        xy = (rng.uniform(x0 + lay.r, x1 - lay.r), rng.uniform(y0 + lay.r, y1 - lay.r))
        if not free_spot(pos, xy, lay):
            continue
        shots = plan(balls_of({**pos, 0: xy}, lay.r), table, plan_group(st), cfg)
        sc = shots[0].score if shots else -1.0
        if sc > best_sc:
            best, best_sc = xy, sc
    return best or (x0 + (x1 - x0) * 0.25, (y0 + y1) / 2)


def ai_shot(pos: dict, st: State, lay: Layout, table, cfg: dict, noise_deg: float,
            rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    """(방향, 파워, 당점 높이). planner 1순위 + 조준/파워 실수. 칠 샷이 없으면 내 공 가장 가까운 것에 세게 맞힘."""
    cue = np.array(pos[0])
    if st.is_break:
        head = min((n for n in pos if n), key=lambda n: np.hypot(*(np.array(pos[n]) - cue)))
        return np.array(pos[head]) - cue, 1.0, 0.0
    shots = plan(balls_of(pos, lay.r), table, plan_group(st), cfg)
    if shots:
        s = shots[0]
        d, pw, h = s.cue_path[1] - s.cue_path[0], s.power, 0.0
    else:
        g = st.groups[st.turn]
        legal = [n for n in pos if n and (group_of(n) == g if g else n != 8)] or [n for n in pos if n]
        n = min(legal, key=lambda n: np.hypot(*(np.array(pos[n]) - cue)))
        d, pw, h = np.array(pos[n]) - cue, 0.5, 0.0
    a = np.radians(rng.normal(0, noise_deg))
    d = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)])
    return d, float(np.clip(pw * (1 + rng.normal(0, 0.05)), 0.05, 1.0)), h


def aim_line(pos: dict, d: np.ndarray, r: float, lay: Layout) -> tuple[np.ndarray, np.ndarray | None]:
    """큐볼에서 d 방향으로: (처음 닿는 공의 고스트볼 중심 또는 쿠션 앞 끝점, 맞는 공 중심 또는 None)."""
    c = np.array(pos[0], float)
    d = d / max(np.hypot(*d), 1e-9)
    best_t, hit = 1e9, None
    for n, p in pos.items():
        if n == 0:
            continue
        m = np.array(p) - c
        t = m @ d
        h2 = m @ m - t * t
        if t > 0 and h2 < 4 * r * r:
            th = t - np.sqrt(4 * r * r - h2)
            if th < best_t:
                best_t, hit = th, np.array(p)
    if hit is None:
        x0, y0, x1, y1 = lay.play
        ts = [((x1 - r if d[0] > 0 else x0 + r) - c[0]) / d[0] if abs(d[0]) > 1e-9 else 1e9,
              ((y1 - r if d[1] > 0 else y0 + r) - c[1]) / d[1] if abs(d[1]) > 1e-9 else 1e9]
        return c + d * min(ts), None
    return c + d * best_t, hit


class Game:
    def __init__(self, cfg: dict, noise_deg: float, seed: int | None = None) -> None:
        self.cfg, self.noise = cfg, noise_deg
        self.lay = Layout()
        self.table = lay_table(self.lay)
        self.prm = Params.from_cfg(cfg)
        self.rng = np.random.default_rng(seed)
        self.mouse = np.array([640.0, 360.0])
        self.power, self.height, self.side = 0.5, 0.0, 0.0
        self.clicked = False
        self.new()

    def new(self) -> None:
        self.pos = {n: (x, y) for x, y, n in rack_balls(self.rng, self.lay)}
        self.st = State(msg="YOU break")

    def on_mouse(self, ev, x, y, flags, _param) -> None:
        self.mouse = np.array([x, y], float)
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.clicked = True
        elif ev == cv2.EVENT_MOUSEWHEEL:
            self.power = float(np.clip(self.power + (0.05 if flags > 0 else -0.05), 0.05, 1.0))

    def frame(self, pos: dict, aim: bool) -> np.ndarray:
        lay = self.lay
        W, H = lay.size
        img = render([(x, y, n) for n, (x, y) in pos.items() if 2 * lay.r < x < W - 2 * lay.r and 2 * lay.r < y < H - 2 * lay.r],
                     lay, seed=0, noise=0, ss=1)
        st = self.st
        if aim and 0 in pos and not st.ball_in_hand:
            c = np.array(pos[0])
            end, hit = aim_line(pos, self.mouse - c, lay.r, lay)
            cv2.line(img, tuple(map(int, c)), tuple(map(int, end)), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(img, tuple(map(int, end)), int(lay.r), (255, 255, 255), 1, cv2.LINE_AA)
            if hit is not None:  # 목적구가 갈 방향 = 고스트볼 → 목적구 중심선
                cv2.line(img, tuple(map(int, hit)), tuple(map(int, hit + 3 * (hit - end))), (0, 255, 255), 1, cv2.LINE_AA)
        if aim and st.ball_in_hand:
            ok = free_spot(pos, self.mouse, lay)
            cv2.circle(img, tuple(map(int, self.mouse)), int(lay.r), (255, 255, 255) if ok else (0, 0, 255), 2, cv2.LINE_AA)
        g = [x or "open" for x in st.groups]
        lines = [f"{NAMES[st.turn]} to shoot   YOU: {g[0]}   AI: {g[1]}",
                 f"power {self.power:.0%}   spin: height {self.height:+.1f} side {self.side:+.1f}", st.msg]
        for i, t in enumerate(lines):
            cv2.putText(img, t, (20, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        x0, _, x1, y1 = lay.play  # 파워 막대
        cv2.rectangle(img, (int(x0), int(y1 + 40)), (int(x0 + (x1 - x0) * self.power), int(y1 + 52)), (60, 200, 255), -1)
        return img

    def play_shot(self, d, power, height, side) -> bool:
        """실시간 재생. Esc 면 False."""
        sim = SpinSim(dict(self.pos), self.table.corners, self.table.pockets, self.lay.r, self.prm)
        sim.strike(d, power, side=side, height=height)
        while sim.moving() and sim.t < 30:
            t_next = sim.t + 1 / 60
            while sim.moving() and sim.t < t_next:
                sim.step()
            cv2.imshow(WIN, self.frame({n: tuple(p) for n, p in sim.positions().items()}, aim=False))
            if cv2.waitKey(16) == 27:
                return False
        self.pos = {n: tuple(p) for n, p in sim.positions().items()}
        self.st = judge(self.st, sim.first_hit, list(sim.potted), set(self.pos))
        if 0 not in self.pos:  # 스크래치: 일단 헤드 스폿에 두고 상대가 공 프리로 옮김
            x0, y0, x1, y1 = self.lay.play
            self.pos[0] = (x0 + (x1 - x0) * 0.25, (y0 + y1) / 2)
        return True

    def loop(self) -> None:
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, self.on_mouse)
        cv2.imshow(WIN, self.frame(self.pos, True))
        cv2.waitKey(1)
        if sys.platform == "win32":  # 오버레이/샷 기록이 이 창을 게임으로 보지 않게 캡처에서 제외 (watch.py 와 같음)
            import ctypes

            hwnd = ctypes.windll.user32.FindWindowW(None, WIN)
            if hwnd:
                ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)
        while True:
            st = self.st
            if st.winner is None and st.turn == 1:
                for _ in range(40):  # AI 생각하는 척 + 화면 갱신
                    cv2.imshow(WIN, self.frame(self.pos, False))
                    if cv2.waitKey(16) == 27:
                        return
                if st.ball_in_hand:
                    self.pos[0] = ai_place(self.pos, st, self.lay, self.table, self.cfg, self.rng)
                    st.ball_in_hand = False
                d, pw, h = ai_shot(self.pos, st, self.lay, self.table, self.cfg, self.noise, self.rng)
                if not self.play_shot(d, pw, h, 0.0):
                    return
                continue
            cv2.imshow(WIN, self.frame(self.pos, st.winner is None))
            k = cv2.waitKey(16)
            if k == 27:
                return
            if k in (ord("r"), ord("R")):
                self.new()
            elif ord("1") <= k <= ord("9") or k == ord("0"):
                self.power = 1.0 if k == ord("0") else (k - ord("0")) / 10
            elif k in (ord("w"), ord("W"), ord("s"), ord("S")):
                self.height = float(np.clip(self.height + (0.1 if k in (ord("w"), ord("W")) else -0.1), -0.5, 0.5))
            elif k in (ord("a"), ord("A"), ord("d"), ord("D")):
                self.side = float(np.clip(self.side + (0.1 if k in (ord("d"), ord("D")) else -0.1), -0.5, 0.5))
            if self.clicked and st.winner is None:
                self.clicked = False
                if st.ball_in_hand:
                    if free_spot(self.pos, self.mouse, self.lay):
                        self.pos[0] = tuple(self.mouse)
                        st.ball_in_hand = False
                elif not self.play_shot(self.mouse - np.array(self.pos[0]), self.power, self.height, self.side):
                    return
            self.clicked = False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=list(LEVELS), default="normal")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    Game(load_config(), LEVELS[args.level], args.seed).loop()
