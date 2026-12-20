"""pooltool 8볼 AI 상대. 후보 샷(공 × 포켓 × 파워 × 당점)을 pooltool 물리 + 8볼 규칙 그대로 미리 쳐 보고 고름.
학습: 실제로 친 샷 결과를 (포켓 종류 | 커트 15° 구간 | 거리 0.5m 구간) 별 성공률로 out/pool3d_ai.json 에 쌓아
다음 선택에 곱함 → 판을 거듭할수록 자기 실수(조준 오차)에 강한 샷을 고르게 됨. 승패도 기록.
오버레이(config.yaml) 와는 완전히 별개.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pooltool as pt
from pooltool.ai.pot.core import (
    calc_cut_angle,
    calc_potting_angle,
    calc_shadow_ball_center,
    get_potting_point,
    viable_pockets,
)
from pooltool.config import settings
from pooltool.constants import on_table as ON_TABLE
from pooltool.evolution.engine import SimulationEngine
from pooltool.ruleset.datatypes import BallInHandOptions
from pooltool.ruleset.utils import head_string

from sim.pool3d_cue import min_elevation

STATS = Path(__file__).resolve().parent.parent / "out" / "pool3d_ai.json"
SPEEDS = (1.5, 2.5, 4.0)   # 큐 속도 (m/s)
SPINS = (0.0, -0.3, 0.3)   # 당점 높이 b (끌어/밀어)


@dataclass
class Decision:
    action: pt.ai.action.Action
    ball_call: str | None
    pocket_call: str | None
    cue_xy: tuple[float, float] | None  # 공 프리로 옮길 자리 (None = 그대로)
    cat: str | None                     # 학습 단위 (None = 브레이크/세이프티: 기록 안 함)
    note: str
    balls: dict | None = None           # 네트워크 상대: 치기 직전 공 위치 (sim/pool3d_net.snapshot)


def on_table(system, bid: str) -> bool:
    return system.balls[bid].state.s in ON_TABLE  # 포켓·테이블 밖이 아닌 공


def copy_game(game):
    """pooltool 1.0.0 의 EightBall.copy() 는 미구현 → 깊은 복사 (AI 객체는 공유)."""
    return copy.deepcopy(game, {id(p.ai): p.ai for p in game.players if p.ai is not None})


def category(pocket_id: str, cut: float, dist: float) -> str:
    return f"{'side' if pocket_id.endswith('c') else 'corner'}|{int(cut // 15)}|{int(dist // 0.5)}"


class PoolAI:
    def __init__(self, noise_deg: float = 0.5, path: Path | None = STATS, seed: int | None = None) -> None:
        self.noise, self.path = noise_deg, path
        self.rng = np.random.default_rng(seed)
        self.data = {"shots": {}, "games": {"won": 0, "lost": 0}}
        if path is not None and path.exists():
            try:
                self.data.update(json.loads(path.read_text(encoding="utf-8")))
            except ValueError:  # 저장 중에 꺼져 잘린 파일 → 새로 시작
                print(f"AI 학습 기록을 읽지 못해 새로 시작: {path}", flush=True)

    # --- 학습 ---
    def rate(self, cat: str) -> float:
        made, tried = self.data["shots"].get(cat, (0, 0))
        return (made + 1) / (tried + 2)  # 베타(1,1) 사전: 처음엔 0.5

    def record(self, cat: str | None, success: bool) -> None:
        if cat is not None:
            made, tried = self.data["shots"].get(cat, (0, 0))
            self.data["shots"][cat] = (made + int(success), tried + 1)
        self.save()

    def record_game(self, won: bool) -> None:
        self.data["games"]["won" if won else "lost"] += 1
        self.save()

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
            try:
                tmp.replace(self.path)  # 쓰는 중에 꺼져도 원래 파일은 온전함
            except PermissionError:  # 백신 등이 잠깐 잡고 있음 → 다음 샷에 다시 저장
                pass

    # --- 판단 ---
    def _try(self, system, game, ball: str, pocket: str | None, V0: float, phi: float, b: float):
        s = system.copy()
        s.cue.set_state(V0=V0, phi=phi, theta=min_elevation(s, phi, b), a=0.0, b=b, cue_ball_id="cue")
        # 게임과 같은 물리로 미리 쳐 봐야 예측이 실제와 맞음
        pt.simulate(s, inplace=True, engine=SimulationEngine(is_3d=settings.gameplay.three_dimensional))
        g = copy_game(game)
        g.shot_constraints.ball_call, g.shot_constraints.pocket_call = ball, pocket
        g.process_shot(s)
        return s, g.shot_info

    def _targets(self, system, game) -> list[str]:
        ids = [b for b in game.shot_constraints.hittable if b in system.balls and on_table(system, b)]
        if game.shot_constraints.ball_in_hand is BallInHandOptions.BEHIND_LINE:  # 헤드라인 안쪽 공을 먼저 맞히면 반칙
            ids = [b for b in ids if system.balls[b].xyz[1] >= head_string(system)] or ids
        return ids

    def _ease(self, system, game, ids: list[str]) -> float:
        """현재 큐볼 자리에서 칠 수 있는 (공, 포켓) 중 가장 쉬운 것 (클수록 쉬움)."""
        cue, balls = system.balls["cue"], [b for b in system.balls.values() if b.state.s in ON_TABLE]
        best = 0.0
        for bid in ids:
            for _, prec in viable_pockets(cue, system.balls[bid], system.table, balls)[:1]:
                best = max(best, 1.0 / (1.0 + prec))
        return best

    def _place(self, system, game) -> tuple[float, float]:
        """공 프리: 무작위 자리 중 가장 쉬운 샷이 나오는 곳 (헤드라인 뒤 규칙이면 그 안에서)."""
        t, R = system.table, system.balls["cue"].params.R
        others = [b.state.rvw[0][:2] for k, b in system.balls.items() if k != "cue" and b.state.s in ON_TABLE]
        best, best_e = None, -1.0
        ids = self._targets(system, game)
        far = head_string(system) if game.shot_constraints.ball_in_hand is BallInHandOptions.BEHIND_LINE else t.l - R
        for _ in range(40):
            xy = (self.rng.uniform(R, t.w - R), self.rng.uniform(R, far))
            if any(np.hypot(xy[0] - o[0], xy[1] - o[1]) < 2.05 * R for o in others):
                continue
            system.balls["cue"].state.rvw[0] = (*xy, R)
            e = self._ease(system, game, ids)
            if e > best_e:
                best, best_e = xy, e
        return best

    def decide(self, system, game) -> Decision:
        system = system.copy()
        cons = game.shot_constraints
        cue_xy = None
        if getattr(game, "breaking", False):
            # 7 m/s 면 3D 물리에서 공이 자주 테이블 밖으로 튐 → 5.5
            ids = [b for b in system.balls if b != "cue" and on_table(system, b)]
            head = min(ids, key=lambda b: np.hypot(*(system.balls[b].xyz[:2] - system.balls["cue"].xyz[:2])))
            return Decision(self._noisy(system, 5.5, pt.aim.at_ball(system, head), 0.0), None, None, None, None, "break")
        if cons.ball_in_hand in (BallInHandOptions.ANYWHERE, BallInHandOptions.BEHIND_LINE):
            cue_xy = self._place(system, game)
            if cue_xy is not None:
                system.balls["cue"].state.rvw[0] = (*cue_xy, system.balls["cue"].params.R)
        ids = self._targets(system, game)
        cue = system.balls["cue"]
        balls = [b for b in system.balls.values() if b.state.s in ON_TABLE]
        cands = []  # (사전 점수, 공, 포켓, phi, cat)
        for bid in ids:
            ob = system.balls[bid]
            for pid, _ in viable_pockets(cue, ob, system.table, balls)[:2]:
                pocket = system.table.pockets[pid]
                ghost = calc_shadow_ball_center(ob, system.table, pocket)
                cut = float(calc_cut_angle(cue.xyz[:2], ghost, get_potting_point(ob, system.table, pocket)))
                dist = float(np.hypot(*(np.asarray(ghost)[:2] - cue.xyz[:2])))
                cat = category(pid, cut, dist)
                prior = self.rate(cat) * (1 - cut / 90)
                cands.append((prior, bid, pid, calc_potting_angle(cue, ob, system.table, pocket), cat))
        cands.sort(key=lambda c: -c[0])
        best, fallback = None, None
        for k, (prior, bid, pid, phi, cat) in enumerate(cands[:6]):
            for V0 in SPEEDS:
                for b in SPINS if k < 2 else SPINS[:1]:
                    s, info = self._try(system, game, bid, pid, V0, phi, b)
                    if not info.legal:
                        continue
                    won = info.game_over and info.winner is not None and info.winner.name == game.active_player.name
                    if info.game_over and not won:
                        continue
                    if fallback is None:
                        fallback = (V0, phi, b, bid, pid)
                    if info.turn_over and not won:
                        continue
                    base = self.rate(cat) + (10 if won else 0)
                    if best is not None and base + 0.3 <= best[0]:  # 다음 샷이 아무리 쉬워도(_ease ≤ 1) 못 이김 → 계산 생략
                        continue
                    rest = [x for x in ids if x != bid and on_table(s, x)] or ["8"] * on_table(s, "8")
                    value = base + 0.3 * self._ease(s, game, rest)
                    if best is None or value > best[0]:
                        best = (value, V0, phi, b, bid, pid, cat)
        if best is not None:
            _, V0, phi, b, bid, pid, cat = best
            return Decision(self._noisy(system, V0, phi, b), bid, pid, cue_xy, cat, f"{bid} -> {pid}")
        if fallback is not None:  # 넣는 샷은 없지만 반칙 아님
            V0, phi, b, bid, pid = fallback
            return Decision(self._noisy(system, V0, phi, b), bid, pid, cue_xy, None, "safety")
        return self.fallback(system, game, ids, cue_xy)

    def fallback(self, system, game, ids: list[str] | None = None, cue_xy=None) -> Decision:
        """넣을 샷도 반칙 없는 샷도 못 찾았을 때 (또는 판단 오류): 칠 수 있는 공 중 가장 가까운 것을 맞힘."""
        cue = system.balls[system.cue.cue_ball_id].xyz[:2]
        ids = ids or self._targets(system, game) or [b for b in system.balls
                                                     if b != system.cue.cue_ball_id and on_table(system, b)]
        bid = min(ids, key=lambda b: np.hypot(*(system.balls[b].xyz[:2] - cue)))
        return Decision(self._noisy(system, 2.0, pt.aim.at_ball(system, bid), 0.0), bid, next(iter(system.table.pockets), None),
                        cue_xy, None, "hit something")

    def _noisy(self, system, V0: float, phi: float, b: float):
        V0, phi = float(V0 * (1 + self.rng.normal(0, 0.03))), float(phi + self.rng.normal(0, self.noise))
        return pt.ai.action.Action(V0=V0, phi=phi, theta=min_elevation(system, phi, b), a=0.0, b=float(b))
