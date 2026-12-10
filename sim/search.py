"""스핀 시뮬로 샷 고르기: planner 상위 샷마다 파워 × 당점(끌어/가운데/밀어)을 돌려 보고
목적구가 의도대로 들어가고(먼저 맞고, 스크래치 없음) 다음 샷이 가장 쉬운 큐볼 자리를 남기는 조합을 고름.
입력은 피클 가능한 단순 값이라 별도 프로세스에서 돌릴 수 있음 (오버레이 FPS 에 영향 없게)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from balls import Ball  # noqa: E402
from planner import plan  # noqa: E402
from sim.spin import Params, SpinSim  # noqa: E402
from table import Table  # noqa: E402

HEIGHTS = {-0.35: "끌어치기", 0.0: "가운데", 0.35: "밀어치기"}


def _table(corners, pockets, dirs) -> Table:
    return Table(np.asarray(corners, np.float32), np.asarray(pockets, np.float32), np.zeros((1, 1), np.uint8),
                 np.asarray(dirs, np.float32))


def advise(balls: list[tuple], corners, pockets, dirs, group: str, cfg: dict) -> dict | None:
    """balls: [(x, y, r, kind, number)]. 반환: 가장 좋은 샷의 {number, pocket, direction, power, height, label, cue_end, value}
    + dead: 어떤 파워/당점으로도 안 들어간 planner 샷 [(번호, 포켓, 경로 점 수)]. 정지 상태로는 안 보이는 실패
    (맞은 뒤 튕긴 큐볼/다른 공이 목적구 길을 막음, 키스, 스크래치)를 시뮬로 걸러냄. 들어가는 샷이 없으면 number=None."""
    table = _table(corners, pockets, dirs)
    bl = [Ball(x, y, r, k, n, 1.0) for x, y, r, k, n in balls]
    cue_i = next((i for i, b in enumerate(bl) if b.kind == "cue"), None)
    if cue_i is None:
        return None
    r = float(np.median([b.r for b in bl]))
    prm = Params.from_cfg(cfg)
    ids = {i: (0 if i == cue_i else i + 1) for i in range(len(bl))}  # 시뮬 id: 큐볼 0 (번호 인식이 겹쳐도 안전)
    best, dead = None, []
    for s in plan(bl, table, group, cfg)[: cfg["search"]["top_shots"]]:
        oi = next(i for i, b in enumerate(bl) if b.number == s.number and np.allclose(b.pos, s.obj_path[0], atol=1))
        direction = s.cue_path[1] - s.cue_path[0]
        made = False
        for pw in (s.power * 0.7, s.power, min(s.power * 1.4, 1.0)):
            for h, label in HEIGHTS.items():
                sim = SpinSim({ids[i]: (b.x, b.y) for i, b in enumerate(bl)}, table.corners, table.pockets, r, prm)
                sim.strike(direction, pw, height=h)
                sim.run()
                if sim.first_hit != ids[oi] or ids[oi] not in sim.potted or 0 in sim.potted:
                    continue
                made = True
                end = sim.positions()
                rest = [Ball(*end[ids[i]], b.r, b.kind, b.number, 1.0) for i, b in enumerate(bl) if ids[i] in end]
                nxt = plan(rest, table, group, cfg)
                # 다음 샷 점수 + 칠 수 있는 공 가짓수 (한 공만 남기는 자리보다 여러 공을 노릴 수 있는 자리 = 연속으로 넣기 쉬움)
                value = (nxt[0].score + cfg["search"]["w_options"] * len({n.number for n in nxt})) if nxt else -1.0
                if best is None or value > best["value"]:
                    best = {"number": s.number, "pocket": s.pocket_index, "direction": direction.tolist(),
                            "power": round(float(pw), 2), "height": h, "label": label,
                            "cue_end": end[0].tolist(), "value": round(float(value), 3)}
        if not made:
            dead.append((s.number, s.pocket_index, len(s.obj_path)))
    return {**(best or {"number": None}), "dead": dead}
