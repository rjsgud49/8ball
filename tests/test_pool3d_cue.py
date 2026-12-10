"""AI 큐가 쿠션·공·레일을 뚫지 않는지: 큐 축을 따라가며 실제로 안 겹치는지 검사."""
import math

import numpy as np
import pytest

pt = pytest.importorskip("pooltool")

from sim.pool3d_cue import EDGE, RAIL, TRAY_TOP, min_elevation  # noqa: E402


def clearance(system, phi, b, theta):
    """큐 표면과 장애물 사이 가장 좁은 틈 (음수 = 뚫음)."""
    cue, spec, t = system.balls["cue"], system.cue.specs, system.table
    R, th = cue.params.R, math.radians(theta)
    back = -np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0])
    axis = back * math.cos(th) + np.array([0, 0, math.sin(th)])
    up = -back * math.sin(th) + np.array([0, 0, math.cos(th)])
    gap = 1.0
    for d in np.arange(R, R + spec.length, 0.002):
        p = cue.state.rvw[0] + axis * d + up * b * (R + spec.tip_radius)
        r = spec.shaft_radius_at_tip + (d - R) / spec.length * (spec.shaft_radius_at_butt - spec.shaft_radius_at_tip)
        out = max(-p[0], p[0] - t.w, -p[1], p[1] - t.l)
        if 0 <= out <= EDGE:
            gap = min(gap, p[2] - r - max(h for o, h in RAIL if o <= out))
        if t.l + EDGE <= p[1] <= t.l + EDGE + 0.08 and -EDGE <= p[0] <= t.w + EDGE:
            gap = min(gap, p[2] - r - TRAY_TOP)
        for k, o in system.balls.items():
            if k != "cue":
                gap = min(gap, np.linalg.norm(p - o.state.rvw[0]) - r - R)
    return gap


def test_cue_never_cuts_through():
    gt, table = pt.GameType.EIGHTBALL, pt.Table.default()
    system = pt.System(cue=pt.Cue.from_game_type(gt), table=table, balls=pt.get_rack(gt, table))
    R, rng, flat_hits = system.balls["cue"].params.R, np.random.default_rng(0), 0
    for _ in range(150):
        while True:  # 다른 공과 안 겹치는 자리
            xy = rng.uniform((R, R), (table.w - R, table.l - R))
            if all(np.hypot(*(xy - o.state.rvw[0][:2])) > 2.1 * R for k, o in system.balls.items() if k != "cue"):
                break
        system.balls["cue"].state.rvw[0] = (*xy, R)
        phi, b = rng.uniform(0, 360), rng.choice([-0.3, 0, 0.3])
        theta = min_elevation(system, phi, b)
        assert clearance(system, phi, b, theta) > -0.0015, (xy, phi, b, theta)
        flat_hits += clearance(system, phi, b, 0.0) < 0
    assert flat_hits > 50  # 예전처럼 눕혀 치면 실제로 뚫음 (검사가 의미 있음)


def test_open_table_stays_flat():
    gt, table = pt.GameType.EIGHTBALL, pt.Table.default()
    system = pt.System(cue=pt.Cue.from_game_type(gt), table=table, balls=pt.get_rack(gt, table))
    system.balls["cue"].state.rvw[0][:2] = (table.w / 2, table.l / 4)
    assert min_elevation(system, 90, 0.0) < 6  # 평범한 샷은 거의 눕힌 그대로
