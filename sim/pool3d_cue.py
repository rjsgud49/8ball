"""큐대가 쿠션·테두리·다른 공·공 레일을 뚫지 않으려면 세워야 하는 최소 각도.
사람 큐는 pooltool(cue_avoid)이 쿠션과 공을 피해 줌 → 사람은 공 레일만 추가, AI 는 전부 여기서."""
from __future__ import annotations

import math

from pooltool.constants import on_table as ON_TABLE

# 7 Ft Showood 모델에서 잰 값 (m): 쿠션 코에서 바깥으로 거리 → 그 자리 높이
RAIL = ((0.0, 0.037), (0.02, 0.043), (0.153, 0.048))
EDGE = 0.153  # 쿠션 코 ~ 당구대 바깥 끝
TRAY_TOP = 0.072  # 공 레일(sim/pool3d_tray, y 가 큰 짧은 변 바깥)에서 가장 높은 곳
BACKSWING = 0.25


def _over(s: float, height: float, radius: float, lift: float) -> float:
    """수평 거리 s, 공 중심보다 height 높은 점을 굵기 radius 인 큐가 넘는 각도. lift = 당점 때문에 큐 축이 올라간 양."""
    d = math.hypot(s, height)
    return math.atan2(height, s) + math.asin(max(-1.0, min(1.0, (radius - lift) / d)))


def min_elevation(system, phi: float, b: float, tray_only: bool = False) -> float:
    """phi(도) 방향, 당점 높이 b 로 칠 때 필요한 큐 각도(도)."""
    cue, spec, table = system.balls[system.cue.cue_ball_id], system.cue.specs, system.table
    R = cue.params.R
    x, y = (float(v) for v in cue.state.rvw[0][:2])
    ux, uy = -math.cos(math.radians(phi)), -math.sin(math.radians(phi))  # 큐가 뻗는 쪽
    lift = b * (R + spec.tip_radius)
    reach = R + spec.length + BACKSWING

    def thick(s):
        k = min(max((s - R) / spec.length, 0), 1)
        return spec.shaft_radius_at_tip + k * (spec.shaft_radius_at_butt - spec.shaft_radius_at_tip)

    def leaves(out):  # 쿠션 코에서 out 만큼 넓힌 사각형을 벗어나는 거리
        return min([((table.w + out if ux > 0 else -out) - x) / ux] * (abs(ux) > 1e-9)
                   + [((table.l + out if uy > 0 else -out) - y) / uy] * (abs(uy) > 1e-9))

    need = [0.0]
    s = leaves(EDGE)
    if uy > 0 and s < reach and abs(y + s * uy - (table.l + EDGE)) < 1e-6:
        need.append(_over(s, TRAY_TOP - R, thick(s), lift))
    if not tray_only:
        for out, h in RAIL:
            s = max(leaves(out), 1e-3)
            if s < reach:
                need.append(_over(s, h - R, thick(s), lift))
        for bid, ball in system.balls.items():
            if bid == system.cue.cue_ball_id or ball.state.s not in ON_TABLE:
                continue
            dx, dy = float(ball.state.rvw[0][0]) - x, float(ball.state.rvw[0][1]) - y
            s, side = dx * ux + dy * uy, abs(dx * uy - dy * ux)
            wide = R + thick(s)
            if 0 < s < reach and side < wide:
                need.append(math.asin(max(-1.0, min(1.0, (math.sqrt(wide ** 2 - side ** 2) - lift) / s))))
    return min(math.degrees(max(need)), 85.0)


def install() -> None:
    """사람 큐: pooltool 이 구한 최소 각도에 공 레일도 반영."""
    from pooltool.ani.collision import CueAvoid
    from pooltool.ani.scene import visual

    collision_task = CueAvoid.collision_task

    def new_task(self, task):
        out = collision_task(self, task)
        system = visual.multisystem.active
        R = system.balls[system.cue.cue_ball_id].params.R
        b = self.avoid_nodes["cue_stick"].getZ() / (R + system.cue.specs.tip_radius)
        phi = self.avoid_nodes["cue_stick_focus"].getH() + 180
        self.min_theta = max(self.min_theta, min_elevation(system, phi, b, tray_only=True))
        return out

    CueAvoid.collision_task = new_task
