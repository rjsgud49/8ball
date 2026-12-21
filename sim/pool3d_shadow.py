"""위에서 봐도 보이는 부드러운 그림자: 공 둘레 + 쿠션 날 안쪽 천.
pooltool 의 공 그림자는 공보다 작아 위에서는 가려지고, 쿠션은 그림자가 없는 데다 천과 색이 같아 경계가 안 보임."""
from __future__ import annotations

import functools
import math

import numpy as np

BALL = ((0.0, 0.55), (0.9, 0.55), (1.25, 0.3), (1.8, 0.0))  # (공 반지름 배수, 진하기)
BALL_SHIFT = 0.18  # 공 반지름 배수만큼 비스듬히 → 공이 떠 보이지 않고 입체로 보임
CUSHION = ((0.0, 0.6), (0.012, 0.35), (0.045, 0.0))  # (쿠션 날에서 거리 m, 진하기)
Z = 0.0006  # 천과 겹쳐 깜빡이지 않게 띄운 높이 (m)


def _mesh(quads):
    """[(점 4개, 진하기 4개)] → 검은 반투명 면."""
    from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
                              NodePath, TransparencyAttrib)

    data = GeomVertexData("shadow", GeomVertexFormat.getV3c4(), Geom.UHStatic)
    v, c = (GeomVertexWriter(data, k) for k in ("vertex", "color"))
    tri = GeomTriangles(Geom.UHStatic)
    for i, (points, alphas) in enumerate(quads):
        for p, a in zip(points, alphas):
            v.addData3(p[0], p[1], Z)
            c.addData4(0, 0, 0, a)
        tri.addVertices(4 * i, 4 * i + 1, 4 * i + 2)
        tri.addVertices(4 * i, 4 * i + 2, 4 * i + 3)
    geom = Geom(data)
    geom.addPrimitive(tri)
    node = GeomNode("soft_shadow")
    node.addGeom(geom)
    np_ = NodePath(node)
    np_.setLightOff()
    np_.setTwoSided(True)
    np_.setTransparency(TransparencyAttrib.MAlpha)
    np_.setDepthWrite(False)
    return np_


def _fan(center, a0: float, a1: float, steps: int, rings):
    """center 둘레 a0~a1(라디안) 부채꼴. rings = (거리, 진하기)."""
    d = [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(a0, a1, steps + 1)]
    return [((center + r0 * p, center + r1 * p, center + r1 * q, center + r0 * q), (k0, k1, k1, k0))
            for p, q in zip(d, d[1:]) for (r0, k0), (r1, k1) in zip(rings, rings[1:])]


@functools.cache
def _ball(R: float):
    return _mesh(_fan(np.array([1.0, -1.0]) * BALL_SHIFT * R, 0, 2 * math.pi, 32, [(r * R, k) for r, k in BALL]))


def outline(table, seg) -> list[tuple]:
    """긴 쿠션 하나의 윤곽: 한쪽 포켓 입구 면 → 둥근 모서리 → 날 → 둥근 모서리 → 반대쪽 입구 면. [(점, 바깥 방향)]"""
    p, q = np.array(seg.p1[:2]), np.array(seg.p2[:2])
    n = np.array([p[1] - q[1], q[0] - p[0]]) / np.linalg.norm(q - p)
    if n @ (np.array(table.center[:2]) - p) < 0:
        n = -n
    ends = [np.array(e[:2]) for s in table.cushion_segments.linear.values() for e in (s.p1, s.p2)]
    sides = []
    for tip in (p, q):
        arc = min(table.cushion_segments.circular.values(), key=lambda c: abs(np.hypot(*(tip - c.center[:2])) - c.radius)
                  + np.hypot(*(tip - c.center[:2])))
        c, r = np.array(arc.center[:2]), arc.radius
        # 입구 면 = 이 모서리 원에 닿으면서 날이 아닌 직선. ends 는 [시작, 끝] 이 번갈아 있음
        k = min((k for k, e in enumerate(ends) if np.hypot(*(e - tip)) > 1e-3), key=lambda k: abs(np.hypot(*(ends[k] - c)) - r))
        a0 = math.atan2(*n[::-1])
        turn = math.atan2(*(ends[k] - c)[::-1]) - a0
        turn = (turn + math.pi) % (2 * math.pi) - math.pi
        d = [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(a0, a0 + turn, 9)]
        sides.append([(c + r * v, v) for v in d] + [(ends[k ^ 1], d[-1])])
    return sides[0][::-1] + sides[1]


def cushion_quads(table) -> list:
    """쿠션마다 윤곽을 따라 바깥으로 옅어지는 띠 + 쿠션 밑은 전부 어둡게 (날이 천보다 높아 비스듬히 보면 밑이 보임)."""
    quads = []
    for seg in table.cushion_segments.linear.values():
        if np.hypot(*(seg.p2 - seg.p1)[:2]) < 0.2:  # 포켓 입구의 짧은 면은 outline 이 이어 붙임
            continue
        line = outline(table, seg)
        first, k = line[0][0], CUSHION[0][1]
        for (p, n), (q, m) in zip(line, line[1:]):
            quads.append(((first, p, q, q), (k,) * 4))
            quads += [((p + r0 * n, p + r1 * n, q + r1 * m, q + r0 * m), (k0, k1, k1, k0))
                      for (r0, k0), (r1, k1) in zip(CUSHION, CUSHION[1:])]
    return quads


def install() -> None:
    from pooltool.objects.ball.render import BallRender
    from pooltool.objects.table.render import TableRender

    init_shadow, init_table = BallRender.init_shadow, TableRender.init_table

    def new_shadow(self):
        node = init_shadow(self)
        _ball(self._ball.params.R).copyTo(node)
        return node

    def new_table(self):
        init_table(self)
        quads = cushion_quads(self._table)
        if quads:
            _mesh(quads).reparentTo(self.nodes["table"])

    BallRender.init_shadow, TableRender.init_table = new_shadow, new_table
