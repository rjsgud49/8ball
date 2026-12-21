"""위에서 봐도 보이는 부드러운 그림자: 공 둘레 + 쿠션 날 안쪽 천.
pooltool 의 공 그림자는 공보다 작아 위에서는 가려지고, 쿠션은 그림자가 없는 데다 천과 색이 같아 경계가 안 보임."""
from __future__ import annotations

import functools
import math

import numpy as np

BALL = ((0.0, 0.55), (0.9, 0.55), (1.25, 0.3), (1.8, 0.0))  # (공 반지름 배수, 진하기)
BALL_SHIFT = 0.18  # 공 반지름 배수만큼 비스듬히 → 공이 떠 보이지 않고 입체로 보임
CUSHION = ((0.0, 0.6), (0.012, 0.35), (0.045, 0.0))  # (쿠션 날에서 거리 m, 진하기)
UNDER = 0.03  # 날 밑으로 들어간 천도 어둡게 (m)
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


def cushion_quads(table) -> list:
    """긴 쿠션마다 날을 따라 안쪽으로 옅어지는 띠. 양 끝(포켓 입구)은 부채꼴로 둥글게 끝냄."""
    quads, center = [], np.array(table.center[:2])
    for seg in table.cushion_segments.linear.values():
        p, q = np.array(seg.p1[:2]), np.array(seg.p2[:2])
        length = np.linalg.norm(q - p)
        if length < 0.2:  # 포켓 입구의 짧은 면
            continue
        along = (q - p) / length
        n = np.array([-along[1], along[0]])
        if n @ (center - p) < 0:
            p, q, along, n = q, p, -along, -n
        rings = ((-UNDER, CUSHION[0][1]), *CUSHION)
        quads += [((p + r0 * n, p + r1 * n, q + r1 * n, q + r0 * n), (k0, k1, k1, k0))
                  for (r0, k0), (r1, k1) in zip(rings, rings[1:])]
        up = math.atan2(n[1], n[0])
        quads += _fan(p, up, up + math.pi / 2, 8, CUSHION) + _fan(q, up - math.pi / 2, up, 8, CUSHION)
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
