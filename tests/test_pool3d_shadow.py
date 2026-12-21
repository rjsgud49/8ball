"""쿠션 그림자가 6개 쿠션 모두 테이블 안쪽 천 위에 놓이는지."""
import numpy as np
import pytest

pt = pytest.importorskip("pooltool")

from sim.pool3d_shadow import UNDER, cushion_quads  # noqa: E402


def test_cushion_shadow_inside_table():
    table = pt.Table.default()
    quads = cushion_quads(table)
    assert len(quads) == 6 * (3 + 2 * 8 * 2)  # 쿠션마다 띠 3겹 + 양 끝 부채꼴
    size = np.array([table.w, table.l])
    for points, alphas in quads:
        depth = np.array([min(*p, *(size - p)) for p in points])  # 쿠션 날에서 안쪽으로 거리
        assert (depth > -UNDER - 1e-3).all()
    edge = [a for points, alphas in quads for p, a in zip(points, alphas) if min(*p, *(size - p)) < -1e-3]
    assert edge and min(edge) == max(edge) == 0.6  # 날 밑은 가장 진하게
