"""쿠션 그림자가 포켓 입구의 꺾인 면까지 쿠션 윤곽을 빈틈없이 따라가는지."""
import numpy as np
import pytest

pt = pytest.importorskip("pooltool")

from pooltool.objects.table.collection import prebuilt_specs  # noqa: E402

from sim.pool3d import TABLE_8BALL  # noqa: E402
from sim.pool3d_shadow import cushion_quads, outline  # noqa: E402


def test_shadow_follows_whole_cushion():
    table = pt.Table.from_table_specs(prebuilt_specs(TABLE_8BALL))
    linear = list(table.cushion_segments.linear.values())
    long = [s for s in linear if np.hypot(*(s.p2 - s.p1)[:2]) > 0.2]
    used = set()
    for seg in long:
        line = outline(table, seg)
        pts, normals = np.array([p for p, _ in line]), np.array([n for _, n in line])
        assert (np.einsum("ij,ij->i", normals[1:], normals[:-1]) > 0.9).all()  # 방향이 튀지 않음 = 그림자가 안 튀어나옴
        for k, s in enumerate(linear):  # 이 윤곽이 양 끝을 다 지나는 면
            if all(np.hypot(*(pts - e[:2]).T).min() < 1e-3 for e in (s.p1, s.p2)):
                used.add(k)
    assert len(long) == 6 and used == set(range(len(linear)))  # 긴 쿠션 6 + 포켓 입구 면 12 전부
    assert all(0 <= a <= 0.6 for _, alphas in cushion_quads(table) for a in alphas)
