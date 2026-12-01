import numpy as np
import pytest

from geometry import cut_angle, entry_angle, entry_penalty, ghost_ball, path_blocked

R = 10.0


def test_ghost_ball_is_2r_behind_object_away_from_pocket():
    g = ghost_ball((100, 100), (300, 100), R)
    assert np.allclose(g, (80, 100))
    g = ghost_ball((0, 0), (30, 40), R)  # 대각선: 단위벡터 (0.6, 0.8)
    assert np.allclose(g, (-12, -16))


def test_cut_angle_straight_and_cut():
    obj, pocket = np.array([100.0, 100]), np.array([300.0, 100])
    g = ghost_ball(obj, pocket, R)
    assert cut_angle((0, 100), g, obj, pocket) == pytest.approx(0, abs=1e-6)
    # 큐볼이 고스트볼 바로 위에서 수직으로 내려오면 90°
    assert cut_angle((g[0], g[1] - 200), g, obj, pocket) == pytest.approx(90, abs=1e-6)
    assert cut_angle((g[0] - 100, g[1] - 100), g, obj, pocket) == pytest.approx(45, abs=1e-6)


def test_path_blocked_by_ball_near_line():
    balls = np.array([[50.0, 0], [50.0, 25], [200.0, 0]])
    assert path_blocked((0, 0), (100, 0), balls, R)                   # 0번이 정확히 경로 위
    assert not path_blocked((0, 0), (100, 0), balls, R, exclude=(0,))  # 0번 제외, 1번은 25 > 2r 떨어짐
    assert path_blocked((0, 0), (100, 0), balls[[1]], 13)               # r=13 이면 25 < 26 → 막힘
    assert not path_blocked((0, 0), (100, 0), balls[[2]], R)            # 끝점 너머 공은 무관
    assert not path_blocked((0, 0), (100, 0), np.empty((0, 2)), R)


def test_entry_angle_and_penalty():
    assert entry_angle((0, 0), (10, 10), (0.7071, 0.7071)) == pytest.approx(0, abs=1e-3)
    assert entry_angle((0, 10), (10, 10), (0.7071, 0.7071)) == pytest.approx(45, abs=1e-3)
    assert entry_penalty(20, 30, 60) == 0
    assert entry_penalty(45, 30, 60) == pytest.approx(0.5)
    assert entry_penalty(61, 30, 60) is None
