import numpy as np

from balls import Ball
from config import load_config
from planner import plan, targets
from table import Table

R = 12.7


def table():
    corners = np.array([[0, 0], [1000, 0], [1000, 500], [0, 500]], np.float32)
    pockets = np.array([[0, 0], [1000, 0], [1000, 500], [0, 500], [500, 0], [500, 500]], np.float32)
    s = 0.7071
    dirs = np.array([[-s, -s], [s, -s], [s, s], [-s, s], [0, -1], [0, 1]], np.float32)
    return Table(corners, pockets, np.zeros((1, 1), np.uint8), dirs)


def ball(x, y, n):
    kind = "cue" if n == 0 else "eight" if n == 8 else "solid" if n < 8 else "stripe"
    return Ball(x, y, R, kind, n, 1.0)


def test_straight_shot_to_side_pocket_ranks_first():
    balls = [ball(500, 400, 0), ball(500, 200, 3)]  # 큐볼-3번-위 중간 포켓 일직선
    best = plan(balls, table(), "solid", load_config())[0]
    assert (best.number, best.pocket_index) == (3, 4)
    assert best.cut < 0.01
    assert np.allclose(best.ghost, (500, 200 + 2 * R))
    assert 0 < best.power <= 1


def test_blocked_paths_are_excluded():
    # 3번 → 위 중간 포켓 경로를 11번이 막음, 큐볼 → 고스트볼 경로는 열려 있음
    balls = [ball(500, 400, 0), ball(500, 200, 3), ball(500, 100, 11)]
    assert all(s.pocket_index != 4 or s.number != 3 for s in plan(balls, table(), "solid", load_config()))
    # 큐볼과 3번 사이에 9번 → 큐볼이 고스트볼까지 못 감
    balls = [ball(500, 400, 0), ball(500, 200, 3), ball(500, 300, 9)]
    assert not any(s.number == 3 and s.pocket_index == 4 for s in plan(balls, table(), "solid", load_config()))


def test_cut_limit_and_group_and_eight():
    cfg = load_config()
    balls = [ball(100, 250, 0), ball(500, 250, 9), ball(800, 250, 2)]
    for s in plan(balls, table(), "stripe", cfg):
        assert s.number == 9 and s.cut <= cfg["planner"]["max_cut_angle"]
    assert [balls[i].number for i in targets(balls, "solid")] == [2]
    only_eight = [ball(100, 250, 0), ball(500, 250, 8), ball(800, 250, 2)]
    assert [only_eight[i].number for i in targets(only_eight, "stripe")] == [8]  # 스트라이프 다 넣음 → 8번


def test_no_cue_no_shots():
    assert plan([ball(500, 200, 3)], table(), "solid", load_config()) == []
