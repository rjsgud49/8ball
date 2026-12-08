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


def test_bank_route_reflects_off_cushion_inset_by_radius():
    from geometry import bank_routes

    t = table()
    routes = bank_routes((300, 300), (1000, 500), t.corners, t.pockets, R)  # 오른쪽 아래 포켓, 위 쿠션 뱅크
    top = [path for _, path in routes if abs(path[1][1] - R) < 1e-6]
    assert len(top) == 1
    obj, hit, pocket = top[0]
    v_in, v_out = hit - obj, pocket - hit
    assert np.isclose(v_in[0] / v_in[1], -v_out[0] / v_out[1])  # 입사각 = 반사각


def test_two_cushion_route_reflects_twice():
    from geometry import bank_routes

    t = table()
    routes = bank_routes((300, 300), (1000, 500), t.corners, t.pockets, R, max_banks=2)
    two = [path for _, path in routes if len(path) == 4]
    assert two
    for obj, h1, h2, pocket in two:
        for a, h, b in ((obj, h1, h2), (h1, h2, pocket)):  # 각 접점에서 입사각 = 반사각 (쿠션은 축 정렬)
            v_in, v_out = h - a, b - h
            on_horizontal = min(abs(h[1] - R), abs(h[1] - (500 - R))) < 1e-6
            i, j = (0, 1) if on_horizontal else (1, 0)
            assert np.isclose(v_in[i] / v_in[j], -v_out[i] / v_out[j])
    assert not [p for _, p in bank_routes((300, 300), (1000, 500), t.corners, t.pockets, R) if len(p) == 4]


def test_planner_offers_bank_when_direct_is_blocked():
    cfg = load_config()
    cfg["planner"]["top_n"] = 50
    # 3번 → 위 중간 포켓 직선을 11번이 막음. 쿠션(아래) 뱅크 말고 다른 경로도 막히게 큐볼은 옆에
    balls = [ball(300, 250, 0), ball(500, 250, 3), ball(500, 120, 11)]
    shots = plan(balls, table(), "solid", cfg)
    banks = [s for s in shots if s.number == 3 and len(s.obj_path) == 3]
    assert banks, [(s.pocket_index, len(s.obj_path)) for s in shots]
    cfg["planner"]["bank_shots"] = False
    assert all(len(s.obj_path) == 2 for s in plan(balls, table(), "solid", cfg))


def test_shot_along_rail_that_hits_cushion_or_jaw_is_excluded():
    from geometry import cushion_segments, reaches_pocket

    t = table()
    cush = cushion_segments(t.corners, t.pockets, R, 3 * R, 2.1 * R)
    assert len(cush) == 6  # 긴 변 2개는 중간 포켓에서 끊김
    # 위 쿠션에 바짝 붙은 공(중심이 쿠션에서 1.5r) → 먼 왼쪽 위 코너: 입구 한참 전에 공 두께가 쿠션에 걸림
    assert not reaches_pocket((400, 1.5 * R), (0, 0), cush, R)
    # 쿠션을 따라 거의 평행하게 가다 코너 모서리(조)에 걸림
    assert not reaches_pocket((400, 1.05 * R), (0, 0), cush, R)
    # 테이블 가운데에서 코너로, 정면으로 중간 포켓으로는 문제없음
    assert reaches_pocket((400, 250), (0, 0), cush, R)
    assert reaches_pocket((500, 250), (500, 0), cush, R)
    # 중간 포켓에 아주 비스듬히 → 조에 걸림
    assert not reaches_pocket((150, 40), (500, 0), cush, R)
    # 플래너: 쿠션에 붙은 공 → 중간 포켓 직선은 입구 어느 점을 노려도 조에 걸림
    balls = [ball(100, 250, 0), ball(150, 1.5 * R, 3)]
    assert not any(s.number == 3 and s.pocket_index == 4 and len(s.obj_path) == 2
                   for s in plan(balls, t, "solid", load_config()))
    # 같은 공 → 가까운 코너는 입구 안쪽 끝을 노리면 들어감 (레일 샷)
    balls = [ball(400, 60, 0), ball(150, 1.5 * R, 3)]
    assert any(s.number == 3 and s.pocket_index == 0 for s in plan(balls, t, "solid", load_config()))
