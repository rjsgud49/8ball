"""스핀 물리: 실제 당구에서 알려진 현상이 나오는지."""
import time

import numpy as np

from sim.spin import SpinSim

R = 12.7
CORNERS = np.array([[0, 0], [1000, 0], [1000, 500], [0, 500]], float)
POCKETS = np.array([[0, 0], [1000, 0], [1000, 500], [0, 500], [500, 0], [500, 500]], float)


def sim(pos):
    return SpinSim(pos, CORNERS, POCKETS, R)


def angle(v):
    return np.degrees(np.arctan2(v[1], v[0]))


def test_center_hit_rolls_at_five_sevenths():
    s = sim({0: (100, 250)})
    s.strike((1, 0), 0.3)
    v0 = s.V[0, 0]
    while np.hypot(*(s.V[0] + R * np.array([s.W[0, 1], -s.W[0, 0]]))) > 1e-6:
        s.step()
    assert abs(s.V[0, 0] / v0 - 5 / 7) < 0.02


def _straight(height, power=0.4):
    # 위 중간 포켓으로 정면 샷: 목적구는 들어가서 되돌아오지 않음. 맞을 때 큐볼은 아직 미끄러지는 중
    s = sim({0: (500, 300), 1: (500, 300 - 8 * R)})
    s.strike((0, -1), power, height=height)
    s.run()
    assert 1 in s.potted and 0 not in s.potted
    return (300 - 6 * R) - s.positions()[0][1]  # 맞은 지점 기준 앞(+)/뒤(-)로 간 거리


def test_stun_draw_follow():
    # 가운데 당점: 6r 굴러가는 동안 천 마찰로 약간 윗회전이 생겨 조금 따라감 (손계산 ≈ 3.3r)
    assert 2 * R < _straight(0.0) < 5 * R
    assert abs(_straight(-0.05)) < 1 * R     # 스턴: 살짝 아래 당점이면 맞은 자리에 멈춤
    assert _straight(-0.4, 0.2) < -4 * R     # 끌어치기: 뒤로 돌아옴
    assert _straight(0.4, 0.12) > 4 * R      # 밀어치기: 앞으로 따라감 (세게 치면 목적구 따라 같은 포켓에 빠짐)


def test_right_english_rebounds_right():
    # 아래에서 위로(-y) 쿠션에 정면으로. 치는 사람 기준 오른쪽 = +x
    s = sim({0: (300, 250)})
    s.strike((0, -1), 0.3, side=0.4)
    while s.V[0, 1] < 0:
        s.step()
    for _ in range(200):
        s.step()
    assert s.V[0, 0] > 0.05 * abs(s.V[0, 1])  # 오른쪽으로 꺾여 나옴
    s = sim({0: (300, 250)})
    s.strike((0, -1), 0.3)
    while s.V[0, 1] < 0:
        s.step()
    assert abs(s.V[0, 0]) < 1e-6  # 회전 없으면 그대로 반사


def test_stun_cut_ninety_degree_rule_and_throw():
    # 30° 커트, 스턴: 큐볼과 목적구가 거의 직각으로 갈라지고, 목적구는 스로우로 중심선에서 큐 진행 쪽으로 약간 밀림
    obj = np.array([500.0, 250.0])
    cut = np.radians(30)
    contact_dir = np.array([np.cos(cut), np.sin(cut)])  # 목적구가 갈 중심선 방향
    ghost = obj - 2 * R * contact_dir
    cue = ghost - 6 * R * np.array([1.0, 0.0])
    s = sim({0: tuple(cue), 1: tuple(obj)})
    s.strike((1, 0), 0.5)
    while s.first_hit is None:
        s.step()
    for _ in range(3):
        s.step()
    sep = abs(angle(s.V[0]) - angle(s.V[1]))
    assert 80 < sep < 100
    throw = angle(s.V[1]) - np.degrees(cut)
    assert -5 < throw < 0  # 큐 진행 방향(+x, 즉 각도 감소 쪽)으로 0~5°


def test_straight_shot_pots_and_identifies_first_hit():
    s = sim({0: (500, 400), 3: (500, 200)})
    s.strike((0, -1), 0.5)
    s.run()
    assert s.potted.get(3) == 4 and s.first_hit == 3


def test_fast_enough():
    rng = np.random.default_rng(0)
    pos = {i: (rng.uniform(50, 950), rng.uniform(50, 450)) for i in range(16)}
    s = sim(pos)
    s.strike((1, 0.3), 1.0, side=0.2, height=0.2)
    t0 = time.perf_counter()
    s.run()
    assert time.perf_counter() - t0 < 3.0


def test_ball_slipping_through_corner_mouth_counts_as_potted():
    # 코너 입구로 레일과 나란히 들어가 포켓 원을 비켜 가도 테이블 밖으로 나가지 않고 포켓 처리
    s = sim({0: (300, 1.5 * R)})
    s.strike((-1, 0), 0.6)
    s.run()
    assert 0 in s.potted and 0 not in s.positions()
