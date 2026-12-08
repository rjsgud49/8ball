"""스핀 물리를 교과서 공식(Leckie & Greenspan, Alciatore "The Illustrated Principles of Pool and Billiards")과 수치 비교."""
import numpy as np
import pytest

from sim.spin import BALL_R_M, G, SpinSim

R = 12.7
CORNERS = np.array([[0, 0], [2000, 0], [2000, 1000], [0, 1000]], float)  # 넉넉한 테이블 (쿠션/포켓에 안 닿게)
POCKETS = np.array([[0, 0], [2000, 0], [2000, 1000], [0, 1000], [1000, 0], [1000, 1000]], float)
PX = R / BALL_R_M  # px / m


def sim(pos):
    return SpinSim(pos, CORNERS, POCKETS, R)


def slip(s, i=0):
    return float(np.hypot(*(s.V[i] + R * np.array([s.W[i, 1], -s.W[i, 0]]))))


def angle(v):
    return np.degrees(np.arctan2(v[1], v[0]))


def test_sliding_distance_and_time():
    # 가운데 당점: 미끄럼 거리 d = 12 v0² / (49 μs g), 시간 t = 2 v0 / (7 μs g)
    s = sim({0: (100, 500)})
    s.strike((1, 0), 0.3)
    v0 = 0.3 * s.prm.v_max
    while slip(s) > 1e-6:
        s.step()
    mu = s.prm.mu_slide
    d = (s.P[0, 0] - 100) / PX
    assert d == pytest.approx(12 * v0 ** 2 / (49 * mu * G), rel=0.03)
    assert s.t == pytest.approx(2 * v0 / (7 * mu * G), rel=0.03)


def test_natural_roll_height_has_no_slip():
    # 당점 높이 2/5 r (공 높이 7/10) = 치자마자 구름
    s = sim({0: (100, 500)})
    s.strike((1, 0), 0.3, height=0.4)
    assert slip(s) < 1e-6 * np.hypot(*s.V[0])


def test_rolling_stop_distance():
    # 구름 정지 거리 = v² / (2 μr g)
    s = sim({0: (100, 500)})
    s.strike((1, 0), 0.05, height=0.4)
    v0 = 0.05 * s.prm.v_max
    s.run()
    d = (s.P[0, 0] - 100) / PX
    assert d == pytest.approx(v0 ** 2 / (2 * s.prm.mu_roll * G), rel=0.03)


def _hit(cut_deg, height, power=0.3, gap=2.0, ideal=False):
    """큐볼을 목적구 고스트볼 gap×r 뒤에서 +x 로. 충돌 직후의 sim 반환. ideal = 완전 탄성 + 공 마찰 0."""
    obj = np.array([1000.0, 500.0])
    c = np.radians(cut_deg)
    ghost = obj - 2 * R * np.array([np.cos(c), np.sin(c)])
    s = sim({0: tuple(ghost - gap * R * np.array([1.0, 0.0])), 1: tuple(obj)})
    if ideal:
        s.prm.e_ball, s.prm.mu_ball = 1.0, 0.0
    s.strike((1, 0), power, height=height)
    while s.first_hit is None:
        s.step()
    return s


def test_head_on_stun_transfers_speed():
    # 정면 스턴: 큐볼 ≈ 멈춤, 목적구 = (1+e)/2 v
    s = sim({0: (900, 500), 1: (900 + 2 * R + 1, 500)})
    s.strike((1, 0), 0.3)
    v = s.V[0, 0]
    while s.first_hit is None:
        s.step()
    e = s.prm.e_ball
    assert s.V[1, 0] == pytest.approx((1 + e) / 2 * v, rel=0.02)
    assert abs(s.V[0, 0]) < (1 - e) / 2 * v + 0.02 * v


@pytest.mark.parametrize("cut", [20, 30, 45])
def test_thirty_degree_rule_rolling_cue_ball(cut):
    # 굴러가는 큐볼의 최종 편향각: tan θc = sinθ cosθ / (sin²θ + 2/5)  (Alciatore TP A.4, 완전 탄성 기준)
    th = np.radians(cut)
    want = np.degrees(np.arctan2(np.sin(th) * np.cos(th), np.sin(th) ** 2 + 0.4))

    def final_angle(ideal):
        s = _hit(cut, height=0.4, ideal=ideal)
        while slip(s) > 1e-6:
            s.step()
        return abs(angle(s.V[0]))

    assert final_angle(True) == pytest.approx(want, abs=0.3)
    assert 0 < want - final_angle(False) < 5  # 반발 손실 + 공 마찰(스로우)로 조금 덜 꺾임


@pytest.mark.parametrize("cut", [15, 30, 45, 60])
def test_object_ball_leaves_along_line_of_centers(cut):
    # 공 마찰 0 이면 목적구는 정확히 중심선(커트각) 방향. 큰 단계(빠른 공)에서도 맞아야 함
    s = _hit(cut, height=0.0, power=1.0, gap=6.0, ideal=True)
    assert angle(s.V[1]) == pytest.approx(cut, abs=0.3)


def test_cushion_perpendicular_rebound_speed():
    # 회전 없는 공이 쿠션에 수직으로: 나가는 속도 = e_cushion × 들어오는 속도
    s = sim({0: (500, 500)})
    s.V[0] = (0, -2.0 * PX)  # 순수 미끄럼 상태에서 바로 쿠션 (천 마찰 영향 최소)
    s.P[0, 1] = R + 0.5
    s.step()
    assert s.V[0, 1] == pytest.approx(s.prm.e_cushion * 2.0 * PX, rel=0.02)
