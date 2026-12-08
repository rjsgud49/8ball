import numpy as np

from config import load_config
from sim.physics import PoolSim, simulate_shot
from sim.render import Layout


def test_straight_shot_pots_into_side_pocket():
    cfg, lay = load_config(), Layout()
    x = (lay.play[0] + lay.play[2]) / 2
    specs = [(x, 500.0, 0), (x, 300.0, 3)]
    assert simulate_shot(specs, lay, np.array([0.0, -1.0]), 0.6, 3, lay.pockets[4], cfg)


def test_balls_stop_and_stay_on_table():
    cfg, lay = load_config(), Layout()
    sim = PoolSim([(400.0, 360.0, 0)], lay, cfg)
    sim.shoot(np.array([1.0, 0.3]), 0.3, cfg)
    assert not sim.moving() and 0 in sim.bodies


def _hit_once(sim, cfg):
    sim.strike(np.array([1.0, 0.0]), 0.5, cfg)
    for _ in range(10000):  # 목적구가 움직일 때까지 (무한 루프 방지)
        if sim.bodies[1].velocity.length > 0:
            return sim
        sim.step()
    raise AssertionError("큐볼이 목적구를 못 맞힘")


def test_power_one_rolls_full_power_distance():
    # 일정 감속: 정지 거리 = v² / (2 decel) = full_power_distance_ratio × 긴 변 (power 1 정의)
    cfg, lay = load_config(), Layout()
    want = cfg["planner"]["full_power_distance_ratio"] * (lay.play[2] - lay.play[0]) * 0.25 ** 2
    sim = PoolSim([(200.0, 360.0, 0)], lay, cfg)
    sim.shoot(np.array([1.0, 0.0]), 0.25, cfg)
    assert abs(sim.bodies[0].position.x - 200.0 - want) < 0.02 * want


def test_cut_object_ball_follows_line_of_centers():
    # 마찰 없는 공: 목적구는 중심선(커트각) 방향, 큐볼은 거의 직각으로 갈라짐
    cfg, lay = load_config(), Layout()
    cut = np.radians(30)
    obj = np.array([640.0, 360.0])
    ghost = obj - 2 * lay.r * np.array([np.cos(cut), np.sin(cut)])
    sim = _hit_once(PoolSim([(*(ghost - [60.0, 0.0]), 0), (*obj, 1)], lay, cfg), cfg)
    for _ in range(3):
        sim.step()
    v0, v1 = sim.bodies[0].velocity, sim.bodies[1].velocity
    a0, a1 = np.degrees(np.arctan2(v0.y, v0.x)), np.degrees(np.arctan2(v1.y, v1.x))
    assert abs(a1 - 30) < 1.0
    assert 85 < abs(a0 - a1) < 95


def test_cushion_rebound_speed_ratio():
    # pymunk 는 두 물체 반발계수를 곱함: 쿠션 0.8 × 공 0.97
    cfg, lay = load_config(), Layout()
    sim = PoolSim([(400.0, lay.play[1] + 3 * lay.r, 0)], lay, cfg)
    sim.bodies[0].velocity = (0.0, -1500.0)
    for _ in range(10000):
        if sim.bodies[0].velocity.y >= 0:
            break
        sim.step()
    e = cfg["sim"]["cushion_elasticity"] * cfg["sim"]["ball_elasticity"]
    assert abs(sim.bodies[0].velocity.y / 1500.0 - e) < 0.03
