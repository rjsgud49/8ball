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
