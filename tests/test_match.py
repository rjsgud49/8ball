"""로컬 8볼 대전 규칙 판정 + AI 끼리 한 판이 끝까지 가는지."""
import numpy as np

from config import load_config
from sim.match import Game, State, ai_place, ai_shot, free_spot, judge
from sim.spin import SpinSim

ALL = set(range(16))


def test_break_keeps_table_open_and_turn_on_pot():
    st = judge(State(), first_hit=1, potted=[3], left=ALL - {3})
    assert st.groups == [None, None] and st.turn == 0 and not st.is_break


def test_first_pot_assigns_groups():
    st = judge(State(is_break=False), first_hit=10, potted=[10], left=ALL - {10})
    assert st.groups == ["stripe", "solid"] and st.turn == 0


def test_miss_passes_turn():
    st = judge(State(is_break=False, groups=["solid", "stripe"]), first_hit=2, potted=[], left=ALL)
    assert st.turn == 1 and not st.ball_in_hand


def test_fouls_give_ball_in_hand():
    base = dict(is_break=False, groups=["solid", "stripe"])
    for first, potted in [(None, []), (12, []), (8, []), (2, [0])]:
        st = judge(State(**base), first_hit=first, potted=potted, left=ALL - set(potted))
        assert st.turn == 1 and st.ball_in_hand, (first, potted)


def test_eight_ball_win_and_losses():
    left = {0, 8, 9, 10}  # 내 solid 는 다 넣음
    st = judge(State(is_break=False, groups=["solid", "stripe"]), first_hit=8, potted=[8], left=left - {8})
    assert st.winner == 0
    st = judge(State(is_break=False, groups=["solid", "stripe"]), first_hit=8, potted=[8, 0], left=left - {8})
    assert st.winner == 1  # 8번 + 스크래치
    st = judge(State(is_break=False, groups=["solid", "stripe"]), first_hit=2, potted=[8], left=(left | {2}) - {8})
    assert st.winner == 1  # 일찍 넣음


def test_ball_in_hand_spot_is_legal():
    g = Game(load_config(), 0.8, seed=1)
    xy = ai_place(g.pos, State(is_break=False), g.lay, g.table, g.cfg, g.rng)
    assert free_spot(g.pos, xy, g.lay)


def test_ai_vs_ai_game_finishes():
    g = Game(load_config(), 0.8, seed=3)
    for _ in range(120):
        st = g.st
        if st.winner is not None:
            break
        if st.ball_in_hand:
            g.pos[0] = ai_place(g.pos, st, g.lay, g.table, g.cfg, g.rng)
            st.ball_in_hand = False
        d, pw, h = ai_shot(g.pos, st, g.lay, g.table, g.cfg, g.noise, g.rng)
        sim = SpinSim(dict(g.pos), g.table.corners, g.table.pockets, g.lay.r, g.prm)
        sim.strike(d, pw, height=h)
        sim.run()
        g.pos = {n: tuple(p) for n, p in sim.positions().items()}
        g.st = judge(st, sim.first_hit, list(sim.potted), set(g.pos))
        if 0 not in g.pos:
            g.pos[0] = (300.0, 360.0)
    assert g.st.winner in (0, 1)
    assert not np.isnan(np.array(list(g.pos.values()))).any()
