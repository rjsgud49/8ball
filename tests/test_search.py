import numpy as np

from config import load_config
from sim.search import advise

CORNERS = [[0, 0], [1000, 0], [1000, 500], [0, 500]]
POCKETS = [[0, 0], [1000, 0], [1000, 500], [0, 500], [500, 0], [500, 500]]
S = 0.7071
DIRS = [[-S, -S], [S, -S], [S, S], [-S, S], [0, -1], [0, 1]]


def test_advise_pots_without_scratch_and_reports_cue_position():
    balls = [(500, 400, 12.7, "cue", 0), (500, 200, 12.7, "solid", 3), (800, 300, 12.7, "solid", 5)]
    cfg = load_config()
    cfg["search"]["top_shots"] = 1  # 테스트 시간 단축
    a = advise(balls, CORNERS, POCKETS, DIRS, "solid", cfg)
    assert a is not None and a["number"] in (3, 5)
    x, y = a["cue_end"]
    assert 0 < x < 1000 and 0 < y < 500  # 큐볼은 테이블 위에 남음
    assert a["label"] in ("끌어치기", "가운데", "밀어치기") and 0 < a["power"] <= 1


def test_no_cue_ball_no_advice():
    assert advise([(500, 200, 12.7, "solid", 3)], CORNERS, POCKETS, DIRS, "solid", load_config()) is None


def test_selfplay_runout_counts_pots_and_apply_keeps_comments(tmp_path):
    from sim.render import Layout
    from sim.selfplay import apply_to_config, lay_table, run_out

    lay = Layout()
    x0, y0, x1, y1 = lay.play
    mx = (x0 + x1) / 2
    pos = {0: (mx, y0 + 300), 3: (mx, y0 + 150)}  # 위 중간 포켓으로 정면 한 개
    made = run_out(pos, lay, lay_table(lay), load_config(), np.random.default_rng(0), 0.0, 0.0)
    assert made == 1
    p = tmp_path / "c.yaml"
    p.write_text("planner:\n  w_cut: 1.0              # 설명\n  w_bank: 0.35\n", encoding="utf-8")
    apply_to_config({"w_cut": 1.4}, p)
    assert p.read_text(encoding="utf-8") == "planner:\n  w_cut: 1.4              # 설명\n  w_bank: 0.35\n"



def test_advise_reports_dead_shots_and_never_recommends_one():
    cfg = load_config()
    balls = [(500, 400, 12.7, "cue", 0), (500, 200, 12.7, "solid", 3), (800, 300, 12.7, "solid", 5)]
    a = advise(balls, CORNERS, POCKETS, DIRS, "solid", cfg)
    assert a["number"] is not None
    assert all((n, p) != (a["number"], a["pocket"]) for n, p, _ in a["dead"])
