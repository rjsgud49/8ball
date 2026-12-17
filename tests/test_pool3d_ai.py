"""pooltool AI: .venv 에 pooltool 이 있을 때만 (python -m pytest 를 .venv 로 실행)."""
import pytest

pt = pytest.importorskip("pooltool")

from sim.pool3d_ai import PoolAI, copy_game  # noqa: E402


def new_game(ai0, ai1):
    gt = pt.GameType.EIGHTBALL
    game = pt.get_ruleset(gt)()
    game.players = [pt.ruleset.Player("P0", ai=ai0), pt.ruleset.Player("P1", ai=ai1)]
    table = pt.Table.default()
    system = pt.System(cue=pt.Cue.from_game_type(gt), table=table, balls=pt.get_rack(gt, table))
    return game, system


def play_shot(game, system, d):
    if d.cue_xy is not None:
        system.balls["cue"].state.rvw[0] = (*d.cue_xy, system.balls["cue"].params.R)
    game.shot_constraints.ball_call, game.shot_constraints.pocket_call = d.ball_call, d.pocket_call
    d.action.apply(system.cue)
    pt.simulate(system, inplace=True)
    game.process_and_advance(system)
    nxt = system.copy()
    nxt.reset_history()
    nxt.cue.reset_state()
    return nxt


def test_copy_game_is_independent():
    game, _ = new_game(PoolAI(path=None), None)
    g2 = copy_game(game)
    g2.shot_number += 5
    assert game.shot_number == 0 and g2.players[0].ai is game.players[0].ai


def test_broken_stats_file_starts_fresh(tmp_path):
    path = tmp_path / "ai.json"
    path.write_text('{"shots": {', encoding="utf-8")
    ai = PoolAI(path=path)
    ai.record("corner|0|0", True)
    assert PoolAI(path=path).data["shots"] == {"corner|0|0": [1, 1]}


def test_ai_vs_ai_legal_game_and_learning(tmp_path):
    import random

    import numpy as np

    random.seed(0)  # 랙 고정: 무작위 랙이면 8번이 일찍 들어가 3개를 못 채울 때가 있음
    np.random.seed(0)
    ai = PoolAI(noise_deg=0.3, path=tmp_path / "ai.json", seed=0)
    game, system = new_game(ai, ai)
    made = 0
    for _ in range(14):  # 몇 샷만: 끝까지 가면 느림 (샷당 수 초)
        if getattr(game, "shot_info", None) is not None and game.shot_info.game_over:
            break
        d = ai.decide(system, game)
        system = play_shot(game, system, d)
        ok = game.shot_info.legal and not game.shot_info.turn_over
        made += ok
        ai.record(d.cat, ok)
    assert made >= 3  # 정확도 낮은 AI 라도 14샷 중 3개는 넣음
    assert (tmp_path / "ai.json").exists() and ai.data["shots"]


def test_player_groups_remembered():
    from pooltool.ruleset.eight_ball import BallGroup

    from sim.pool3d import player_groups
    from sim.pool3d_ko import tr

    game, _ = new_game(None, None)
    assert player_groups(game) == {"P0": "undecided", "P1": "undecided"}
    game.shot_constraints.hittable = BallGroup.STRIPES.balls  # P0 이 스트라이프로 정해짐
    assert player_groups(game) == {"P0": "stripes", "P1": "solids"}
    game.shot_constraints.hittable = ("8",)  # 다 넣고 8번만 남아도 그대로
    assert player_groups(game) == {"P0": "stripes", "P1": "solids"}
    assert tr("My balls: solids") == "내 공: 솔리드(1~7)"
    assert tr("P1 balls: stripes") == "P1 공: 스트라이프(9~15)"


def test_hud_state_me_left_and_remaining_balls():
    from pooltool.ruleset.eight_ball import BallGroup

    from sim.pool3d import hud_state

    ai = PoolAI(noise_deg=0)
    game, system = new_game(ai, None)  # P0 = AI, P1 = 사람 → 사람이 왼쪽
    assert [s[0] for s in hud_state(game, system)["sides"]] == ["P1", "P0"]
    game.shot_constraints.hittable = BallGroup.SOLIDS.balls  # 치는 P0(AI) = 솔리드
    system.balls["3"].state.s = 4  # 3번 들어감
    st = hud_state(game, system)
    ai_side = st["sides"][1]
    assert ai_side[1] == "solids" and ai_side[3] is True
    assert dict(ai_side[2])[3] is False and dict(ai_side[2])[1] is True
    assert [n for n, _ in st["sides"][0][2]] == list(range(9, 16))
    assert hud_state(game, system) == st  # 같은 상태 = 같은 값 → 다시 안 그림


def test_rules_applied(tmp_path, monkeypatch):
    from pooltool.ruleset.datatypes import BallInHandOptions

    import sim.pool3d_menu as menu
    from sim.pool3d import apply_rules, install_rules

    monkeypatch.setattr(menu, "RULES_PATH", tmp_path / "rules.json")
    assert menu.load_rules()["call_shot"] is True  # 저장 없으면 기본값
    menu.save_rules({"call_shot": False, "bih": "behind_line", "cloth": "fast", "cushion": "nope"})
    rules = menu.load_rules()
    assert rules["cushion"] == "normal"  # 잘못된 값은 무시
    install_rules()
    game, system = new_game(None, None)
    u_r = system.balls["1"].params.u_r
    apply_rules(game, system, rules)
    assert system.balls["1"].params.u_r == pytest.approx(u_r * 0.6) and game.three_foul_rule is True
    system.cue.set_state(V0=0.3, phi=pt.aim.at_ball(system, "1"))  # 약해서 쿠션도 못 닿음 = 반칙
    pt.simulate(system, inplace=True)
    game.process_and_advance(system)
    c = game.shot_constraints
    assert c.call_shot is False and c.ball_in_hand is BallInHandOptions.BEHIND_LINE


def _one_ball_shot(target, hittable):
    """콜샷 끔 + 목표 공 하나를 코너에 넣는 샷."""
    import numpy as np
    from pooltool.ruleset.datatypes import BallInHandOptions, ShotConstraints

    from sim.pool3d import apply_rules, install_rules
    from sim.pool3d_menu import RULE_CHOICES

    install_rules()
    game, s = new_game(None, None)
    apply_rules(game, s, {k: v[1][0][0] for k, v in RULE_CHOICES.items()} | {"call_shot": False})
    game.breaking = False
    for b, ball in s.balls.items():
        if b not in ("cue", target) and (target == "8" or b == "15"):
            ball.state.s = 4
        elif b not in ("cue", target):  # 다른 공은 길에서 치움 (반대쪽 벽에 줄 세움)
            ball.state.rvw[0] = (0.1, 0.1 + 0.07 * int(b), ball.params.R)
    p, d, R = s.table.pockets["rt"].center[:2], np.array([-1, -1]) / 2**0.5, s.balls["cue"].params.R
    s.balls[target].state.rvw[0] = (*(p + d * 0.3), R)
    s.balls["cue"].state.rvw[0] = (*(p + d * 0.7), R)
    game.shot_constraints = ShotConstraints(ball_in_hand=BallInHandOptions.NONE, movable=[], cueable=["cue"],
                                            hittable=hittable, call_shot=False)
    s.cue.set_state(V0=1.2, phi=45, b=-0.3)
    pt.simulate(s, inplace=True)
    assert s.balls[target].state.s == 4
    game.process_and_advance(s)
    return game


def test_no_call_shot_can_win_and_decides_group():
    from pooltool.ruleset.eight_ball import BallGroup

    info = _one_ball_shot("8", BallGroup.EIGHT.balls).shot_info
    assert info.legal and info.winner.name == "P0"  # 예전: 8번을 제대로 넣어도 패배
    assert _one_ball_shot("1", BallGroup.UNDECIDED.balls).active_group is BallGroup.SOLIDS  # 예전: 계속 미정
    assert _one_ball_shot("1", BallGroup.SOLIDS.balls).active_group is BallGroup.SOLIDS  # 예전: AssertionError
    info = _one_ball_shot("8", BallGroup.UNDECIDED.balls).shot_info
    assert not info.legal and info.winner.name == "P1"  # 자기 차례가 아닌 8번은 여전히 패배


def test_ai_places_behind_head_string():
    from pooltool.ruleset.datatypes import BallInHandOptions

    ai = PoolAI(noise_deg=0, path=None, seed=0)
    game, s = new_game(ai, None)
    game.breaking = False
    game.shot_constraints.ball_in_hand = BallInHandOptions.BEHIND_LINE
    s.balls["1"].state.rvw[0, :2] = (0.3, 0.2)  # 헤드라인 안쪽 공은 노리면 안 됨
    s.balls["2"].state.s = 6  # 테이블 밖
    assert not {"1", "2"} & set(ai._targets(s, game))
    assert ai._place(s, game)[1] <= s.table.l / 4


def test_fast_stroke_is_not_weakest(monkeypatch):
    from pooltool.objects.cue.render import StrokeError, StrokeRecording

    from sim.pool3d import fast_stroke_power

    slow = StrokeRecording([0.0, 0.1, 0.2, 0.15, 0.1, 0.05, 0.0], [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8])
    fast = StrokeRecording([0.0, 0.1, 0.2, 0.1, 0.0], [0, 0.2, 0.4, 0.42, 0.44])
    before = slow.V0()
    with pytest.raises(StrokeError):
        fast.V0()
    monkeypatch.setattr(StrokeRecording, "V0", StrokeRecording.V0)  # 테스트 뒤 원래대로
    fast_stroke_power()
    assert slow.V0() == before and fast.V0() == pytest.approx(5.0)
    with pytest.raises(StrokeError):
        StrokeRecording().V0()  # 스트로크 없음은 그대로
