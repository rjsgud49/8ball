import numpy as np

from balls import Ball
from config import load_config
from planner import Shot, plan
from shotlog import ShotRecorder, judge, success_table


def ball(x, y, n):
    kind = "cue" if n == 0 else "eight" if n == 8 else "solid" if n < 8 else "stripe"
    return Ball(float(x), float(y), 12.0, kind, n, 1.0)


def shot_at(target):
    t = np.array(target, float)
    return Shot(3, 4, t + (0, 24), (np.zeros(2), t + (0, 24)), (t, np.array([500.0, 0.0])), 10.0, 1.0, 0.5)


def cfg_tmp(tmp_path):
    cfg = load_config()
    cfg["learn"]["log_path"] = str(tmp_path / "log.jsonl")
    cfg["learn"]["stable_frames"] = 3
    return cfg


def test_recorder_logs_potted_shot_and_ignores_flicker(tmp_path):
    cfg = cfg_tmp(tmp_path)
    rec = ShotRecorder(cfg)
    before = [ball(500, 400, 0), ball(500, 200, 3), ball(100, 100, 9)]
    after = [ball(500, 230, 0), ball(100, 100, 9)]  # 3번이 들어가고 큐볼은 앞으로
    s = [shot_at((500, 200))]
    out = [rec.update(before, s) for _ in range(5)]
    out += [rec.update(before[:2], s)]               # 한 프레임 공 하나 놓침 (깜빡임)
    out += [rec.update(before, s) for _ in range(5)]  # 다시 같은 상태 → 샷 아님
    assert not any(out)
    for y in (380, 330, 280):                          # 공이 굴러감
        rec.update([ball(500, y, 0), ball(500, 150, 3), ball(100, 100, 9)], s)
    out = [rec.update(after, []) for _ in range(5)]
    logged = [o for o in out if o]
    assert len(logged) == 1
    assert logged[0]["result"] == {"followed": True, "potted": True, "scratch": False}
    assert cfg["learn"]["n"] == 1 and list(cfg["learn"]["table"].values()) == [[1, 1]]
    assert ShotRecorder(cfg_tmp(tmp_path)).records  # 파일에서 다시 읽힘


def test_judge_not_followed_and_scratch():
    before = [[500, 400, 12, "cue", 0], [500, 200, 12, "solid", 3], [100, 100, 12, "stripe", 9]]
    after = [[500, 200, 12, "solid", 3], [140, 90, 12, "stripe", 9]]  # 9번을 침, 큐볼 빠짐
    r = judge(before, after, {"target": [500, 200], "number": 3})
    assert r == {"followed": False, "potted": False, "scratch": True}
    recs = [{"shot": {"category": "side|0|0"}, "result": {"followed": True, "potted": p}} for p in (1, 0, 1)]
    assert success_table(recs + [{"shot": {"category": "x"}, "result": {"followed": False, "potted": 0}}]) == {"side|0|0": [2, 3]}


def test_learned_rate_changes_shot_ranking():
    from test_planner import ball as pball, table

    cfg = load_config()
    balls = [pball(500, 400, 0), pball(500, 200, 3), pball(200, 250, 4)]
    base = plan(balls, table(), "solid", cfg)
    side = [s for s in base if s.pocket_index >= 4][0]
    cat = f"side|0|{int(side.cut // 15)}"
    cfg["learn"]["table"] = {cat: [0, 10]}  # 이 종류 샷은 10번 다 실패했음
    learned = [s for s in plan(balls, table(), "solid", cfg) if s.number == side.number and s.pocket_index == side.pocket_index]
    assert learned and learned[0].score < side.score


def test_judge_cue_ball_rolling_into_target_spot_still_counts():
    # 정면 샷: 3번이 들어가고 큐볼이 3번 자리에 멈춤 → 추천을 따랐고 성공
    before = [[500, 400, 12, "cue", 0], [500, 200, 12, "solid", 3]]
    after = [[502, 203, 12, "cue", 0]]
    assert judge(before, after, {"target": [500, 200], "number": 3}) == {"followed": True, "potted": True, "scratch": False}


def test_moved_needs_cue_to_move_with_another_ball():
    cue, a, b = [500, 400, 12, "cue", 0], [500, 200, 12, "solid", 3], [100, 100, 12, "stripe", 9]
    assert not ShotRecorder._moved([cue, a, b], [cue, a])                     # 공 하나 깜빡임 (가려짐)
    assert not ShotRecorder._moved([cue, a], [cue, a, [300, 300, 9, "stripe", 14]])  # 가짜 공 등장
    assert not ShotRecorder._moved([cue, a], [[200, 300, 12, "cue", 0], a])  # 프리볼로 큐볼만 옮김
    assert ShotRecorder._moved([cue, a, b], [[500, 230, 12, "cue", 0], b])    # 실제 샷: 3번 들어감
    assert ShotRecorder._moved([cue, a], [a])                                 # 스크래치
