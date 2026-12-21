"""처음 켠 PC (pooltool 기본 = 9볼) 에서 8볼로 바꾸는 설정 저장이 죽지 않는지."""
import numpy as np
import pytest

pytest.importorskip("pooltool")

import sim.pool3d as M  # noqa: E402
from pooltool.config import settings  # noqa: E402
from pooltool.game.datatypes import GameType  # noqa: E402


def test_force_eight_ball_on_fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "path", tmp_path / "general.yaml")
    keep = settings.gameplay.game_type, settings.gameplay.table_name
    try:
        settings.gameplay.game_type = GameType.NINEBALL
        M.force_eight_ball()
        assert settings.gameplay.game_type is GameType.EIGHTBALL
        assert "table_name: 7 Ft Showood" in (tmp_path / "general.yaml").read_text()
    finally:
        settings.gameplay.game_type, settings.gameplay.table_name = keep


def test_rules_on_once(monkeypatch, tmp_path):
    """새 PC: pooltool 기본은 규칙 꺼짐 → 처음 한 번 켬. 사용자가 다시 끄면 그대로 둠."""
    import sim.pool3d_auth as auth

    monkeypatch.setattr(settings, "path", tmp_path / "general.yaml")
    monkeypatch.setattr(auth, "STATE", tmp_path / "pool3d" / "account.json")
    keep = settings.gameplay.enforce_rules
    try:
        settings.gameplay.enforce_rules = False
        M.default_rules_on()
        assert settings.gameplay.enforce_rules is True
        with settings.write() as s:
            s.gameplay.enforce_rules = False
        M.default_rules_on()
        assert settings.gameplay.enforce_rules is False
    finally:
        settings.gameplay.enforce_rules = keep


def test_unused_keys_removed(monkeypatch):
    """게임에 필요 없는 키(스페이스, 다시 보기, 샷 취소, 다른 공 치기, 재생 조작, 시점 옮기기)는 등록 안 함. 다른 키는 그대로."""
    from pooltool.ani import tasks
    from pooltool.ani.action import Action

    got = []
    monkeypatch.setattr(tasks, "register_event", lambda seq, func, args=None: got.append(seq))
    M.remove_keys()
    tasks.register_event("space", print)
    for seq, act in [("space", Action.exec_shot), ("space-up", Action.exec_shot), ("r", Action.restart_ani),
                     ("p-up", Action.prev_shot), ("n-up", Action.next_shot), ("z", Action.undo_shot),
                     ("q", Action.pick_ball), ("x", Action.power), ("v", Action.view), ("v-up", Action.move), ("arrow_left", Action.rewind), ("s", Action.stroke), ("a", Action.aim)]:
        tasks.register_event(seq, print, [act, True])

    def change_speed(x):
        pass

    tasks.register_event("arrow_up", change_speed, [2.0])
    tasks.register_event("escape", print)
    assert got == ["s", "a", "escape"]


def test_aim_guide_geometry():
    """조준 가이드라인: 정면이면 맞은 공은 그대로 앞으로·수구는 거의 안 꺾임, 얇게 맞으면 서로 직각, 공이 없으면 쿠션까지."""
    import numpy as np
    import pooltool as pt

    t = pt.Table.default()
    R = pt.BallParams.default().R
    cue = pt.Ball.create("cue", xy=(t.w / 2, 0.5))
    obj = pt.Ball.create("1", xy=(t.w / 2, 1.0))
    system = pt.System(cue=pt.Cue(cue_ball_id="cue"), table=t, balls={"cue": cue, "1": obj})

    g = M.aim_guide(system, 90.0)  # 정면
    assert g["ball"] == "1" and np.allclose(g["ghost"], (t.w / 2, 1.0 - 2 * R))
    assert np.allclose(g["obj"][1] - g["obj"][0], (0, np.linalg.norm(g["obj"][1] - g["obj"][0])))
    assert np.linalg.norm(g["cue"][1] - g["cue"][0]) < 1e-9

    phi = np.degrees(np.arctan2(0.5, 1.5 * R))  # 얇게: 중심에서 1.5R 비껴 맞음
    g = M.aim_guide(system, phi)
    n, tan = g["obj"][1] - g["obj"][0], g["cue"][1] - g["cue"][0]
    assert g["ball"] == "1" and abs(n @ tan) < 1e-9 and np.linalg.norm(tan) > 0

    g = M.aim_guide(system, 0.0)  # 옆 쿠션
    assert g["ball"] is None and np.allclose(g["path"][1], (t.w - R, 0.5))


def test_top_view_fits_whole_table():
    from types import SimpleNamespace

    table = SimpleNamespace(w=1.0, l=2.0)
    for fov in [(46.4, 30.0), (30.0, 46.4)]:  # 가로 창, 세로 창
        h = M.top_view_height(table, fov)
        assert h * np.tan(np.radians(fov[0]) / 2) > table.l / 2
        assert h * np.tan(np.radians(fov[1]) / 2) > table.w / 2
