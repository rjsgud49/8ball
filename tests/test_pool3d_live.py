"""친구와 대전: 상대가 조준하는 모습 보내기·검사·따라가기."""
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("pooltool")
from sim import pool3d_live as live  # noqa: E402
from tests.test_pool3d_net import pair  # noqa: E402

CUE = SimpleNamespace(phi=350.0, theta=5.0, a=0.1, b=0.2)
TABLE = SimpleNamespace(w=1.0, l=2.0)


def test_only_latest_aim_and_shots_still_counted():
    """aim 은 번호 없음: 마지막 것만 남고, 뒤에 오는 shot 은 그대로 도착 (다시 보낼 목록에도 안 쌓임)."""
    h, g = pair()
    try:
        for x in (0.1, 0.2):
            h.send(live.message([1, 0], CUE, x, (0.5, 0.5), True))
        assert not h._out
        h.send({"t": "shot", "V0": 1})
        assert g.wait("shot")["V0"] == 1
        got = live.check(g.aim, [1, 0], TABLE)
        assert got["x"] == 0.2 and got["phi"] == 350.0 and got["cue"] is True and not g.ready("aim")
    finally:
        h.close()
        g.close()


def test_check_rejects_other_shots_and_bad_values():
    msg = live.message([1, 3], CUE, 0.1, (0.5, 0.5), True)
    assert live.check(msg, [1, 3], TABLE) and live.check(None, [1, 3], TABLE) is None
    assert live.check(msg, [1, 4], TABLE) is None  # 앞 샷의 늦은 메시지
    for bad in ({"phi": float("nan")}, {"x": "a"}, {"ball": [1]}, {"ball": None}, {"a": 10 ** 400}, {"theta": None}):
        assert live.check(msg | bad, [1, 3], TABLE) is None
    wild = live.check(msg | {"ball": [9, -9], "x": 50, "a": -5}, [1, 3], TABLE)
    assert (wild["bx"], wild["by"], wild["x"], wild["a"]) == (1.0, 0.0, 1.0, -0.7)


def test_step_turns_the_short_way_and_arrives():
    cur = live.check(live.message([0, 0], CUE, 0.0, (0.5, 0.5), True), [0, 0], TABLE)
    to = cur | {"phi": 10.0, "x": 0.2, "cue": False}
    mid = live.step(cur, to, 0.02)
    assert (mid["phi"] > 350 or mid["phi"] < 10) and 0 < mid["x"] < 0.2 and mid["cue"] is False
    end = live.step(cur, to, 1.0)
    assert end["phi"] == pytest.approx(10, abs=0.01) and end["x"] == pytest.approx(0.2, abs=0.001)
