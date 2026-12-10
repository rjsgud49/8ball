"""들어간 공 레일: 순서, 다시 꺼낸 공, 겹치지 않게 구르기."""
import pytest

pt = pytest.importorskip("pooltool")

from sim.pool3d_tray import earlier_balls, roll  # noqa: E402


def system(potted_now, start_potted):
    """potted_now = 이 샷에서 넣은 순서, start_potted = 이미 들어가 있던 공."""
    from types import SimpleNamespace as NS

    from pooltool.events.datatypes import EventType

    return NS(events=[NS(ids=(b, "lb"), time=float(i), event_type=EventType.BALL_POCKET) for i, b in enumerate(potted_now)],
              balls={b: NS(history=[], state=NS(s=4 if b in start_potted else 0)) for b in ("cue", "1", "3", "8", "9")})


class Multi(list):
    active_index = property(lambda self: len(self) - 1)
    active = property(lambda self: self[-1])


def test_order_kept_and_respotted_ball_removed():
    ms = Multi([system(["9", "cue", "3"], []), system(["1"], ["9", "3"]), system([], ["9", "3", "1"])])
    assert earlier_balls(ms) == ["9", "3", "1"]  # 들어간 순서, 흰 공 제외
    ms = Multi([system(["8", "3"], []), system(["8"], ["3"]), system([], ["3", "8"])])
    assert earlier_balls(ms) == ["3", "8"]  # 8번: 꺼냈다가 나중에 다시 들어감
    ms = Multi([system(["8", "3"], []), system([], ["3"])])
    assert earlier_balls(ms) == ["3"]


def test_balls_line_up_without_overlap():
    R = 0.0286
    balls = [[1.5, 0.5], [1.5, 0.5], [1.5, 0.5]]  # 동시에 들어가도
    for _ in range(600):
        roll(balls, 0.2, R, 1 / 60)
        assert all(b[0] - a[0] >= 2 * R - 1e-9 for a, b in zip(balls, balls[1:]))
    assert [b[0] for b in balls] == pytest.approx([0.2 + R, 0.2 + 3 * R, 0.2 + 5 * R])
