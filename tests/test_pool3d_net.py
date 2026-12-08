"""네트워크 대전: 같은 PC 에서 방장/참가 연결, 샷 전송, 같은 시드 = 같은 랙."""
import random
import threading

import numpy as np
import pytest

pt = pytest.importorskip("pooltool")

from sim import pool3d_net as net  # noqa: E402



def _free_port() -> int:  # 고정 포트는 Windows 예약 범위(Hyper-V 등, 재부팅마다 바뀜)에 걸릴 수 있음
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()


def pair():
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("h", net.host("방장", port=PORT, timeout=10)))
    th.start()
    for _ in range(50):
        try:
            g = net.join("127.0.0.1", "손님", port=PORT, timeout=2)
            break
        except OSError:
            threading.Event().wait(0.1)
    th.join()
    return res["h"], g


def rack(seed):
    random.seed(seed)
    np.random.seed(seed)
    t = pt.Table.default()
    return pt.System(cue=pt.Cue.from_game_type(pt.GameType.EIGHTBALL), table=t,
                     balls=pt.get_rack(pt.GameType.EIGHTBALL, t))


def test_connect_send_shot_and_same_rack():
    h, g = pair()
    try:
        assert (h.peer_name, g.peer_name) == ("손님", "방장") and h.seed == g.seed
        a, b = rack(h.seed), rack(g.seed)
        assert net.snapshot(a) == net.snapshot(b)  # 같은 시드 → 같은 랙

        game = pt.get_ruleset(pt.GameType.EIGHTBALL)()
        a.balls["cue"].state.rvw[0][0] += 0.05  # 공 프리로 옮긴 큐볼도 전달되는지
        a.cue.set_state(V0=3.0, phi=12.5, theta=0.0, a=0.1, b=-0.2)
        h.send(net.shot_msg(a, game))
        d = net.RemotePlayer(g).decide(b, game)
        assert (d.action.V0, d.action.phi, d.action.a, d.action.b) == (3.0, 12.5, 0.1, -0.2)
        net.apply_snapshot(b, d.balls)
        assert net.snapshot(b) == net.snapshot(a)

        g.send({"t": "rematch"})
        assert h.wait("rematch")["t"] == "rematch"
    finally:
        h.close()
        g.close()


def test_disconnect_wakes_waiting_player():
    h, g = pair()
    h.close()
    with pytest.raises(ConnectionError):
        net.RemotePlayer(g).decide(None, None)
    g.close()
