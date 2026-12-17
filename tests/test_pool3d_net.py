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


def pair():
    PORT = _free_port()  # 방장은 대전 내내 포트를 열어 둠 (다시 접속용) → 쌍마다 새 포트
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
        shot = a.copy()
        pt.simulate(shot, inplace=True)
        h.send(net.result_msg(shot, 0))  # 친 쪽은 계산이 끝나면 판정 재료도 보냄
        d = net.RemotePlayer(g).decide(b, game)
        assert g.wait("result")["n"] == 0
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


def test_silent_peer_detected(monkeypatch):
    """상대가 말없이 사라짐(ping 끊김) → DROP 초 뒤 끊고 다시 잇기 시도 → GONE 초 못 이으면 끝 → 기다리던 쪽이 깨어남."""
    monkeypatch.setattr(net, "PING", 0.1)
    monkeypatch.setattr(net, "DROP", 0.5)
    monkeypatch.setattr(net, "GONE", 1.0)
    h, g = pair()
    h.closed = True  # 방장이 bye 없이 멈춤 (소켓은 열린 채: 와이파이 끊김과 같음)
    with pytest.raises(ConnectionError):
        net.RemotePlayer(g).decide(None, None)
    assert g.closed
    h.close()
    g.close()


def _until(cond, sec=10.0):
    import time

    end = time.monotonic() + sec
    while not cond():
        assert time.monotonic() < end
        time.sleep(0.05)


def test_reconnects_and_resends_lost_messages(monkeypatch):
    """연결이 끊겨도 참가자가 다시 접속 → 끊긴 동안 보낸 메시지를 순서대로, 한 번씩 받음."""
    monkeypatch.setattr(net, "PING", 0.1)
    h, g = pair()
    try:
        h.send({"t": "shot", "x": 1})
        assert g.wait("shot")["x"] == 1
        net._shut(g._sock)  # 와이파이 끊김 흉내 (bye 없이 연결만 사라짐)
        h.send({"t": "result", "x": 2})
        h.send({"t": "result", "x": 3})
        g.send({"t": "shot", "x": 4})
        assert [g.wait("result")["x"], g.wait("result")["x"]] == [2, 3]
        assert h.wait("shot")["x"] == 4
        _until(lambda: g.up and h.up)
        assert not g.closed and not h.closed and g.poll("result") is None  # 두 번 오지 않음
        _until(lambda: not h._out and not g._out)  # ack 받으면 보관한 것 지움
    finally:
        g.close()
    _until(lambda: h.closed, 3)  # 나가면 bye → 상대는 다시 접속을 기다리지 않음
    h.close()


def test_listen_falls_back_and_join_takes_ip_port():
    import socket

    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]
        srv = net.listen((taken, 0))  # 첫 포트가 막혀 있으면 다음 것
    port = srv.getsockname()[1]
    assert port != taken and net.address(srv).endswith(f":{port}")
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("h", net.host("방장", srv=srv, timeout=10)))
    th.start()
    g = net.join(f"127.0.0.1:{port}", "손님", timeout=5)
    th.join()
    assert res["h"].peer_name == "손님"
    res["h"].close()
    g.close()


def _rules_outcome(shot):
    from pooltool.ruleset.utils import get_id_of_first_ball_hit, get_pocketed_ball_ids_during_shot

    return get_pocketed_ball_ids_during_shot(shot), get_id_of_first_ball_hit(shot)


def test_result_overrides_diverged_simulation():
    """받는 쪽 계산이 조금 달라도 (다른 CPU), 판정 재료와 최종 위치는 친 쪽 것으로 같아짐."""
    import json

    import attrs

    shooter = rack(7)
    shooter.cue.set_state(V0=7.0, phi=pt.aim.at_ball(shooter, "1"), theta=0.0, a=0.0, b=0.0)
    receiver = shooter.copy()
    for b in receiver.balls.values():  # 받는 쪽 물리를 일부러 다르게
        b.params = attrs.evolve(b.params, u_r=b.params.u_r * 1.3)
    pt.simulate(shooter, inplace=True)
    pt.simulate(receiver, inplace=True)
    assert any(not np.array_equal(receiver.balls[i].state.rvw, b.state.rvw) for i, b in shooter.balls.items())

    msg = json.loads(json.dumps(net.result_msg(shooter, 3)))  # 실제로 보내는 것처럼 JSON 한 번 거침
    assert len(msg["z"]) < 200_000  # 브레이크도 압축하면 수십 KB
    moved = net.apply_result(receiver, msg)
    assert moved and msg["n"] == 3
    for bid, b in shooter.balls.items():
        assert np.array_equal(receiver.balls[bid].state.rvw, b.state.rvw) and receiver.balls[bid].state.s == b.state.s
    assert [(e.event_type, e.ids, e.time) for e in receiver.events] == [(e.event_type, e.ids, e.time) for e in shooter.events]
    assert _rules_outcome(receiver) == _rules_outcome(shooter) and receiver.t == shooter.t


def test_host_rules_reach_guest():
    """친구와 대전 = 방장의 룰: hello 로 참가자에게 감."""
    srv = net.listen((0,))
    port = srv.getsockname()[1]
    rules = {"call_shot": False, "bih": "behind_line", "three_foul": True, "cloth": "fast", "cushion": "dead", "guide": False}
    res = {}
    t = threading.Thread(target=lambda: res.update(h=net.host("방장", srv=srv, rules=rules)))
    t.start()
    g = net.join("127.0.0.1", "손님", port=port)
    t.join(5)
    try:
        assert res["h"].rules == rules and g.rules == rules
    finally:
        g.close()
        res["h"].close()


def test_host_survives_bad_clients_and_sends_no_token(monkeypatch):
    """말 없는 접속·다른 버전·엉뚱한 데이터가 와도 방은 그대로, 다음 손님을 받음. hello 에는 닉네임만."""
    import json
    import socket

    monkeypatch.setattr(net, "HELLO", 0.3)
    srv = net.listen((0,))
    port, res = srv.getsockname()[1], {}
    t = threading.Thread(target=lambda: res.update(h=net.host("방장", srv=srv)))
    t.start()
    for line in (None, b'{"t": "hello", "v": 0}\n', b"GET / HTTP/1.1\r\n", b"[]\n"):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c, c.makefile("r", encoding="utf-8") as f:
            assert set(json.loads(f.readline())) == {"t", "v", "name", "seed", "sid", "rules"}
            if line:
                c.sendall(line)
            try:
                assert f.readline() == ""  # 방장이 끊음
            except ConnectionError:
                pass
    g = net.join("127.0.0.1", "긴\n이름" * 20, port=port)
    t.join(5)
    assert len(res["h"].peer_name) == 20 and "\n" not in res["h"].peer_name
    g.close()
    res["h"].close()


def test_silent_client_does_not_block_cancel(monkeypatch):
    import socket

    monkeypatch.setattr(net, "HELLO", 0.3)
    srv, stop, err = net.listen((0,)), threading.Event(), []

    def run():
        try:
            net.host("방장", srv=srv, stop=stop)
        except ConnectionError as e:
            err.append(str(e))

    t = threading.Thread(target=run)
    t.start()
    with socket.create_connection(("127.0.0.1", srv.getsockname()[1]), timeout=5) as c:
        c.recv(1)  # 방장이 인사를 기다리는 중
        stop.set()
        t.join(3)
    assert err == ["취소됨"]


def test_join_gives_up_on_silent_host():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        with pytest.raises(OSError):
            net.join("127.0.0.1", "손님", port=s.getsockname()[1], timeout=0.3)


def test_ping_measures_round_trip(monkeypatch):
    """핑: ping 에 보낸 시각 → 상대가 pong 으로 돌려줌 → 왕복 시간. pong 은 메시지함에 안 쌓임 (예전 버전도 무시)."""
    import sim.pool3d as M

    monkeypatch.setattr(net, "PING", 0.1)
    h, g = pair()
    try:
        _until(lambda: h.rtt is not None and g.rtt is not None)
        assert 0 <= h.rtt < 1 and 0 <= g.rtt < 1
        assert h.poll("pong") is None and g.poll("pong") is None and not h._out and not g._out
        text, _ = M.ping_text(h)
        assert text.startswith("핑 ") and text.endswith("ms")
        h.rtt = None
        assert M.ping_text(h)[0] == "핑 -"
    finally:
        g.close()
    _until(lambda: h.closed, 3)
    assert M.ping_text(h)[0] == "끊김"
    h.close()
