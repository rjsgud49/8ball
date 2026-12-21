"""중계 서버로 친구와 대전: 방 목록으로 만나기, 끊겼다 다시 잇기, 방장이 나감, 서버에 못 닿으면 직접 접속."""
import asyncio
import threading
import time

import pytest

from sim import pool3d_net as net
from sim import pool3d_relay as relay


@pytest.fixture
def server(monkeypatch):
    loop = asyncio.new_event_loop()
    srv = loop.run_until_complete(relay.serve("127.0.0.1", 0))
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    addr = ("127.0.0.1", srv.sockets[0].getsockname()[1])
    monkeypatch.setattr(net, "RELAY", [addr])
    yield addr

    async def shutdown():
        srv.close()
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()

    asyncio.run_coroutine_threadsafe(shutdown(), loop).result(2)
    loop.call_soon_threadsafe(loop.stop)
    t.join(2)


def _thread(fn):
    t = threading.Thread(target=fn, daemon=True)  # 테스트가 실패해도 기다리는 방장 때문에 pytest 가 안 끝나는 일 없게
    t.start()
    return t


def _until(cond, sec=10.0):
    end = time.monotonic() + sec
    while not cond():
        assert time.monotonic() < end
        time.sleep(0.05)


def pair(code_case=str.lower):
    srv = net.listen()
    assert isinstance(srv, net.RelayRoom) and net.is_room_code(net.address(srv))
    res = {}
    t = _thread(lambda: res.update(h=net.host("방장", srv=srv, rules={"cloth": "fast"})))
    g = net.join(code_case(net.address(srv)), "손님", timeout=5)  # 소문자로 쳐도 됨
    t.join(5)
    return res["h"], g


def test_meet_by_room_code_and_exchange(server):
    h, g = pair()
    try:
        assert (h.peer_name, g.peer_name) == ("손님", "방장") and h.seed == g.seed and g.rules == {"cloth": "fast"}
        big = {"t": "result", "z": "x" * 200_000}  # 브레이크 결과 크기
        h.send(big)
        g.send({"t": "shot", "V0": 3.0})
        assert g.wait("result")["z"] == big["z"] and h.wait("shot")["V0"] == 3.0
    finally:
        g.close()
    _until(lambda: h.closed, 3)  # bye 도 중계됨
    h.close()


def test_reconnect_through_relay(server, monkeypatch):
    monkeypatch.setattr(net, "PING", 0.1)
    h, g = pair()
    try:
        net._shut(g._sock)  # 참가자 쪽 연결이 끊김 → 서버가 방장 쪽도 끊음 → 둘 다 서버로 다시
        h.send({"t": "result", "x": 1})
        g.send({"t": "shot", "x": 2})
        assert g.wait("result")["x"] == 1 and h.wait("shot")["x"] == 2
        _until(lambda: g.up and h.up)
        net._shut(h._sock)  # 이번엔 방장 쪽
        h.send({"t": "result", "x": 3})
        assert g.wait("result")["x"] == 3
        assert not g.closed and not h.closed
    finally:
        g.close()
        h.close()


def test_host_vanishes_guest_gives_up(server, monkeypatch):
    """방장이 bye 없이 사라짐 (게임이 죽음) → 서버의 방이 없어짐 → 참가자는 GONE 초 기다리지 않고 끝."""
    monkeypatch.setattr(net, "PING", 0.1)
    h, g = pair()
    h.closed = True  # 방장 스레드들 멈춤
    h._srv.close()
    net._shut(h._sock)
    _until(lambda: g.closed, 5)
    with pytest.raises(ConnectionError):
        net.RemotePlayer(g).decide(None, None)


def test_room_list(server, monkeypatch):
    """기다리는 방만 목록에: 대전을 시작하면 (끊겨서 다시 잇는 동안에도) 빠지고, 방장이 취소하면 사라짐."""
    assert net.relay_rooms(server) == []
    a, b = net.listen(name="  철수\n"), net.listen(name="영희" * 20)
    assert net.relay_rooms(server) == [(b.room, "영희" * 10), (a.room, "철수")]
    b.close()
    _until(lambda: net.relay_rooms(server) == [(a.room, "철수")], 3)
    res = {}
    t = _thread(lambda: res.update(h=net.host("철수", srv=a)))
    g = net.join(net.relay_rooms(server)[0][0], "손님", timeout=5)
    t.join(5)
    try:
        assert net.relay_rooms(server) == []
        g._dial = lambda: (_ for _ in ()).throw(OSError())  # 참가자가 못 돌아오는 동안
        net._shut(g._sock)
        _until(lambda: not res["h"].up)
        for _ in range(10):
            assert net.relay_rooms(server) == []
            time.sleep(0.05)
    finally:
        g.close()
        res["h"].close()


def test_room_stays_listed_after_bad_guest(server):
    """버전이 다른 손님이 들어왔다 나가도 방은 목록에 그대로."""
    srv = net.listen(name="방장")
    stop = threading.Event()

    def wait():
        try:
            net.host("방장", srv=srv, stop=stop)
        except ConnectionError:
            pass

    t = _thread(wait)
    bad = net.relay_join(server, srv.room, 5)
    bad.sendall(b'{"t": "hello", "v": 1}\n')
    _until(lambda: net.relay_rooms(server) == [(srv.room, "방장")], 5)
    net._shut(bad)
    stop.set()
    t.join(5)


def test_old_server_without_list(monkeypatch):
    import socket

    with socket.create_server(("127.0.0.1", 0)) as s:
        _thread(lambda: s.accept()[0].close())
        with pytest.raises((ConnectionError, ValueError)):
            net.relay_rooms(s.getsockname())


def test_unknown_code(server):
    with pytest.raises(ConnectionRefusedError, match="방이 없거나"):
        net.join("ZZZZZZ", "손님", timeout=5)


def test_room_survives_refresh(server, monkeypatch):
    """방장 대기 줄을 계속 새로 열어도 (30초마다) 방 코드는 그대로, 참가 가능."""
    monkeypatch.setattr(net.RelayRoom, "REFRESH", 0.05)
    srv = net.listen()
    code = net.address(srv)
    srv.settimeout(0.1)
    for _ in range(10):
        with pytest.raises(TimeoutError):
            srv.accept()
    assert srv.room == code
    res = {}
    t = _thread(lambda: res.update(h=net.host("방장", srv=srv)))
    g = net.join(code, "손님", timeout=5)
    t.join(5)
    assert res["h"].peer_name == "손님"
    g.close()
    res["h"].close()


def test_relay_down_falls_back_to_direct(monkeypatch):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()  # 아무도 안 듣는 포트
    monkeypatch.setattr(net, "RELAY", [dead])
    srv = net.listen((0,))
    try:
        assert isinstance(srv, socket.socket) and not net.is_room_code(net.address(srv))
    finally:
        srv.close()


def test_relay_address(tmp_path, monkeypatch):
    monkeypatch.delenv("POOL3D_RELAY", raising=False)
    assert net.relay_address(tmp_path) is None
    (tmp_path / "relay.txt").write_text(" relay.example.com \n", encoding="utf-8")
    assert net.relay_address(tmp_path) == ("relay.example.com", net.RELAY_PORT)
    monkeypatch.setenv("POOL3D_RELAY", "1.2.3.4:6000")
    assert net.relay_address(tmp_path) == ("1.2.3.4", 6000)
    assert net.is_room_code("k7q2mx") and not net.is_room_code("1.2.3.4") and not net.is_room_code("1.2.3.4:6000")
