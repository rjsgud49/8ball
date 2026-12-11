"""pooltool 8볼 1:1 네트워크 대전 (방 만들기 / IP 참가, 서버 없음). TCP 한 줄 = JSON 메시지 하나.
방장 = Player 1 (먼저 브레이크). 샷마다 친 쪽이 큐 값 + 치기 직전 모든 공 위치를 보냄 → 받는 쪽은 위치를 맞추고 같은 샷을 시뮬.
랙은 방장이 보낸 시드로 양쪽이 같게 만듦.
shortcut: 같은 샷의 결과(들어간 공)는 양쪽이 각자 계산 → 부동소수 차이로 아주 드물게 어긋날 수 있음. 어긋나면 방장 결과를 보내 덮어쓰는 동기화로.
"""
from __future__ import annotations

import json
import queue
import random
import socket
import threading
import time
from collections import defaultdict

PORT = 50555
PORTS = (PORT, 41555, 32555, 23555, 0)  # Windows 가 포트 대역을 예약해 막는 경우가 있음 → 차례로, 마지막은 OS 가 고른 빈 포트
VERSION = 2  # 2: ping (상대가 말없이 사라져도 알아챔)
PING, LAG, DEAD = 3.0, 6.0, 15.0  # 초: ping 간격 / 이만큼 조용하면 통신 불량 (치기 막음) / 끊긴 것으로


def local_ip() -> str:
    """같은 네트워크의 상대가 접속할 내 IP (실제로 패킷을 보내지는 않음)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class Peer:
    def __init__(self, sock: socket.socket, f, name: str, peer_name: str, seed: int) -> None:
        self.sock, self.name, self.peer_name, self.seed = sock, name, peer_name, seed
        self.boxes: dict[str, queue.Queue] = defaultdict(queue.Queue)  # 메시지 종류별 (기다리는 동안 다른 종류를 버리지 않게)
        self.closed = False
        self._file = f  # 인사 때 쓴 버퍼 그대로 (새로 만들면 이미 읽어 둔 데이터를 잃음)
        self.last = time.monotonic()  # 마지막으로 뭐라도 받은 때
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._ping, daemon=True).start()

    def _read(self) -> None:
        try:
            for line in self._file:
                self.last = time.monotonic()
                msg = json.loads(line)
                if msg.get("t") != "ping":
                    self.boxes[msg.get("t", "")].put(msg)
        except (OSError, ValueError):
            pass
        self.closed = True

    def _ping(self) -> None:
        """와이파이 끊김·강제 종료는 TCP 가 알려 주지 않음 → 서로 ping, DEAD 초 동안 조용하면 끊긴 것."""
        while not self.closed:
            self.send({"t": "ping"})
            time.sleep(PING)
            if time.monotonic() - self.last > DEAD:
                self.close()

    def send(self, msg: dict) -> None:
        try:
            self.sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
        except OSError:
            self.closed = True

    def wait(self, kind: str) -> dict:
        """kind 메시지가 올 때까지 대기. 연결이 끊기면 {"t": "bye"}."""
        while True:
            try:
                return self.boxes[kind].get(timeout=0.2)
            except queue.Empty:
                if self.closed:
                    return {"t": "bye"}

    def poll(self, kind: str) -> dict | None:
        try:
            return self.boxes[kind].get_nowait()
        except queue.Empty:
            return None

    def drain(self, kind: str) -> None:
        while self.poll(kind) is not None:
            pass

    def close(self) -> None:
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # makefile 이 소켓을 잡고 있으면 close() 만으론 상대에게 끊김이 안 감
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _hello(sock: socket.socket, msg: dict):
    sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
    f = sock.makefile("r", encoding="utf-8")
    line = f.readline()
    if not line:
        raise ConnectionError("상대가 연결을 끊음")
    got = json.loads(line)
    if got.get("t") != "hello" or got.get("v") != VERSION:
        raise ConnectionError("게임 버전이 다름")
    return got, f


def _check(sock, got: dict, verify) -> str:
    """verify(token) → 인증된 계정 닉네임 또는 None. 인증 안 된 상대는 연결 끊음. verify 없으면 보낸 이름 그대로."""
    if verify is None:
        return got.get("name", "상대")
    nick = verify(got.get("token"))
    if nick is None:
        sock.close()
        raise ConnectionError("상대가 이메일 인증된 계정이 아님")
    return nick


def listen(ports=PORTS) -> socket.socket:
    """방 만들기용 소켓: ports 를 차례로 시도 (전부 막히면 마지막 OSError)."""
    err = None
    for port in ports:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind(("0.0.0.0", port))
            srv.listen(1)
            return srv
        except OSError as e:
            srv.close()
            err = e
    raise err


def address(srv: socket.socket) -> str:
    """상대가 '참가' 칸에 넣을 주소. 기본 포트면 IP 만."""
    port = srv.getsockname()[1]
    return local_ip() if port == PORT else f"{local_ip()}:{port}"


def host(name: str, port: int | None = None, timeout: float | None = None, stop: threading.Event | None = None,
         token: str | None = None, verify=None, srv: socket.socket | None = None) -> Peer:
    """방 만들기: 한 명이 접속할 때까지 대기 (stop 이 켜지면 중단). token/verify = Firebase 로그인 (sim/pool3d_auth).
    srv = listen() 으로 미리 연 소켓 (주소를 먼저 보여 주려고). 없으면 port(없으면 PORTS) 로 엶."""
    if srv is None:
        srv = listen((port,) if port is not None else PORTS)
    srv.settimeout(0.5)
    waited = 0.0
    try:
        while True:
            if stop is not None and stop.is_set():
                raise ConnectionError("취소됨")
            try:
                sock, _ = srv.accept()
                break
            except socket.timeout:
                waited += 0.5
                if timeout is not None and waited >= timeout:
                    raise
    finally:
        srv.close()
    seed = random.randrange(1 << 30)
    got, f = _hello(sock, {"t": "hello", "v": VERSION, "name": name, "seed": seed, "token": token})
    return Peer(sock, f, name, _check(sock, got, verify), seed)


def join(ip: str, name: str, port: int = PORT, timeout: float = 10.0, token: str | None = None, verify=None) -> Peer:
    """ip 는 "192.168.0.5" 또는 방장 화면에 나온 그대로 "192.168.0.5:41555"."""
    if ip.count(":") == 1:
        ip, p = ip.split(":")
        port = int(p)
    sock = socket.create_connection((ip.strip(), port), timeout=timeout)
    sock.settimeout(None)
    got, f = _hello(sock, {"t": "hello", "v": VERSION, "name": name, "token": token})
    return Peer(sock, f, name, _check(sock, got, verify), int(got["seed"]))


def snapshot(system) -> dict:
    """치기 직전 모든 공 위치/상태 (공 프리로 옮긴 큐볼 포함)."""
    return {bid: [list(map(float, b.state.rvw[0])), int(b.state.s)] for bid, b in system.balls.items()}


def apply_snapshot(system, snap: dict) -> None:
    for bid, (pos, s) in snap.items():
        if bid in system.balls:
            system.balls[bid].state.rvw[0] = pos
            system.balls[bid].state.s = s


def shot_msg(system, game) -> dict:
    c = system.cue
    return {"t": "shot", "V0": c.V0, "phi": c.phi, "theta": c.theta, "a": c.a, "b": c.b,
            "ball_call": game.shot_constraints.ball_call, "pocket_call": game.shot_constraints.pocket_call,
            "balls": snapshot(system)}


class RemotePlayer:
    """pooltool AIPlayer 자리에 끼우는 원격 상대: decide() 는 상대가 친 샷이 올 때까지 기다림."""

    def __init__(self, peer: Peer) -> None:
        self.peer = peer

    def decide(self, system, game):
        import pooltool as pt

        from sim.pool3d_ai import Decision

        msg = self.peer.wait("shot")
        if msg["t"] == "bye":
            raise ConnectionError("상대 연결 끊김")
        act = pt.ai.action.Action(V0=msg["V0"], phi=msg["phi"], theta=msg["theta"], a=msg["a"], b=msg["b"])
        return Decision(act, msg["ball_call"], msg["pocket_call"], None, None, "remote", balls=msg["balls"])
