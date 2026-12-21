"""pooltool 8볼 1:1 네트워크 대전 (방 만들기 / 방 목록 또는 IP 로 참가). TCP 한 줄 = JSON 메시지 하나.
중계 서버(sim/pool3d_relay.py)가 설정돼 있으면 둘 다 서버로 접속해 방 목록에서 만남 (포트포워딩 불필요),
없거나 닿지 않으면 방장 PC 로 직접 접속 (같은 공유기 / 포트포워딩).
방장 = Player 1 (먼저 브레이크). 샷마다 친 쪽이 큐 값 + 치기 직전 모든 공 위치를 보내고 (shot),
계산이 끝나면 결과 = 공마다 움직임 기록 + 이벤트를 보냄 (result). 받는 쪽은 직접 계산하지 않고 그 결과를 그대로 씀
→ CPU·설정이 달라 물리 계산이 조금 달라도 들어간 공과 차례가 양쪽에서 같음. 랙은 방장이 보낸 시드로 같게 만듦.
"""
from __future__ import annotations

import atexit
import base64
import json
import queue
import os
import random
import re
import select
import socket
import threading
import time
import zlib
from collections import defaultdict

PORT = 50555
PORTS = (PORT, 41555, 32555, 23555, 0)  # Windows 가 포트 대역을 예약해 막는 경우가 있음 → 차례로, 마지막은 OS 가 고른 빈 포트
RELAY_PORT = 50556
RELAY: list = [None]  # (주소, 포트) 중계 서버. pool3d 가 relay_address() 로 정함. None = 직접 접속만
VERSION = 4  # 2: ping (상대가 말없이 사라져도 알아챔), 3: 샷 결과를 친 쪽이 보냄 + 끊겨도 다시 이음, 4: 로그인 토큰 안 보냄
HELLO = 5.0  # 초: 접속한 쪽의 첫 메시지를 기다리는 시간
PING, LAG, DROP, GONE = 1.0, 4.0, 8.0, 60.0  # 초: ping 간격 / 이만큼 조용하면 통신 불량 (치기 막음) / 끊고 다시 잇기 / 포기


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
    """한 판 동안의 상대. 연결이 끊겨도 GONE 초 동안은 다시 이어 붙임 (참가자가 방장에게 다시 접속).
    ping 말고는 메시지마다 번호(s)를 붙이고 상대가 받았다고(ack) 할 때까지 보관 → 다시 이어지면 못 받은 것부터 다시 보냄."""

    def __init__(self, sock: socket.socket, f, name: str, peer_name: str, seed: int, sid: str,
                 srv=None, dial=None) -> None:
        self.name, self.peer_name, self.seed, self.sid = name, peer_name, seed, sid
        self.boxes: dict[str, queue.Queue] = defaultdict(queue.Queue)  # 메시지 종류별 (기다리는 동안 다른 종류를 버리지 않게)
        self.aim: dict | None = None  # 상대가 조준하는 모습, 마지막 것만 (sim/pool3d_live.py)
        self.closed = False  # 완전히 끝 (상대가 나감 / GONE 초 동안 못 이음)
        self.up = False  # 지금 연결돼 있음
        self.down_since = 0.0
        self.rules: dict | None = None
        self.last = time.monotonic()  # 마지막으로 뭐라도 받은 때
        self.rtt: float | None = None  # 핑: 내 ping 이 상대에게 갔다 돌아오기까지 (초). 상대가 v1.0.6 이하면 안 잼
        self._lock = threading.Lock()  # 보내기·다시 이어 붙이기 (줄이 섞이거나 순서가 바뀌지 않게)
        self._sock = None
        self._gen = 0  # 연결 번호: 예전 연결의 읽기 스레드가 끝나도 새 연결을 끊긴 걸로 보지 않게
        self._seq = 0  # 내가 보낸 마지막 번호
        self._got = 0  # 상대에게서 받은 마지막 번호
        self._out: list[tuple[int, dict]] = []  # 상대가 아직 받았다고 안 한 메시지
        self._srv, self._dial = srv, dial  # 방장: 다시 접속을 받을 소켓(또는 RelayRoom) / 참가자: 다시 접속하는 함수
        self._attach(sock, f, 0)
        threading.Thread(target=self._ping, daemon=True).start()
        if srv is not None:
            threading.Thread(target=self._accept, daemon=True).start()
        atexit.register(self.close)  # 창을 닫아 끝나도 상대가 GONE 초나 기다리지 않게 bye

    def _attach(self, sock: socket.socket, f, peer_got: int) -> None:
        """새 연결로 바꾸고, 상대가 못 받은 메시지를 순서대로 다시 보냄."""
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # 작은 메시지를 모았다 보내지 않음 (최대 0.2초 지연)
        with self._lock:
            old, self._sock = self._sock, sock
            self._gen += 1
            gen = self._gen
            self._out = [(s, m) for s, m in self._out if s > peer_got]
            self.up, self.last = True, time.monotonic()
            try:
                for _, m in self._out:
                    sock.sendall(_line(m))
            except OSError:
                pass  # 읽기 스레드가 곧 끊김을 알아챔
        if gen > 1:
            log("reconnected, resent", len(self._out))
        _shut(old)  # 한쪽만 끊김을 먼저 알아챈 경우의 예전 연결
        threading.Thread(target=self._read, args=(sock, f, gen), daemon=True).start()

    def _read(self, sock, f, gen: int) -> None:
        try:
            for line in f:
                self.last = time.monotonic()
                msg = json.loads(line)
                if "ack" in msg:
                    with self._lock:
                        self._out = [(s, m) for s, m in self._out if s > msg["ack"]]
                t = msg.get("t", "")
                if t == "bye":
                    log("opponent left")
                    self.closed = True
                    break
                if t == "ping":
                    if "ts" in msg:  # 보낸 시각을 그대로 돌려줌 → 상대가 왕복 시간을 잼
                        self.send({"t": "pong", "ts": msg["ts"]})
                    continue
                if t == "pong":
                    self.rtt = time.monotonic() - msg["ts"]
                    continue
                if t == "aim":
                    self.aim = msg
                    continue
                s = msg.get("s", 0)
                if s <= self._got:  # 다시 이어지며 두 번 온 것
                    continue
                self._got = s
                self.boxes[t].put(msg)
        except (OSError, ValueError) as e:
            log("connection read ended:", type(e).__name__, e)
        self._lost(gen)

    def _lost(self, gen: int) -> None:
        """이 연결은 버리고 다시 잇기 시작 (Windows 는 소켓을 닫아도 막혀 있는 읽기가 안 깨어날 때가 있어 기다리지 않음)."""
        with self._lock:
            if gen != self._gen or self.closed:
                return
            self._gen += 1  # 예전 연결의 읽기 스레드가 나중에 끝나도 무시
            self.up, self.down_since = False, time.monotonic()
            sock, self._sock = self._sock, None
        _shut(sock)
        log("connection lost, waiting to reconnect")
        if self._dial is not None:
            threading.Thread(target=self._redial, daemon=True).start()

    def _redial(self) -> None:
        """참가자: 방장에게 다시 접속될 때까지 계속 시도."""
        while not self.up and not self.closed:
            try:
                sock = self._dial()
                sock.settimeout(5)
                sock.sendall(_line({"t": "resume", "v": VERSION, "sid": self.sid, "got": self._got}))
                f = sock.makefile("r", encoding="utf-8")
                got = json.loads(f.readline() or "{}")
                if got.get("t") == "resume" and got.get("sid") == self.sid:
                    self._attach(sock, f, got["got"])
                    return
                sock.close()
            except ConnectionRefusedError:  # 방장 PC 는 닿는데 포트가 닫힘 / 중계 서버에 방이 없음 = 방장이 게임을 나감
                log("redial refused: host left")
                self.close()
                return
            except (OSError, ValueError) as e:
                log("redial failed:", type(e).__name__)
            time.sleep(1.0)

    def _accept(self) -> None:
        """방장: 대전 내내 같은 포트에서 다시 접속을 받음 (한쪽만 끊김을 먼저 알아챈 경우도 새 연결로 바꿈)."""
        srv = self._srv
        srv.settimeout(1.0)
        while not self.closed:
            try:
                sock, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                sock.settimeout(5)
                f = sock.makefile("r", encoding="utf-8")
                got = json.loads(f.readline() or "{}")
                if got.get("t") == "resume" and got.get("v") == VERSION and got.get("sid") == self.sid:
                    sock.sendall(_line({"t": "resume", "sid": self.sid, "got": self._got}))
                    self._attach(sock, f, got["got"])
                    continue
            except (OSError, ValueError):
                pass
            sock.close()  # 다른 사람·다른 대전

    def _ping(self) -> None:
        """와이파이 끊김은 TCP 가 알려 주지 않음 → 서로 ping. DROP 초 조용하면 끊고 다시 잇기, GONE 초 못 이으면 끝."""
        while not self.closed:
            self.send({"t": "ping", "ts": time.monotonic()})
            time.sleep(PING)
            now = time.monotonic()
            if self.up and now - self.last > DROP:
                log(f"silent {now - self.last:.1f}s, dropping connection")
                self._lost(self._gen)
            elif not self.up and now - self.down_since > GONE:
                log("could not reconnect, giving up")
                self.close()

    def send(self, msg: dict) -> None:
        with self._lock:
            if msg["t"] == "ping":
                msg = {**msg, "ack": self._got}
            elif msg["t"] in ("pong", "aim"):
                pass  # 번호 없음: 끊긴 동안의 것은 다시 보낼 필요 없음
            else:
                self._seq += 1
                msg = {**msg, "s": self._seq}
                self._out.append((self._seq, msg))
            if not self.up or self.closed:
                return  # 다시 이어지면 보냄
            try:
                self._sock.sendall(_line(msg))
            except OSError:
                gen = self._gen
            else:
                return
        self._lost(gen)

    def wait(self, kind: str) -> dict:
        """kind 메시지가 올 때까지 대기 (끊겨도 다시 이어지길 기다림). 완전히 끝나면 {"t": "bye"}."""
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

    def ready(self, kind: str) -> bool:
        return not self.boxes[kind].empty()

    def drain(self, kind: str) -> None:
        while self.poll(kind) is not None:
            pass

    def close(self) -> None:
        """나감: 상대에게 bye (다시 접속을 기다리지 않게) 후 끊음."""
        if self.closed and self._sock is None:
            return
        with self._lock:
            if self.up and not self.closed:
                try:
                    self._sock.settimeout(1)
                    self._sock.sendall(_line({"t": "bye"}))
                except OSError:
                    pass
            self.closed = True
            sock, self._sock = self._sock, None
        _shut(sock)
        if self._srv is not None:
            self._srv.close()


def _line(msg: dict) -> bytes:
    return (json.dumps(msg) + "\n").encode("utf-8")


def _shut(sock) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)  # makefile 이 소켓을 잡고 있으면 close() 만으론 상대에게 끊김이 안 감
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _hello(sock: socket.socket, msg: dict):
    sock.sendall(_line(msg))
    f = sock.makefile("r", encoding="utf-8")
    line = f.readline()
    if not line:
        raise ConnectionError("상대가 연결을 끊음")
    got = json.loads(line)
    if not isinstance(got, dict) or got.get("t") != "hello" or got.get("v") != VERSION:
        raise ConnectionError("게임 버전이 다름")
    return got, f


def _peer_name(got: dict) -> str:
    """상대(또는 방 목록)가 보낸 닉네임 (확인 안 된 값) → 화면이 깨지지 않게 한 줄, 20자까지."""
    return " ".join(str(got.get("name", "")).split())[:20] or "상대"


def relay_address(root) -> tuple[str, int] | None:
    """중계 서버 주소: 환경변수 POOL3D_RELAY 또는 root/relay.txt 의 "주소[:포트]". 없으면 None."""
    text = os.environ.get("POOL3D_RELAY")
    if not text:
        try:
            text = (root / "relay.txt").read_text(encoding="utf-8")
        except OSError:
            return None
    text = text.strip()
    if not text:
        return None
    h, _, p = text.rpartition(":") if text.count(":") == 1 else (text, "", "")
    return (h, int(p)) if p else (text, RELAY_PORT)


def is_room_code(text: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9]{6}", text.strip()) is not None


def _relay_line(sock) -> dict:
    """중계 서버가 보낸 한 줄. 한 바이트씩: 짝지어진 뒤 바로 오는 상대 데이터까지 읽어 버리지 않게."""
    buf = b""
    while not buf.endswith(b"\n"):
        c = sock.recv(1)
        if not c:
            raise ConnectionError("중계 서버 연결 끊김")
        buf += c
        if len(buf) > 512:
            raise ConnectionError("중계 서버 응답 이상")
    got = json.loads(buf)
    if not isinstance(got, dict):
        raise ConnectionError("중계 서버 응답 이상")
    return got


RELAY_ERRORS = {"no_room": "방이 없거나 이미 끝났습니다", "busy": "방에 이미 상대가 있습니다", "full": "중계 서버가 가득 찼습니다"}


def relay_rooms(addr: tuple, timeout: float = 5.0) -> list[tuple[str, str]]:
    """상대를 기다리는 방: [(방 코드, 방장 닉네임)], 새 방부터."""
    with socket.create_connection(addr, timeout=timeout) as sock:
        sock.sendall(_line({"relay": "list"}))
        with sock.makefile("rb") as f:
            got = json.loads(f.readline(65536) or b"null")
    rooms = got.get("rooms") if isinstance(got, dict) else None
    if not isinstance(rooms, list):  # 목록을 모르는 예전 서버는 그냥 끊음
        raise ConnectionError("중계 서버가 예전 버전")
    return [(r["room"], _peer_name(r)) for r in rooms if isinstance(r, dict) and is_room_code(str(r.get("room")))]


def relay_join(addr: tuple, code: str, timeout: float) -> socket.socket:
    """참가자: 중계 서버에서 방 code 의 방장과 짝지어진 소켓. 방이 없으면 ConnectionRefusedError (방장이 나감)."""
    sock = socket.create_connection(addr, timeout=timeout)
    try:
        sock.sendall(_line({"relay": "join", "room": code.strip().upper()}))
        got = _relay_line(sock)
    except BaseException:
        _shut(sock)
        raise
    if got.get("t") != "paired":
        _shut(sock)
        msg = RELAY_ERRORS.get(got.get("msg"), "중계 서버 오류")
        raise ConnectionRefusedError(msg) if got.get("msg") == "no_room" else ConnectionError(msg)
    return sock


class RelayRoom:
    """중계 서버의 방: listen() 소켓 대신 host()·Peer 가 같은 모양(settimeout/accept/close)으로 씀.
    방장은 서버에 대기 줄을 늘 열어 둠 → 참가자가 처음 들어올 때도, 끊겨서 다시 들어올 때도 그 줄과 짝지어짐."""

    REFRESH = 30.0  # 초: 새 대기 줄을 엶 (방장 쪽 네트워크가 잠깐 끊겼다 와도 살아 있는 줄이 있게. 서버는 60초 뒤 정리)
    SETTLE = 5.0    # 초: 더 새 줄이 생기고 이만큼 지났는데 조용한 줄은 닫음 (서버는 가장 새 줄부터 짝지음 → 다시 쓰일 일 없음)

    def __init__(self, addr: tuple, name: str = "") -> None:
        self.addr, self.name, self.room, self.key = addr, name, None, None
        self.open = True  # 방 목록에 보임
        self.closed = False
        self._timeout: float | None = None
        self._lines: list[tuple[socket.socket, float]] = []  # (대기 줄, 연 때). 서버는 가장 최근 줄부터 짝지음
        self._register()  # 서버에 못 닿으면 OSError → listen() 이 직접 접속으로

    def _register(self) -> None:
        sock = socket.create_connection(self.addr, timeout=5)
        try:
            sock.sendall(_line({"relay": "host", "open": self.open, **(
                {"name": self.name} if self.room is None else {"room": self.room, "key": self.key})}))
            got = _relay_line(sock)
            if "room" not in got:
                raise ConnectionError(RELAY_ERRORS.get(got.get("msg"), "중계 서버 오류"))
        except BaseException:
            _shut(sock)
            raise
        self.room, self.key = got["room"], got["key"]
        self._lines.append((sock, time.monotonic()))

    def unlist(self) -> None:
        """대전 시작: 끊겨서 다시 잇는 동안에도 목록에 안 보이게 서버에 알림."""
        self.open = False
        try:
            self._register()
        except (OSError, ValueError):  # 다음 새 줄에서 알려짐
            pass

    def settimeout(self, t: float | None) -> None:
        self._timeout = t

    def accept(self):
        if self.closed:
            raise OSError("방 닫힘")
        now = time.monotonic()
        if not self._lines or now - self._lines[-1][1] > self.REFRESH:
            try:
                self._register()
            except (OSError, ValueError):
                if not self._lines:  # 서버에 잠깐 못 닿음 → 다음 accept 에서 다시
                    time.sleep(self._timeout or 1.0)
                    raise socket.timeout from None
        try:
            ready = select.select([s for s, _ in self._lines], [], [], self._timeout)[0]
        except (OSError, ValueError):  # close() 가 다른 스레드에서 줄을 닫음
            if self.closed:
                raise OSError("방 닫힘") from None
            raise socket.timeout from None
        # 예전 줄은 새 줄이 자리 잡은 뒤에만 닫음: 새 줄을 여는 순간 예전 줄과 짝지어진 참가자를 끊지 않게
        now = time.monotonic()
        for (sock, _), (_, newer) in zip(self._lines, self._lines[1:]):
            if sock not in ready and now - newer > self.SETTLE:
                self._drop(sock)
        if not ready:
            raise socket.timeout
        sock = ready[-1]
        self._drop(sock, shut=False)
        try:
            sock.settimeout(5)
            got = _relay_line(sock)
        except (OSError, ValueError):  # 서버가 줄을 닫음 (오래됨 등)
            got = {}
        if got.get("t") != "paired":
            _shut(sock)
            raise socket.timeout
        try:
            self._register()  # 바로 다음 줄: 이 접속이 끊겨 상대가 다시 들어올 자리
        except (OSError, ValueError):
            pass
        return sock, None

    def _drop(self, sock, shut: bool = True) -> None:
        self._lines = [(s, t) for s, t in self._lines if s is not sock]
        if shut:
            _shut(sock)

    def close(self) -> None:
        self.closed = True
        lines, self._lines = self._lines, []
        for sock, _ in lines:
            _shut(sock)


def listen(ports=PORTS, relay: bool = True, name: str = ""):
    """방 만들기: 중계 서버가 설정돼 있으면 거기 방(RelayRoom), 아니면(또는 서버에 못 닿으면) ports 를 차례로 연 소켓.
    name = 방 목록에 보일 방장 닉네임."""
    if relay and RELAY[0] is not None:
        try:
            return RelayRoom(RELAY[0], name)
        except (OSError, ValueError) as e:
            log("relay unreachable, direct:", type(e).__name__, e)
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


def address(srv) -> str:
    """상대가 '참가' 칸에 넣을 것: 방 코드, 또는 IP (기본 포트가 아니면 IP:포트)."""
    if isinstance(srv, RelayRoom):
        return srv.room
    port = srv.getsockname()[1]
    return local_ip() if port == PORT else f"{local_ip()}:{port}"


def host(name: str, port: int | None = None, timeout: float | None = None, stop: threading.Event | None = None,
         srv=None, rules: dict | None = None) -> Peer:
    """방 만들기: 한 명이 접속할 때까지 대기 (stop 이 켜지면 중단). 말이 없거나 버전이 다른 접속은 끊고 계속 기다림.
    srv = listen() 으로 미리 연 소켓 (주소를 먼저 보여 주려고). 없으면 port(없으면 PORTS) 로 엶."""
    if srv is None:
        srv = listen((port,), relay=False) if port is not None else listen(name=name)
    srv.settimeout(0.5)
    waited = 0.0
    try:
        while True:
            if stop is not None and stop.is_set():
                raise ConnectionError("취소됨")
            try:
                sock, _ = srv.accept()
            except socket.timeout:
                waited += 0.5
                if timeout is not None and waited >= timeout:
                    raise
                continue
            seed, sid = random.randrange(1 << 30), f"{random.getrandbits(64):016x}"
            try:
                sock.settimeout(HELLO)
                got, f = _hello(sock, {"t": "hello", "v": VERSION, "name": name, "seed": seed, "sid": sid,
                                       "rules": rules})
            except (OSError, ValueError):
                _shut(sock)
                continue
            if stop is not None and stop.is_set():  # 인사하는 사이에 취소함
                _shut(sock)
                raise ConnectionError("취소됨")
            if isinstance(srv, RelayRoom):
                srv.unlist()
            peer = Peer(sock, f, name, _peer_name(got), seed, sid, srv=srv)  # srv 는 다시 접속용으로 계속 엶
            break
    except BaseException:
        srv.close()
        raise
    peer.rules = rules  # 이번 대전의 룰 = 방장 것 (None = 기본)
    return peer


def join(ip: str, name: str, port: int = PORT, timeout: float = 10.0) -> Peer:
    """ip 는 방장 화면에 나온 그대로: 방 코드 "K7Q2MX" (중계 서버), "192.168.0.5" 또는 "192.168.0.5:41555"."""
    ip = ip.strip()
    if RELAY[0] is not None and is_room_code(ip):
        relay = RELAY[0]
        sock = relay_join(relay, ip, timeout)
        dial = lambda: relay_join(relay, ip, 3)  # noqa: E731
    else:
        if ip.count(":") == 1:
            ip, p = ip.split(":")
            ip, port = ip.strip(), int(p)
        sock = socket.create_connection((ip, port), timeout=timeout)
        dial = lambda: socket.create_connection((ip, port), timeout=3)  # noqa: E731
    try:
        got, f = _hello(sock, {"t": "hello", "v": VERSION, "name": name})  # timeout 은 인사까지 적용
    except BaseException:
        _shut(sock)
        raise
    peer = Peer(sock, f, name, _peer_name(got), int(got["seed"]), got["sid"], dial=dial)
    peer.rules = got.get("rules")  # 방장의 룰 (검사는 적용할 때 sim/pool3d_menu.check_rules)
    return peer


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


def result_msg(system, n: int) -> dict:
    """친 쪽의 판정 재료: 이벤트(종류·공 번호·시간) + 공마다 최종 상태. 압축해서 브레이크도 수십 KB.
    공 움직임 전체(브레이크 8MB)는 안 보냄 → 애니메이션은 받는 쪽이 직접 계산한 것."""
    ev = [[str(e.event_type), [[a.id, str(a.agent_type)] for a in e.agents], float(e.time)] for e in system.events]
    final = {bid: [b.state.rvw.tolist(), int(b.state.s), float(b.state.t)] for bid, b in system.balls.items()}
    z = zlib.compress(json.dumps({"events": ev, "final": final, "t": float(system.t)}).encode("utf-8"), 6)
    return {"t": "result", "n": n, "z": base64.b64encode(z).decode("ascii")}


def apply_result(system, msg: dict) -> list[str]:
    """받는 쪽이 계산한 system 의 이벤트·최종 상태를 친 쪽 것으로 바꿈. 최종 상태가 달랐던 공 번호를 돌려줌."""
    import numpy as np
    from pooltool.events.datatypes import Agent, AgentType, Event, EventType
    from pooltool.objects.ball.datatypes import BallState

    d = json.loads(zlib.decompress(base64.b64decode(msg["z"])))
    system.events = [Event(EventType(t), tuple(Agent(id=i, agent_type=AgentType(k)) for i, k in agents), tm)
                     for t, agents, tm in d["events"]]
    moved = []
    for bid, (rvw, s, t) in d["final"].items():
        b = system.balls[bid]
        rvw = np.array(rvw, dtype=np.float64)
        if not (np.array_equal(b.state.rvw, rvw) and b.state.s == s):
            moved.append(bid)
        b.state = BallState(rvw=rvw, s=s, t=t)
    system.t = d["t"]
    return moved


LOG: list = [None]  # 진단 로그 파일 경로 (pool3d 가 정함). 딜레이·멈춤 원인 찾기용


def log(*a) -> None:
    path = LOG[0]
    if path is None:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d} " + " ".join(map(str, a)) + "\n")
    except OSError:
        pass


class RemotePlayer:
    """pooltool AIPlayer 자리에 끼우는 원격 상대: decide() 는 상대가 친 샷이 올 때까지 기다림."""

    def __init__(self, peer: Peer) -> None:
        self.peer = peer

    def decide(self, system, game):
        import pooltool as pt

        from sim.pool3d_ai import Decision

        msg = self.peer.wait("shot")
        log("shot received", getattr(game, "shot_number", None), msg["t"])
        if msg["t"] == "bye":
            raise ConnectionError("상대 연결 끊김")
        act = pt.ai.action.Action(V0=msg["V0"], phi=msg["phi"], theta=msg["theta"], a=msg["a"], b=msg["b"])
        return Decision(act, msg["ball_call"], msg["pocket_call"], None, None, "remote", balls=msg["balls"])
