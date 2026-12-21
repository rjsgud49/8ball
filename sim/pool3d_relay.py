"""친구와 대전 중계 서버: 방장과 참가자가 둘 다 여기로 접속 → 방 목록에서 고른 방으로 짝지어 바이트를 그대로 넘겨줌 (게임 내용은 안 봄).
공유기 포트포워딩 없이 인터넷 너머 친구와 대전하려고. 표준 라이브러리만 씀:
  python sim/pool3d_relay.py [--port 50556]
게임 쪽: exe/프로젝트 폴더의 relay.txt 또는 환경변수 POOL3D_RELAY 에 "서버주소[:포트]" (sim/pool3d_net.relay_address).

접속 첫 줄 (JSON 한 줄):
  {"relay": "host", "name": 닉네임, "open": true} → {"room": 코드, "key": 비밀}  새 방
  {"relay": "host", "room": 코드, "key": 비밀} → 같은 방에 대기 줄 하나 더 (방장이 늘 하나 열어 둠: 다시 접속 받기용)
                                               "open" = 목록에 보일지 (대전을 시작한 방장은 false)
  {"relay": "list"}                          → {"rooms": [{"room": 코드, "name": 닉네임}, ...]}  상대를 기다리는 방, 새 방부터
  {"relay": "join", "room": 코드}             → 대기 중인 방장 줄과 짝지음, 없으면 {"t": "error", "msg": "no_room" | "busy"}
짝지어지면 양쪽에 {"t": "paired"} 한 줄 후 그대로 중계. 한쪽이 끊으면 다른 쪽도 끊음.
방은 대기 줄도 진행 중인 대전도 없으면 사라짐.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import secrets

PORT = 50556
CODE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # 헷갈리는 0/O, 1/I 뺌
FIRST_LINE = 10.0  # 초: 접속 후 첫 줄을 기다리는 시간
WAIT = 60.0        # 초: 방장 대기 줄 최대 유지 (방장은 30초마다 새로 엶 → 죽은 줄은 여기서 정리)
IDLE = 120.0       # 초: 대전 중 아무 데이터도 없으면 끊음 (게임은 1초마다 ping)
MAX_WAITING = 3    # 방마다 대기 줄 수
MAX_ROOMS = 10000
MAX_LIST = 50     # 목록 한 번에 보내는 방 수
# shortcut: IP 별 접속 수 제한 없음. 공개 서버에서 누가 방을 마구 만들면 MAX_ROOMS 에서 막힘 → 그땐 IP 별 제한 추가


class Room:
    def __init__(self, key: str, name: str) -> None:
        self.key, self.name = key, name
        self.open = False
        self.waiting: list[asyncio.Future] = []  # 방장 대기 줄마다: 참가자 (reader, writer) 를 받을 자리
        self.active = 0


class Relay:
    def __init__(self) -> None:
        self.rooms: dict[str, Room] = {}

    def _new_code(self) -> str:
        while True:
            code = "".join(secrets.choice(CODE_CHARS) for _ in range(6))
            if code not in self.rooms:
                return code

    def _cleanup(self, code: str) -> None:
        room = self.rooms.get(code)
        if room is not None and not room.waiting and room.active == 0:
            del self.rooms[code]

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), FIRST_LINE)
            msg = json.loads(line) if 0 < len(line) <= 512 else None
            if not isinstance(msg, dict):
                return
            if msg.get("relay") == "host":
                await self._host(reader, writer, msg)
            elif msg.get("relay") == "join":
                await self._join(reader, writer, str(msg.get("room", "")).strip().upper())
            elif msg.get("relay") == "list":
                _send(writer, {"rooms": self._list()})
                await writer.drain()
        except (OSError, ValueError, asyncio.TimeoutError):
            pass
        finally:
            writer.close()

    def _list(self) -> list[dict]:
        found = [{"room": code, "name": r.name} for code, r in reversed(self.rooms.items())
                 if r.open and r.waiting and r.active == 0]
        return found[:MAX_LIST]

    async def _host(self, reader, writer, msg: dict) -> None:
        code = msg.get("room")
        if code is None:
            if len(self.rooms) >= MAX_ROOMS:
                return _send(writer, {"t": "error", "msg": "full"})
            code = self._new_code()
            self.rooms[code] = Room(secrets.token_hex(16), str(msg.get("name", ""))[:20])
        elif code not in self.rooms or not secrets.compare_digest(self.rooms[code].key, str(msg.get("key", ""))):
            return _send(writer, {"t": "error", "msg": "no_room"})  # 방 비밀을 모르면 남의 방에 대기 줄을 못 끼움
        room = self.rooms[code]
        room.open = msg.get("open") is True
        _send(writer, {"room": code, "key": room.key})
        fut = asyncio.get_running_loop().create_future()
        room.waiting.append(fut)
        if len(room.waiting) > MAX_WAITING:
            room.waiting.pop(0).cancel()  # 가장 오래된 줄 (방장 쪽에서 이미 죽었을 수 있음)
        gone = asyncio.ensure_future(reader.read(1))  # 짝지어지기 전 방장은 아무것도 안 보냄 → 오면 끊긴 것
        try:
            await asyncio.wait([fut, gone], timeout=WAIT, return_when=asyncio.FIRST_COMPLETED)
        finally:
            gone.cancel()
            if fut in room.waiting:
                room.waiting.remove(fut)
        if not fut.done() or fut.cancelled():
            fut.cancel()
            self._cleanup(code)
            return
        g_reader, g_writer = fut.result()
        room.active += 1
        try:
            for w in (writer, g_writer):
                _send(w, {"t": "paired"})
            await asyncio.gather(_pipe(reader, g_writer), _pipe(g_reader, writer))
        finally:
            g_writer.close()
            room.active -= 1
            self._cleanup(code)

    async def _join(self, reader, writer, code: str) -> None:
        room = self.rooms.get(code)
        if room is None:
            return _send(writer, {"t": "error", "msg": "no_room"})
        while room.waiting:
            fut = room.waiting.pop()  # 가장 최근 줄 (살아 있을 가능성이 가장 큼)
            if not fut.done():
                done = asyncio.get_running_loop().create_future()
                fut.set_result((reader, _Closing(writer, done)))
                await done  # 중계가 끝날 때까지 이 접속을 붙잡아 둠 (handle 이 먼저 닫지 않게)
                return
        _send(writer, {"t": "error", "msg": "busy"})


class _Closing:
    """참가자 writer: 방장 쪽 중계가 닫으면 _join 의 대기도 풀어 줌."""

    def __init__(self, writer: asyncio.StreamWriter, done: asyncio.Future) -> None:
        self._w, self._done = writer, done

    def write(self, data: bytes) -> None:
        self._w.write(data)

    async def drain(self) -> None:
        await self._w.drain()

    def close(self) -> None:
        self._w.close()
        if not self._done.done():
            self._done.set_result(None)


def _send(writer, msg: dict) -> None:
    writer.write((json.dumps(msg) + "\n").encode("utf-8"))


async def _pipe(reader, writer) -> None:
    try:
        while data := await asyncio.wait_for(reader.read(65536), IDLE):
            writer.write(data)
            await writer.drain()
    except (OSError, asyncio.TimeoutError):
        pass
    finally:
        writer.close()  # 다른 방향의 read 도 끝나게


async def serve(host: str = "0.0.0.0", port: int = PORT) -> asyncio.Server:
    return await asyncio.start_server(Relay().handle, host, port)


async def _main(port: int) -> None:
    server = await serve(port=port)
    print(f"pool3d relay: port {server.sockets[0].getsockname()[1]}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    asyncio.run(_main(ap.parse_args().port))
