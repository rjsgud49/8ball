"""들어간 공을 당구대 짧은 쪽(랙 쪽) 바깥 레일로 굴려 들어간 순서대로 진열. 보이기만 하는 것: 물리·규칙은 그대로.
당구대 모델은 안 바꾸고, 같은 나무·천 텍스처를 입힌 레일을 만들어 붙임."""
from __future__ import annotations

import functools
import math

import numpy as np
import pooltool.constants as const
from pooltool.ani.globals import Global
from pooltool.events.datatypes import EventType

from sim import pool3d_look as look

DROP = 0.25  # 초: 포켓에 떨어지는 게 보인 뒤 레일에 나타남
ACCEL, SPEED = 0.35, 0.35  # 레일 기울기로 붙는 속도 (m/s², 나올 때 m/s)
NUMBER_UP = (0, 0, -50)  # 공 모델은 번호가 +x 를 봄 (레일 좌표에서 당구대 쪽) → 위로 기울임
SLOPE = 0.005  # 레일 끝까지 내려가는 높이 비율


def pocket_events(system) -> list[tuple[str, float]]:
    return [(e.ids[0], e.time) for e in system.events if e.event_type == EventType.BALL_POCKET]


def earlier_balls(multisystem) -> list[str]:
    """지금 샷을 치기 전에 이미 들어가 있던 공, 들어간 순서대로. 다시 꺼내 놓은 공과 흰 공은 빠짐."""
    order: list[str] = []
    for i in range(multisystem.active_index):
        for bid, _ in pocket_events(multisystem[i]):
            if bid in order:  # 꺼내 놓았다가 또 들어감
                order.remove(bid)
            order.append(bid)

    def start_state(bid):
        b = multisystem.active.balls[bid]
        return (b.history[0] if len(b.history) else b.state).s

    return [b for b in order if b != "cue" and start_state(b) == const.pocketed]


def roll(ys: list[list[float]], y_stop: float, R: float, dt: float) -> None:
    """[위치, 속도] 들을 dt 만큼 y 가 줄어드는 쪽으로 굴림. 앞 공에 닿으면 멈춤."""
    stop = y_stop + R
    for b in ys:
        b[1] += ACCEL * dt
        b[0] -= b[1] * dt
        if b[0] <= stop:
            b[0], b[1] = stop, 0.0
        stop = b[0] + 2 * R


@functools.cache
def rolling_sound():
    """나무 홈을 구르는 소리 (4초 반복). 파일 없이 만들어 Panda 메모리 디스크에 넣음."""
    import io
    import wave

    from panda3d.core import VirtualFileMountRamdisk, VirtualFileSystem

    sr, sec = 44100, 4
    n = sr * sec
    rng = np.random.default_rng(0)  # 게임 랙과 상관없는 난수
    # 실제로 구르는 소리 = 거친 면을 지나며 생기는 아주 작은 충돌의 연속 → 나무 홈이 그때마다 짧게 울림
    hits = np.zeros(n)
    np.add.at(hits, rng.integers(0, n, 1500 * sec), rng.lognormal(0, 0.8, 1500 * sec) * rng.choice([-1, 1], 1500 * sec))
    t = np.arange(int(0.12 * sr)) / sr
    wood = sum(a * np.exp(-t / d) * np.sin(2 * np.pi * f * t) for f, d, a in (  # 울림 주파수, 잦아드는 시간, 크기
        (95, 0.030, 0.25), (170, 0.022, 0.45), (290, 0.015, 0.6), (470, 0.010, 0.7), (760, 0.007, 0.65),
        (1250, 0.005, 0.5), (2100, 0.003, 0.35), (3400, 0.002, 0.15)))
    f = np.fft.rfftfreq(n, 1 / sr)

    def smooth(width):  # 천천히 변하는 잡음 (평균 0, 표준편차 1)
        x = np.fft.irfft(np.exp(-((f / width) ** 2)) * (f > 0) * np.exp(2j * np.pi * rng.random(len(f))), n)
        return x / x.std()

    # 원형 합성곱이라 끝과 처음이 이어짐 → 반복해도 안 튐
    x = np.fft.irfft(np.fft.rfft(hits) * np.fft.rfft(wood, n), n)
    x *= np.clip(1 + 0.22 * smooth(6), 0.4, 1.6)  # 공이 홈 안에서 미세하게 흔들려 고르지 않음
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x / np.abs(x).max() * 30000).astype("<i2").tobytes())
    vfs = VirtualFileSystem.getGlobalPtr()
    vfs.mount(VirtualFileMountRamdisk(), "/pool3d_snd", 0)
    vfs.writeFile("/pool3d_snd/roll.wav", buf.getvalue(), False)
    snd = Global.base.loader.loadSfx("/pool3d_snd/roll.wav")
    snd.setLoop(True)
    return snd


@functools.cache
def click_sound():
    from panda3d.core import Filename
    from pooltool.ani.constants import sound_dir

    return Global.base.loader.loadSfx(Filename.from_os_specific(str(sound_dir / "ball.ogg")))


def _round(x0: float, z0: float, x1: float, z1: float, r: float) -> list[tuple]:
    """모서리를 둥글린 네모 단면: (x, z, 바깥 방향 x, z)."""
    pts = []
    for k, (cx, cz) in enumerate(((x1 - r, z1 - r), (x0 + r, z1 - r), (x0 + r, z0 + r), (x1 - r, z0 + r))):
        for a in np.linspace(k, k + 1, 6) * math.pi / 2:
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a), math.cos(a), math.sin(a)))
    return pts + pts[:1]


def _extrude(parent, profile: list[tuple], y0: float, y1: float, caps: bool = True):
    """단면을 y0~y1 로 길게 늘인 모양. 텍스처는 45cm 마다 반복, 결은 길이 방향."""
    from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
                              Material)

    data = GeomVertexData("tray", GeomVertexFormat.getV3n3t2(), Geom.UHStatic)
    v, n, t = (GeomVertexWriter(data, k) for k in ("vertex", "normal", "texcoord"))
    tri = GeomTriangles(Geom.UHStatic)
    # 고리: (y, 안으로 줄인 정도, y 쪽으로 기운 정도). 막힌 모양은 양 끝 모서리도 깎음
    b = min(0.006, (y1 - y0) / 3)
    rings = ((y0, b, -1), (y0 + b, 0, 0), (y1 - b, 0, 0), (y1, b, 1)) if caps else ((y0, 0, 0), (y1, 0, 0))
    k, around = len(rings), 0.0
    for i, (x, z, nx, nz) in enumerate(profile):
        around += math.dist(profile[i - 1][:2], (x, z)) if i else 0.0
        for j, (y, inset, lean) in enumerate(rings):
            v.addData3(x - inset * nx, y, z - inset * nz)
            n.addData3(nx, lean, nz)
            t.addData2(y / 0.45, around / 0.45)
            if i and j:
                a = k * i + j
                tri.addVertices(a - k - 1, a - k, a)
                tri.addVertices(a - k - 1, a, a - 1)
    for y, inset, side in (rings[0], rings[-1]) if caps else ():
        first = data.getNumRows()
        for i, (x, z, nx, nz) in enumerate(profile):
            v.addData3(x - inset * nx, y, z - inset * nz)
            n.addData3(0, side, 0)
            t.addData2(x / 0.45, z / 0.45)
            if i > 1:
                tri.addVertices(first, first + i - 1, first + i)
    geom = Geom(data)
    geom.addPrimitive(tri)
    node = GeomNode("tray_part")
    node.addGeom(geom)
    np_ = parent.attachNewNode(node)
    np_.setTwoSided(True)
    m = Material()
    m.setBaseColor((1, 1, 1, 1))
    np_.setMaterial(m)
    return np_


class Tray:
    def __init__(self) -> None:
        self.table = None  # 레일을 붙인 당구대 노드
        self.key = None
        self.loud = 0.0  # 지금 구르는 소리 크기
        self.clear()

    def sound(self, target: float, dt: float) -> None:
        """구르는 소리를 target 크기로 부드럽게. 0 이면 끔."""
        if target == 0 and self.loud == 0:
            return
        snd = rolling_sound()
        if self.loud == 0:
            snd.play()
        self.loud += (target - self.loud) * min(1, dt * 12)
        if target == 0 and (self.loud < 0.005 or dt == 0):
            self.loud = 0.0
            snd.stop()
            return
        snd.setVolume(self.loud)
        snd.setPlayRate(0.8 + 1.2 * self.loud)  # 빠를수록 높은 소리

    def clear(self) -> None:
        self.balls: dict[str, dict] = {}  # 들어간 순서. node, move=[y, 속도], wait=남은 DROP
        self.hidden: dict[str, object] = {}

    def build(self, table_render) -> None:
        """랙 쪽 짧은 변 바깥에 레일. 레일 좌표: +y = 공이 나오는 쪽(오른쪽), +x = 당구대 쪽."""
        self.clear()
        self.table = table_render.nodes["table"]
        box = table_render.bounding_box()
        R = self.R = next(iter(self.scene.balls.values()))._ball.params.R
        self.y0, self.y1 = 0.02, box.x_max - box.x_min - 0.02  # 멈추는 끝, 나오는 끝
        self.root = self.table.attachNewNode("pool3d_tray")
        # 공 윗부분이 당구대 테두리 위로 조금 보이는 높이. 더 높이면 sim/pool3d_cue.TRAY_TOP 도 (큐가 넘는 높이)
        self.root.setPos(box.x_min, box.y_max + 1.45 * R, box.top - 0.3 * R)
        self.root.setH(-90)
        rail = self.root.attachNewNode("rail")
        rail.setPos(0, self.y0, -R)
        rail.setP(math.degrees(math.atan(SLOPE)))
        L, t, out = self.y1 - self.y0, 0.008, 0.022
        wood, felt, hide = (self.table.findTexture(k + "*") for k in ("Wood048", "Fabric059", "pocket_texture"))

        def part(profile, y0, y1, tex, kind, shade=1.0, caps=True):
            node = _extrude(rail, profile, y0, y1, caps)
            if tex:
                node.setTexture(tex)
            node.setColorScale(shade, shade, shade, 1)
            look.dress(node, kind, table_render._table)

        w, low = 1.25 * R, -0.045
        xs = np.linspace(-w, w, 13)  # 가운데가 살짝 파인 천 홈
        slope = 0.7 * R / w ** 2
        groove = [(x, slope / 2 * x * x, -slope * x / math.hypot(1, slope * x), 1 / math.hypot(1, slope * x)) for x in xs]
        part(groove, 0, L, felt, look.CLOTH, 0.7, caps=False)
        part(_round(-w - 0.001, low, w + 0.001, -0.002, 0.001), 0, L, wood, look.WOOD)  # 밑판
        part(_round(-w - out, low, -w, 0.7 * R, 0.007), -t, L, wood, look.WOOD)  # 바깥 벽
        part(_round(w, low, w + t, 0.7 * R, 0.003), -t, L, wood, look.WOOD)  # 당구대 쪽 벽
        part(_round(-w - out, low, w + t, 0.9 * R, 0.008), -out, 0, hide, look.LEATHER)  # 멈춤판
        part(_round(-w - out, low, w + t, 2 * R + 0.003 - SLOPE * L, 0.026), L - 2.4 * R, L + t, hide, look.LEATHER)  # 공이 나오는 통
        hole = [(R * math.cos(a), R + R * math.sin(a), 0, 0) for a in np.linspace(0, 2 * math.pi, 33)]
        part(hole, L - 2.4 * R - 0.001, L - 2.4 * R, hide, look.LEATHER, 0.15)  # 통의 구멍

    def place(self, i: int, b: dict) -> None:
        y = b["move"][0]
        b["node"].setPos(0, y, (y - self.y0) * SLOPE)
        # 제자리에 섰을 때 각도 0 = 번호가 위로 (거기서 거꾸로 세어 굴림)
        b["node"].setP(math.degrees((self.y0 + self.R * (2 * i + 1) - y) / self.R))

    def add(self, bid: str, settled: bool) -> None:
        node = self.root.attachNewNode(f"tray_{bid}")
        ball = self.scene.balls[bid].nodes["sphere"].copyTo(node)
        ball.setPos(0, 0, 0)
        ball.setHpr(*NUMBER_UP)
        y = self.y0 + self.R * (2 * len(self.balls) + 1) if settled else self.y1 - self.R
        self.balls[bid] = dict(node=node, move=[y, 0.0 if settled else SPEED], wait=0.0 if settled else DROP)
        if settled:
            self.place(len(self.balls) - 1, self.balls[bid])
        else:
            node.hide()

    def update(self, dt: float) -> None:
        from pooltool.ani.scene import visual

        self.scene = visual
        ms = visual.multisystem
        if not len(ms) or not visual.systems or "table" not in visual.table.nodes:
            self.table = self.key = None
            self.sound(0, 0)
            return
        if self.table is None or self.table != visual.table.nodes["table"]:
            self.build(visual.table)
            self.key = None
        pb = visual.playback
        key = (ms.active_index, id(ms.active), pb is not None)
        if key != self.key:  # 샷이 바뀔 때만 기록을 훑음
            self.key = key
            self.before = earlier_balls(ms)
            self.now = [e for e in pocket_events(ms.active) if e[0] != "cue"] if pb is not None else []
        t = -math.inf if pb is None else math.inf if pb.finished else pb.t
        want = self.before + [b for b, at in self.now if at <= t]

        for bid in [b for b in self.balls if b not in want]:  # 되감기, 샷 취소, 다시 꺼낸 공
            self.balls.pop(bid)["node"].removeNode()
        for bid in want:
            if bid not in self.balls:
                self.add(bid, settled=bid in self.before)

        rolling, waiting = [], False
        for bid, b in self.balls.items():
            if b["wait"] > 0:
                b["wait"] -= dt
                if b["wait"] > 0:
                    waiting = True
                    break  # 뒤에 들어간 공은 앞 공 다음에 나옴
                b["node"].show()
            rolling.append(b)
        old = [tuple(b["move"]) for b in rolling]
        roll([b["move"] for b in rolling], self.y0, self.R, dt)
        for i, b in enumerate(rolling):
            if b["move"][0] != old[i][0]:
                self.place(i, b)
            if old[i][1] > 0.1 and b["move"][1] == 0:  # 앞 공이나 멈춤판에 닿음
                click_sound().setVolume(min(0.35, 0.3 * old[i][1]))
                click_sound().play()
        fastest = max((b["move"][1] for b in rolling if b["move"][1] > 0.1), default=0)
        # 포켓에 떨어지자마자 (아직 당구대 밑을 구르는 중) 작게 시작
        self.sound(0 if dt == 0 else min(0.3, 0.06 + 0.22 * fastest) if fastest else 0.06 if waiting else 0, dt)
        self.hide_potted({bid for bid, b in self.balls.items() if b["wait"] <= 0})

    def hide_potted(self, potted: set[str]) -> None:
        """레일에 나온 공은 포켓 안에서 숨김. 샷마다 공 노드가 새로 생겨서 노드로 비교."""
        for bid, render in self.scene.balls.items():
            node = render.nodes.get("pos")
            if node is None:
                continue
            if bid in potted and self.hidden.get(bid) != node:
                node.hide()
                render.nodes["shadow"].hide()
                self.hidden[bid] = node
            elif bid not in potted and bid in self.hidden:
                if self.hidden.pop(bid) == node:
                    node.show()
                    render.nodes["shadow"].show()


def install() -> None:
    from pooltool.ani import tasks
    from pooltool.ani.animate import Game
    from pooltool.ani.modes.datatypes import Mode

    init, tray = Game.__init__, Tray()

    def task(t):
        paused = Global.mode_mgr.mode == Mode.purgatory
        tray.update(0.0 if paused else min(Global.clock.getDt(), 0.05))
        return t.cont

    def new_init(self, *a, **k):
        init(self, *a, **k)
        tasks.add(task, "pool3d_tray")

    Game.__init__ = new_init
