"""오픈소스 pooltool(Apache 2.0) 3D 8볼 + AI 상대(sim/pool3d_ai.py) + 1:1 네트워크 대전(sim/pool3d_net.py) + 한글(sim/pool3d_ko.py).
  .venv\\Scripts\\python sim/pool3d.py                  # 게임 안 메뉴: AI 대전 · 친구와 대전 · 같은 PC 2인 · 계정 (전체화면, --windowed = 창)
  .venv\\Scripts\\python sim/pool3d.py --ai             # AI 대전으로 준비(n)   (--noise 1.0 = AI 조준 오차°, 클수록 약함)
  .venv\\Scripts\\python sim/pool3d.py --host           # 방 만들기 (상대가 방 코드 또는 내 IP 로 참가)
  .venv\\Scripts\\python sim/pool3d.py --join K7Q2MX    # 참가 (방 코드, 또는 1.2.3.4)
  .venv\\Scripts\\python sim/pool3d.py --watch          # AI vs AI 구경 (보는 동안에도 학습)
  .venv\\Scripts\\python sim/pool3d.py --no-ai          # 같은 PC 2인
AI 는 친 샷마다 out/pool3d_ai_<조준 오차>.json (난이도별) 에 결과를 쌓아 다음 판단에 씀 (플레이할수록 학습). 게임 끝 화면에서 R = 다시 하기.
설치: python -m venv .venv; .venv\\Scripts\\pip install -r requirements-3d.txt
중계 서버(인터넷 너머 친구와 대전): relay.txt 에 서버 주소 (sim/pool3d_relay.py, sim/pool3d_net.relay_address)
"""
import argparse
import functools
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path

if getattr(sys, "frozen", False):  # PyInstaller exe
    ROOT = Path(sys.executable).resolve().parent
    # 물리 코드 컴파일은 약 1분 → 빌드 때 `pool3d.exe --warmup` 으로 exe 폴더 안에 캐시를 만들어 같이 배포.
    # 캐시는 CPU 종류별이라 'generic' 으로 컴파일해야 다른 PC 에서도 그대로 씀 (속도 차이는 측정상 없음)
    os.environ.setdefault("NUMBA_CPU_NAME", "generic")
else:
    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from direct.stdpy import threading  # noqa: E402  Panda3D 에 등록된 스레드 (기본 threading 은 Panda 스레드 검사에 걸려 죽음)

import pooltool.ani.animate as animate  # noqa: E402

# shortcut: pooltool 1.0.0 이 요구하는 panda3d 개발 빌드 + AMD 드라이버(Radeon 780M)에서 simplepbr 파이프라인이 첫 프레임에
# 세그폴트 (simplepbr 단독으로도 재현). PBR 없이 Panda3D 기본 렌더러로 그림 → 화질↓. pooltool/panda3d 가 고쳐지면 삭제.
animate._init_simplepbr = lambda: types.SimpleNamespace(_filtermgr=types.SimpleNamespace(cleanup=lambda: None))

import pooltool.ani.utils as autils  # noqa: E402
from pooltool.ani.animate import Game  # noqa: E402
from pooltool.ani.globals import Global  # noqa: E402
from pooltool.ani.action import Action  # noqa: E402
from pooltool.ani.modes.aim import AimMode  # noqa: E402
from pooltool.ani.modes.shot import ShotMode  # noqa: E402
from pooltool.ani.modes.stroke import StrokeMode  # noqa: E402
from pooltool.ani.modes.datatypes import Mode  # noqa: E402
from pooltool.config import settings  # noqa: E402
from pooltool.constants import on_table as ON_TABLE  # noqa: E402
from pooltool.game.datatypes import GameType  # noqa: E402
from pooltool.main import run  # noqa: E402
from pooltool.objects.cue.render import StrokeRecording  # noqa: E402
from pooltool.objects.table.collection import TableName  # noqa: E402
from pooltool.ruleset.datatypes import Player, Ruleset  # noqa: E402
from pooltool.system.datatypes import System  # noqa: E402

from sim import pool3d_cue as cue_angle  # noqa: E402
from sim import pool3d_live as live  # noqa: E402
from sim import pool3d_look as look  # noqa: E402
from sim import pool3d_net as net  # noqa: E402
from sim import pool3d_options as options  # noqa: E402
from sim import pool3d_shadow as shadow  # noqa: E402
from sim import pool3d_tray as tray  # noqa: E402
from sim import pool3d_update as update  # noqa: E402
from sim.pool3d_ai import PoolAI, on_table  # noqa: E402

TABLE_8BALL = TableName.SEVEN_FOOT_SHOWOOD  # 문자열로 넣으면 설정 저장(StrEnum 직렬화)에서 죽음

# 지금 고른 대전 (메뉴에서 바뀜). make() → [Player, Player], ai = 학습 기록할 PoolAI, peer = 네트워크 상대
SESSION = {"make": lambda: [Player("Player 1"), Player("Player 2")], "ai": None, "peer": None, "count": False,
           "games": 0}


def set_session(make, ai: PoolAI | None = None, peer: "net.Peer | None" = None, count: bool = False) -> None:
    old = SESSION["peer"]
    if old is not None and old is not peer:  # 다른 대전으로 바꾸면 이전 네트워크 상대는 끊음
        old.close()
    SESSION.update(make=make, ai=ai, peer=peer, count=count, games=0)


def play(make, **kw) -> None:
    """메뉴에서 대전 시작."""
    set_session(make, **kw)
    Global.game = None
    Global.base.messenger.send("enter-game")


TITLE = "pool3d"


def already_running() -> bool:
    """이미 켜져 있으면 그 창을 앞으로 가져오고 True (두 번째 실행은 바로 끝냄)."""
    import ctypes

    from panda3d.core import loadPrcFileData

    k, u = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.windll.user32
    if update.updating():
        u.MessageBoxW(None, "업데이트하는 중입니다. 잠시 뒤 저절로 켜집니다.", TITLE, 0x40)
        return True
    global _mutex  # 프로세스가 끝날 때까지 핸들 유지
    _mutex = k.CreateMutexW(None, False, "Local\\pool3d_single_instance")
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        loadPrcFileData("pool3d-title", f"window-title {TITLE}")
        return False
    hwnd = u.FindWindowW(None, TITLE)
    if hwnd:
        u.ShowWindow(hwnd, 9)  # SW_RESTORE
        u.SetForegroundWindow(hwnd)
    else:  # 아직 창이 안 뜸 (방 만들기 대기 중 등)
        u.MessageBoxW(None, "게임이 이미 실행 중입니다.", TITLE, 0x40)
    return True


def fast_ball_models() -> None:
    """샷이 끝날 때마다 pooltool 이 공 16개 + 그림자 층 ~320개 모델을 파일에서 다시 읽어 화면이 3초 멈춤
    (매번 파일 확인 + 대소문자 조회) → 한 번 읽은 모델은 기억해 두고 복사본을 줌 (Panda 모델 풀과 같은 결과)."""
    import functools

    import pooltool.objects.ball.render as brender
    from direct.showbase.Loader import Loader
    from panda3d.core import NodePath

    brender.panda_path = functools.lru_cache(maxsize=None)(brender.panda_path)
    load, cache = Loader.loadModel, {}

    def loadModel(self, modelPath, *a, **k):
        if a or k or not isinstance(modelPath, str):
            return load(self, modelPath, *a, **k)
        if modelPath not in cache:
            cache[modelPath] = load(self, modelPath)
        return cache[modelPath].copyTo(NodePath())

    Loader.loadModel = loadModel
    # 공을 다시 만들 때마다 모델 폴더 검색(glob) + 모델 크기 계산(getTightBounds) 반복 → 결과 기억
    from pooltool.objects.ball.sets import BallSet

    ids = functools.lru_cache(maxsize=None)(lambda path: [p.stem for p in path.glob("*glb")])
    BallSet.ids = property(lambda self: ids(self.path))
    scale, scales = brender.BallRender.get_scale_factor, {}

    def get_scale_factor(self, node):
        key = (node.getName(), self._ball.params.R)
        if key not in scales:
            scales[key] = scale(self, node)
        return scales[key]

    brender.BallRender.get_scale_factor = get_scale_factor


def prebuild_shot_animation() -> None:
    """공이 굴러가기 시작하는 순간 화면 스레드가 애니메이션 조각 수천 개를 만드느라 0.05~0.25초 끊김
    → 샷 계산 스레드에서 계산 직후 미리 만들어 두고, 화면 스레드는 받아 쓰기만 함 (못 만들었으면 원래대로)."""
    from pooltool.ani import tasks
    from pooltool.ani.modes.calculate import CalculateMode
    from pooltool.ani.scene import RENDER_DT
    from pooltool.evolution.engine import SimulationEngine
    from pooltool.evolution.event_based.simulate import simulate
    from pooltool.objects.ball.render import BallRender
    from pooltool.system.render import SystemRender

    pre: dict = {}
    resample, sequence = SystemRender.resample, BallRender.get_playback_sequence

    def run_simulation(self, system, task):
        pre.clear()
        peer, game, t0 = SESSION["peer"], Global.game, time.monotonic()
        simulate(system, engine=SimulationEngine(is_3d=settings.gameplay.three_dimensional), inplace=True)
        if peer is not None and game is not None:  # 상대 화면 애니메이션은 상대가 직접 계산, 판정은 친 쪽 결과로
            n, mine = game.shot_number, not game.active_player.is_ai
            if mine:
                msg = net.result_msg(system, n)
                peer.send(msg)
            net.log("simulated", n, "mine" if mine else "theirs", f"{time.monotonic() - t0:.2f}s",
                    len(system.events), "events", f"{len(msg['z']) // 1024}KB sent" if mine else "")
        try:
            scene = self.scene
            if not scene.is_parallel_mode:
                speed = scene.playback_speed
                built = {}
                for sr in scene.systems.values():
                    resample(sr, RENDER_DT * speed)
                    built[("rs", id(sr))] = RENDER_DT * speed
                hold = max(Sequence(sr.cue.get_stroke_sequence(scene.strokes.get(i, StrokeRecording()))).getDuration()
                           for i, sr in scene.systems.items())
                for sr in scene.systems.values():
                    for ball in sr.balls.values():
                        built[id(ball)] = (speed, hold, sequence(ball, speed, hold))
                pre.update(built)
        except Exception:  # 미리 못 만들면 화면 스레드가 원래대로 만듦
            traceback.print_exc()
            pre.clear()
        tasks.remove("run_simulation")
        return task.done

    def new_resample(self, dt):
        if pre.pop(("rs", id(self)), None) == dt:
            return
        resample(self, dt)

    def new_sequence(self, playback_speed, hold):
        got = pre.pop(id(self), None)
        if got is not None and got[:2] == (playback_speed, hold):
            return got[2]
        return sequence(self, playback_speed, hold)

    from direct.interval.IntervalGlobal import Sequence

    CalculateMode.run_simulation = run_simulation
    SystemRender.resample, BallRender.get_playback_sequence = new_resample, new_sequence


def warm_physics() -> None:
    """2D·3D 물리 둘 다 컴파일 (게임 기본은 2D, pooltool 자체 준비는 3D 만 함 → 첫 샷에서 15초 멈췄음)."""
    from pooltool.evolution.engine import SimulationEngine
    from pooltool.evolution.event_based.simulate import simulate

    for is_3d in (True, False):
        simulate(System.example(), engine=SimulationEngine(is_3d=is_3d), inplace=True)


AI_STROKE = [False]  # 다음 계산 모드에서 AI 큐 동작을 보여 줄지


def ai_stroke(V0: float, hz: int = 60) -> StrokeRecording:
    """AI 가 칠 때 큐를 뒤로 뺐다 치는 동작 (세기에 따라 백스윙 길이·속도). 위치는 공에서 뒤로 m."""
    back = 0.06 + 0.14 * min(V0 / 6, 1)
    t_back, t_hold, t_fwd = 0.45, 0.15, max(0.08, 1.5 * back / max(V0, 0.3))
    ts = np.arange(0, t_back + t_hold + t_fwd + 1e-9, 1 / hz)
    xs = np.where(ts < t_back, back * np.sin(ts / t_back * np.pi / 2),
                  np.where(ts < t_back + t_hold, back, back * (1 - (ts - t_back - t_hold) / t_fwd)))
    return StrokeRecording(positions=[float(x) for x in np.clip(xs, 0, None)], times=[float(t) for t in ts])


def finish_stroke(x: float, V0: float) -> StrokeRecording:
    """상대가 당기는 모습을 이미 봤을 때: 지금 보이는 자리(x)에서 공까지 치는 동작만."""
    return StrokeRecording(positions=[x, 0.0], times=[0.0, min(max(x / max(V0, 0.1), 0.03), 0.15)])


def fast_stroke_power() -> None:
    """pooltool 은 타격 직전 일정 시간의 평균 속도로 세기를 정하는데, 그보다 빨리 치면 포기하고 최저 세기(0.1 m/s)
    → 빠르게 칠수록 공이 안 나감. 그때는 백스윙 끝 ~ 타격의 평균 속도로 (pooltool 최대 속도까지)."""
    from pooltool.ani.constants import max_stroke_speed
    from pooltool.objects.cue.render import StrokeError

    power = StrokeRecording.V0

    def V0(self):
        try:
            return power(self)
        except StrokeError:
            _, apex, strike = self.key_times()
            if strike <= apex:
                raise
            return min(max(self.positions) / (strike - apex), max_stroke_speed)

    StrokeRecording.V0 = V0


def power_bar_after_shot() -> None:
    """파워 바 = 친 세기. 조준하는 동안엔 아직 정해지지 않았으니 0 (pooltool 은 상관없는 기본값 2 m/s 를 보여 줌)."""
    from pooltool.ani import hud
    from pooltool.system.datatypes import multisystem

    update, init = hud.HUD.update_cue, hud.Power.init

    def update_cue(self, *a, **k):
        update(self, *a, **k)
        if self.initialized and not multisystem.active.simulated:
            self.elements[hud.HUDElement.power].set(0)

    def power_init(self):
        init(self)
        self.set(0)

    hud.HUD.update_cue, hud.Power.init = update_cue, power_init


def stroke_while_calculating() -> None:
    """다른 당구 게임처럼 계산 시간을 동작으로 가림: AI 샷은 계산이 도는 동안 큐 스트로크를 보여 주고,
    스트로크가 끝나야 공이 움직임 (그 전에 계산이 끝나도 기다림). 사람 샷은 이미 직접 친 동작이 보였으니 그대로."""
    from direct.interval.IntervalGlobal import Sequence
    from pooltool.ani.modes.calculate import CalculateMode

    enter, view, leave = CalculateMode.enter, CalculateMode.calculate_view_task, CalculateMode.exit

    def new_enter(self):
        enter(self)
        self._stroke = None
        rec = self.scene.strokes.get(self.scene.multisystem.active_index)
        if AI_STROKE[0] and rec is not None and rec.positions:
            self.scene.cue.show()
            self._stroke = Sequence(self.scene.cue.get_stroke_sequence(rec))
            self._stroke.start()
        AI_STROKE[0] = False

    def new_view(self, task):
        if getattr(self, "_stroke", None) is not None and self._stroke.isPlaying():
            return task.cont
        return view(self, task)

    def new_exit(self):
        if getattr(self, "_stroke", None) is not None:
            self._stroke.finish()
            self._stroke = None
        leave(self)

    CalculateMode.enter, CalculateMode.calculate_view_task, CalculateMode.exit = new_enter, new_view, new_exit


def count_physics_loads() -> list[int]:
    """[준비된 물리 함수 수, 전체 수]. 컴파일이든 캐시에서 읽기든 함수마다 numba 가 load_overload 를 한 번 부름."""
    from numba.core.caching import Cache

    # shortcut: 전체 수는 pooltool 1.0.0 에서 잰 값 (캐시 있음 51, 없음 119). pooltool 을 올리면 다시 재기 (틀려도 막대만 부정확)
    n, load = [0, 51], Cache.load_overload

    def load_overload(self, *a):
        got = load(self, *a)
        n[0] += 1
        if got is None:
            n[1] = 119
        return got

    Cache.load_overload = load_overload
    return n


def loading_screen() -> None:
    """창이 뜨자마자 물리 코드 컴파일을 뒤에서 시작하고, 끝날 때까지 메뉴를 덮는 로딩 막대 (클릭 막음).
    pooltool 은 게임 들어갈 때 화면을 멈춘 채 컴파일 → 그때쯤엔 이미 끝나 있어 바로 시작."""
    from direct.gui.DirectGui import DirectFrame
    from pooltool.ani import tasks

    init = Game.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        n, shown = count_physics_loads(), [0.0]
        th = threading.Thread(target=warm_physics, daemon=True)
        th.start()
        # 화면 전체를 덮는 프레임 (state normal → 아래 메뉴 버튼 클릭이 안 먹힘)
        f = DirectFrame(parent=Global.aspect2d, frameColor=(0.02, 0.06, 0.04, 1), frameSize=(-5, 5, -1, 1),
                        state="normal", sortOrder=1000)
        f.setBin("gui-popup", 1000)
        back = DirectFrame(parent=f, frameColor=(1, 1, 1, 0.15), frameSize=(0, 1.4, -0.02, 0.02), pos=(-0.7, 0, 0))
        back.setBin("gui-popup", 1001)
        bar = DirectFrame(parent=f, frameColor=(0.3, 0.95, 0.4, 1), frameSize=(0, 1.4, -0.02, 0.02), pos=(-0.7, 0, 0))
        bar.setBin("gui-popup", 1002)
        label = autils.CustomOnscreenText(text="", pos=(0, 0.06), scale=0.06, fg=(1, 1, 1, 1), parent=f, mayChange=True)
        label.setBin("gui-popup", 1002)

        def tick(task):
            goal = min(n[0] / n[1], 0.99) if th.is_alive() else 1.0
            shown[0] += max(goal - shown[0], 0) * 0.2  # 뚝뚝 끊기지 않게 따라감, 뒤로는 안 감
            if goal == 1 and shown[0] > 0.99:
                f.destroy()
                return task.done
            bar.setSx(max(shown[0], 0.001))
            label.setText(f"{shown[0]:.0%}")
            return task.cont

        tasks.add(tick, "pool3d_loading")

    Game.__init__ = new_init


def setup_window(windowed: bool) -> None:
    """저장된 화면 모드로 창을 엶. 전체화면 = 테두리 없는 창을 화면 크기로 (Panda 진짜 전체화면은 해상도 전환 + pooltool 이 꺼 둠)."""
    import ctypes

    from panda3d.core import Filename, loadPrcFileData

    icon = Path(getattr(sys, "_MEIPASS", ROOT)) / "asset" / "icon.ico"  # 창·작업 표시줄 아이콘 (exe 파일 아이콘은 빌드 --icon)
    if icon.exists():
        loadPrcFileData("pool3d-icon", f"icon-filename {Filename.fromOsSpecific(str(icon)).getFullpath()}")
    ctypes.windll.user32.SetProcessDPIAware()  # 배율 125% 등에서도 실제 픽셀 크기
    if windowed and options.O["display"] == "full":
        options.O["display"] = "1280x800"
    x, y, w, h = options.window_rect(options.O["display"])
    loadPrcFileData("pool3d", f"win-size {w} {h}\nwin-origin {x} {y}\nundecorated {int(options.O['display'] == 'full')}")
    win_task = animate.window_task

    def window_task(win=None):
        if win is not None:
            Global.base.windowEvent(win)  # pooltool 이 이 처리를 덮어씀 → 창 X 로 닫기, 크기 바뀔 때 화면 비율
        if options.O["display"] != "full":
            return win_task(win)
        # pooltool 은 창을 16:10 으로 되돌림 → 전체화면에선 비율 고정 없이 포커스 확인만
        ratio = settings.system.aspect_ratio
        settings.system.aspect_ratio = Global.base.win.getXSize() / max(1, Global.base.win.getYSize())
        try:
            win_task(win)
        finally:
            settings.system.aspect_ratio = ratio

    animate.window_task = window_task


def readable_overlays() -> None:
    """pooltool 안내창(AI 생각 중, 일시정지, 샷 계산 중...)은 어두운 화면에 검은 글씨 → 글씨 뒤에 어두운 판 + 흰 글씨."""
    from direct.gui import DirectGuiGlobals as DGG

    init = autils.TextOverlay.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        self.title.configure(relief=DGG.FLAT, frameColor=(0, 0, 0, 0.7), pad=(0.4, 0.25), text_fg=(1, 1, 1, 1))
        self.title.resetFrameSize()

    autils.TextOverlay.__init__ = new_init


PAUSE = {"want": False, "open": False, "hidden": [], "playing": False}


def mode_before_pause() -> Mode:
    """멈추기 전 모드. 키를 누르고 있는 동안만 쓰는 모드(스트로크, 콜샷, 공 옮기기...)로는 못 돌아가서 조준/재생으로."""
    from pooltool.system.datatypes import multisystem

    last = Global.mode_mgr.last_mode
    if last in (Mode.aim, Mode.view, Mode.shot, Mode.calculate, Mode.game_over):
        return last
    return Mode.shot if len(multisystem.active.events) else Mode.aim


def open_pause() -> None:
    """Esc: 게임을 멈추고 설정창 (pool3d_pause). 멈춤은 pooltool 의 창 비활성 모드(purgatory)를 같이 씀."""
    from pooltool.ani.menu import MenuRegistry
    from pooltool.ani.playback import PlaybackState
    from pooltool.ani.scene import visual

    pb = visual.playback if Global.mode_mgr.mode == Mode.shot else None
    playing = pb is not None and pb.state is PlaybackState.PLAYING
    if playing:
        pb.pause()
    hidden = [n for n in Global.aspect2d.getChildren() if not n.isHidden()]  # HUD 가 설정창과 겹치지 않게
    for n in hidden:
        n.hide()
    PAUSE.update(want=False, open=True, hidden=hidden, playing=playing)
    Global.mode_mgr.change_mode(Mode.purgatory)
    Global.mode_mgr.modes[Mode.purgatory].dim_overlay.hide()
    Global.base.accept("escape", resume_game)  # 모드가 바뀌면 pooltool 이 알아서 지움
    MenuRegistry.show_menu("pool3d_pause")


def close_pause() -> None:
    from pooltool.ani.menu import MenuRegistry

    MenuRegistry.hide_all()
    for n in PAUSE["hidden"]:
        if not n.isEmpty():
            n.show()
    PAUSE.update(want=False, open=False, hidden=[])


def resume_game() -> None:
    from pooltool.ani.scene import visual

    close_pause()
    if PAUSE["playing"]:
        visual.playback.play()
    Global.mode_mgr.change_mode(mode_before_pause())


def leave_game() -> None:
    close_pause()
    if SESSION["peer"] is not None:
        SESSION["peer"].close()  # 상대가 "기다리는 중" 에 계속 머물지 않게
    Global.mode_mgr.change_mode(Mode.menu)  # 장면보다 먼저: 공 옮기기 모드는 끝날 때 공 모델을 건드림
    Global.base.messenger.send("close-scene")


def install_pause() -> None:
    """Esc = 설정창. 다른 창을 누르면 문구 없이 어둡게만 하고 멈췄다가, 창이 다시 앞으로 오면 바로 이어서."""
    from pooltool.ani.modes.datatypes import BaseMode
    from pooltool.ani.modes.purgatory import PurgatoryMode

    init, task, shared = PurgatoryMode.__init__, PurgatoryMode.purgatory_task, BaseMode.shared_task

    def new_init(self, scene):
        init(self, scene)
        self.dim_overlay.title.hide()

    def purgatory_task(self, t):
        self.keymap[Action.regain_control] = False
        if not PAUSE["open"] and Global.base.win.get_properties().foreground:
            Global.mode_mgr.change_mode(mode_before_pause())
            return t.done
        return task(self, t)

    def shared_task(self, t):
        peer = SESSION["peer"]
        if self.keymap.get(Action.quit):
            self.keymap[Action.quit] = False
            if peer is not None and peer.closed:  # 끊긴 대전은 바로 메뉴로
                leave_game()
                return t.done
            PAUSE["want"] = True
        # 샷 계산 중에 멈추면 돌아올 때 계산을 또 함 → 공이 구르기 시작하면 멈춤
        if PAUSE["want"] and self.name not in (Mode.calculate, Mode.purgatory, Mode.menu):
            open_pause()
            return t.cont
        return shared(self, t)

    PurgatoryMode.__init__, PurgatoryMode.purgatory_task = new_init, purgatory_task
    BaseMode.shared_task = shared_task


def no_pause_on_opponent_turn() -> None:
    """창이 포커스를 잃으면 pooltool 이 '클릭해서 계속' 일시정지 → AI/상대 차례면 멈출 이유가 없어 건너뜀."""
    win_task = animate.window_task

    def window_task(win=None):
        game = Global.game
        if game is not None and game.active_player.is_ai and not Global.base.win.get_properties().foreground:
            return  # 창 크기 보정은 포커스가 돌아올 때 다시 불림
        win_task(win)

    animate.window_task = window_task


def force_eight_ball() -> None:
    """AI/네트워크 대전은 8볼 + 포켓 테이블 고정 (캐롬대에서 8볼이면 넣을 곳이 없음)."""
    if settings.gameplay.game_type is not GameType.EIGHTBALL or settings.gameplay.table_name != TABLE_8BALL:
        with settings.write() as s:
            s.gameplay.game_type = GameType.EIGHTBALL
            s.gameplay.table_name = TABLE_8BALL


def install_rematch() -> None:
    """게임 끝 화면에서 R = 같은 설정으로 다시 하기. 네트워크 대전이면 한쪽이 누르면 둘 다 시작."""
    from pooltool.ani.modes.game_over import GameOverMode

    enter, exit_ = GameOverMode.enter, GameOverMode.exit

    def rematch(local: bool = True):
        Global.base.ignore("r")
        Global.task_mgr.remove("rematch_poll")
        peer = SESSION["peer"]
        if peer is not None and local:
            peer.send({"t": "rematch"})
        Global.base.messenger.send("close-scene")  # 장면/멀티시스템 정리
        Global.game = None                          # → _enter_game 이 새 규칙/랙으로 _create_system
        Global.base.messenger.send("enter-game")

    def poll(task):
        if SESSION["peer"] is None:
            return task.done
        if SESSION["peer"].poll("rematch") is not None:
            rematch(local=False)
            return task.done
        return task.cont

    def new_enter(self):
        enter(self)
        self.rematch_hint = autils.CustomOnscreenText(text="R = play again   Esc = menu", style=1, fg=(1, 1, 1, 1),
                                                      bg=(0, 0, 0, 0.6), pos=(0, -0.35), scale=0.05)
        Global.base.accept("r", rematch)
        Global.task_mgr.add(esc_task, "game_over_esc", extraArgs=[self], appendTask=True)
        if SESSION["peer"] is not None:
            Global.task_mgr.add(poll, "rematch_poll")

    def esc_task(mode, task):  # pooltool 결과창은 Esc 를 등록만 하고 처리 안 함 → 메뉴로
        if mode.keymap.get(Action.quit):
            mode.keymap[Action.quit] = False
            Global.base.messenger.send("close-scene")
            Global.mode_mgr.change_mode(Mode.menu)
            return task.done
        return task.cont

    def new_exit(self):
        Global.base.ignore("r")
        Global.task_mgr.remove("rematch_poll")
        Global.task_mgr.remove("game_over_esc")
        if hasattr(self, "rematch_hint"):
            self.rematch_hint.destroy()
            del self.rematch_hint
        exit_(self)

    GameOverMode.enter, GameOverMode.exit = new_enter, new_exit
    fix_nested_mode_change()


def fix_nested_mode_change() -> None:
    """pooltool 버그: 샷이 끝나 aim 으로 바꾸는 도중(ShotMode.exit) game_over 로 바꾸면
    바깥 change_mode 가 aim 을 이어서 시작 → 결과창이 안 사라지고 게임이 계속됨.
    도중에 요청된 모드가 있으면 바깥 요청 대신 그 모드로 들어간다."""
    from pooltool.ani.modes.datatypes import ModeManager

    if getattr(ModeManager, "_nested_fix", False):
        return
    state = {"busy": False, "next": None}

    def change_mode(self, mode, exit_kwargs=None, enter_kwargs=None):
        assert mode in Mode
        if state["busy"]:
            state["next"] = mode
            return
        state["busy"] = True
        try:
            self.end_mode(**(exit_kwargs or {}))
        finally:
            state["busy"] = False
        if state["next"] is not None:
            mode, enter_kwargs, state["next"] = state["next"], None, None
        self.start_mode(mode, **(enter_kwargs or {}))

    ModeManager.change_mode = change_mode
    ModeManager._nested_fix = True


def aim_guide(system, phi: float) -> dict | None:
    """조준 가이드라인 (직선 기하학, 회전·마찰 무시): 수구가 처음 닿는 공 또는 쿠션.
    → {"path": (수구, 닿는 점), "ghost": 맞는 순간 수구 중심, "ball": 맞은 공 번호, "obj": 맞은 공이 갈 방향 끝, "cue": 수구가 꺾여 갈 방향 끝}"""
    cue_id = system.cue.cue_ball_id
    cue = system.balls[cue_id]
    R = cue.params.R
    c = cue.state.rvw[0][:2]
    d = np.array([np.cos(np.radians(phi)), np.sin(np.radians(phi))])
    best, hit = np.inf, None
    for bid, b in system.balls.items():  # 중심 사이 거리가 2R 이 되는 첫 지점
        if bid == cue_id or b.state.s not in ON_TABLE:
            continue
        rel = b.state.rvw[0][:2] - c
        along = rel @ d
        miss2 = rel @ rel - along ** 2
        if along <= 0 or miss2 >= (2 * R) ** 2:
            continue
        t = along - np.sqrt((2 * R) ** 2 - miss2)
        if 0 <= t < best:
            best, hit = t, bid
    lo, hi = np.array([R, R]), np.array([system.table.w - R, system.table.l - R])  # 쿠션에 닿는 수구 중심 범위
    wall = min(((hi[i] if d[i] > 0 else lo[i]) - c[i]) / d[i] for i in (0, 1) if abs(d[i]) > 1e-9)
    wall = max(wall, 0.0)
    if hit is None or best > wall:
        return {"path": (c, c + wall * d), "ghost": None, "ball": None, "obj": None, "cue": None}
    g = c + best * d
    b = system.balls[hit].state.rvw[0][:2]
    n = (b - g) / np.linalg.norm(b - g)  # 맞은 공은 두 중심을 잇는 방향으로
    tangent = d - (d @ n) * n  # 수구는 그와 직각으로 (얇게 맞을수록 많이)
    length = 0.35
    return {"path": (c, g), "ghost": g, "ball": hit, "obj": (b, b + n * length * max(d @ n, 0.25)),
            "cue": (g, g + tangent * length)}


def install_guide() -> None:
    """내 차례(와 상대가 조준하는 모습이 보이는 동안)에 aim_guide 를 테이블 위에 그림 (룰 설정 → 유도선)."""
    from panda3d.core import LineSegs, NodePath

    holder = {"node": None, "key": None}

    def clear():
        if holder["node"] is not None:
            holder["node"].removeNode()
        holder.update(node=None, key=None)

    def task(t):
        game, mode = Global.game, Global.mode_mgr.mode if Global.mode_mgr else None
        on = getattr(game, "_rules", {}).get("guide")  # 판을 시작할 때 정해진 룰 (친구와 대전 = 방장 룰)
        from pooltool.ani.scene import visual

        if (not on or mode not in (Mode.aim, Mode.stroke)
                or game.active_player.is_ai and not (WATCH["key"] == shot_key() and visual.cue.visible)):
            clear()
            return t.cont
        try:
            system = visual.multisystem.active
            phi = (visual.cue.get_node("cue_stick_focus").getH() + 180) % 360
            key = (round(phi, 3), tuple(np.round(system.balls[system.cue.cue_ball_id].state.rvw[0], 5)))
            if key == holder["key"]:
                return t.cont
            g = aim_guide(system, phi)
        except Exception:  # 장면이 바뀌는 중 등: 이번 프레임은 안 그림
            clear()
            return t.cont
        clear()
        z = system.balls[system.cue.cue_ball_id].params.R * 0.15  # 천 바로 위
        ls = LineSegs("aim_guide")
        ls.setThickness(2.0)

        def seg(p, q, color):
            ls.setColor(*color)
            ls.moveTo(p[0], p[1], z)
            ls.drawTo(q[0], q[1], z)

        white = (1, 1, 1, 0.85)
        seg(*g["path"], white)
        if g["ghost"] is not None:
            R = system.balls[system.cue.cue_ball_id].params.R
            ring = [g["ghost"] + R * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 25)]
            for p, q in zip(ring, ring[1:]):
                seg(p, q, white)
            seg(*g["obj"], (1.0, 0.85, 0.2, 0.95))  # 맞은 공 방향
            seg(*g["cue"], (0.6, 0.85, 1.0, 0.7))  # 수구 방향
        node = NodePath(ls.create())
        node.setTransparency(True)
        node.setLightOff()
        node.reparentTo(Global.render)
        holder.update(node=node, key=key)
        return t.cont

    init = Game.__init__

    def new_init(self, *a, **k):  # 창이 생긴 뒤에 매 프레임 작업 등록
        init(self, *a, **k)
        Global.task_mgr.add(task, "aim_guide")

    Game.__init__ = new_init


def top_view_height(table, fov) -> float:
    """탑뷰 카메라 높이 (긴 변이 화면 가로). fov = (가로, 세로) 도. 여백은 테두리 + HUD 자리 (오른쪽 아래 당점 표시가 포켓을 안 가리게)."""
    long, short = table.l / 2 + 0.45, table.w / 2 + 0.3
    return max(long / np.tan(np.radians(fov[0]) / 2), short / np.tan(np.radians(fov[1]) / 2))


def install_top_view() -> None:
    """v 누르고 있는 동안만 위에서 내려다봄. 렌즈(base.cam)만 잠깐 떼어 옮김 → 조준에 쓰는 pooltool 카메라(cam)는 그대로."""
    from panda3d.core import KeyboardButton

    key = KeyboardButton.asciiKey("v")

    def task(t):
        base = Global.base
        on = (Global.game is not None and Global.mode_mgr.mode not in (Mode.menu, Mode.purgatory, None)
              and base.mouseWatcherNode.isButtonDown(key))
        if on:
            from pooltool.ani.scene import visual

            table = visual.multisystem.active.table
            base.cam.reparentTo(base.render)
            base.cam.setPosHpr(table.w / 2, table.l / 2, top_view_height(table, base.camLens.getFov()), 90, -90, 0)
        elif base.cam.getParent() != base.camera:
            base.cam.reparentTo(base.camera)
            base.cam.clearTransform()
        return t.cont

    init = Game.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        Global.task_mgr.add(task, "top_view")

    Game.__init__ = new_init


def ping_text(peer) -> tuple[str, tuple]:
    """친구와 대전 화면 구석에 보일 통신 상태: (글자, 색)."""
    if peer.closed or not peer.up:
        return "끊김", (1.0, 0.35, 0.3, 1)
    if peer.rtt is None:
        return "핑 -", (0.8, 0.8, 0.8, 1)  # 상대가 v1.0.6 이하이거나 아직 첫 측정 전
    ms = round(peer.rtt * 1000)
    color = (0.45, 1.0, 0.5, 1) if ms < 80 else (1.0, 0.85, 0.3, 1) if ms < 200 else (1.0, 0.35, 0.3, 1)
    return f"핑 {ms}ms", color


def install_ping() -> None:
    """친구와 대전 중 오른쪽 위에 핑(왕복 시간) 표시. 0.5초마다 갱신."""
    from direct.gui.OnscreenText import OnscreenText
    from panda3d.core import TextNode

    shown = {"text": None}

    def task(t):
        peer = SESSION["peer"]
        if peer is None or Global.game is None or Global.mode_mgr.mode in (Mode.menu, None):
            if shown["text"] is not None:
                shown["text"].destroy()
                shown["text"] = None
            return t.again
        text, color = ping_text(peer)
        if shown["text"] is None:
            shown["text"] = OnscreenText(text=text, fg=color, parent=Global.base.a2dTopRight, align=TextNode.ARight,
                                         pos=(-0.05, -0.27), scale=0.045, shadow=(0, 0, 0, 0.8), mayChange=True)
        else:
            shown["text"].setText(text)
            shown["text"].setFg(color)
        return t.again

    init = Game.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        Global.task_mgr.doMethodLater(0.5, task, "net_ping")

    Game.__init__ = new_init


WATCH = {"key": None, "cur": None, "t": 0.0, "drawn": 0.0}  # 상대가 조준하는 모습: 어느 샷, 지금 보이는 값, 그때, 큐를 당긴 때


def shot_key() -> list:
    return [SESSION["games"], Global.game.shot_number]


def install_live_aim() -> None:
    """친구와 대전에서 내가 조준하는 모습을 상대에게 보냄 (보는 쪽은 watch_opponent)."""
    sent = {"msg": None, "t": 0.0}

    def task(t):
        peer, game, now = SESSION["peer"], Global.game, time.monotonic()
        mode = Global.mode_mgr.mode if Global.mode_mgr else None
        if (peer is None or game is None or now - sent["t"] < 1 / live.HZ or game.active_player.is_ai
                or mode not in (Mode.aim, Mode.stroke, Mode.call_shot, Mode.ball_in_hand)):
            return t.cont
        from pooltool.ani.scene import visual

        cue = visual.multisystem.active.cue
        pos = visual.balls[cue.cue_ball_id].get_node("pos").getPos()  # 옮기는 중인 공은 화면 위치만 바뀜
        msg = live.message(shot_key(), cue, visual.cue.get_node("cue_stick").getX(), (pos[0], pos[1]),
                           mode != Mode.ball_in_hand)
        if msg != sent["msg"] or now - sent["t"] > live.KEEP:
            sent.update(msg=msg, t=now)
            peer.send(msg)
        return t.cont

    init = Game.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        Global.task_mgr.add(task, "live_aim")

    Game.__init__ = new_init


def watch_opponent(mode: AimMode, peer: "net.Peer") -> None:
    """상대 차례 매 프레임: 카메라는 내 마우스로, 큐와 큐볼은 상대가 움직이는 대로."""
    from pooltool.ani.camera import cam
    from pooltool.ani.hud import hud
    from pooltool.ani.mouse import mouse

    if not Global.base.win.get_properties().foreground:
        mouse.touch()
    elif mode.keymap[Action.zoom]:
        cam.zoom_via_mouse()
    else:
        cam.rotate_via_mouse(fine_control=mode.keymap[Action.fine_control])

    scene, now, key = mode.scene, time.monotonic(), shot_key()
    system = scene.multisystem.active
    to = live.check(peer.aim, key, system.table)
    if to is None:  # 아직 앞 샷을 보고 있거나, 이 기능이 없는 버전
        return
    old = WATCH["cur"] if WATCH["key"] == key else None
    cur = to if old is None else live.step(old, to, now - WATCH["t"])
    WATCH.update(key=key, cur=cur, t=now)
    if to["x"] > 0.01:
        WATCH["drawn"] = now
    cue, ball = system.cue, system.balls[system.cue.cue_ball_id]
    if np.hypot(cur["bx"] - ball.state.rvw[0][0], cur["by"] - ball.state.rvw[0][1]) > 1e-4:
        ball.state.rvw[0] = (cur["bx"], cur["by"], ball.params.R)
        scene.balls[ball.id].set_render_state_as_object_state()
        cam.move_fixation(scene.balls[ball.id].get_node("pos").getPos())
    cue.set_state(**{k: cur[k] for k in ("phi", "theta", "a", "b")})
    scene.cue.set_render_state_as_object_state()
    scene.cue.get_node("cue_stick").setX(cur["x"])
    (scene.cue.show if cur["cue"] else scene.cue.hide)()
    if old is None or any(abs(old[k] - cur[k]) > 1e-4 for k in ("theta", "a", "b")):
        hud.update_cue(cue, ball)


def install_players() -> None:
    """SESSION["make"]() 로 매 판 선수를 만듦. ai 가 있는 선수(PoolAI 또는 net.RemotePlayer) 차례면 자동으로 침."""
    pending = {"thread": None, "decision": None, "overlay": None, "cat": None, "ai_shot": False, "dead": False,
               "gen": 0}

    def clear_overlay():
        if pending["overlay"] is not None:
            pending["overlay"].hide()
            pending["overlay"] = None

    create = Game._create_system

    def _create_system(self):
        force_eight_ball()
        peer = SESSION["peer"]
        if peer is not None:  # 양쪽이 같은 랙: 방장 시드 + 판 번호
            random.seed(peer.seed + SESSION["games"])
            np.random.seed((peer.seed + SESSION["games"]) % (1 << 32))
            peer.drain("rematch")
        SESSION["games"] += 1
        # 이전 판에서 생각 중이던 AI/상대 대기는 버림 (gen 이 바뀌면 결과 무시)
        pending.update(thread=None, decision=None, dead=False, ai_shot=False, gen=pending["gen"] + 1)
        clear_overlay()
        g = settings.gameplay
        keep = g.enforce_rules
        if peer is not None:  # 한쪽만 규칙이 꺼져 있으면 차례 판단이 갈려 둘 다 상대를 기다리며 멈춤
            g.enforce_rules = True
        try:
            create(self)
        finally:
            g.enforce_rules = keep
        Global.game.players = SESSION["make"]()
        from sim.pool3d_menu import check_rules, guide_of, load_rules, rules_summary
        from pooltool.system.datatypes import multisystem

        # 친구와 대전 = 방장의 룰 (양쪽이 같은 값으로 물리·판정)
        rules = check_rules(peer.rules) if peer is not None else load_rules()
        if peer is not None:
            rules["guide"] = guide_of(peer.rules)
        apply_rules(Global.game, multisystem.active, rules)
        if peer is not None:
            Global.game.log.add_msg(f"방장 룰: {rules_summary(rules)}")

    Game._create_system = _create_system

    from direct.showbase.DirectObject import DirectObject

    listener = DirectObject()  # Global.base 의 close-scene 핸들러를 덮어쓰지 않게 따로
    listener.accept("close-scene", lambda: (clear_overlay(), clear_lag_note()))  # Esc 로 나가면 "AI thinking..." 등 지움
    pending["listener"] = listener

    aim_task = AimMode.aim_task

    def disconnected() -> None:
        pending["dead"] = True
        net.log("disconnected")
        clear_overlay()
        clear_lag_note()
        pending["overlay"] = autils.TextOverlay(title="Opponent disconnected. Esc = menu", frame_color=(0, 0, 0, 0.5),
                                                title_pos=(0, 0, 0.6), text_scale=0.05)
        pending["overlay"].show()

    lag_note = [None]  # (문구, 오버레이)

    def clear_lag_note() -> None:
        if lag_note[0]:
            lag_note[0][1].hide()
        lag_note[0] = None

    def peer_unreachable() -> bool:
        """네트워크 대전에서 상대가 나갔거나, 끊겨서 다시 잇는 중이거나, net.LAG 초 넘게 응답이 없으면 True → 치지 못하게."""
        peer = SESSION["peer"]
        if peer is None:
            return False
        if peer.closed and not pending["dead"]:
            disconnected()
        note = None
        if not peer.closed and not peer.up:
            note = "Opponent connection lost. Reconnecting..."
        elif not peer.closed and time.monotonic() - peer.last > net.LAG:
            note = "Waiting for opponent's connection..."
        if note != (lag_note[0][0] if lag_note[0] else None):
            net.log(note or "opponent back", f"{time.monotonic() - peer.last:.1f}s")
            clear_lag_note()
            if note:  # "상대를 기다리는 중" 문구(0.6)와 안 겹치게 조금 아래
                o = autils.TextOverlay(title=note, frame_color=(0, 0, 0, 0.5), title_pos=(0, 0, 0.45), text_scale=0.05)
                o.show()
                lag_note[0] = (note, o)
        return peer.closed or note is not None

    def auto_aim_task(self, task):
        game = Global.game
        player = game.active_player
        if not player.is_ai:
            if peer_unreachable():  # 쳐도 상대에게 안 감 → 조준·카메라만 되고 치기는 막음
                self.keymap[Action.stroke] = self.keymap[Action.exec_shot] = False
            return aim_task(self, task)
        if pending["dead"]:
            return task.cont
        peer_unreachable()  # 상대 차례에도 끊김·재연결 중을 보여 줌
        if pending["thread"] is None:  # 계산/대기는 별도 스레드 (화면 안 멈추게)
            system = self.scene.multisystem.active
            gen = pending["gen"]

            def think():
                try:
                    d = player.ai.decide(system, game)
                except ConnectionError:
                    d = None
                except Exception:  # AI 판단 실패해도 게임은 계속: 가장 가까운 공을 그냥 맞힘
                    traceback.print_exc()
                    d = player.ai.fallback(system, game) if hasattr(player.ai, "fallback") else None
                if pending["gen"] == gen:
                    pending["decision"] = d

            clear_overlay()
            if isinstance(player.ai, PoolAI):  # 상대(사람)는 조준하는 모습이 보이므로 문구로 안 가림
                pending["overlay"] = autils.TextOverlay(title="AI thinking...", frame_color=(0, 0, 0, 0.3),
                                                        title_pos=(0, 0, 0.6), text_scale=0.05)
                pending["overlay"].show()
            pending["thread"] = threading.Thread(target=think, daemon=True)
            pending["thread"].start()
            return task.cont
        if pending["thread"].is_alive():
            if SESSION["peer"] is not None:
                watch_opponent(self, SESSION["peer"])
            return task.cont
        d = pending["decision"]
        pending["thread"] = None
        clear_overlay()
        if d is None:  # 네트워크 끊김
            disconnected()
            return task.cont
        pending.update(decision=None, cat=d.cat, ai_shot=isinstance(player.ai, PoolAI))
        system = self.scene.multisystem.active
        if d.balls is not None:  # 상대 화면의 치기 직전 공 위치로 맞춤
            net.apply_snapshot(system, d.balls)
            for bid, br in self.scene.balls.items():
                br.set_render_state_as_object_state()
        if d.cue_xy is not None:  # AI 공 프리
            system.balls["cue"].state.rvw[0] = (*d.cue_xy, system.balls["cue"].params.R)
            self.scene.balls["cue"].set_render_state_as_object_state()
        game.shot_constraints.ball_call, game.shot_constraints.pocket_call = d.ball_call, d.pocket_call
        d.action.apply(system.cue)
        self.scene.cue.set_render_state_as_object_state()
        Global.mode_mgr.mode_stroked_from = Mode.aim
        seen = WATCH["key"] == shot_key() and time.monotonic() - WATCH["drawn"] < 1.0
        self.scene.record_stroke(finish_stroke(self.scene.cue.get_node("cue_stick").getX(), system.cue.V0) if seen
                                 else ai_stroke(system.cue.V0))
        AI_STROKE[0] = True
        system.strike()
        Global.mode_mgr.change_mode(Mode.calculate)
        return task.done

    AimMode.aim_task = auto_aim_task
    stroke_task = StrokeMode.stroke_task

    def guarded_stroke_task(self, task):  # 당기는 도중에 끊기면 스트로크 취소
        if not Global.game.active_player.is_ai and peer_unreachable():
            Global.mode_mgr.change_mode(Mode.aim)
            return task.done
        return stroke_task(self, task)

    StrokeMode.stroke_task = guarded_stroke_task
    view_task = ShotMode.shot_view_task

    def guarded_view_task(self, task):  # 상대 샷: 결과가 올 때까지 다음 차례로 안 넘김 (화면을 멈추고 기다리지 않게)
        peer, game = SESSION["peer"], Global.game
        if (peer is not None and game is not None and game.active_player.is_ai and not peer.closed
                and not peer.ready("result") and (self.keymap[Action.aim] or self.playback.finished)):
            peer_unreachable()
            return task.cont
        return view_task(self, task)

    ShotMode.shot_view_task = guarded_view_task

    strike = System.strike

    def send_strike(self, **kwargs):  # 내가 친 샷 → 상대에게 (GUI 의 strike() 는 사람이 칠 때 + 위 자동 샷만 부름)
        strike(self, **kwargs)
        game, peer = Global.game, SESSION["peer"]
        if peer is not None and game is not None and not game.active_player.is_ai:
            peer.send(net.shot_msg(self, game))
            net.log("shot sent", game.shot_number)

    System.strike = send_strike

    advance = Ruleset.process_and_advance

    def process_and_advance(self, shot):
        shooter = self.active_player
        peer = SESSION["peer"]
        if peer is not None and shooter.is_ai:  # 상대 샷: 판정은 상대 PC 의 결과로 (계산이 조금 달라도 차례가 갈리지 않게)
            t0 = time.monotonic()
            msg = peer.wait("result")  # 보통 애니메이션이 끝나기 전에 이미 와 있음
            if msg["t"] == "result":
                from pooltool.ani.scene import visual

                moved = net.apply_result(shot, msg)
                for bid in moved:  # 드물게 계산이 달랐던 공: 친 쪽 최종 위치로 옮김
                    visual.balls[bid].set_render_state_as_object_state()
                net.log("result applied", self.shot_number, "remote n", msg["n"], f"waited {time.monotonic() - t0:.2f}s",
                        "differs:", moved or "none")
        advance(self, shot)  # GUI 에서만 불림 (AI 의 가상 샷은 process_shot 만 씀) → 실제 결과만 학습
        info, ai = self.shot_info, SESSION["ai"]
        if ai is not None and shooter.ai is ai and pending["ai_shot"]:
            ai.record(pending["cat"], info.legal and not info.turn_over)
            pending["ai_shot"] = False
        if SESSION["count"] and ai is not None and info.game_over and info.winner is not None:
            ai.record_game(info.winner.ai is ai)

    Ruleset.process_and_advance = process_and_advance


CLOTH = {"normal": 1.0, "fast": 0.6, "slow": 1.6}  # 구름 마찰 배수
CUSHION = {"normal": None, "bouncy": 0.93, "dead": 0.72}  # 쿠션 반발 계수 (pooltool 기본 0.85)


def apply_rules(game, system, rules: dict | None) -> None:
    """룰 설정을 이번 판에 적용. None = 기본 규칙 (네트워크 대전은 방장 것을 양쪽이 같이 씀).
    판마다 game 에 기억 → AI 가 판을 복사해 미리 쳐 볼 때도 같은 규칙."""
    import attrs

    if not rules:
        return
    game._rules = rules
    game.three_foul_rule = rules["three_foul"]
    for b in system.balls.values():
        e_c = CUSHION[rules["cushion"]]
        b.params = attrs.evolve(b.params, u_r=b.params.u_r * CLOTH[rules["cloth"]],
                                **({"e_c": e_c} if e_c is not None else {}))


def install_rules() -> None:
    """콜샷 끄기 / 공 프리를 헤드라인 뒤로: pooltool 8볼의 샷 판정과 다음 샷 조건을 고쳐서."""
    from pooltool.ani.modes.ball_in_hand import BallInHandMode
    from pooltool.events import EventType
    from pooltool.ruleset.datatypes import BallInHandOptions
    from pooltool.ruleset.eight_ball import _EightBall as EightBall
    from pooltool.ruleset.utils import head_string

    if getattr(EightBall, "_pool3d_rules", False):  # 두 번 불려도 한 번만
        return
    EightBall._pool3d_rules = True
    nxt, info, place = EightBall.next_shot_constraints, EightBall.build_shot_info, BallInHandMode.try_placement

    def build_shot_info(self, shot):
        """pooltool 은 브레이크 말고는 콜이 있다고 가정 (없으면 8번 = 무조건 패배, 그룹도 안 정해짐)
        → 콜샷을 껐으면 실제로 들어간 첫 자기 공을 콜한 것으로 침."""
        r, c = getattr(self, "_rules", None), self.shot_constraints
        if r and not r["call_shot"] and not self.breaking:
            c.ball_call, c.pocket_call = next((e.ids for e in shot.events if e.event_type == EventType.BALL_POCKET
                                               and e.ids[0] in c.hittable), (None, None))
        return info(self, shot)

    def try_placement(self):
        """pooltool 은 공끼리 겹치는지만 봄 → 테이블 안인지, 헤드라인 뒤 규칙이면 그 안인지도."""
        system, b = self.scene.multisystem.active, self.grabbed_ball._ball
        x, y, _ = self.grab_ball_node.getPos()
        R, far = b.params.R, system.table.l - b.params.R
        if Global.game.shot_constraints.ball_in_hand is BallInHandOptions.BEHIND_LINE:
            far = head_string(system)
        return R <= x <= system.table.w - R and R <= y <= far and place(self)

    def next_shot_constraints(self, shot):
        c = nxt(self, shot)
        r = getattr(self, "_rules", None)
        if r:
            if not r["call_shot"]:
                c.call_shot = False
            # 헤드라인 너머에 칠 공이 하나도 없으면 무조건 반칙이 됨 → 그때는 아무 데나
            if (r["bih"] == "behind_line" and c.ball_in_hand is BallInHandOptions.ANYWHERE
                    and any(on_table(shot, b) and shot.balls[b].xyz[1] >= head_string(shot) for b in c.hittable)):
                c.ball_in_hand = BallInHandOptions.BEHIND_LINE
        return c

    EightBall.next_shot_constraints, EightBall.build_shot_info = next_shot_constraints, build_shot_info
    BallInHandMode.try_placement = try_placement


def player_groups(game) -> dict[str, str]:
    """선수 이름 → solids/stripes/undecided. 8볼 규칙은 치는 사람 그룹만 알려 줌 → 정해지는 순간 둘 다 기억."""
    from pooltool.ruleset.eight_ball import BallGroup

    groups = game.__dict__.setdefault("_groups", {})
    g = getattr(game, "active_group", BallGroup.UNDECIDED)
    if not groups and g in (BallGroup.SOLIDS, BallGroup.STRIPES):
        other = BallGroup.STRIPES if g is BallGroup.SOLIDS else BallGroup.SOLIDS
        groups.update({p.name: str(g if p is game.active_player else other) for p in game.players})
    return {p.name: groups.get(p.name, "undecided") for p in game.players}


# 테이블 위 공과 상단 아이콘이 같이 씀. 빨강(3)·주황(5)·갈색(7)은 색조와 밝기가 모두 다르게
BALL_RGB = {1: (1, 0.82, 0), 2: (0.05, 0.25, 0.85), 3: (0.88, 0.02, 0.08), 4: (0.45, 0.1, 0.65),
            5: (1, 0.5, 0), 6: (0, 0.5, 0.2), 7: (0.38, 0.2, 0.08), 8: (0.05, 0.05, 0.05)}


def recolor(img: np.ndarray, new) -> np.ndarray:
    """공 텍스처 (H, W, BGR 또는 BGRA, uint8) 의 바탕색만 new (BGR, 0~1) 로. 번호판의 흰색·검정은 그대로, 경계는 섞인 비율만큼."""
    px = img[..., :3].astype(np.float32)
    old = px[img.shape[0] // 2, 0]  # 가운데 줄 왼쪽 끝: 솔리드·스트라이프 모두 바탕색
    cream = np.float32([222, 246, 252])
    reach = min(np.linalg.norm(old), np.linalg.norm(cream - old))
    w = np.clip(1 - np.linalg.norm(px - old, axis=-1, keepdims=True) / reach, 0, 1)
    out = img.copy()
    out[..., :3] = np.clip(px + w * (np.float32(new) * 255 - old), 0, 255)
    return out


def install_ball_colors() -> None:
    """pooltool 은 공 텍스처를 sRGB 로 읽고 화면에 되돌리지 않음 → 어두워져 주황은 빨강, 빨강은 갈색처럼 보임."""
    from panda3d.core import Texture
    from pooltool.objects.ball.render import BallRender

    init_sphere, done = BallRender.init_sphere, set()

    def new_init_sphere(self):
        init_sphere(self)
        name = self.model_path.stem
        tex = self.nodes["sphere"].find_texture(name)
        if tex is None or tex in done:  # 모델은 캐시돼서 텍스처를 판마다 같이 씀
            return
        done.add(tex)
        n = int(name) if name.isdigit() else 0
        if 1 <= n <= 15:
            rgb = BALL_RGB[n if n <= 8 else n - 8]
            img = np.frombuffer(tex.getRamImage(), np.uint8).reshape(tex.getYSize(), tex.getXSize(), -1)
            tex.setRamImage(recolor(img, rgb[::-1]).tobytes())
        tex.setFormat({Texture.F_srgb: Texture.F_rgb, Texture.F_srgb_alpha: Texture.F_rgba}.get(
            tex.getFormat(), tex.getFormat()))

    BallRender.init_sphere = new_init_sphere


@functools.cache
def ball_texture(n: int):
    """남은 공 아이콘 (1~15). 솔리드는 통째로 색, 스트라이프는 가운데 띠만 색, 가운데 번호 자리는 흰색."""
    from panda3d.core import Texture

    S, c = 64, BALL_RGB[n if n <= 8 else n - 8]
    yy, xx = np.mgrid[0:S, 0:S] - (S - 1) / 2
    d = np.hypot(xx, yy) / (S / 2)
    white = (d < 0.36) | ((n > 8) & (np.abs(yy) > S * 0.24))
    shade = 1 - 0.35 * np.clip(d, 0, 1) ** 2
    rgb = np.where(white[..., None], 1.0, np.array(c)) * shade[..., None]
    img = np.dstack([rgb, d <= 1])  # 픽셀마다 파이썬으로 칠하면 15개에 0.4초 → 그룹이 정해지는 순간 끊김
    tex = Texture(f"pool3d_ball_{n}")
    tex.setup2dTexture(S, S, Texture.T_unsigned_byte, Texture.F_rgba)
    tex.setRamImageAs((img * 255).astype(np.uint8).tobytes(), "RGBA")  # 위아래 대칭이라 뒤집을 필요 없음
    return tex


def hud_state(game, system) -> dict:
    """상단 바에 그릴 것: 선수(왼쪽 = 나), 그룹, 남은 공, 차례. 같으면 다시 안 그림."""
    groups = player_groups(game)
    humans = [p for p in game.players if not p.is_ai]
    players = sorted(game.players, key=lambda p: p.is_ai) if len(humans) == 1 else list(game.players)

    def remains(bid):  # 샷 재생 중엔 친 직전 상태 (결과 미리 안 보이게)
        b = system.balls.get(bid)
        if b is None:
            return False
        st = b.history[0] if len(b.history) else b.state
        return st.s in ON_TABLE  # 포켓에 들어가거나 테이블 밖으로 나간 공은 빠짐

    sides = []
    for p in players:
        g = groups[p.name]
        nums = range(1, 8) if g == "solids" else range(9, 16) if g == "stripes" else ()
        sides.append((p.name, g, tuple((n, remains(str(n))) for n in nums), p is game.active_player,
                      game.score[p.name]))
    return dict(sides=tuple(sides), eight=remains("8"))


def build_top_bar(st: dict, tr=lambda s: s):
    """위쪽에 한 줄로 [나 | 상대]: 이름, 남은 공 아이콘 (넣은 공은 흐리게), 점수. 차례인 쪽은 초록 테두리."""
    from direct.gui.DirectGui import DirectFrame
    from direct.gui.OnscreenImage import OnscreenImage
    from panda3d.core import TextNode, TransparencyAttrib

    bar = Global.aspect2d.attachNewNode("pool3d_top_bar")
    text = lambda **k: autils.CustomOnscreenText(parent=bar, mayChange=False, **k)  # noqa: E731
    y, w, h, name_w = 0.945, 0.42, 0.034, 0.31
    for side, (name, group, balls, active, score) in zip((-1, 1), st["sides"]):
        cx = side * 0.45
        if active:  # 테두리 = 조금 큰 밝은 판 뒤에 깔기
            DirectFrame(parent=bar, frameColor=(0.3, 0.95, 0.4, 0.9), pos=(cx, 0, y),
                        frameSize=(-w - 0.006, w + 0.006, -h - 0.006, h + 0.006))
        DirectFrame(parent=bar, frameColor=(0.05, 0.2, 0.1, 0.92) if active else (0, 0, 0, 0.6),
                    frameSize=(-w, w, -h, h), pos=(cx, 0, y))
        x0 = cx - w + 0.025
        label = dict(text=name, pos=(x0, y - 0.011), align=TextNode.ALeft,
                     fg=(1, 1, 1, 1) if active else (0.8, 0.8, 0.8, 1))
        t = text(scale=0.036, **label)
        a, b = t.getTightBounds()
        if b.x - a.x > name_w:  # 긴 이름은 공 아이콘과 안 겹치게 작게
            t.destroy()
            text(scale=0.036 * name_w / (b.x - a.x), **label)
        text(text=str(score), pos=(cx + w - 0.02, y - 0.011), scale=0.036, align=TextNode.ARight, fg=(1, 0.9, 0.4, 1))
        x0 += name_w + 0.015
        if not balls:
            text(text=tr("Group undecided"), pos=(x0, y - 0.01), scale=0.032, align=TextNode.ALeft,
                 fg=(0.75, 0.75, 0.75, 1))
            continue
        icons = list(balls) + [(8, st["eight"] and not any(on for _, on in balls))]  # 자기 공 다 넣으면 8번 차례
        for i, (n, on) in enumerate(icons):
            x = x0 + 0.024 + i * 0.052
            img = OnscreenImage(image=ball_texture(n), pos=(x, 0, y), scale=0.024, parent=bar)
            img.setTransparency(TransparencyAttrib.MAlpha)
            img.setAlphaScale(1 if on else 0.22)
            text(text=str(n), pos=(x, y - 0.007), scale=0.02, fg=(0, 0, 0, 1 if on else 0.3))
    return bar


def install_group_hud(tr=lambda s: s) -> None:
    """상단 바 (나 vs 상대, 남은 공, 차례). pooltool HUD 는 매 프레임 글자를 새로 만들어 fps 를 깎음
    → 보여 줄 내용이 바뀐 프레임에만 다시 그림. tr = 한글 번역."""
    from pooltool.ani.hud import PlayerStats

    def new_update(self, game):
        from pooltool.system.datatypes import multisystem

        st = hud_state(game, multisystem.active)
        if self.on_screen and getattr(self, "_pool3d_key", None) == st:
            return
        self._pool3d_key = st
        self.init()  # pooltool 오른쪽 점수 줄은 바와 겹쳐서 안 그림 (on_screen 비움 → 바도 여기 붙여 같이 정리)
        self.on_screen.append(build_top_bar(st, tr))

    PlayerStats.update = new_update


def ai_stats(noise: float) -> Path:
    """AI 학습 기록은 난이도(조준 오차)별: 쉬움 AI 의 실수가 어려움 AI 의 샷 선택에 섞이지 않게."""
    return ROOT / "out" / f"pool3d_ai_{noise:g}.json"


def ai_session(name: str, noise: float) -> dict:
    ai = PoolAI(noise_deg=noise, path=ai_stats(noise))
    g = ai.data["games"]
    print(f"AI 학습 기록: 샷 종류 {len(ai.data['shots'])}개, 전적 {g['won']}승 {g['lost']}패", flush=True)
    return dict(make=lambda: [Player(name), Player("AI", ai=ai)], ai=ai, count=True)


def watch_session(noise: float) -> dict:
    ai = PoolAI(noise_deg=noise, path=ai_stats(noise))
    return dict(make=lambda: [Player("AI 1", ai=ai), Player("AI 2", ai=ai)], ai=ai)


def manual_session(name: str) -> dict:
    other = "플레이어 2" if name != "플레이어 2" else "플레이어 1"
    return dict(make=lambda: [Player(name), Player(other)])


def net_session(peer: "net.Peer", host: bool) -> dict:
    import platform

    net.LOG[0] = ROOT / "out" / "pool3d_net.log"
    try:  # 판마다 새로 (이전 것은 .old 로 하나만 남김)
        net.LOG[0].parent.mkdir(exist_ok=True)
        if net.LOG[0].exists():
            net.LOG[0].replace(net.LOG[0].with_suffix(".old.log"))
    except OSError:
        pass
    net.log("connected", "host" if host else "guest", peer.name, "vs", peer.peer_name, "protocol", net.VERSION,
            "cpu", platform.processor(), "3d", settings.gameplay.three_dimensional, "rules", peer.rules)
    remote = net.RemotePlayer(peer)
    host_name, guest_name = (peer.name, peer.peer_name) if host else (peer.peer_name, peer.name)
    if guest_name == host_name:  # pooltool 은 점수를 이름으로 구분 → 같으면 꼬임
        guest_name += " 2"
    if host:  # 방장이 Player 1 (브레이크). 양쪽 모두 같은 순서
        make = lambda: [Player(host_name), Player(guest_name, ai=remote)]  # noqa: E731
    else:
        make = lambda: [Player(host_name, ai=remote), Player(guest_name)]  # noqa: E731
    return dict(make=make, peer=peer)


def default_2d_physics() -> None:
    """3D 물리는 샷 계산이 0.1~0.5초라 '샷 계산 중'이 뜸 → 처음 한 번만 끔 (설정 메뉴에서 다시 켤 수 있음)."""
    from pooltool.config import settings

    from sim.pool3d_auth import STATE

    mark = STATE.parent / "physics_default_2d"
    if not mark.exists():
        with settings.write() as s:
            s.gameplay.three_dimensional = False
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()


def default_rules_on() -> None:
    """pooltool 기본은 '규칙 적용' 꺼짐 (자유 연습: 친 사람이 계속 침) → 처음 한 번만 켬 (설정에서 끌 수 있음)."""
    from sim.pool3d_auth import STATE

    mark = STATE.parent / "rules_default_on"
    if not mark.exists():
        with settings.write() as s:
            s.gameplay.enforce_rules = True
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()


def default_60fps() -> None:
    """pooltool 기본 상한이 45fps 라 60Hz 화면에서 고르지 않게 보임 → 처음 한 번만 60 으로 (직접 바꾼 값은 그대로)."""
    from sim.pool3d_auth import STATE

    mark = STATE.parent / "fps_default_60"
    if not mark.exists():
        if settings.graphics.fps == 45:
            with settings.write() as s:
                s.graphics.fps = 60
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()


def remove_keys() -> None:
    """pooltool 키 중 게임에 필요 없는 것을 등록하지 않고, 도움말(h)에서도 뺌.
    스페이스: 조준 땐 바로 치기, 공이 구를 땐 재생 일시정지 → 치려고 누르다 재생이 표시 없이 멈춰 게임이 멈춘 것처럼 보였음.
    샷 취소(z)·다른 공으로 치기(q)는 AI/친구 대전에서 반칙이고 상대와 판이 갈림. 파워(x)는 스페이스로 칠 때만 쓰던 값 (세기는 s 로 치는 속도). 나머지는 재생·디버그용."""
    from pooltool.ani import hud, tasks

    register = tasks.register_event
    drop = {Action.exec_shot, Action.restart_ani, Action.prev_shot, Action.next_shot, Action.undo_shot,
            Action.rewind, Action.fast_forward, Action.introspect, Action.pick_ball, Action.parallel, Action.power}

    def register_event(sequence, func, func_args=None):
        if sequence in ("space", "v", "v-up") or getattr(func, "__name__", "") == "change_speed":  # 재생 멈춤 / 시점 옮기기(→ install_top_view) / ↑↓ 재생 속도
            return
        if func_args and func_args[0] in drop:
            return
        register(sequence, func, func_args)

    tasks.register_event = register_event

    from sim.pool3d_ko import tr

    init = hud.Help.init

    def help_init(self):  # 번역이 빈 줄(= 뺀 기능)은 숨기고 그 자리를 다음 줄이 씀. 줄 간격은 원래(0.06)보다 넓게
        real, y = autils.CustomOnscreenText, [0.9]

        def text(*a, **k):
            if k.get("text") == "Pan - [hold v + mouse]":
                k["text"] = "Top view - [hold v]"
            shown = bool(tr(k.get("text", "x")))
            if shown and k.get("parent") == Global.base.a2dTopLeft:  # 도움말 줄 (맨 위 'h' 안내 제외)
                x, title = k["pos"][0], k["pos"][0] < -1.5
                y[0] -= 0.115 if title else 0.07  # 제목 위는 더 띄움
                k.update(pos=(x, y[0]), scale=k["scale"] * (0.8 if title else 1))
            t = real(*a, **k)
            if not shown:
                t.hide()
            return t

        autils.CustomOnscreenText = text
        try:
            init(self)
        finally:
            autils.CustomOnscreenText = real

    toggle = hud.Help.toggle

    def help_toggle(self):  # 게임 기록이 쌓이면 도움말 맨 아래와 겹침 → 도움말이 떠 있는 동안 숨김
        toggle(self)
        log = hud.hud.elements[hud.HUDElement.log_win]
        (log.show if self.help_node.is_hidden() else log.hide)()

    hud.Help.init, hud.Help.toggle = help_init, help_toggle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", action="store_true", help="AI 대전으로 준비 (메뉴에서 n = 바로 시작)")
    ap.add_argument("--noise", type=float, default=0.5, help="AI 조준 오차 (도)")
    ap.add_argument("--host", action="store_true", help="방 만들기 (상대가 올 때까지 기다린 뒤 창이 뜸)")
    ap.add_argument("--join", metavar="IP", help="참가")
    ap.add_argument("--name", default="나")
    ap.add_argument("--no-ai", action="store_true", help="같은 PC 2인")
    ap.add_argument("--watch", action="store_true", help="AI vs AI")
    ap.add_argument("--windowed", action="store_true", help="전체화면 대신 창 모드")
    ap.add_argument("--english", action="store_true", help="한글 패치 끄기")
    ap.add_argument("--warmup", action="store_true", help="물리 코드만 컴파일(캐시)하고 끝 (빌드 때 씀)")
    ap.add_argument("--finish-update", metavar="폴더", help="업데이트 마무리 (sim/pool3d_update.py 가 부름)")
    ap.add_argument("--update-failed", metavar="이유", help="업데이트가 실패해 이전 버전으로 다시 켜짐")
    args, rest = ap.parse_known_args()
    if args.finish_update:
        update.finish(ROOT, Path(args.finish_update))
        return
    if args.warmup:
        warm_physics()
        return
    if already_running():
        return
    if not args.english:
        from sim import pool3d_ko

        pool3d_ko.install()
    options.load()
    options.apply_sensitivity()
    setup_window(args.windowed)
    no_pause_on_opponent_turn()
    readable_overlays()
    install_pause()
    default_2d_physics()
    default_rules_on()
    default_60fps()
    loading_screen()
    stroke_while_calculating()
    fast_stroke_power()
    power_bar_after_shot()
    fast_ball_models()
    prebuild_shot_animation()
    net.RELAY[0] = net.relay_address(ROOT)
    sys.setswitchinterval(0.0005)  # 뒤 스레드(AI·샷 계산)가 GIL 을 오래 쥐어 화면 fps 가 떨어지는 것 방지 (기본 5ms)

    if args.no_ai:
        set_session(**manual_session(args.name))
    elif args.watch:
        set_session(**watch_session(args.noise))
    elif args.ai:
        set_session(**ai_session(args.name, args.noise))
    elif args.host:
        srv = net.listen(name=args.name)
        print(f"방 만들기: 상대는 {net.address(srv)} 로 참가. 기다리는 중...", flush=True)
        from sim.pool3d_menu import load_rules

        set_session(**net_session(net.host(args.name, srv=srv, rules=load_rules()), host=True))
    elif args.join:
        set_session(**net_session(net.join(args.join, args.name), host=False))

    from sim import pool3d_menu

    pool3d_menu.install(ROOT, types.SimpleNamespace(
        ai=lambda name, noise: play(**ai_session(name, noise)),
        manual=lambda name: play(**manual_session(name)),
        net=lambda peer, host: play(**net_session(peer, host)),
        resume=resume_game, leave=leave_game, ball_icon=ball_texture,
    ))
    if args.update_failed:
        pool3d_menu.S.msg = f"업데이트하지 못해 이전 버전으로 켰습니다: {args.update_failed}"
    if getattr(sys, "frozen", False):
        update.begin(ROOT)
    install_players()
    install_live_aim()
    install_guide()
    install_top_view()
    install_ping()
    remove_keys()
    install_rules()
    install_group_hud(tr=pool3d_ko.tr if not args.english else (lambda s: s))
    install_rematch()
    install_ball_colors()
    tray.install()
    cue_angle.install()
    shadow.install()
    look.install()
    sys.argv = [sys.argv[0], *rest]
    run()


if __name__ == "__main__":
    main()
