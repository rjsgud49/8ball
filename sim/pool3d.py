"""오픈소스 pooltool(Apache 2.0) 3D 8볼 + AI 상대(sim/pool3d_ai.py) + 1:1 네트워크 대전(sim/pool3d_net.py) + 한글(sim/pool3d_ko.py).
  .venv\\Scripts\\python sim/pool3d.py                  # 게임 안 메뉴: AI 대전 · 친구와 대전 · 같은 PC 2인 · 계정 (전체화면, --windowed = 창)
  .venv\\Scripts\\python sim/pool3d.py --ai             # AI 대전으로 준비(n)   (--noise 1.0 = AI 조준 오차°, 클수록 약함)
  .venv\\Scripts\\python sim/pool3d.py --host           # 방 만들기 (상대가 내 IP 로 참가)
  .venv\\Scripts\\python sim/pool3d.py --join 1.2.3.4   # 참가
  .venv\\Scripts\\python sim/pool3d.py --watch          # AI vs AI 구경 (보는 동안에도 학습)
  .venv\\Scripts\\python sim/pool3d.py --no-ai          # 같은 PC 2인
AI 는 친 샷마다 out/pool3d_ai.json 에 결과를 쌓아 다음 판단에 씀 (플레이할수록 학습). 게임 끝 화면에서 R = 다시 하기.
설치: python -m venv .venv; .venv\\Scripts\\pip install pooltool-billiards --extra-index-url https://archive.panda3d.org/
"""
import argparse
import os
import random
import sys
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
from pooltool.ani.modes.datatypes import Mode  # noqa: E402
from pooltool.config import settings  # noqa: E402
from pooltool.game.datatypes import GameType  # noqa: E402
from pooltool.main import run  # noqa: E402
from pooltool.objects.cue.render import StrokeRecording  # noqa: E402
from pooltool.ruleset.datatypes import Player, Ruleset  # noqa: E402
from pooltool.system.datatypes import System  # noqa: E402

from sim import pool3d_net as net  # noqa: E402
from sim.pool3d_ai import PoolAI  # noqa: E402

TABLE_8BALL = "7 Ft Showood"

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


def loading_screen(text: str = "물리 코드 준비 중") -> None:
    """창이 뜨자마자 물리 코드 컴파일을 뒤에서 시작하고, 끝날 때까지 메뉴를 덮는 로딩 화면 (클릭 막음).
    pooltool 은 게임 들어갈 때 화면을 멈춘 채 컴파일 → 그때쯤엔 이미 끝나 있어 바로 시작."""
    import time

    from direct.gui.DirectGui import DirectFrame
    from pooltool.ani import tasks
    from pooltool.evolution.event_based.simulate import simulate

    init = Game.__init__

    def new_init(self, *a, **k):
        init(self, *a, **k)
        done, t0 = [], time.time()
        th = threading.Thread(target=lambda: (simulate(System.example(), inplace=True), done.append(1)), daemon=True)
        th.start()
        # 화면 전체를 덮는 프레임 (state normal → 아래 메뉴 버튼 클릭이 안 먹힘)
        f = DirectFrame(parent=Global.aspect2d, frameColor=(0.02, 0.06, 0.04, 1), frameSize=(-5, 5, -1, 1),
                        state="normal", sortOrder=1000)
        label = autils.CustomOnscreenText(text="", pos=(0, 0), scale=0.08, fg=(1, 1, 1, 1), parent=Global.aspect2d,
                                          mayChange=True, sort=1001)
        f.setBin("gui-popup", 1000); label.setBin("gui-popup", 1001)

        def tick(task):
            if done or not th.is_alive():
                f.destroy(); label.destroy()
                return task.done
            s = int(time.time() - t0)
            label.setText(f"{text}{'.' * (s % 4)}\n\n{s}초  (처음 한 번만 최대 1분 걸려요)")
            return task.cont

        tasks.add(tick, "pool3d_loading")

    Game.__init__ = new_init


def fullscreen(on: bool = True) -> None:
    """테두리 없는 창을 화면 크기로 (Panda 진짜 전체화면은 해상도 전환 + pooltool 이 꺼 둠)."""
    if not on:
        return
    import ctypes

    from panda3d.core import loadPrcFileData

    u = ctypes.windll.user32
    u.SetProcessDPIAware()  # 배율 125% 등에서도 실제 픽셀 크기
    w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    loadPrcFileData("pool3d", f"win-size {w} {h}\nwin-origin 0 0\nundecorated #t")
    # pooltool window_task 는 창을 16:10 으로 되돌림 → 전체화면에선 비율 고정 없이 포커스 확인만
    win_task = animate.window_task

    def window_task(win=None):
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
        create(self)
        Global.game.players = SESSION["make"]()

    Game._create_system = _create_system

    from direct.showbase.DirectObject import DirectObject

    listener = DirectObject()  # Global.base 의 close-scene 핸들러를 덮어쓰지 않게 따로
    listener.accept("close-scene", clear_overlay)  # Esc 로 나가면 "AI thinking..." 등 지움
    pending["listener"] = listener

    aim_task = AimMode.aim_task

    def auto_aim_task(self, task):
        game = Global.game
        player = game.active_player
        if not player.is_ai:
            return aim_task(self, task)
        if pending["dead"]:
            return task.cont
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

            title = "AI thinking..." if isinstance(player.ai, PoolAI) else "Waiting for opponent..."
            clear_overlay()
            pending["overlay"] = autils.TextOverlay(title=title, frame_color=(0, 0, 0, 0.3), title_pos=(0, 0, 0.6),
                                                    text_scale=0.05)
            pending["overlay"].show()
            pending["thread"] = threading.Thread(target=think, daemon=True)
            pending["thread"].start()
            return task.cont
        if pending["thread"].is_alive():
            return task.cont
        d = pending["decision"]
        pending["thread"] = None
        clear_overlay()
        if d is None:  # 네트워크 끊김
            pending["dead"] = True
            pending["overlay"] = autils.TextOverlay(title="Opponent disconnected. Esc = menu", frame_color=(0, 0, 0, 0.5),
                                                    title_pos=(0, 0, 0.6), text_scale=0.05)
            pending["overlay"].show()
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
        self.scene.record_stroke(StrokeRecording())
        system.strike()
        Global.mode_mgr.change_mode(Mode.calculate)
        return task.done

    AimMode.aim_task = auto_aim_task

    strike = System.strike

    def send_strike(self, **kwargs):  # 내가 친 샷 → 상대에게 (GUI 의 strike() 는 사람이 칠 때 + 위 자동 샷만 부름)
        strike(self, **kwargs)
        game, peer = Global.game, SESSION["peer"]
        if peer is not None and game is not None and not game.active_player.is_ai:
            peer.send(net.shot_msg(self, game))

    System.strike = send_strike

    advance = Ruleset.process_and_advance

    def process_and_advance(self, shot):
        shooter = self.active_player
        advance(self, shot)  # GUI 에서만 불림 (AI 의 가상 샷은 process_shot 만 씀) → 실제 결과만 학습
        info, ai = self.shot_info, SESSION["ai"]
        if ai is not None and shooter.ai is ai and pending["ai_shot"]:
            ai.record(pending["cat"], info.legal and not info.turn_over)
            pending["ai_shot"] = False
        if SESSION["count"] and ai is not None and info.game_over and info.winner is not None:
            ai.record_game(info.winner.ai is ai)

    Ruleset.process_and_advance = process_and_advance


def player_groups(game) -> dict[str, str]:
    """선수 이름 → solids/stripes/undecided. 8볼 규칙은 치는 사람 그룹만 알려 줌 → 정해지는 순간 둘 다 기억."""
    from pooltool.ruleset.eight_ball import BallGroup

    groups = game.__dict__.setdefault("_groups", {})
    g = getattr(game, "active_group", BallGroup.UNDECIDED)
    if not groups and g in (BallGroup.SOLIDS, BallGroup.STRIPES):
        other = BallGroup.STRIPES if g is BallGroup.SOLIDS else BallGroup.SOLIDS
        groups.update({p.name: str(g if p is game.active_player else other) for p in game.players})
    return {p.name: groups.get(p.name, "undecided") for p in game.players}


def install_group_hud(tr=lambda s: s) -> None:
    """화면 위 가운데에 내 공(솔리드/스트라이프) + 차례 안내. 사람이 한 명이면 그 사람 것만. tr = 한글 번역 (줄마다)."""
    from pooltool.ani.hud import PlayerStats

    update = PlayerStats.update

    def new_update(self, game):
        update(self, game)  # self.on_screen 을 매 프레임 지우고 다시 만듦 → 같이 붙여 두면 같이 정리됨
        groups = player_groups(game)
        humans = [p for p in game.players if not p.is_ai]
        if len(humans) == 1:
            lines = [f"My balls: {groups[humans[0].name]}"]
        else:
            lines = [f"{p.name} balls: {groups[p.name]}" for p in game.players]
        up = game.active_player  # 지금 누가 치고, 나는 뭘 해야 하는지
        if up.is_ai:
            lines.append(f"{up.name}'s turn: please wait")
        else:
            lines.append("My turn: shoot" if len(humans) == 1 else f"{up.name}'s turn: shoot")
            sc = game.shot_constraints  # 이번 샷에 먼저 해야 할 일 (안 하면 반칙이거나 막힘)
            if str(sc.ball_in_hand) != "none":
                lines.append("Hint: ball in hand")
            if sc.call_shot and sc.ball_call is None:
                lines.append("Hint: call shot")
        # 한 덩어리 글씨 = 뒤 어두운 판도 하나 (줄마다 따로 만들면 일부 줄의 판이 안 그려짐)
        self.on_screen.append(autils.CustomOnscreenText(text="\n".join(map(tr, lines)), pos=(0, 0.89), scale=0.065,
                                                        fg=(1, 1, 0.6, 1), bg=(0, 0, 0, 0.6), mayChange=True))

    PlayerStats.update = new_update


def ai_session(name: str, noise: float) -> dict:
    ai = PoolAI(noise_deg=noise, path=ROOT / "out" / "pool3d_ai.json")
    g = ai.data["games"]
    print(f"AI 학습 기록: 샷 종류 {len(ai.data['shots'])}개, 전적 {g['won']}승 {g['lost']}패", flush=True)
    return dict(make=lambda: [Player(name), Player("AI", ai=ai)], ai=ai, count=True)


def watch_session(noise: float) -> dict:
    ai = PoolAI(noise_deg=noise, path=ROOT / "out" / "pool3d_ai.json")
    return dict(make=lambda: [Player("AI 1", ai=ai), Player("AI 2", ai=ai)], ai=ai)


def manual_session(name: str) -> dict:
    other = "플레이어 2" if name != "플레이어 2" else "플레이어 1"
    return dict(make=lambda: [Player(name), Player(other)])


def net_session(peer: "net.Peer", host: bool) -> dict:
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
    args, rest = ap.parse_known_args()
    if args.warmup:
        from pooltool.evolution.event_based.simulate import simulate
        from pooltool.system import System

        simulate(System.example(), inplace=True)
        return
    if already_running():
        return
    if not args.english:
        from sim import pool3d_ko

        pool3d_ko.install()
    fullscreen(not args.windowed)
    no_pause_on_opponent_turn()
    readable_overlays()
    default_2d_physics()
    loading_screen("물리 코드 준비 중" if not args.english else "Preparing physics")

    if args.no_ai:
        set_session(**manual_session(args.name))
    elif args.watch:
        set_session(**watch_session(args.noise))
    elif args.ai:
        set_session(**ai_session(args.name, args.noise))
    elif args.host:
        srv = net.listen()
        print(f"방 만들기: 상대는 {net.address(srv)} 로 참가. 기다리는 중...", flush=True)
        set_session(**net_session(net.host(args.name, srv=srv), host=True))
    elif args.join:
        set_session(**net_session(net.join(args.join, args.name), host=False))

    from sim import pool3d_menu

    pool3d_menu.install(ROOT, types.SimpleNamespace(
        ai=lambda name, noise: play(**ai_session(name, noise)),
        manual=lambda name: play(**manual_session(name)),
        net=lambda peer, host: play(**net_session(peer, host)),
    ))
    install_players()
    install_group_hud(tr=pool3d_ko.tr if not args.english else (lambda s: s))
    install_rematch()
    sys.argv = [sys.argv[0], *rest]
    run()


if __name__ == "__main__":
    main()
