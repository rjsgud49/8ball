"""오픈소스 pooltool(Apache 2.0) 3D 8볼 + AI 상대(sim/pool3d_ai.py) + 1:1 네트워크 대전(sim/pool3d_net.py) + 한글(sim/pool3d_ko.py).
  .venv\\Scripts\\python sim/pool3d.py                  # 시작 창: 닉네임 / AI 대전 · 방 만들기 · 참가
  .venv\\Scripts\\python sim/pool3d.py --ai             # 바로 AI 대전   (--noise 1.0 = AI 조준 오차°, 클수록 약함)
  .venv\\Scripts\\python sim/pool3d.py --host           # 방 만들기 (상대가 내 IP 로 참가)
  .venv\\Scripts\\python sim/pool3d.py --join 1.2.3.4   # 참가
  .venv\\Scripts\\python sim/pool3d.py --watch          # AI vs AI 구경 (보는 동안에도 학습)
  .venv\\Scripts\\python sim/pool3d.py --no-ai          # pooltool 원래대로 (2인 수동)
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
    # numba 는 컴파일 캐시를 소스 옆에 쓰는데 exe 엔 소스가 없음 → 사용자 폴더로
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.home() / ".cache" / "pool3d_numba"))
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


def force_eight_ball() -> None:
    """AI/네트워크 대전은 8볼 + 포켓 테이블 고정 (캐롬대에서 8볼이면 넣을 곳이 없음)."""
    if settings.gameplay.game_type is not GameType.EIGHTBALL or settings.gameplay.table_name != TABLE_8BALL:
        with settings.write() as s:
            s.gameplay.game_type = GameType.EIGHTBALL
            s.gameplay.table_name = TABLE_8BALL


def install_rematch(peer: "net.Peer | None" = None) -> None:
    """게임 끝 화면에서 R = 같은 설정으로 다시 하기. 네트워크 대전이면 한쪽이 누르면 둘 다 시작."""
    from pooltool.ani.modes.game_over import GameOverMode

    enter, exit_ = GameOverMode.enter, GameOverMode.exit

    def rematch(local: bool = True):
        Global.base.ignore("r")
        Global.task_mgr.remove("rematch_poll")
        if peer is not None and local:
            peer.send({"t": "rematch"})
        Global.base.messenger.send("close-scene")  # 장면/멀티시스템 정리
        Global.game = None                          # → _enter_game 이 새 규칙/랙으로 _create_system
        Global.base.messenger.send("enter-game")

    def poll(task):
        if peer.poll("rematch") is not None:
            rematch(local=False)
            return task.done
        return task.cont

    def new_enter(self):
        enter(self)
        self.rematch_hint = autils.CustomOnscreenText(text="R = play again   Esc = menu", style=1, fg=(1, 1, 1, 1),
                                                      pos=(0, -0.35), scale=0.05)
        Global.base.accept("r", rematch)
        Global.task_mgr.add(esc_task, "game_over_esc", extraArgs=[self], appendTask=True)
        if peer is not None:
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


def install_players(make_players, ai: PoolAI | None = None, peer: "net.Peer | None" = None,
                    count_games: bool = False) -> None:
    """make_players() → [Player, Player]. ai= 가 있는 플레이어(PoolAI 또는 net.RemotePlayer) 차례면 자동으로 침."""
    pending = {"thread": None, "decision": None, "overlay": None, "cat": None, "ai_shot": False, "games": 0,
               "dead": False}

    create = Game._create_system

    def _create_system(self):
        force_eight_ball()
        if peer is not None:  # 양쪽이 같은 랙: 방장 시드 + 판 번호
            random.seed(peer.seed + pending["games"])
            np.random.seed((peer.seed + pending["games"]) % (1 << 32))
            peer.drain("rematch")
        pending["games"] += 1
        create(self)
        Global.game.players = make_players()

    Game._create_system = _create_system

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

            def think():
                try:
                    pending["decision"] = player.ai.decide(system, game)
                except ConnectionError:
                    pending["decision"] = None
                except Exception:  # AI 판단 실패해도 게임은 계속: 가장 가까운 공을 그냥 맞힘
                    traceback.print_exc()
                    pending["decision"] = player.ai.fallback(system, game) if hasattr(player.ai, "fallback") else None

            title = "AI thinking..." if isinstance(player.ai, PoolAI) else "Waiting for opponent..."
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
        pending["overlay"].hide()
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

    if peer is not None:  # 내가 친 샷 → 상대에게 (GUI 의 strike() 는 사람이 칠 때 + 위 자동 샷만 부름)
        strike = System.strike

        def send_strike(self, **kwargs):
            strike(self, **kwargs)
            game = Global.game
            if game is not None and not game.active_player.is_ai:
                peer.send(net.shot_msg(self, game))

        System.strike = send_strike

    advance = Ruleset.process_and_advance

    def process_and_advance(self, shot):
        shooter = self.active_player
        advance(self, shot)  # GUI 에서만 불림 (AI 의 가상 샷은 process_shot 만 씀) → 실제 결과만 학습
        info = self.shot_info
        if ai is not None and shooter.ai is ai and pending["ai_shot"]:
            ai.record(pending["cat"], info.legal and not info.turn_over)
            pending["ai_shot"] = False
        if count_games and ai is not None and info.game_over and info.winner is not None:
            ai.record_game(info.winner.ai is ai)

    Ruleset.process_and_advance = process_and_advance


def start_dialog() -> dict | None:
    """시작 창: 계정(Firebase) / 모드 / IP / 난이도. 방 만들기는 상대가 들어올 때까지 이 창에서 기다림. 취소 = None.
    AI 대전은 로그인 없이, 방 만들기·참가는 이메일 인증된 계정만 (firebase_api_key.txt 가 없으면 계정 없이 닉네임만)."""
    import tkinter as tk
    from tkinter import messagebox, ttk

    from sim.pool3d_auth import Auth, AuthError, api_key

    key = api_key(ROOT)
    auth = Auth(key) if key else None
    acct = {"a": auth.load() if auth else None}
    out: dict = {}
    root = tk.Tk()
    root.title("8볼 3D")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=16)
    frm.grid()
    name = tk.StringVar(value="플레이어")
    mode = tk.StringVar(value="ai")
    ip = tk.StringVar(value="")
    level = tk.StringVar(value="보통")
    status = tk.StringVar(value="")
    who = tk.StringVar()
    stop = threading.Event()

    # --- 계정 ---
    acc = ttk.LabelFrame(frm, text="계정", padding=8)
    acc.grid(row=0, column=0, columnspan=2, sticky="we")
    ttk.Label(acc, textvariable=who).grid(row=0, column=0, columnspan=4, sticky="w")
    b_login = ttk.Button(acc, text="로그인")
    b_signup = ttk.Button(acc, text="가입")
    b_check = ttk.Button(acc, text="인증 확인")
    b_resend = ttk.Button(acc, text="인증 메일 다시")
    b_logout = ttk.Button(acc, text="로그아웃")

    def refresh_ui():
        for b in (b_login, b_signup, b_check, b_resend, b_logout):
            b.grid_remove()
        a = acct["a"]
        if auth is None:
            who.set("계정 기능 꺼짐 (firebase_api_key.txt 없음): 닉네임만 사용")
            name_entry.state(["!disabled"])
            return
        if a is None:
            who.set("로그인하지 않음 (AI 대전만 가능)")
            b_login.grid(row=1, column=0, pady=(6, 0))
            b_signup.grid(row=1, column=1, pady=(6, 0))
            name_entry.state(["!disabled"])
            return
        name.set(a.nickname)
        name_entry.state(["disabled"])  # 로그인하면 닉네임 = 계정 닉네임
        if a.verified:
            who.set(f"✔ {a.nickname}  ({a.email})")
        else:
            who.set(f"{a.email}: 메일의 인증 링크를 누른 뒤 '인증 확인'")
            b_check.grid(row=1, column=0, pady=(6, 0))
            b_resend.grid(row=1, column=1, pady=(6, 0))
        b_logout.grid(row=1, column=2, pady=(6, 0))

    def ask(title, fields):
        """간단한 입력 창: fields = [(라벨, 숨김여부)] → 값 리스트 또는 None."""
        win = tk.Toplevel(root)
        win.title(title)
        win.transient(root)
        win.grab_set()
        vars_ = []
        for i, (label, hide) in enumerate(fields):
            ttk.Label(win, text=label).grid(row=i, column=0, sticky="w", padx=8, pady=4)
            v = tk.StringVar()
            ttk.Entry(win, textvariable=v, width=28, show="*" if hide else "").grid(row=i, column=1, padx=8, pady=4)
            vars_.append(v)
        res = {}
        ttk.Button(win, text="확인", command=lambda: (res.setdefault("ok", True), win.destroy())).grid(
            row=len(fields), column=0, columnspan=2, pady=8)
        root.wait_window(win)
        return [v.get().strip() for v in vars_] if res else None

    def run(fn, done_msg=None):
        try:
            r = fn()
            if hasattr(r, "email"):
                acct["a"] = r
            if done_msg:
                messagebox.showinfo("계정", done_msg)
        except AuthError as e:
            messagebox.showerror("계정", str(e))
        refresh_ui()

    def do_login():
        v = ask("로그인", [("이메일", False), ("비밀번호", True)])
        if v:
            run(lambda: auth.sign_in(v[0], v[1]))
            if acct["a"] is None and messagebox.askyesno("계정", "비밀번호를 잊으셨으면 재설정 메일을 보낼까요?"):
                run(lambda: auth.reset_password(v[0]), "비밀번호 재설정 메일을 보냈습니다.")

    def do_signup():
        v = ask("가입", [("이메일", False), ("비밀번호 (6자 이상)", True), ("닉네임", False)])
        if v:
            run(lambda: auth.sign_up(v[0], v[1], v[2] or v[0].split("@")[0]),
                f"{v[0]} 로 인증 메일을 보냈습니다. 메일의 링크를 누른 뒤 '인증 확인'을 누르세요.")

    def do_check():
        run(lambda: auth.refresh(acct["a"].refresh_token))
        if acct["a"] is not None and not acct["a"].verified:
            messagebox.showinfo("계정", "아직 인증되지 않았습니다. 메일함(스팸함 포함)의 링크를 눌러 주세요.")

    def do_logout():
        auth.sign_out()
        acct["a"] = None
        refresh_ui()

    b_login.configure(command=do_login)
    b_signup.configure(command=do_signup)
    b_check.configure(command=do_check)
    b_resend.configure(command=lambda: run(lambda: auth.send_verification(acct["a"].id_token), "인증 메일을 다시 보냈습니다."))
    b_logout.configure(command=do_logout)

    # --- 모드 ---
    ttk.Label(frm, text="닉네임").grid(row=1, column=0, sticky="w", pady=(10, 0))
    name_entry = ttk.Entry(frm, textvariable=name, width=24)
    name_entry.grid(row=1, column=1, sticky="we", pady=(10, 0))
    ttk.Radiobutton(frm, text="AI 대전", variable=mode, value="ai").grid(row=2, column=0, sticky="w", pady=(10, 0))
    ttk.Combobox(frm, textvariable=level, values=["쉬움", "보통", "어려움"], width=8, state="readonly").grid(
        row=2, column=1, sticky="w", pady=(10, 0))
    ttk.Radiobutton(frm, text="방 만들기", variable=mode, value="host").grid(row=3, column=0, sticky="w")
    ttk.Label(frm, text=f"내 IP: {net.local_ip()}  (포트 {net.PORT})").grid(row=3, column=1, sticky="w")
    ttk.Radiobutton(frm, text="참가 (IP)", variable=mode, value="join").grid(row=4, column=0, sticky="w")
    ttk.Entry(frm, textvariable=ip, width=24).grid(row=4, column=1, sticky="we")
    ttk.Label(frm, textvariable=status, foreground="#a33").grid(row=6, column=0, columnspan=2, pady=(8, 0))
    refresh_ui()

    def net_auth():
        """(token, verify) — 계정 기능이 켜져 있으면 인증된 계정만 멀티 가능."""
        if auth is None:
            return None, None
        a = acct["a"]
        if a is None or not a.verified:
            raise PermissionError("방 만들기/참가는 이메일 인증된 계정으로 로그인해야 합니다.")
        a = acct["a"] = auth.refresh(a.refresh_token)  # 토큰은 1시간짜리 → 접속 직전에 새로

        def verify(token):
            p = auth.verify_peer(token) if token else None
            return p.nickname if p else None

        return a.id_token, verify

    def finish(**kw):
        out.update(name=name.get().strip() or "플레이어", **kw)
        root.destroy()

    def go():
        n = name.get().strip() or "플레이어"
        m = mode.get()
        if m == "ai":
            finish(mode="ai", noise={"쉬움": 1.5, "보통": 0.5, "어려움": 0.2}[level.get()])
            return
        try:
            token, verify = net_auth()
        except (PermissionError, AuthError) as e:
            messagebox.showwarning("계정", str(e))
            return
        if m == "join":
            try:
                finish(mode="net", peer=net.join(ip.get().strip(), n, token=token, verify=verify), host=False)
            except (OSError, ConnectionError) as e:
                messagebox.showerror("참가 실패", f"{ip.get()} 에 접속 못 함: {e}")
            return
        btn.state(["disabled"])
        status.set(f"상대를 기다리는 중... 상대는 '참가'에 {net.local_ip()} 입력")
        res: dict = {}

        def wait():
            try:
                res["peer"] = net.host(n, stop=stop, token=token, verify=verify)
            except (OSError, ConnectionError) as e:
                res["err"] = e

        th = threading.Thread(target=wait, daemon=True)
        th.start()

        def check():
            if th.is_alive():
                root.after(200, check)
            elif "peer" in res:
                finish(mode="net", peer=res["peer"], host=True)
            else:
                btn.state(["!disabled"])
                status.set(f"방 만들기 실패: {res.get('err')}")

        check()

    btn = ttk.Button(frm, text="시작", command=go)
    btn.grid(row=5, column=0, columnspan=2, pady=(12, 0), sticky="we")
    root.protocol("WM_DELETE_WINDOW", lambda: (stop.set(), root.destroy()))
    root.mainloop()
    stop.set()
    return out or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ai", action="store_true", help="시작 창 없이 AI 대전")
    ap.add_argument("--noise", type=float, default=0.5, help="AI 조준 오차 (도)")
    ap.add_argument("--host", action="store_true", help="방 만들기")
    ap.add_argument("--join", metavar="IP", help="참가")
    ap.add_argument("--name", default="나")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--watch", action="store_true", help="AI vs AI")
    ap.add_argument("--english", action="store_true", help="한글 패치 끄기")
    args, rest = ap.parse_known_args()
    if not args.english:
        from sim import pool3d_ko

        pool3d_ko.install()

    if args.no_ai:
        cfg = {"mode": "manual"}
    elif args.watch:
        cfg = {"mode": "watch"}
    elif args.ai:
        cfg = {"mode": "ai", "noise": args.noise, "name": args.name}
    elif args.host:
        print(f"방 만들기: 상대는 {net.local_ip()} 로 참가 (포트 {net.PORT}). 기다리는 중...", flush=True)
        cfg = {"mode": "net", "peer": net.host(args.name), "host": True, "name": args.name}
    elif args.join:
        cfg = {"mode": "net", "peer": net.join(args.join, args.name), "host": False, "name": args.name}
    else:
        cfg = start_dialog()
        if cfg is None:
            return

    mode = cfg["mode"]
    if mode == "ai":
        ai = PoolAI(noise_deg=cfg["noise"], path=ROOT / "out" / "pool3d_ai.json")
        g = ai.data["games"]
        print(f"AI 학습 기록: 샷 종류 {len(ai.data['shots'])}개, 전적 {g['won']}승 {g['lost']}패", flush=True)
        install_players(lambda: [Player(cfg["name"]), Player("AI", ai=ai)], ai=ai, count_games=True)
        install_rematch()
    elif mode == "watch":
        ai = PoolAI(noise_deg=args.noise, path=ROOT / "out" / "pool3d_ai.json")
        install_players(lambda: [Player("AI 1", ai=ai), Player("AI 2", ai=ai)], ai=ai)
        install_rematch()
    elif mode == "net":
        peer = cfg["peer"]
        remote = net.RemotePlayer(peer)
        host_name, guest_name = (peer.name, peer.peer_name) if cfg["host"] else (peer.peer_name, peer.name)
        if guest_name == host_name:  # pooltool 은 점수를 이름으로 구분 → 같으면 꼬임
            guest_name += " 2"
        if cfg["host"]:  # 방장이 Player 1 (브레이크). 양쪽 모두 같은 순서
            make = lambda: [Player(host_name), Player(guest_name, ai=remote)]  # noqa: E731
        else:
            make = lambda: [Player(host_name, ai=remote), Player(guest_name)]  # noqa: E731
        install_players(make, peer=peer)
        install_rematch(peer)
    else:
        install_rematch()
    sys.argv = [sys.argv[0], *rest]
    run()


if __name__ == "__main__":
    main()
