"""게임 창 안의 메뉴: 대전 선택(AI / 같은 PC 2인 / 방 만들기 / 참가) + 계정(로그인·가입·닉네임·인증·로그아웃).
pooltool 의 메뉴 시스템(MenuRegistry)에 우리 메뉴를 등록하고 main_menu 를 바꿔 끼운다.

install(root, start) 의 start 는 게임을 시작하는 콜백 묶음:
  start.ai(name, noise)  start.manual(name)  start.net(peer, host: bool)
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from direct.stdpy import threading
from pooltool.ani.menu import MenuRegistry
from pooltool.ani.menu._datatypes import (
    BaseMenu,
    MenuBackButton,
    MenuButton,
    MenuInput,
    MenuText,
    MenuTitle,
)
from pooltool.ani.menu._registry import MenuNavigator

from sim import pool3d_net as net
from sim.pool3d_auth import STATE, Auth, AuthError, api_key

LEVELS = {"쉬움": 1.5, "보통": 0.5, "어려움": 0.2}

# 룰 설정 (AI 대전·같은 PC 2인에 적용. 친구와 대전은 양쪽 물리가 같아야 해서 항상 기본 규칙)
RULES_PATH = STATE.parent / "rules.json"
RULE_CHOICES = {  # 키: (이름, [(값, 보이는 글자)...]) — 첫 값이 기본
    "call_shot": ("콜샷", [(True, "켬 (넣을 공·포켓 지정)"), (False, "끔 (자기 공 아무거나)")]),
    "bih": ("반칙 시 공 프리", [("anywhere", "아무 데나"), ("behind_line", "헤드라인 뒤에서만")]),
    "three_foul": ("3연속 반칙 패배", [(True, "켬"), (False, "끔")]),
    "cloth": ("당구대 천", [("normal", "보통"), ("fast", "빠름 (공이 오래 굴러감)"), ("slow", "느림")]),
    "cushion": ("쿠션 탄성", [("normal", "보통"), ("bouncy", "강함"), ("dead", "약함")]),
}


def load_rules() -> dict:
    rules = {k: v[1][0][0] for k, v in RULE_CHOICES.items()}
    try:
        saved = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        rules.update({k: v for k, v in saved.items() if k in RULE_CHOICES and v in [c for c, _ in RULE_CHOICES[k][1]]})
    except (OSError, ValueError):
        pass
    return rules


def save_rules(rules: dict) -> None:
    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULES_PATH.write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
GUEST = STATE.parent / "guest_name.txt"

S = SimpleNamespace(auth=None, acct=None, msg="", start=None, host=None, busy=False)


def _say(msg: str, menu: str) -> None:
    S.msg = msg
    MenuRegistry.show_menu(menu)  # 다시 그려서 메시지/상태 반영


def _bg(menu: str, fn, done) -> None:
    """네트워크 일(로그인, 접속...)은 스레드에서 → 화면이 안 멈춤. 끝나면 done(결과, 예외) 를 게임 쪽에서 부름.
    도는 동안 '처리 중...' 을 보여 주고, 버튼을 또 눌러도 무시."""
    from pooltool.ani import tasks

    if S.busy:
        return
    S.busy = True
    box = {}

    def work():
        try:
            box["ok"] = fn()
        except Exception as e:  # noqa: BLE001  (어떤 실패든 메뉴에 글로 보여 줌)
            box["err"] = e

    th = threading.Thread(target=work, daemon=True)
    th.start()
    _say("처리 중...", menu)

    def poll(task):
        if th.is_alive():
            return task.cont
        S.busy = False
        done(box.get("ok"), box.get("err"))
        return task.done

    tasks.add(poll, "pool3d_bg")


def guest_name() -> str:
    try:
        return GUEST.read_text(encoding="utf-8").strip() or "플레이어"
    except OSError:
        return "플레이어"


def my_name() -> str:
    return S.acct.nickname if S.acct else guest_name()


def account_line() -> str:
    if S.auth is None:
        return f"닉네임: {my_name()} (계정 기능 꺼짐)"
    if S.acct is None:
        return f"로그인 안 함 · 게스트 '{my_name()}' (AI 대전만 가능)"
    if S.acct.verified:
        return f"로그인: {S.acct.nickname} ({S.acct.email})"
    return f"{S.acct.email}: 이메일 인증 전 (계정 메뉴에서 '인증 확인')"


def net_auth():
    """(token, verify) — 계정 기능이 켜져 있으면 인증된 계정만 멀티 가능. 안 되면 PermissionError."""
    if S.auth is None:
        return None, None
    if S.acct is None or not S.acct.verified:
        raise PermissionError("방 만들기/참가는 이메일 인증된 계정으로 로그인해야 합니다. (계정 메뉴)")
    S.acct = S.auth.refresh(S.acct.refresh_token)  # 토큰은 1시간짜리 → 접속 직전에 새로

    def verify(token):
        p = S.auth.verify_peer(token) if token else None
        return p.nickname if p else None

    return S.acct.id_token, verify


def _input(name: str, initial: str = "", hide: bool = False, on_enter=None) -> MenuInput:
    def cmd(text: str) -> str:
        if on_enter is not None:
            on_enter(text.strip())
        return text

    m = MenuInput.create(name=name, initial_value=initial, command=cmd, width=14)
    if hide:
        m.direct_entry["obscured"] = 1
    return m


def _btn(text: str, command) -> MenuButton:
    return MenuButton.create(text=text, command=command, description="")


class _Menu(BaseMenu):
    title_text = ""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: dict[str, MenuInput] = {}
        # 스크롤 없이: 캔버스를 상자 크기(1.1)와 같게 하고 스크롤바 숨김 (메뉴는 9줄 이내로)
        self.area["frameSize"] = (-1, 1, -0.8, 0.3)
        self.area["canvasSize"] = (-1, 1, -0.15, 0.95)
        self.area.verticalScroll.hide()

    def value(self, key: str) -> str:
        return self.inputs[key].direct_entry.get().strip()

    def head(self, back: str | None = "main_menu") -> None:
        if back:
            self.add_back_button(MenuBackButton.create(MenuNavigator.go_to_menu(back)))
        self.add_title(MenuTitle.create(text=self.title_text))
        if S.msg:
            self.add_text(MenuText.create(text=S.msg))
            S.msg = ""

    def inp(self, key: str, *a, **k) -> None:
        self.inputs[key] = _input(*a, **k)
        self.add_input(self.inputs[key])


class MainMenu(_Menu):
    name = "main_menu"
    title_text = "8볼 3D"

    def populate(self) -> None:
        self.head(back=None)
        self.add_text(MenuText.create(text=account_line()))
        self.add_button(_btn("AI 대전", MenuNavigator.go_to_menu("pool3d_ai")))
        self.add_button(_btn("친구와 대전", MenuNavigator.go_to_menu("pool3d_net")))
        self.add_button(_btn("같은 PC 2인", lambda: S.start.manual(my_name())))
        self.add_button(_btn("계정", MenuNavigator.go_to_menu("pool3d_account")))
        self.add_button(_btn("룰 설정", MenuNavigator.go_to_menu("pool3d_rules")))
        self.add_button(_btn("설정", MenuNavigator.go_to_menu("pool3d_settings")))
        self.add_button(_btn("종료", MenuNavigator.quit_application))


class SettingsMenu(_Menu):
    name = "pool3d_settings"
    title_text = "설정"

    def populate(self) -> None:
        import attrs
        from pooltool.ani.menu._factory import create_menu_element
        from pooltool.config import settings

        self.head()
        fields = attrs.fields_dict(type(settings.gameplay))
        for f in ("three_dimensional", "enforce_rules"):  # 3D 물리 / 규칙 적용 (다음 샷·다음 판부터)
            self.add_element(create_menu_element(settings.gameplay, fields[f]))
        self.add_button(_btn("그래픽 · 소리", MenuNavigator.go_to_menu("settings")))


def _gfx_menu():
    """pooltool 의 그래픽·소리 설정. 뒤로 가기가 메인 메뉴로 고정 → 우리 설정 화면으로."""
    from pooltool.ani.menu.menus.settings import SettingsMenu as PtSettings

    class GfxMenu(PtSettings):
        def __init__(self) -> None:
            super().__init__()
            self.back_button = MenuBackButton.create(MenuNavigator.go_to_menu("pool3d_settings"))

    return GfxMenu


class RulesMenu(_Menu):
    """항목을 누를 때마다 다음 값으로 바뀌고 바로 저장 (다음 판부터 적용)."""
    name = "pool3d_rules"
    title_text = "룰 설정"

    def populate(self) -> None:
        self.head()
        self.add_text(MenuText.create(text="누르면 바뀝니다. 다음 판부터 적용 (친구와 대전은 항상 기본 규칙)."))
        rules = load_rules()
        for key, (label, choices) in RULE_CHOICES.items():
            values = [v for v, _ in choices]
            i = values.index(rules[key])
            self.add_button(_btn(f"{label}: {choices[i][1]}", lambda k=key, v=values[(i + 1) % len(values)]: self._set(k, v)))
        self.add_button(_btn("기본값으로", self._reset))

    def _set(self, key, value) -> None:
        rules = load_rules()
        rules[key] = value
        save_rules(rules)
        MenuRegistry.show_menu(self.name)

    def _reset(self) -> None:
        save_rules({})
        MenuRegistry.show_menu(self.name)


class AIMenu(_Menu):
    name = "pool3d_ai"
    title_text = "AI 대전"

    def populate(self) -> None:
        self.head()
        self.add_text(MenuText.create(text="난이도를 고르면 바로 시작합니다."))
        for label, noise in LEVELS.items():
            self.add_button(_btn(label, lambda n=noise: S.start.ai(my_name(), n)))


class NetMenu(_Menu):
    name = "pool3d_net"
    title_text = "친구와 대전"

    def populate(self) -> None:
        self.head()
        if S.auth is not None and not (S.acct and S.acct.verified):
            self.add_text(MenuText.create(text="이메일 인증된 계정으로 로그인해야 합니다."))
            self.add_button(_btn("계정 메뉴로", MenuNavigator.go_to_menu("pool3d_account")))
            return
        self.add_text(MenuText.create(text=f"내 IP: {net.local_ip()}"))
        self.add_button(_btn("방 만들기", self.host))
        self.inp("ip", "상대 IP", on_enter=lambda _: self.join())
        self.add_button(_btn("참가", self.join))

    def host(self) -> None:
        def ready(r, err):
            if err is not None:
                return _say(str(err) if isinstance(err, (PermissionError, AuthError)) else f"방 만들기 실패: {err}",
                            self.name)
            (token, verify), srv = r
            S.host = {"stop": threading.Event(), "res": {}, "addr": net.address(srv)}
            h, name = S.host, my_name()

            def wait():
                try:
                    h["res"]["peer"] = net.host(name, stop=h["stop"], token=token, verify=verify, srv=srv)
                except (OSError, ConnectionError) as e:
                    h["res"]["err"] = e

            h["thread"] = threading.Thread(target=wait, daemon=True)
            h["thread"].start()
            MenuRegistry.show_menu("pool3d_host")

        _bg(self.name, lambda: (net_auth(), net.listen()), ready)

    def join(self) -> None:
        ip = self.value("ip")
        if not ip:
            return _say("상대 IP 를 입력하세요.", self.name)

        def done(peer, err):
            if isinstance(err, (PermissionError, AuthError)):
                return _say(str(err), self.name)
            if err is not None:
                return _say(f"{ip} 에 접속 못 함: {err}", self.name)
            S.start.net(peer, host=False)

        def go():
            token, verify = net_auth()
            return net.join(ip, my_name(), token=token, verify=verify)

        _bg(self.name, go, done)


class HostWaitMenu(_Menu):
    name = "pool3d_host"
    title_text = "상대를 기다리는 중..."

    def populate(self) -> None:
        self.head(back=None)
        addr = S.host["addr"] if S.host else net.local_ip()
        self.add_text(MenuText.create(text=f"상대에게 {addr} 를 알려 주세요. (상대: '참가' 칸에 그대로 입력)"))
        self.add_button(_btn("취소", self.cancel))
        from pooltool.ani import tasks

        tasks.add(self.poll, "pool3d_host_poll")

    def hide(self) -> None:  # 취소/Esc/게임 시작 어느 쪽이든 기다리기 종료
        from pooltool.ani import tasks

        tasks.remove("pool3d_host_poll")
        if S.host is not None and S.host["thread"].is_alive():
            S.host["stop"].set()
            S.host = None
        super().hide()

    def poll(self, task):
        h = S.host
        if h is None or h["thread"].is_alive():
            return task.cont
        S.host = None
        if "peer" in h["res"]:
            S.start.net(h["res"]["peer"], host=True)
        else:
            _say(f"방 만들기 실패: {h['res'].get('err')}", "pool3d_net")
        return task.done

    def cancel(self) -> None:
        MenuRegistry.show_menu("pool3d_net")


class AccountMenu(_Menu):
    name = "pool3d_account"
    title_text = "계정"

    def populate(self) -> None:
        self.head()
        if S.auth is None:
            self.inp("nick", "닉네임", guest_name(), on_enter=lambda _: self.save_guest())
            self.add_button(_btn("닉네임 저장", self.save_guest))
            return
        a = S.acct
        if a is None:
            self.inp("email", "이메일")
            self.inp("pw", "비밀번호", hide=True)
            self.inp("nick", "닉네임", guest_name(), on_enter=lambda _: self.save_guest())
            self.add_button(_btn("로그인", self.login))
            self.add_button(_btn("가입", self.signup))
            self.add_button(_btn("비밀번호 찾기", self.reset))
            return
        self.add_text(MenuText.create(text=account_line()))
        if not a.verified:
            self.add_button(_btn("인증 확인 (메일의 버튼을 누른 뒤)", self.check))
            self.add_button(_btn("인증 메일 다시 보내기", self.resend))
        self.inp("nick", "닉네임", a.nickname, on_enter=lambda _: self.rename())
        self.add_button(_btn("닉네임 변경", self.rename))
        self.add_button(_btn("로그아웃", self.logout))

    def hide(self) -> None:  # 로그인 안 했으면 닉네임 칸 = 게스트 이름 → 나갈 때 자동 저장
        if S.acct is None and "nick" in self.inputs:
            nick = self.value("nick")
            if 0 < len(nick) <= 20 and nick != guest_name():
                GUEST.parent.mkdir(parents=True, exist_ok=True)
                GUEST.write_text(nick, encoding="utf-8")
        super().hide()

    def _run(self, fn, done="") -> None:
        """done: 성공 메시지 (또는 결과를 반영한 뒤 메시지를 만드는 함수)."""
        def after(r, err):
            if err is not None:
                return _say(str(err) if isinstance(err, AuthError) else f"연결 실패: {err}", self.name)
            if hasattr(r, "email"):
                S.acct = r
            _say(done() if callable(done) else done, self.name)

        _bg(self.name, fn, after)

    def login(self) -> None:
        email, pw = self.value("email"), self.value("pw")
        if not email or not pw:
            return _say("이메일과 비밀번호를 입력하세요.", self.name)
        self._run(lambda: S.auth.sign_in(email, pw), "로그인했습니다.")

    def signup(self) -> None:
        email, pw, nick = self.value("email"), self.value("pw"), self.value("nick")
        if not email or not pw:
            return _say("이메일, 비밀번호(6자 이상), 닉네임을 입력하고 '가입'.", self.name)
        self._run(lambda: S.auth.sign_up(email, pw, nick or email.split("@")[0]),
                  f"{email} 로 인증 메일을 보냈습니다. 메일의 버튼을 누른 뒤 '인증 확인'.")

    def reset(self) -> None:
        email = self.value("email")
        if not email:
            return _say("위에 이메일을 입력한 뒤 누르세요.", self.name)
        self._run(lambda: S.auth.reset_password(email), f"{email} 로 비밀번호 재설정 메일을 보냈습니다.")

    def check(self) -> None:
        self._run(lambda: S.auth.refresh(S.acct.refresh_token),
                  lambda: "인증 완료! 이제 친구와 대전을 할 수 있습니다." if S.acct.verified
                  else "아직 인증되지 않았습니다. 메일의 인증 버튼을 눌러 주세요.")

    def resend(self) -> None:
        self._run(lambda: S.auth.send_verification(S.acct.id_token), "인증 메일을 다시 보냈습니다.")

    def rename(self) -> None:
        nick = self.value("nick")
        if not nick or len(nick) > 20:
            return _say("닉네임은 1~20자.", self.name)
        self._run(lambda: S.auth.set_nickname(S.acct, nick), f"닉네임을 '{nick}'(으)로 바꿨습니다.")

    def save_guest(self) -> None:
        nick = self.value("nick")
        if not nick or len(nick) > 20:
            return _say("닉네임은 1~20자.", self.name)
        GUEST.parent.mkdir(parents=True, exist_ok=True)
        GUEST.write_text(nick, encoding="utf-8")
        _say(f"게스트 닉네임: {nick}", self.name)

    def logout(self) -> None:
        S.auth.sign_out()  # 저장된 로그인 파일만 지움 (네트워크 없음)
        S.acct = None
        _say("로그아웃했습니다.", self.name)


def install(root: Path, start) -> None:
    """메뉴 등록. 저장된 로그인이 있으면 자동 로그인 (네트워크 1회)."""
    key = api_key(root)
    S.auth = Auth(key) if key else None
    S.acct = S.auth.load() if S.auth else None
    S.start = start
    for m in (MainMenu, SettingsMenu, RulesMenu, AIMenu, NetMenu, HostWaitMenu, AccountMenu, _gfx_menu()):
        MenuRegistry.register(m)
    _esc_goes_back()
    _hover_sound()


def _hover_sound() -> None:
    """메뉴 버튼·체크박스·드롭다운에 마우스를 올리면 작은 공 소리 (소리 설정/음량 따름)."""
    from direct.gui import DirectGuiGlobals as DGG
    from panda3d.core import Filename
    from pooltool.ani.constants import sound_dir
    from pooltool.ani.globals import Global

    show = MenuRegistry.show_menu.__func__

    def show_menu(cls, name):
        if DGG.getDefaultRolloverSound() is None:  # 창(ShowBase)이 생긴 뒤 첫 메뉴에서 한 번 로드
            s = Global.base.loader.loadSfx(Filename.from_os_specific(str(sound_dir / "ball.ogg")))
            s.setVolume(0.25)
            DGG.setDefaultRolloverSound(s)
        show(cls, name)

    MenuRegistry.show_menu = classmethod(show_menu)


def _esc_goes_back() -> None:
    """pooltool 메뉴는 어디서든 Esc = 프로그램 종료 → 하위 메뉴에선 메인 메뉴로."""
    from pooltool.ani.action import Action
    from pooltool.ani.modes.menu import MenuMode

    menu_task = MenuMode.menu_task

    def task(self, t):
        cur = MenuRegistry.get_current_menu()
        if self.keymap[Action.exit] and cur is not None and cur.name != "main_menu" and not any(
                isinstance(e, MenuInput) and e.has_focus for e in cur.elements.elements):
            self.keymap[Action.exit] = False
            MenuRegistry.show_menu({"pool3d_host": "pool3d_net", "settings": "pool3d_settings"}.get(cur.name, "main_menu"))
            return t.cont
        return menu_task(self, t)

    MenuMode.menu_task = task
