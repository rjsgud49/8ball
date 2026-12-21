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
from sim import pool3d_options as options
from sim import pool3d_update as update
from sim.pool3d_auth import STATE, Auth, AuthError, api_key

LEVELS = {"쉬움": 1.5, "보통": 0.5, "어려움": 0.2}

# 룰 설정 (RULES_PATH = AI 대전·같은 PC 2인. 친구와 대전은 방장이 방 만들 때 정한 룰 = ROOM_PATH → 참가자에게 보내 양쪽이 같게)
RULES_PATH = STATE.parent / "rules.json"
ROOM_PATH = STATE.parent / "room_rules.json"
RULE_CHOICES = {  # 키: (이름, [(값, 보이는 글자)...]) — 첫 값이 기본
    "call_shot": ("콜샷", [(True, "켬"), (False, "끔")]),
    "bih": ("반칙 시 공 프리", [("anywhere", "아무 데나"), ("behind_line", "헤드라인 뒤")]),
    "three_foul": ("3연속 반칙 패배", [(True, "켬"), (False, "끔")]),
    "cloth": ("당구대 천", [("normal", "보통"), ("fast", "빠름"), ("slow", "느림")]),
    "cushion": ("쿠션 탄성", [("normal", "보통"), ("bouncy", "강함"), ("dead", "약함")]),
    "guide": ("유도선", [(True, "켬"), (False, "끔")]),
}


def check_rules(saved) -> dict:
    """기본 규칙 + saved 중 메뉴에 있는 값만 (파일이 깨졌거나 상대가 이상한 값을 보내도 안전)."""
    rules = {k: v[1][0][0] for k, v in RULE_CHOICES.items()}
    if isinstance(saved, dict):
        rules.update({k: v for k, v in saved.items() if k in RULE_CHOICES and v in [c for c, _ in RULE_CHOICES[k][1]]})
    return rules


def load_rules(path: Path | None = None) -> dict:
    try:
        return check_rules(json.loads((path or RULES_PATH).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return check_rules(None)


def rules_summary(rules: dict) -> str:
    """메인 메뉴에 보일 한 줄: 기본과 다른 것만."""
    changed = [f"{name} {dict(choices)[rules[k]]}" for k, (name, choices) in RULE_CHOICES.items()
               if rules[k] != choices[0][0]]
    more = f" 외 {len(changed) - 2}개" if len(changed) > 2 else ""  # 한 줄에 두 개까지만 들어감
    return " · ".join(changed[:2]) + more or "기본 규칙"


def guide_of(rules) -> bool:
    """방장이 보낸 유도선 룰. 없으면(유도선이 없던 v1.0.4 이하 방장) 끔."""
    return isinstance(rules, dict) and rules.get("guide") is True


def save_rules(rules: dict, path: Path | None = None) -> None:
    path = path or RULES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")


GUEST = STATE.parent / "guest_name.txt"

S = SimpleNamespace(auth=None, acct=None, msg="", start=None, host=None, busy=False, root=None,
                    rooms=None)  # rooms = 방 목록 (None = 아직 안 받음, 예외 = 서버에 못 닿음)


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


def account_button() -> str:
    """메인 메뉴 오른쪽 위 (이메일은 계정 화면에서만)."""
    if S.auth is None:
        return my_name()
    if S.acct is None:
        return f"{my_name()} (게스트) · 로그인"
    return my_name() + ("" if S.acct.verified else " · 이메일 인증 필요")


def check_login() -> None:
    """계정 기능이 켜져 있으면 인증된 계정만 멀티 가능. 상대에겐 닉네임만 보냄 (토큰을 주면 상대가 내 계정을 쓸 수 있음)."""
    if S.auth is not None and (S.acct is None or not S.acct.verified):
        raise PermissionError("이메일 인증된 계정으로 로그인하세요.")


def _input(name: str, initial: str = "", hide: bool = False, on_enter=None) -> MenuInput:
    def cmd(text: str) -> str:
        if on_enter is not None:
            on_enter(text.strip())
        return text

    m = MenuInput.create(name=name, initial_value=initial, command=cmd, width=19)
    if hide:
        m.direct_entry["obscured"] = 1
    return m


WHITE, DIM, GREEN = (1, 1, 1, 1), (0.72, 0.78, 0.75, 1), (0.36, 0.9, 0.48, 1)
ROW, GAP, LEFT, RIGHT = 0.095, 0.012, -0.9, 0.9  # 줄 높이, 줄 사이, 판 안쪽 좌우


def _btn(text: str, command, w: float = RIGHT - LEFT, h: float = ROW, scale: float = 0.048, primary: bool = False,
         center: bool = False, plain: bool = False) -> MenuButton:
    """납작한 버튼 (왼쪽 가운데가 기준점). 마우스를 올리면 초록."""
    from direct.gui import DirectGuiGlobals as DGG
    from direct.gui.DirectGui import DirectButton
    from panda3d.core import TextNode
    from pooltool.ani.fonts import load_font

    base = (0.13, 0.5, 0.25, 1) if primary else (1, 1, 1, 0) if plain else (1, 1, 1, 0.07)
    hover = (0.18, 0.62, 0.32, 1)
    b = DirectButton(text=text, command=command, relief=DGG.FLAT, frameSize=(0, w, -h / 2, h / 2),
                     frameColor=(base, (0.1, 0.4, 0.2, 1), hover, base), text_scale=scale, text_fg=WHITE,
                     text_align=TextNode.ACenter if center else TextNode.ALeft, text_font=load_font("LABTSECW"),
                     text_pos=(w / 2 if center else 0.035, -0.3 * scale))
    return MenuButton(text=text, command=command, description="", button=b)


class _Widgets:
    """메뉴가 닫힐 때 같이 지울 것들."""

    def __init__(self, *widgets) -> None:
        self.widgets = widgets

    def cleanup(self) -> None:
        for w in self.widgets:
            w.destroy()


class _Menu(BaseMenu):
    """어두운 판에 위에서부터 한 줄씩 (self.y = 다음 줄의 위쪽). 스크롤 없음."""
    title_text = ""
    frame = (-1, 1, -0.86, 0.86)
    panel = (0.03, 0.07, 0.055, 0.88)

    def __init__(self) -> None:
        super().__init__()
        self.inputs: dict[str, MenuInput] = {}
        self.area["frameSize"] = self.area["canvasSize"] = self.frame
        self.area["frameColor"] = self.panel
        self.area.verticalScroll.hide()
        self.y = self.frame[3]

    def _create_backdrop(self) -> None:
        _dark_backdrop(self)

    def show(self) -> None:
        super().show()
        if self.y < self.frame[3]:  # 판을 내용 길이에 맞춤 (메인 메뉴는 줄을 안 쌓으므로 그대로)
            self.area["frameSize"] = self.area["canvasSize"] = (*self.frame[:2], self.y - 0.07, self.frame[3])

    def value(self, key: str) -> str:
        return self.inputs[key].direct_entry.get().strip()

    def put(self, widget, x: float, y: float) -> None:
        widget.reparentTo(self.area.getCanvas())
        widget.setPos(x, 0, y)

    def label(self, text: str, x: float, y: float, scale: float, fg=WHITE, right: bool = False, bold: bool = False,
              center: bool = False, wrap: float | None = None):
        from direct.gui.DirectGui import DirectLabel
        from panda3d.core import TextNode
        from pooltool.ani.fonts import load_font

        align = TextNode.ARight if right else TextNode.ACenter if center else TextNode.ALeft
        w = DirectLabel(text=text, relief=None, text_scale=scale, text_fg=fg, text_align=align,
                        text_wordwrap=wrap / scale if wrap else None, **({"text_font": load_font("LABTSECW")} if bold else {}))
        w["state"] = "disabled"  # 글자가 아래 버튼의 클릭을 가로채지 않게
        self.put(w, x, y)
        self.elements.add(_Widgets(w))
        return w

    def head(self, back: str | None = "main_menu") -> None:
        self.label(self.title_text, LEFT, 0.68, 0.085, bold=True)
        if back:
            b = _btn("뒤로 (Esc)", MenuNavigator.go_to_menu(back), w=0.32, h=0.08, scale=0.04, center=True)
            self.put(b.button, RIGHT - 0.32, 0.71)
            self.elements.add(MenuBackButton(command=b.command, button=b.button))
        self.y = 0.58
        if S.msg:
            self.add_text(MenuText.create(text=S.msg), GREEN)
            S.msg = ""

    def add_text(self, menu_text: MenuText, fg=DIM) -> None:
        menu_text.cleanup()  # pooltool 글자 (검은색) 대신 우리 모양으로
        w = self.label(menu_text.text, LEFT, self.y - 0.04, 0.04, fg, wrap=RIGHT - LEFT)
        self.y -= w.component("text0").textNode.getNumRows() * 0.054 + 0.025

    def section(self, text: str) -> None:
        self.y -= 0.012
        self.label(text, LEFT, self.y - 0.036, 0.036, GREEN, bold=True)
        self.y -= 0.052

    def add_button(self, b: MenuButton, value: str | None = None) -> None:
        """value = 오른쪽에 보일 현재 값 (누르면 다음 값으로)."""
        self.put(b.button, LEFT, self.y - ROW / 2)
        self.elements.add(b)
        if value is not None:
            self.label(value + "  ›", RIGHT - 0.035, self.y - ROW / 2 - 0.013, 0.042, GREEN, right=True)
        self.y -= ROW + GAP

    def add_input(self, m: MenuInput) -> None:
        mid = self.y - ROW / 2
        m.title["text_fg"] = WHITE
        m.title.setScale(0.048)
        self.put(m.title, LEFT + 0.035, mid - 0.014)
        self.put(m.direct_entry, 0.05, mid - 0.013)
        self.put(m.message, 0.05, mid - 0.075)
        m.message.hide()
        self.elements.add(m)
        self.y -= ROW + GAP

    def inp(self, key: str, *a, **k) -> None:
        self.inputs[key] = _input(*a, **k)
        self.add_input(self.inputs[key])


def _dark_backdrop(menu) -> None:
    from direct.gui.DirectGui import DirectFrame
    from pooltool.ani.globals import Global
    from pooltool.ani.menu._datatypes import MENU_ASSETS
    from pooltool.utils import panda_path

    menu.area_backdrop = DirectFrame(frameColor=(0, 0, 0, 1), frameSize=(-1, 1, -1, 1), parent=Global.render2d)
    menu.area_backdrop.setImage(panda_path(MENU_ASSETS / "menu_background.jpeg"))
    menu.area_backdrop.setColorScale(0.3, 0.42, 0.36, 1)


class MainMenu(_Menu):
    """게임 시작 카드 3개를 크게, 나머지(계정·룰·설정·종료)는 가장자리에 작게."""
    name = "main_menu"
    frame = (-1.5, 1.5, -0.95, 0.95)
    panel = (0, 0, 0, 0)

    def populate(self) -> None:
        L, W, gap = -1.2, 0.76, 0.06  # 왼쪽 끝, 카드 너비, 카드 사이
        self.label("8볼 3D", L, 0.6, 0.17, bold=True)
        acct = _btn(account_button() + "  ›", MenuNavigator.go_to_menu("pool3d_account"), w=0, h=0.1, scale=0.044)
        node = acct.button.component("text0").textNode  # 닉네임 길이에 맞춘 너비
        w = node.calcWidth(node.getWtext()) * 0.044 + 0.07
        acct.button["frameSize"] = (0, w, -0.05, 0.05)
        self.small(acct, -L - w, 0.655)
        self.label(f"v{update.VERSION}", -L, -0.74, 0.036, DIM, right=True)
        if update.U.new:
            self.small(_btn(f"새 버전 {update.U.new['tag']} · 업데이트  ›", MenuNavigator.go_to_menu("pool3d_update"), w=0.86,
                            h=0.1, scale=0.044, primary=True), -L - 0.86, 0.49)
        else:
            self.watch_update()
        if S.msg:
            self.label(S.msg, L, 0.46, 0.042, GREEN, wrap=1.45)
            S.msg = ""
        for i, (title, balls, go) in enumerate((
                ("AI 대전", (8,), MenuNavigator.go_to_menu("pool3d_ai")),
                ("친구와 대전", (1, 9), MenuNavigator.go_to_menu("pool3d_net")),
                ("같은 PC 2인", (2, 10), lambda: S.start.manual(my_name())))):
            self.card(L + i * (W + gap), W, title, balls, go)
        self.small(_btn(f"룰: {rules_summary(load_rules())}  ›", MenuNavigator.go_to_menu("pool3d_rules"), w=1.58,
                        h=0.1, scale=0.042), L, -0.6)
        self.small(_btn("설정", MenuNavigator.go_to_menu("pool3d_settings"), w=0.35, h=0.1, scale=0.044, center=True),
                   -L - 0.76, -0.6)
        self.small(_btn("종료", MenuNavigator.quit_application, w=0.35, h=0.1, scale=0.044, center=True), -L - 0.35, -0.6)

    def watch_update(self) -> None:
        """새 버전 확인이 끝나면 (화면이 떠 있는 동안) 버튼이 나타나게 다시 그림."""
        from pooltool.ani import tasks

        def poll(task):
            cur = MenuRegistry.get_current_menu()
            if cur is None or cur.name != self.name:
                return task.done
            if update.U.new:
                _say(S.msg, self.name)
                return task.done
            return task.cont

        tasks.remove("pool3d_update_poll")
        tasks.add(poll, "pool3d_update_poll")

    def small(self, b: MenuButton, x: float, y: float) -> None:
        self.put(b.button, x, y)
        self.elements.add(b)

    def card(self, x: float, w: float, title: str, balls: tuple, go) -> None:
        from direct.gui.OnscreenImage import OnscreenImage
        from panda3d.core import TransparencyAttrib

        b = _btn(title, go, w=w, h=0.8, scale=0.085, center=True)
        b.button["text_pos"] = (w / 2, -0.16)
        self.small(b, x, -0.04)
        for k, n in enumerate(balls):
            img = OnscreenImage(image=S.start.ball_icon(n), scale=0.1, parent=self.area.getCanvas(),
                                pos=(x + w / 2 + (k - (len(balls) - 1) / 2) * 0.22, 0, 0.14))
            img.setTransparency(TransparencyAttrib.MAlpha)
            self.elements.add(_Widgets(img))
            self.label(str(n), img.getX(), 0.14 - 0.02, 0.058, (0, 0, 0, 1), center=True, bold=True)


class _OptionsMenu(_Menu):
    """감도 · 소리 · 디스플레이 줄. 메인 메뉴 '설정' 과 게임 중 Esc 설정창이 같이 씀."""

    def add_slider(self, label: str, value: float, lo: float, hi: float, on_change) -> None:
        from direct.gui.DirectGui import DirectFrame, DirectSlider

        mid = self.y - ROW / 2
        bg = DirectFrame(frameColor=(1, 1, 1, 0.07), frameSize=(0, RIGHT - LEFT, -ROW / 2, ROW / 2))
        self.put(bg, LEFT, mid)
        self.label(label, LEFT + 0.035, mid - 0.0145, 0.048, bold=True)
        num = self.label(f"{value:.0%}", RIGHT - 0.035, mid - 0.013, 0.042, GREEN, right=True)

        def moved():
            v = round(slider["value"], 2)
            num["text"] = f"{v:.0%}"
            on_change(v)

        slider = DirectSlider(range=(lo, hi), value=value, pageSize=(hi - lo) / 20,
                              frameSize=(-0.36, 0.36, -0.03, 0.03), frameColor=(1, 1, 1, 0.3),
                              thumb_frameSize=(-0.018, 0.018, -0.032, 0.032), thumb_frameColor=GREEN,
                              thumb_relief="flat")
        self.put(slider, 0.3, mid)
        slider["command"] = moved  # 만든 뒤에 연결 (만들 때 불리지 않게)
        self.elements.add(_Widgets(slider, bg))
        self.y -= ROW + GAP

    def add_options(self) -> None:
        from pooltool.config import settings

        self.volume = None  # 바꿨을 때만 저장

        def sens(key):
            def change(v):
                options.O[key] = v
                options.apply_sensitivity()
            return change

        def vol(v):
            self.volume = v
            options.apply_volume(v)

        self.section("조작")
        self.add_slider("조준 감도", options.O["aim"], *options.SENS, sens("aim"))
        self.add_slider("스트로크 감도", options.O["stroke"], *options.SENS, sens("stroke"))
        self.section("소리")
        self.add_slider("소리 크기", options.volume(), 0, 1, vol)
        self.section("화면")
        modes, fps = list(options.DISPLAYS), settings.graphics.fps
        mode = options.O["display"]
        self.add_button(_btn("화면", lambda: self._redraw(
            options.set_display, modes[(modes.index(mode) + 1) % len(modes)])), options.DISPLAYS[mode])
        nxt = options.FPS[(options.FPS.index(fps) + 1) % len(options.FPS)] if fps in options.FPS else options.FPS[0]
        self.add_button(_btn("최대 프레임", lambda: self._redraw(options.set_fps, nxt)), str(fps))

    def _redraw(self, fn, value) -> None:
        fn(value)
        MenuRegistry.show_menu(self.name)

    def hide(self) -> None:  # 슬라이더를 끄는 동안 매번 쓰지 않고 닫힐 때 한 번 저장
        options.save()
        if self.volume is not None:
            options.save_volume(self.volume)
            self.volume = None
        super().hide()


class SettingsMenu(_OptionsMenu):
    name = "pool3d_settings"
    title_text = "설정"

    def populate(self) -> None:
        from pooltool.config import settings

        self.head()
        self.add_options()
        self.section("게임")
        for key, label in (("three_dimensional", "3D 물리 (느림)"), ("enforce_rules", "규칙 적용")):
            on = getattr(settings.gameplay, key)
            self.add_button(_btn(label, lambda k=key, v=not on: self._redraw(lambda x: self._game(k, x), v)),
                            "켬" if on else "끔")
        self.y -= 0.01
        b = _btn("고급 그래픽  ›", MenuNavigator.go_to_menu("settings"), w=0.4, h=0.07, scale=0.036, plain=True)
        self.put(b.button, LEFT, self.y - 0.035)
        self.elements.add(b)
        self.y -= 0.07

    @staticmethod
    def _game(key: str, value: bool) -> None:  # 다음 샷·다음 판부터
        from pooltool.config import settings

        with settings.write() as s:
            setattr(s.gameplay, key, value)


class PauseMenu(_OptionsMenu):
    """게임 중 Esc. 뒤에 멈춘 게임 화면이 어둡게 보임."""
    name = "pool3d_pause"
    title_text = "설정"

    def _create_backdrop(self) -> None:
        from direct.gui.DirectGui import DirectFrame
        from pooltool.ani.globals import Global

        self.area_backdrop = DirectFrame(frameColor=(0, 0, 0, 0.6), frameSize=(-1, 1, -1, 1), parent=Global.render2d)

    def populate(self) -> None:
        self.head(back=None)
        self.add_button(_btn("계속하기 (Esc)", S.start.resume, primary=True))
        self.add_options()
        self.y -= 0.03
        self.add_button(_btn("메인 메뉴로 나가기", S.start.leave))


def _gfx_menu():
    """pooltool 의 그래픽·소리 설정. 뒤로 가기가 메인 메뉴로 고정 → 우리 설정 화면으로."""
    from pooltool.ani.menu.menus.settings import SettingsMenu as PtSettings

    class GfxMenu(PtSettings):
        def _create_backdrop(self) -> None:
            _dark_backdrop(self)

        def __init__(self) -> None:
            super().__init__()
            self.back_button.cleanup()  # 안 지우면 원래 버튼이 화면 가운데 계속 남음
            self.back_button = MenuBackButton.create(MenuNavigator.go_to_menu("pool3d_settings"))
            self.area["frameColor"] = (0.8, 0.84, 0.82, 0.92)  # pooltool 글자가 검은색이라 밝은 판
            self.area["frameSize"] = (-1, 1, -0.86, 0.86)

        def populate(self) -> None:
            super().populate()
            self.back_button.button.setZ(0.78)

    return GfxMenu


class RulesMenu(_Menu):
    """항목을 누를 때마다 다음 값으로 바뀌고 바로 저장 (다음 판부터 적용)."""
    name = "pool3d_rules"
    title_text = "룰 설정"

    @staticmethod
    def path() -> Path:
        return RULES_PATH

    def populate(self) -> None:
        self.head()
        self.add_text(MenuText.create(text="다음 판부터 적용 · 친구와 대전은 방 만들 때 정함"))
        self.add_rules()

    def add_rules(self) -> None:
        rules = load_rules(self.path())
        for key, (label, choices) in RULE_CHOICES.items():
            values = [v for v, _ in choices]
            i = values.index(rules[key])
            self.add_button(_btn(label, lambda k=key, v=values[(i + 1) % len(values)]: self._set(k, v)), choices[i][1])
        self.add_button(_btn("기본값으로", self._reset))

    def _set(self, key, value) -> None:
        rules = load_rules(self.path())
        rules[key] = value
        save_rules(rules, self.path())
        MenuRegistry.show_menu(self.name)

    def _reset(self) -> None:
        save_rules({}, self.path())
        MenuRegistry.show_menu(self.name)


class UpdateMenu(_Menu):
    """받는 동안 뒤로 나가 게임해도 됨. 다 받은 뒤 이 화면에 있을 때만 게임을 끄고 바꿈."""
    name = "pool3d_update"
    title_text = "업데이트"

    def populate(self) -> None:
        from pooltool.ani import tasks

        u = update.U
        self.head()
        self.add_text(MenuText.create(text=f"v{update.VERSION} → {u.new['tag']} · {u.new['size'] / 1e6:.0f}MB"))
        if u.state in ("", "fail"):
            if u.state == "fail":
                self.add_text(MenuText.create(text=f"실패: {u.err}. 다시 하거나 {update.PAGE} 에서 직접 받으세요."))
            self.add_button(_btn("업데이트", self.go, primary=True))
            return
        self.add_text(MenuText.create(text="다 받으면 게임이 꺼졌다가 새 버전으로 다시 켜집니다."))
        bar = self.label("", LEFT, self.y - 0.06, 0.06, GREEN, bold=True)
        self.y -= 0.1

        def poll(task):
            if u.state == "fail":
                MenuRegistry.show_menu(self.name)
                return task.done
            if u.state == "ready":
                try:
                    update.launch(S.root)
                except OSError as e:
                    u.state, u.err = "fail", str(e)
                    return task.cont
                MenuNavigator.quit_application()
            text = f"받는 중 {u.pct}%" if u.pct < 99 else "확인하고 푸는 중..."
            if bar["text"] != text:
                bar["text"] = text
            return task.cont

        tasks.add(poll, "pool3d_update_bar")

    def go(self) -> None:
        update.start(S.root)
        MenuRegistry.show_menu(self.name)

    def hide(self) -> None:
        from pooltool.ani import tasks

        tasks.remove("pool3d_update_bar")
        super().hide()


class AIMenu(_Menu):
    name = "pool3d_ai"
    title_text = "AI 대전"

    def populate(self) -> None:
        self.head()
        for label, noise in LEVELS.items():
            self.add_button(_btn(label, lambda n=noise: S.start.ai(my_name(), n)))


class NetMenu(_Menu):
    name = "pool3d_net"
    title_text = "친구와 대전"
    SHOWN, EVERY = 8, 3.0  # 화면에 들어가는 방 수, 목록 새로고침 간격 (초)

    def populate(self) -> None:
        msg = S.msg
        self.head()
        if S.auth is not None and not (S.acct and S.acct.verified):
            self.add_text(MenuText.create(text="이메일 인증된 계정으로 로그인하세요."))
            self.add_button(_btn("계정 메뉴로", MenuNavigator.go_to_menu("pool3d_account")))
            return
        self.add_button(_btn("방 만들기", MenuNavigator.go_to_menu("pool3d_room"), primary=True))
        if net.RELAY[0] is not None:
            self.section("방 목록")
            if isinstance(S.rooms, list):
                for code, name in S.rooms[:self.SHOWN]:
                    self.add_button(_btn(f"{name}의 방", lambda c=code: self.join(c)), "참가")
            if not isinstance(S.rooms, Exception):
                if not S.rooms:
                    self.add_text(MenuText.create(text="불러오는 중..." if S.rooms is None else "아직 열린 방이 없습니다."))
                return self.watch(msg)
            self.add_text(MenuText.create(text="서버에 연결할 수 없습니다. 같은 공유기에서는 IP 로 참가할 수 있습니다."))
            S.rooms = None  # 다음에 이 화면을 열면 다시 시도
        self.inp("ip", "상대 IP", on_enter=lambda _: self.join(self.value("ip")))
        self.add_button(_btn("참가", lambda: self.join(self.value("ip"))))

    def watch(self, msg: str) -> None:
        """이 화면이 떠 있는 동안 EVERY 초마다 목록을 새로 받아, 달라졌을 때만 다시 그림 (보이던 안내 msg 는 유지)."""
        from pooltool.ani import tasks

        box = {"next": 0.0, "thread": None}

        def fetch():
            try:
                box["got"] = net.relay_rooms(net.RELAY[0])
            except (OSError, ValueError) as e:
                box["got"] = e

        def poll(task):
            if S.busy:
                return task.cont
            if box["thread"] is None:
                if task.time >= box["next"]:
                    box["thread"] = threading.Thread(target=fetch, daemon=True)
                    box["thread"].start()
            elif not box["thread"].is_alive():
                box.update(thread=None, next=task.time + self.EVERY)
                if box["got"] != S.rooms:
                    S.rooms = box["got"]
                    _say(msg, self.name)
                    return task.done
            return task.cont

        tasks.remove("pool3d_rooms")
        tasks.add(poll, "pool3d_rooms")

    def hide(self) -> None:
        from pooltool.ani import tasks

        tasks.remove("pool3d_rooms")
        super().hide()

    def join(self, ip: str) -> None:
        """ip = 상대 IP, 또는 목록에서 고른 방의 코드."""
        if not ip:
            return _say("상대 IP 를 입력하세요.", self.name)

        def done(peer, err):
            if isinstance(err, PermissionError):
                return _say(str(err), self.name)
            if err is not None:
                return _say(f"접속 못 함: {err}", self.name)
            S.start.net(peer, host=False)

        def go():
            check_login()
            return net.join(ip, my_name())

        _bg(self.name, go, done)


class RoomMenu(RulesMenu):
    """방 만들기: 이 방의 룰을 정하고 만듦. 메인 메뉴의 룰과 따로 저장 (다음 방은 지난 방의 룰로 시작)."""
    name = "pool3d_room"
    title_text = "방 만들기"

    @staticmethod
    def path() -> Path:
        return ROOM_PATH

    def populate(self) -> None:
        self.head(back="pool3d_net")
        self.add_button(_btn("방 만들기", self.host, primary=True))
        self.section("이 방의 룰")
        self.add_rules()

    def host(self) -> None:
        def ready(r, err):
            if err is not None:
                return _say(str(err) if isinstance(err, PermissionError) else f"방 만들기 실패: {err}",
                            self.name)
            _, srv = r
            S.host = {"stop": threading.Event(), "res": {}, "addr": net.address(srv), "relay": isinstance(srv, net.RelayRoom)}
            h, name = S.host, my_name()

            def wait():
                try:
                    h["res"]["peer"] = net.host(name, stop=h["stop"], srv=srv, rules=load_rules(self.path()))
                except (OSError, ConnectionError) as e:
                    h["res"]["err"] = e

            h["thread"] = threading.Thread(target=wait, daemon=True)
            h["thread"].start()
            MenuRegistry.show_menu("pool3d_host")

        _bg(self.name, lambda: (check_login(), net.listen(name=my_name())), ready)


class HostWaitMenu(_Menu):
    name = "pool3d_host"
    title_text = "상대를 기다리는 중..."

    def populate(self) -> None:
        self.head(back=None)
        if S.host and S.host["relay"]:
            self.add_text(MenuText.create(text=f"방 목록에 '{my_name()}의 방' 으로 보입니다."))
        else:
            addr = S.host["addr"] if S.host else net.local_ip()
            self.add_text(MenuText.create(text=f"내 주소: {addr}"))
            if net.RELAY[0] is not None:
                self.add_text(MenuText.create(text="중계 서버 연결 실패: 같은 공유기에서만 참가 가능"))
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
        self.add_text(MenuText.create(text=a.email + ("" if a.verified else " · 인증 전")))
        if not a.verified:
            self.add_button(_btn("인증 확인", self.check))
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
            return _say("이메일과 비밀번호(6자 이상)를 입력하세요.", self.name)
        self._run(lambda: S.auth.sign_up(email, pw, nick or email.split("@")[0]),
                  f"{email} 로 인증 메일을 보냈습니다.")

    def reset(self) -> None:
        email = self.value("email")
        if not email:
            return _say("이메일을 입력하세요.", self.name)
        self._run(lambda: S.auth.reset_password(email), f"{email} 로 비밀번호 재설정 메일을 보냈습니다.")

    def check(self) -> None:
        self._run(lambda: S.auth.refresh(S.acct.refresh_token),
                  lambda: "인증 완료!" if S.acct.verified
                  else "아직 인증 전입니다. 메일의 버튼을 누르세요.")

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
    S.start, S.root = start, root
    for m in (MainMenu, SettingsMenu, PauseMenu, RulesMenu, UpdateMenu, AIMenu, NetMenu, RoomMenu,
              HostWaitMenu, AccountMenu, _gfx_menu()):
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
            options.apply_volume(options.volume())  # pooltool 은 첫 샷에서야 저장된 음량을 적용
        show(cls, name)

    MenuRegistry.show_menu = classmethod(show_menu)


def _esc_goes_back() -> None:
    """pooltool 메뉴는 어디서든 Esc = 프로그램 종료 → 하위 메뉴에선 메인 메뉴로, 메인 메뉴에선 설정으로 (끄기는 '종료' 버튼)."""
    from pooltool.ani.action import Action
    from pooltool.ani.modes.menu import MenuMode

    menu_task = MenuMode.menu_task

    def task(self, t):
        self.keymap[Action.new_game] = False  # pooltool 단축키 N = 새 게임: 닉네임에 n 을 쳐도 시작돼 버림
        cur = MenuRegistry.get_current_menu()
        if self.keymap[Action.exit] and cur is not None and not any(
                isinstance(e, MenuInput) and e.has_focus for e in cur.elements.elements):
            self.keymap[Action.exit] = False
            MenuRegistry.show_menu({"main_menu": "pool3d_settings", "pool3d_host": "pool3d_net",
                                    "pool3d_room": "pool3d_net",
                                    "settings": "pool3d_settings"}.get(cur.name, "main_menu"))
            return t.cont
        return menu_task(self, t)

    MenuMode.menu_task = task
