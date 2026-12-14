"""감도 · 조준 가이드라인 · 소리 · 디스플레이 설정. 바꾸면 바로 적용. 감도/가이드라인/화면 모드는 options.json, 음량/프레임은 pooltool 설정에 저장."""
from __future__ import annotations

import json

from pooltool.ani.globals import Global
from pooltool.config import settings

from sim.pool3d_auth import STATE

PATH = STATE.parent / "options.json"
SENS = (0.2, 3.0)  # 감도 배수 범위
DISPLAYS = {"full": "전체화면", "1600x1000": "창 1600x1000", "1280x800": "창 1280x800"}
FPS = (60, 120, 144, 240, 30)

O = {"aim": 1.0, "stroke": 1.0, "display": "full", "guide": True}  # guide = 조준 가이드라인


def load() -> None:
    try:
        saved = json.loads(PATH.read_text(encoding="utf-8"))
        for k in ("aim", "stroke"):
            O[k] = min(max(float(saved.get(k, 1.0)), SENS[0]), SENS[1])
        if isinstance(saved.get("guide"), bool):
            O["guide"] = saved["guide"]
        if saved.get("display") in DISPLAYS:
            O["display"] = saved["display"]
    except (OSError, ValueError, TypeError, AttributeError):  # 없거나 깨진 파일 = 기본값
        pass


def save() -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(O), encoding="utf-8")


def apply_sensitivity() -> None:
    """pooltool 은 감도 상수를 모듈마다 import 해 둠 → 쓰는 모듈의 값을 바꿈."""
    import pooltool.ani.camera._camera as cam
    import pooltool.ani.constants as c
    import pooltool.ani.modes.stroke as stroke

    for k in ("rotate_sensitivity_x", "rotate_sensitivity_y", "rotate_fine_sensitivity_x"):
        setattr(cam, k, getattr(c, k) * O["aim"])
    stroke.stroke_sensitivity = c.stroke_sensitivity * O["stroke"]


def volume() -> float:
    return settings.audio.volume if settings.audio.sound_effects else 0.0


def apply_volume(v: float) -> None:
    from pooltool.ani import sound

    sound.configure(v, v > 0)


def save_volume(v: float) -> None:
    with settings.write() as s:
        s.audio.volume, s.audio.sound_effects = v, v > 0


def set_fps(fps: int) -> None:
    with settings.write() as s:
        s.graphics.fps = fps
    Global.clock.setFrameRate(fps)


def window_rect(mode: str) -> tuple[int, int, int, int]:
    """(x, y, 너비, 높이). 창이 화면보다 크면 비율을 지키며 줄임."""
    import ctypes

    u = ctypes.windll.user32
    sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    if mode == "full":
        return 0, 0, sw, sh
    w, h = map(int, mode.split("x"))
    k = min(1, 0.9 * sw / w, 0.85 * sh / h)
    w, h = int(w * k), int(h * k)
    return (sw - w) // 2, (sh - h) // 2, w, h


def set_display(mode: str) -> None:
    from panda3d.core import WindowProperties

    O["display"] = mode
    x, y, w, h = window_rect(mode)
    p = WindowProperties()
    p.setUndecorated(mode == "full")
    p.setOrigin(x, y)
    p.setSize(w, h)
    Global.base.win.requestProperties(p)
