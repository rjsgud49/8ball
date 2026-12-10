import cv2
import numpy as np

from config import load_config
from hud import read_group
from table import Table


def hud_image(left, right):
    """테이블(긴 변 1000) 위 아이콘 줄. left/right: 'solid' | 'stripe' | 'empty' 목록."""
    img = np.full((900, 1300, 3), (240, 236, 232), np.uint8)
    cv2.rectangle(img, (150, 350), (1150, 850), (40, 140, 50), -1)
    cv2.circle(img, (80, 200), 40, (180, 80, 150), -1)  # 아바타
    for i, kind in enumerate(left + ["empty"] + right):
        c, r = (650 + (i - 7) * 45, 200), 20  # 가운데(빈 칸) 기준 좌우 7칸
        if kind == "empty":
            cv2.circle(img, c, r, (80, 65, 50), -1)
            continue
        col = (40, 60, 230) if i % 2 else (30, 200, 240)
        if kind == "solid":
            cv2.circle(img, c, r, col, -1)
        else:
            cv2.circle(img, c, r, (250, 250, 250), -1)
            cv2.rectangle(img, (c[0] - r, c[1] - 9), (c[0] + r, c[1] + 9), col, -1)
            cv2.circle(img, c, r, (250, 250, 250), 3)
        cv2.circle(img, c, 8, (255, 255, 255), -1)  # 번호 원
        cv2.circle(img, c, r, (150, 150, 150), 1)  # 실제 아이콘처럼 옅은 테두리
    corners = np.array([[150, 350], [1150, 350], [1150, 850], [150, 850]], np.float32)
    return img, Table(corners, np.zeros((6, 2), np.float32), np.zeros((1, 1), np.uint8), np.zeros((6, 2), np.float32))


def test_reads_my_group_from_hud_icons():
    cfg = load_config()
    img, t = hud_image(["solid"] * 5 + ["empty"] * 2, ["empty"] * 5 + ["stripe"] * 2)
    assert read_group(img, t, 14.0, cfg) == "solid"
    cfg["hud"]["my_side"] = "right"
    assert read_group(img, t, 14.0, cfg) == "stripe"


def test_unassigned_hud_is_none():
    img, t = hud_image(["empty"] * 7, ["empty"] * 7)
    assert read_group(img, t, 14.0, load_config()) is None


def test_turn_ring_on_my_avatar():
    from hud import my_turn

    img, t = hud_image(["solid"] * 7, ["stripe"] * 7)
    assert my_turn(img, t, load_config()) is None  # 테두리 없음
    cv2.circle(img, (80, 200), 44, (30, 140, 245), 5)  # 왼쪽(내) 아바타 주황 테두리
    assert my_turn(img, t, load_config()) is True
    cfg = load_config()
    cfg["hud"]["my_side"] = "right"
    assert my_turn(img, t, cfg) is False
