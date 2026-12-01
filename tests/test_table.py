import cv2
import numpy as np

from config import load_config
from table import detect_table


def synthetic(w=1280, h=720):
    img = np.full((h, w, 3), (30, 60, 90), np.uint8)              # 갈색 레일
    cv2.rectangle(img, (140, 120), (1140, 620), (160, 90, 20), -1)  # 파란 천 1000x500
    cv2.circle(img, (500, 300), 12, (255, 255, 255), -1)            # 공 하나 (천에 구멍)
    for p in [(140, 120), (1140, 120), (1140, 620), (140, 620), (640, 120), (640, 620)]:
        cv2.circle(img, p, 18, (0, 0, 0), -1)                       # 포켓 (천에 홈)
    return img


def no_offset_cfg():
    cfg = load_config()
    cfg["table"]["pocket_offset"] = {"corner": 0.0, "side": 0.0}
    return cfg


def test_detects_rect_and_pockets():
    t = detect_table(synthetic(), no_offset_cfg())
    assert t is not None
    expect = np.array([(140, 120), (1140, 120), (1140, 620), (140, 620), (640, 120), (640, 620)])
    assert np.abs(t.pockets - expect).max() < 15
    assert abs(t.long_side - 1000) < 15
    assert t.mask[300, 500] == 255 and t.mask[50, 50] == 0
    assert np.allclose(t.pocket_dirs[0], [-0.7071, -0.7071], atol=0.01)  # 코너 = 대각선 바깥
    assert np.allclose(t.pocket_dirs[4], [0, -1], atol=0.01)            # 위 중간 = 위쪽


def test_no_table_on_menu_screen():
    assert detect_table(np.full((720, 1280, 3), 40, np.uint8), load_config()) is None


def test_pocket_offset_pushes_outward():
    cfg = load_config()
    cfg["table"]["pocket_offset"] = {"corner": 0.02, "side": 0.02}
    p = detect_table(synthetic(), cfg).pockets
    assert p[0][0] < 140 and p[0][1] < 120  # tl 은 왼쪽 위로
    assert p[4][1] < 120                    # 위쪽 중간 포켓은 위로


def test_perspective_trapezoid():
    img = np.full((720, 1280, 3), (30, 60, 90), np.uint8)
    quad = np.array([(300, 150), (980, 150), (1150, 620), (130, 620)], np.int32)
    cv2.fillConvexPoly(img, quad, (160, 90, 20))
    for p in quad:
        cv2.circle(img, tuple(int(v) for v in p), 18, (0, 0, 0), -1)
    t = detect_table(img, load_config())
    assert np.abs(t.corners - quad).max() < 6
