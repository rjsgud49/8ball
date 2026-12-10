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


def test_find_cloth_on_desktop_any_color():
    from capture import find_cloth

    for cloth in [(160, 90, 20), (40, 140, 30)]:  # 파란 천(config 색), 초록 천(자동 색상 추정)
        img = synthetic()
        img[np.all(img == (160, 90, 20), axis=2)] = cloth
        desk = np.full((1440, 2560, 3), (45, 45, 45), np.uint8)    # 회색 바탕화면 + 게임 창
        cv2.rectangle(desk, (50, 50), (400, 300), (200, 40, 200), -1)  # 작은 다른 색 UI
        desk[300:1020, 700:1980] = img
        found = find_cloth(desk, load_config())
        assert found is not None, cloth
        (x, y, w, h), lo, hi = found
        assert abs(x - 840) <= 4 and abs(y - 420) <= 4 and abs(w - 1000) <= 8 and abs(h - 500) <= 8, (cloth, found)


def test_find_cloth_ignores_similar_page_background():
    # 회귀: 웹 게임 배경(청록, 색상 84)이 천(초록, 72)과 비슷하고 화면에서 가장 많은 색 → 배경을 테이블로 잡던 문제
    from capture import find_cloth
    from table import detect_table

    img = synthetic()
    img[np.all(img == (160, 90, 20), axis=2)] = (52, 141, 30)       # 초록 천 (HSV 약 72)
    desk = np.full((1440, 2560, 3), (140, 160, 26), np.uint8)       # 청록 페이지 배경 (HSV 약 84), 화면 끝까지
    desk[300:1020, 700:1980] = img
    cfg = load_config()
    cfg["table"]["min_area_ratio"] = 0.03
    (x, y, w, h), lo, hi = find_cloth(desk, cfg)
    assert abs(x - 840) <= 4 and abs(w - 1000) <= 8, (x, y, w, h)
    cfg["table"]["cloth_hsv_lower"], cfg["table"]["cloth_hsv_upper"] = lo, hi
    t = detect_table(desk, cfg)
    assert t is not None and abs(t.long_side - 1000) < 15, t and t.long_side
