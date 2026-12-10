"""테이블 위 HUD 의 공 아이콘 줄에서 내 그룹(solid/stripe) 읽기.
bloob.io 8볼: 내 아바타 쪽 줄에 내 그룹의 남은 공이 색 아이콘으로, 넣은 공은 어두운 빈 칸으로 표시됨."""
from __future__ import annotations

import cv2
import numpy as np

from table import Table


def _band(frame: np.ndarray, table: Table, cfg: dict) -> tuple[np.ndarray, int, float]:
    """HUD 띠 잘라내기 → (crop, crop 의 왼쪽 x, 테이블 가운데 x 를 crop 좌표로)."""
    h = cfg["hud"]
    L = table.long_side
    x0, y0 = table.corners.min(0)
    x1 = table.corners.max(0)[0]
    top, bot = int(max(y0 - h["band"][0] * L, 0)), int(max(y0 - h["band"][1] * L, 0))
    left, right = int(max(x0 - 0.05 * L, 0)), int(min(x1 + 0.05 * L, frame.shape[1]))
    return frame[top:bot, left:right], left, (x0 + x1) / 2 - left


def my_turn(frame: np.ndarray, table: Table, cfg: dict) -> bool | None:
    """지금 차례인 사람의 아바타에 주황 테두리 → 내 쪽에 있으면 True, 상대 쪽이면 False, 안 보이면 None."""
    crop, _, _ = _band(frame, table, cfg)
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    orange = (hsv[..., 0] >= 8) & (hsv[..., 0] <= 22) & (hsv[..., 1] > 150) & (hsv[..., 2] > 180)
    w = crop.shape[1]
    left, right = int(orange[:, : w // 8].sum()), int(orange[:, -(w // 8):].sum())
    if max(left, right) < 100:
        return None
    return (left > right) == (cfg["hud"]["my_side"] == "left")


def read_group(frame: np.ndarray, table: Table, r: float, cfg: dict) -> str | None:
    """내 쪽 아이콘 다수결 → 'solid' | 'stripe'. 아이콘이 없으면 (그룹 미정, 또는 다 넣음) None."""
    h = cfg["hud"]
    crop, left, mid = _band(frame, table, cfg)
    if crop.size == 0:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=1.6 * r, param1=100, param2=18,
                         minRadius=int(1.0 * r), maxRadius=int(1.8 * r))
    if c is None:
        return None
    circles = c[0]
    med = float(np.median(circles[:, 2]))
    row_y = float(np.median(circles[:, 1]))  # 아이콘 줄 높이 (빈 칸 포함 대부분이 여기)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    votes = []
    for cx, cy, cr in circles:
        if not 0.85 * med <= cr <= 1.15 * med or abs(cy - row_y) > 0.2 * med:
            continue  # 아바타 / 줄 밖의 원
        if (cx < mid) != (h["my_side"] == "left"):
            continue
        R = int(cr) + 1
        sub = hsv[max(int(cy) - R, 0):int(cy) + R + 1, max(int(cx) - R, 0):int(cx) + R + 1]
        yy, xx = np.indices(sub.shape[:2])
        dy, dx = yy + max(int(cy) - R, 0) - cy, xx + max(int(cx) - R, 0) - cx
        inside = np.hypot(dx, dy) < 0.9 * cr
        if sub[..., 2][inside].mean() < 130 or sub[..., 1][inside].mean() < 40:
            continue  # 어두운 빈 칸(넣은 공) / 가운데 큐볼 아이콘
        caps = inside & (np.abs(dy) > 0.55 * cr)
        white = (sub[..., 1] < 60) & (sub[..., 2] > 190)
        if white[np.hypot(dx, dy) < 0.4 * cr].mean() < 0.25:
            continue  # 공 아이콘은 가운데에 흰 번호 원이 있음 (아바타 등은 없음)
        votes.append("stripe" if white[caps].mean() > 0.3 else "solid")  # 스트라이프 = 위아래가 흰색
    if not votes:
        return None
    return max(("solid", "stripe"), key=votes.count)
