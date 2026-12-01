"""테이블(플레이 영역) + 포켓 6개 검출."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Table:
    corners: np.ndarray  # (4,2) float32, 순서 tl, tr, br, bl (플레이 영역 = 쿠션 안쪽)
    pockets: np.ndarray  # (6,2) float32, 순서 tl, tr, br, bl, 긴 변 중점 2개
    mask: np.ndarray     # uint8 프레임 크기, 플레이 영역 = 255 (balls.py 가 사용)
    pocket_dirs: np.ndarray  # (6,2) 포켓 입구가 바깥으로 열린 방향 단위벡터 (코너 = 두 쿠션의 이등분선)

    @property
    def long_side(self) -> float:
        tl, tr, _, bl = self.corners
        return float(max(np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)))


def _odd(k: int) -> int:
    return max(1, int(k) | 1)


def cloth_mask(frame: np.ndarray, cfg: dict) -> np.ndarray:
    t = cfg["table"]
    k = _odd(t["blur"])
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (k, k), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(t["cloth_hsv_lower"]), np.array(t["cloth_hsv_upper"]))
    kernel = np.ones((_odd(t["morph_kernel"]),) * 2, np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def order_corners(pts: np.ndarray) -> np.ndarray:
    # shortcut: 합/차 정렬이라 테이블이 ~45° 돌아가 있으면 깨짐. 화면 게임은 거의 수평이라 충분
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _quad_from_hull(hull: np.ndarray) -> np.ndarray:
    # 코너 포켓이 천 모서리를 깎아서 꼭짓점이 안쪽으로 밀림 → 가장 긴 변 4개를 직선으로 연장해 교점을 꼭짓점으로.
    # 원근(사다리꼴) 화면도 그대로 처리됨
    poly = cv2.approxPolyDP(hull, 0.005 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float64)
    n = len(poly)
    if n >= 4:
        edges = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
        idx = sorted(np.argsort([np.linalg.norm(b - a) for a, b in edges])[-4:])  # 윤곽 순서 유지
        lines = [np.cross([*edges[i][0], 1], [*edges[i][1], 1]) for i in idx]
        pts = [np.cross(lines[k], lines[(k + 1) % 4]) for k in range(4)]
        if all(abs(p[2]) > 1e-9 for p in pts):
            return np.array([p[:2] / p[2] for p in pts], np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull))


def detect_table(frame: np.ndarray, cfg: dict) -> Table | None:
    t = cfg["table"]
    mask = cloth_mask(frame, cfg)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < t["min_area_ratio"] * frame.shape[0] * frame.shape[1]:
        return None  # 메뉴 화면 등

    corners = order_corners(_quad_from_hull(cv2.convexHull(c)))  # hull 이 중간 포켓 홈을 메움

    center = corners.mean(0)
    tl, tr, br, bl = corners
    long_side = max(np.linalg.norm(tr - tl), np.linalg.norm(bl - tl))
    if t["inset_ratio"]:
        d = t["inset_ratio"] * long_side * np.sqrt(2)  # 대각선 방향으로 이동 = 각 변에서 inset 만큼 안쪽
        corners = np.array([p + d * _unit(center - p) for p in corners], np.float32)
        tl, tr, br, bl = corners

    if np.linalg.norm(tr - tl) >= np.linalg.norm(bl - tl):
        sides = [(tl + tr) / 2, (bl + br) / 2]  # 가로로 긴 테이블
    else:
        sides = [(tl + bl) / 2, (tr + br) / 2]
    off_c = t["pocket_offset"]["corner"] * long_side
    off_s = t["pocket_offset"]["side"] * long_side
    pockets = [p + off_c * _unit(p - center) for p in corners] + [m + off_s * _unit(m - center) for m in sides]

    dirs = [-_unit(_unit(corners[(i + 1) % 4] - p) + _unit(corners[(i - 1) % 4] - p)) for i, p in enumerate(corners)]
    dirs += [_unit(m - center) for m in sides]

    play = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(play, corners.astype(np.int32), 255)
    return Table(corners, np.array(pockets, np.float32), play, np.array(dirs, np.float32))


if __name__ == "__main__":
    import sys

    from capture import FileSource
    from config import load_config

    cfg = load_config()
    for name, frame in FileSource(sys.argv[1] if len(sys.argv) > 1 else "samples/"):
        tb = detect_table(frame, cfg)
        if tb is None:
            print(f"{name}: 테이블 없음")
        else:
            print(f"{name}: 긴 변 {tb.long_side:.0f}px, 포켓 {np.round(tb.pockets).astype(int).tolist()}")
    print("시각화는: python src/debug_view.py")
