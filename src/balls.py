from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from table import Table


@dataclass
class Ball:
    x: float
    y: float
    r: float
    kind: str        # "cue" | "eight" | "solid" | "stripe"
    number: int      # 0 = 큐볼, 1~15
    confidence: float

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], np.float32)


def _lab(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)  # L 0~100, a/b ±127


def _disc(img: np.ndarray, x: float, y: float, rad: float) -> np.ndarray:
    """중심 (x,y) 반지름 rad 원 안의 픽셀들."""
    x0, y0 = max(int(x - rad), 0), max(int(y - rad), 0)
    patch = img[y0:int(y + rad) + 1, x0:int(x + rad) + 1]
    yy, xx = np.mgrid[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]]
    return patch[(xx - x) ** 2 + (yy - y) ** 2 <= rad * rad]


def _refine(diff: np.ndarray, x: float, y: float, r: float, edge: float, n: int = 48) -> tuple[float, float, float]:
    """서브픽셀 보정: n개 방사선에서 색차가 안쪽 수준의 edge 배로 떨어지는 경계점 → 최소제곱 원 맞춤.
    Hough 중심은 누적기 격자(~1px)로 양자화돼 있고, 1px 오차도 먼 샷에선 접점이 크게 어긋남."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = np.linspace(0.5 * r, 1.5 * r, 41)
    c, s_ = np.cos(ang)[:, None], np.sin(ang)[:, None]
    prof = cv2.remap(diff, (x + c * rad).astype(np.float32), (y + s_ * rad).astype(np.float32), cv2.INTER_LINEAR)
    thr = edge * prof[:, :8].mean(1, keepdims=True)
    below = prof < thr
    j = below.argmax(1)
    ok = below.any(1) & (j > 0)  # 경계 없음 = 옆 공과 붙은 방향 → 제외
    if ok.sum() < n // 3:
        return x, y, r
    i, j = np.nonzero(ok)[0], j[ok]
    p0, p1 = prof[i, j - 1], prof[i, j]
    rr = rad[j - 1] + (p0 - thr[i, 0]) / np.maximum(p0 - p1, 1e-6) * (rad[1] - rad[0])
    pts = np.c_[x + c[i, 0] * rr, y + s_[i, 0] * rr]
    sol = np.linalg.lstsq(np.c_[2 * pts, np.ones(len(pts))], (pts ** 2).sum(1), rcond=None)[0]
    fx, fy = sol[0], sol[1]
    fr = float(np.sqrt(sol[2] + fx * fx + fy * fy))
    if np.hypot(fx - x, fy - y) > 0.5 * r or abs(fr - r) > 0.3 * r:
        return x, y, r
    return float(fx), float(fy), fr


def _palette_lab(cfg: dict) -> tuple[list[int], np.ndarray]:
    pal = cfg["balls"]["palette"]
    groups = sorted(int(k) for k in pal)
    return groups, _lab(np.array([[pal[g] for g in groups]], np.uint8))[0]


def classify(frame: np.ndarray, x: float, y: float, r: float, cfg: dict) -> tuple[str, int, float, float]:
    """(kind, number, confidence, white_ratio)"""
    b = cfg["balls"]
    px = _disc(frame, x, y, r * b["sample_ratio"])
    if len(px) == 0:
        return "solid", 0, 0.0, 0.0
    hsv = cv2.cvtColor(px[None], cv2.COLOR_BGR2HSV)[0]
    white = (hsv[:, 1] < b["white_s_max"]) & (hsv[:, 2] > b["white_v_min"])
    black = hsv[:, 2] < b["black_v_max"]
    w, k = float(white.mean()), float(black.mean())
    if w > b["cue_white_ratio"]:
        return "cue", 0, min(1.0, w), w
    if k > b["eight_black_ratio"]:
        return "eight", 8, min(1.0, k), w
    cmask = ~white & ~black
    colored, cv = px[cmask], hsv[cmask, 2]
    if len(colored) < 3:
        return "solid", 0, 0.0, w
    colored = colored[cv >= np.median(cv)]  # 가장자리 음영 제외, 밝은 절반 = 실제 공 색에 가까움
    lab = np.median(_lab(colored[None])[0], axis=0)
    groups, ref = _palette_lab(cfg)
    # 음영/조명은 밝기·채도를 바꾸고 색상각은 거의 유지 → 색상각 위주, 밝기·채도는 빨강/갈색 구분용 보조
    hue = lambda v: np.degrees(np.arctan2(v[..., 2], v[..., 1]))  # noqa: E731
    chroma = lambda v: np.hypot(v[..., 1], v[..., 2])  # noqa: E731
    dh = np.abs((hue(ref) - hue(lab) + 180) % 360 - 180)
    dist = dh + 0.3 * np.abs(ref[:, 0] - lab[0]) + 0.2 * np.abs(chroma(ref) - chroma(lab))
    g = groups[int(dist.argmin())]
    kind = "stripe" if w > b["stripe_white_ratio"] else "solid"
    return kind, g + 8 if kind == "stripe" else g, float(np.clip(1 - dist.min() / 40, 0, 1)), w


def kind_of(number: int) -> str:
    return "cue" if number == 0 else "eight" if number == 8 else "solid" if number < 8 else "stripe"


def _cloth_diff(frame: np.ndarray, table: Table, b: dict) -> tuple[int, int, np.ndarray, np.ndarray]:
    """테이블 bounding rect 안의 천 색과의 색차 이미지 (가중 L1, uint8).
    파란 천 위 파란 공(2번)처럼 밝기 차가 없어도 경계가 생김. 반환: (x0, y0, 플레이영역 mask, diff)"""
    x, y, w, h = cv2.boundingRect(table.mask)
    crop, mask = frame[y:y + h, x:x + w], table.mask[y:y + h, x:x + w] > 0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab)  # 8bit: L×2.55, a/b +128
    cloth = np.median(lab[::4, ::4][mask[::4, ::4]], axis=0)
    diff = cv2.transform(cv2.absdiff(lab, (*map(float, cloth), 0.0)), np.array([[0.4, 1.0, 1.0]]))
    diff = cv2.convertScaleAbs(diff, alpha=b["diff_gain"])
    diff[~mask] = 0
    return x, y, mask, cv2.GaussianBlur(diff, (5, 5), 0)


def detect_balls(frame: np.ndarray, table: Table, cfg: dict) -> list[Ball]:
    """config balls.detector 로 Hough(2단계) / YOLO(6단계) 선택. 출력 형식은 동일."""
    if cfg["balls"]["detector"] == "yolo":
        return _detect_yolo(frame, table, cfg)
    return _detect_hough(frame, table, cfg)


def _detect_yolo(frame: np.ndarray, table: Table, cfg: dict) -> list[Ball]:
    from yolo import yolo_detect

    b = cfg["balls"]
    x, y, mask, diff = _cloth_diff(frame, table, b)
    diff_f = diff.astype(np.float32)
    out: list[Ball] = []
    for cx, cy, r, num, conf in yolo_detect(frame, table, cfg):
        lx, ly = cx - x, cy - y
        if not (0 <= int(ly) < mask.shape[0] and 0 <= int(lx) < mask.shape[1]) or not mask[int(ly), int(lx)]:
            continue
        if np.linalg.norm(table.pockets - (cx, cy), axis=1).min() < b["pocket_reject_ratio"] * r:
            continue
        lx, ly, r = _refine(diff_f, lx, ly, r, b["edge_threshold"])  # 박스 중심도 서브픽셀 보정
        out.append(Ball(float(lx + x), float(ly + y), float(r), kind_of(num), num, conf))
    return out


def _detect_hough(frame: np.ndarray, table: Table, cfg: dict) -> list[Ball]:
    b = cfg["balls"]
    L = table.long_side
    rmin, rmax = (v * L for v in b["radius_ratio"])
    x, y, mask, diff = _cloth_diff(frame, table, b)
    h, w = mask.shape
    circles = cv2.HoughCircles(diff, cv2.HOUGH_GRADIENT, dp=b["hough_dp"], minDist=b["min_dist_ratio"] * rmin,
                               param1=b["hough_param1"], param2=b["hough_param2"],
                               minRadius=int(rmin), maxRadius=int(np.ceil(rmax)))
    if circles is None:
        return []
    diff_f = diff.astype(np.float32)
    found: list[tuple[Ball, float]] = []  # (공, 흰 비율)
    for cx, cy, cr in circles[0]:
        ix, iy = int(cx), int(cy)
        if not (0 <= iy < h and 0 <= ix < w) or not mask[iy, ix]:
            continue
        gx, gy = cx + x, cy + y
        if np.linalg.norm(table.pockets - (gx, gy), axis=1).min() < b["pocket_reject_ratio"] * cr:
            continue  # 포켓 구멍 자체
        if _disc(diff, cx, cy, cr * 0.7).mean() < b["min_diff"] * b["diff_gain"]:
            continue  # 천 얼룩/조명
        cx, cy, cr = _refine(diff_f, cx, cy, cr, b["edge_threshold"])
        gx, gy = cx + x, cy + y
        kind, num, conf, w_ratio = classify(frame, gx, gy, cr, cfg)
        found.append((Ball(float(gx), float(gy), float(cr), kind, num, conf), w_ratio))
    # 큐볼은 하나뿐: 흰 비율 최고만 남기고 나머지는 큐볼 판정 없이 재분류
    cues = sorted((f for f in found if f[0].kind == "cue"), key=lambda f: -f[1])
    no_cue = {**cfg, "balls": {**b, "cue_white_ratio": 2.0}}
    for bl, _ in cues[1:]:
        bl.kind, bl.number, bl.confidence, _w = classify(frame, bl.x, bl.y, bl.r, no_cue)
    return [bl for bl, _ in found]


class BallSmoother:
    """최근 N프레임 위치 평균으로 깜빡임/떨림 억제. 공이 r 이상 움직이면 그 공은 히스토리 리셋."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.tracks: list[tuple[deque, Ball]] = []

    def update(self, balls: list[Ball]) -> list[Ball]:
        free, new_tracks, out = list(self.tracks), [], []
        for bl in balls:
            best = min(free, key=lambda t: float(np.hypot(*(t[0][-1] - bl.pos))), default=None)
            dist = float(np.hypot(*(best[0][-1] - bl.pos))) if best else np.inf
            if best is not None and dist < 2 * bl.r:
                free.remove(best)
                hist = best[0] if dist < bl.r else deque(maxlen=self.n)
            else:
                hist = deque(maxlen=self.n)
            hist.append(bl.pos)
            mx, my = np.mean(hist, axis=0)
            new_tracks.append((hist, bl))
            out.append(replace(bl, x=float(mx), y=float(my)))
        self.tracks = new_tracks
        return out


if __name__ == "__main__":
    import sys

    from capture import FileSource
    from config import load_config
    from table import detect_table

    cfg = load_config()
    for name, frame in FileSource(sys.argv[1] if len(sys.argv) > 1 else "samples/"):
        t = detect_table(frame, cfg)
        if t is None:
            print(f"{name}: 테이블 없음")
            continue
        bs = detect_balls(frame, t, cfg)
        print(f"{name}: {len(bs)}개  " + " ".join(f"{b.number}{b.kind[:2]}" for b in sorted(bs, key=lambda b: b.number)))
    print("시각화는: python src/debug_view.py")
