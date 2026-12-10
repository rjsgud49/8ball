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


def _rim_white(frame: np.ndarray, x: float, y: float, r: float, b: dict) -> float:
    """가장자리 띠(0.7r~r)의 흰 비율. 스트라이프 띠가 정면이면 흰 캡이 테두리 초승달로만 보임 (안쪽 흰 비율은 작음),
    솔리드의 숫자 원은 테두리에 걸려도 띠의 일부만 차지."""
    def white(rad: float) -> tuple[int, int]:
        px = _disc(frame, x, y, rad)
        if len(px) == 0:
            return 0, 0
        hsv = cv2.cvtColor(px[None], cv2.COLOR_BGR2HSV)[0]
        return int(((hsv[:, 1] < b["white_s_max"]) & (hsv[:, 2] > b["white_v_min"])).sum()), len(px)
    (wo, no), (wi, ni) = white(r), white(0.7 * r)
    return (wo - wi) / max(no - ni, 1)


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


def _cloth_group(cfg: dict) -> int:
    """천 색과 가장 가까운 공 색 그룹 (초록 천이면 6/14)."""
    t = cfg["table"]
    hsv = np.array([[[(lo + hi) / 2 for lo, hi in zip(t["cloth_hsv_lower"], t["cloth_hsv_upper"])]]], np.uint8)
    lab = _lab(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))[0, 0]
    groups, ref = _palette_lab(cfg)
    return groups[int(np.linalg.norm(ref - lab, axis=1).argmin())]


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
    kind = "stripe" if w > b["stripe_white_ratio"] or _rim_white(frame, x, y, r, b) > b["stripe_rim_ratio"] else "solid"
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


def _is_aim_ring(frame: np.ndarray, cx: float, cy: float, r: float) -> bool:
    """속이 빈 흰 링 = 게임이 그리는 고스트볼 표시. 테두리를 한 바퀴 흰색이 두르는데 가운데는 흰색이 아님.
    큐볼은 가운데도 흰색, 스트라이프 공은 흰 부분이 양쪽 끝에만 있어 둘레의 ~80% 이하."""
    R = int(r * 1.3) + 1
    x0, y0 = int(cx), int(cy)
    sub = cv2.cvtColor(frame[max(y0 - R, 0):y0 + R + 1, max(x0 - R, 0):x0 + R + 1], cv2.COLOR_BGR2HSV)
    iy, ix = np.indices(sub.shape[:2])
    dx, dy = ix + max(x0 - R, 0) - cx, iy + max(y0 - R, 0) - cy
    d = np.hypot(dx, dy) / r
    white = (sub[..., 1] < 60) & (sub[..., 2] > 170)
    if not (d < 0.45).any() or white[d < 0.45].mean() >= 0.5:
        return False
    bins = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    return len(np.unique(bins[white & (d > 0.7) & (d < 1.15)])) >= 22


def _is_aim_gauge(frame: np.ndarray, cx: float, cy: float, r: float, cfg: dict) -> bool:
    """파워 게이지 눈금 = 얇은 흰 선 + 어두운 반투명 테두리, 사이사이 천이 보임.
    천 비율만 보면 초록 공(초록 천)을, 어두운 비율만 보면 검정/진한 공을 버리게 되어 둘 다 볼 때만 버림."""
    R = int(r) + 2
    x0, y0 = int(cx), int(cy)
    sub = frame[max(y0 - R, 0):y0 + R + 1, max(x0 - R, 0):x0 + R + 1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    iy, ix = np.indices(sub.shape[:2])
    disc = np.hypot(ix + max(x0 - R, 0) - cx, iy + max(y0 - R, 0) - cy) < r
    t = cfg["table"]
    cloth = cv2.inRange(hsv, np.array(t["cloth_hsv_lower"]), np.array(t["cloth_hsv_upper"])) > 0
    cloth_h = (t["cloth_hsv_lower"][0] + t["cloth_hsv_upper"][0]) / 2
    dh = np.abs(hsv[..., 0].astype(int) - cloth_h)
    outline = (hsv[..., 2] < 110) & (hsv[..., 1] > 100) & (np.minimum(dh, 180 - dh) >= 8)  # 그림자(같은 색상)는 제외
    return cloth[disc].mean() > 0.3 and outline[disc].mean() > 0.08


def _detect_hough(frame: np.ndarray, table: Table, cfg: dict) -> list[Ball]:
    b = cfg["balls"]
    L = table.long_side
    rmin, rmax = (v * L for v in b["radius_ratio"])
    x, y, mask, diff = _cloth_diff(frame, table, b)
    h, w = mask.shape

    def hough(lo: float, hi: float):
        return cv2.HoughCircles(diff, cv2.HOUGH_GRADIENT, dp=b["hough_dp"], minDist=b["min_dist_ratio"] * lo,
                                param1=b["hough_param1"], param2=b["hough_param2"],
                                minRadius=int(lo), maxRadius=int(np.ceil(hi)))

    circles = hough(rmin, rmax)
    if circles is None:
        return []
    # 게임마다 공 크기가 달라 범위가 넓음 → 넓으면 붙은 공(랙) 사이에 큰 원이 생김. 중앙값 주변으로 좁혀 다시 찾기
    med = float(np.median(circles[0][:, 2]))
    circles = hough(max(rmin, med * 0.85), min(rmax, med * 1.15))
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
        if _is_aim_ring(frame, gx, gy, cr) or _is_aim_gauge(frame, gx, gy, cr, cfg):
            continue  # 게임 조준 UI (고스트볼 링, 파워 게이지)
        kind, num, conf, w_ratio = classify(frame, gx, gy, cr, cfg)
        found.append((Ball(float(gx), float(gy), float(cr), kind, num, conf), w_ratio))
    # 큐볼은 하나뿐: 흰 비율 최고만 남기고 나머지는 큐볼 판정 없이 재분류.
    # 흰 머리(캡)가 위로 온 스트라이프도 거의 흰 공으로 보임 → 동률이면 크기가 제대로인 쪽이 큐볼
    # (천과 비슷한 색의 띠는 경계에서 천과 섞여 원이 작게 잡힘)
    med_r = float(np.median([bl.r for bl, _ in found])) if found else 0.0
    cues = sorted((f for f in found if f[0].kind == "cue"), key=lambda f: -(round(f[1], 1) + (f[0].r >= 0.9 * med_r)))
    no_cue = {**cfg, "balls": {**b, "cue_white_ratio": 2.0}}
    for bl, _ in cues[1:]:
        bl.kind, bl.number, bl.confidence, _w = classify(frame, bl.x, bl.y, bl.r, no_cue)
        if bl.number == 0:  # 띠 색이 천에 묻혀 안 보임 = 천과 가장 비슷한 색의 스트라이프
            bl.kind, bl.number, bl.r = "stripe", _cloth_group(cfg) + 8, med_r
    # 번호는 하나씩뿐: 같은 색 솔리드가 둘이면 테두리 흰 비율이 큰 쪽이 스트라이프 (스트라이프 둘이면 작은 쪽이 솔리드)
    for g in {bl.number % 8 for bl, _ in found if bl.kind in ("solid", "stripe")} - {0}:
        same = [bl for bl, _ in found if bl.kind in ("solid", "stripe") and bl.number % 8 == g]
        if len(same) == 2 and same[0].kind == same[1].kind:
            lo, hi = sorted(same, key=lambda bl: _rim_white(frame, bl.x, bl.y, bl.r, b))
            lo.kind, lo.number, hi.kind, hi.number = "solid", g, "stripe", g + 8
    return [bl for bl, _ in found]


class PottedMemory:
    """이번 판에 들어간 번호 기억. 같은 색 공이 하나만 남으면 솔리드/스트라이프를 비교할 짝이 없어서
    이미 들어간 번호로 읽히곤 함 (6번을 넣은 뒤 남은 초록 공 = 14번). 그런 공은 짝 번호로 바로잡음.
    공이 멈춘 상태끼리만 비교 (조준선/큐대에 가려 잠깐 안 보이는 공을 들어간 걸로 착각하지 않게)."""

    def __init__(self, stable_frames: int = 8) -> None:
        self.stable_frames = stable_frames
        self.gone: set[int] = set()
        self.prev: np.ndarray | None = None
        self.still = 0
        self.rest: set[int] | None = None  # 마지막으로 멈춰 있던 상태의 번호들

    def update(self, balls: list[Ball]) -> list[Ball]:
        pos = np.array([b.pos for b in balls], np.float64).reshape(-1, 2)
        same = self.prev is not None and len(pos) == len(self.prev) and             (len(pos) == 0 or np.abs(np.sort(pos, axis=0) - np.sort(self.prev, axis=0)).max() < 1.5)
        self.prev = pos
        self.still = self.still + 1 if same else 0
        balls = self.apply(balls)
        if self.still == self.stable_frames:
            nums = {b.number for b in balls if b.kind in ("solid", "stripe")}
            if self.rest is not None and len(nums) > len(self.rest) + 3:
                self.gone.clear()  # 공이 많이 늘어남 = 새 판 (랙)
            elif self.rest is not None and len(nums) < len(self.rest):
                self.gone |= self.rest - nums
            self.rest = nums
        return balls

    def apply(self, balls: list[Ball]) -> list[Ball]:
        nums = {b.number for b in balls}
        out = []
        for b in balls:
            twin = b.number + 8 if b.kind == "solid" else b.number - 8
            if b.kind in ("solid", "stripe") and b.number in self.gone and twin not in self.gone and twin not in nums:
                b = replace(b, kind="stripe" if b.kind == "solid" else "solid", number=twin)
            out.append(b)
        return out


class BallSmoother:
    """최근 N프레임 위치 평균으로 깜빡임/떨림 억제. 공이 r 이상 움직이면 그 공은 히스토리 리셋."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.memory = PottedMemory()
        self.tracks: list[tuple[deque, Ball]] = []

    def update(self, balls: list[Ball]) -> list[Ball]:
        free, new_tracks, out = list(self.tracks), [], []
        for bl in balls:
            best = min(free, key=lambda t: float(np.hypot(*(t[0][-1] - bl.pos))), default=None)
            dist = float(np.hypot(*(best[0][-1] - bl.pos))) if best else np.inf
            if best is not None and dist < 2 * bl.r:
                free = [t for t in free if t is not best]  # remove() 는 == 비교 → numpy 배열이라 ValueError
                hist = best[0] if dist < bl.r else deque(maxlen=self.n)
            else:
                hist = deque(maxlen=self.n)
            hist.append(bl.pos)
            mx, my = np.mean(hist, axis=0)
            new_tracks.append((hist, bl))
            out.append(replace(bl, x=float(mx), y=float(my)))
        self.tracks = new_tracks
        return self.memory.update(out)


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
