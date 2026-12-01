"""탑뷰 2D 당구 테이블 렌더러. 샘플 이미지 생성 + 시뮬레이터 화면에 사용 (정답 좌표를 알고 있는 이미지)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

BallSpec = tuple[float, float, int]  # (x, y, 번호) 0 = 큐볼

# 렌더러 고유 색 (config 팔레트와 일부러 조금 다르게 = 실제 게임과 설정값이 어긋나는 상황)
COLORS = {1: (20, 200, 245), 2: (190, 80, 25), 3: (35, 35, 210), 4: (125, 45, 105),
          5: (20, 125, 245), 6: (60, 135, 35), 7: (35, 45, 115), 8: (22, 22, 22)}
WHITE = (238, 238, 238)


@dataclass
class Layout:
    size: tuple[int, int] = (1280, 720)
    play: tuple[float, float, float, float] = (140.0, 110.0, 1140.0, 610.0)  # 쿠션 안쪽 x0,y0,x1,y1
    r: float = 12.7  # 공 반지름 = 긴 변 1000 * 1.27% (실제 규격 비율)
    cloth: tuple[int, int, int] = (175, 110, 35)
    cushion: tuple[int, int, int] = (120, 72, 22)
    rail: tuple[int, int, int] = (35, 70, 120)
    bg: tuple[int, int, int] = (35, 30, 28)

    @property
    def pocket_r(self) -> float:
        return 1.9 * self.r

    @property
    def pockets(self) -> np.ndarray:
        x0, y0, x1, y1 = self.play
        c, s, mx = 0.5 * self.r, 0.9 * self.r, (x0 + x1) / 2
        return np.array([(x0 - c, y0 - c), (x1 + c, y0 - c), (x1 + c, y1 + c), (x0 - c, y1 + c),
                         (mx, y0 - s), (mx, y1 + s)], np.float32)


def _draw_ball(img: np.ndarray, cx: float, cy: float, R: float, n: int, rng: np.random.Generator) -> None:
    x0, y0 = int(cx - R) - 1, int(cy - R) - 1
    x1, y1 = int(cx + R) + 2, int(cy + R) + 2
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    d = np.hypot(dx, dy) / R
    col = np.empty(dx.shape + (3,), np.float32)
    if n == 0 or n > 8:
        col[:] = WHITE
    else:
        col[:] = COLORS[n]
    if n > 8:  # 스트라이프: 임의 각도의 색 띠
        th = rng.uniform(0, np.pi)
        col[np.abs(-dx * np.sin(th) + dy * np.cos(th)) < 0.5 * R] = COLORS[n - 8]
    if n > 0:  # 번호 원
        ox, oy = rng.uniform(-0.25, 0.25, 2) * R
        col[np.hypot(dx - ox, dy - oy) < 0.4 * R] = WHITE
    shade = (1 - 0.35 * d ** 2)[..., None]
    hl = np.exp(-((dx + 0.35 * R) ** 2 + (dy + 0.4 * R) ** 2) / (2 * (0.15 * R) ** 2))[..., None]
    col = np.clip(col * shade + 255 * 0.6 * hl, 0, 255)
    inside = d <= 1
    img[y0:y1, x0:x1][inside] = col[inside].astype(np.uint8)
    if n > 0:
        txt, fs, th_ = str(n), 0.4 * R / 22, max(1, int(R / 12))
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th_)
        cv2.putText(img, txt, (int(cx + ox - tw / 2), int(cy + oy + tht / 2)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), th_)


@lru_cache(maxsize=4)
def _vignette(W: int, H: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    return (1 - 0.6 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2))[..., None].astype(np.float32)


def render(balls: list[BallSpec], lay: Layout = Layout(), seed: int = 0, noise: float = 2.0, ss: int = 3) -> np.ndarray:
    S = ss  # S배로 그린 뒤 축소 = 안티에일리어싱 (실시간 뷰어는 1)
    W, H = lay.size
    rng = np.random.default_rng(seed)
    img = np.full((H * S, W * S, 3), lay.bg, np.uint8)
    x0, y0, x1, y1 = (v * S for v in lay.play)

    def rect(e: float, color) -> None:
        cv2.rectangle(img, (int(x0 - e * S), int(y0 - e * S)), (int(x1 + e * S), int(y1 + e * S)), color, -1)

    rect(60, lay.rail)
    rect(20, lay.cushion)
    rect(0, lay.cloth)
    for i in range(1, 8):  # 레일 다이아몬드 (방해 요소)
        for y in (y0 - 40 * S, y1 + 40 * S):
            cv2.circle(img, (int(x0 + (x1 - x0) * i / 8), int(y)), 3 * S, (190, 215, 230), -1)
    for i in range(1, 4):
        for x in (x0 - 40 * S, x1 + 40 * S):
            cv2.circle(img, (int(x), int(y0 + (y1 - y0) * i / 4)), 3 * S, (190, 215, 230), -1)
    for px, py in lay.pockets * S:
        cv2.circle(img, (int(px), int(py)), int(lay.pocket_r * S), (12, 12, 12), -1)

    R = lay.r * S
    shadow = np.zeros(img.shape[:2], np.uint8)
    for x, y, _ in balls:
        cv2.circle(shadow, (int(x * S + 0.25 * R), int(y * S + 0.3 * R)), int(R), 255, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), R * 0.25)
    img = (img * (1 - 0.45 * shadow[..., None] / 255.0)).astype(np.uint8)
    for x, y, n in balls:
        _draw_ball(img, x * S, y * S, R, n, rng)

    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) * _vignette(W, H)  # 조명 비네팅
    if noise:
        img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def random_balls(rng: np.random.Generator, lay: Layout = Layout(), n_obj: int | None = None) -> list[BallSpec]:
    n_obj = int(rng.integers(3, 16)) if n_obj is None else n_obj
    nums = [0] + [int(v) for v in rng.choice(np.arange(1, 16), n_obj, replace=False)]
    x0, y0, x1, y1 = lay.play
    r, out = lay.r, []
    for n in nums:
        for _ in range(1000):
            p = (rng.uniform(x0 + r, x1 - r), rng.uniform(y0 + r, y1 - r))
            if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 2 * r + 1 for q in out):
                out.append((p[0], p[1], n))
                break
    return out


def rack_balls(rng: np.random.Generator, lay: Layout = Layout()) -> list[BallSpec]:
    x0, y0, x1, y1 = lay.play
    r, cy = lay.r, (y0 + y1) / 2
    nums = [int(v) for v in rng.permutation([n for n in range(1, 16) if n != 8])]
    out: list[BallSpec] = [(x0 + (x1 - x0) * 0.25, cy, 0)]
    for row in range(5):
        for k in range(row + 1):
            n = 8 if (row, k) == (2, 1) else nums.pop()
            out.append((x0 + (x1 - x0) * 0.75 + row * r * np.sqrt(3) * 1.002, cy + (k - row / 2) * 2.002 * r, n))
    return out


def render_menu(lay: Layout = Layout()) -> np.ndarray:
    W, H = lay.size
    img = np.full((H, W, 3), (60, 40, 30), np.uint8)
    cv2.putText(img, "8 BALL PRACTICE", (380, 200), cv2.FONT_HERSHEY_DUPLEX, 2.0, (230, 230, 230), 3)
    for i, t in enumerate(["PLAY", "OPTIONS", "QUIT"]):
        cv2.rectangle(img, (520, 300 + i * 100), (760, 370 + i * 100), (180, 120, 40), -1)
        cv2.putText(img, t, (560, 348 + i * 100), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
    return img
