"""샷 기하 계산. 전부 순수 함수, 좌표는 (x, y) 픽셀."""
from __future__ import annotations

from typing import Iterable

import numpy as np

Vec = np.ndarray | tuple[float, float]


def unit(v: Vec) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def ghost_ball(obj: Vec, pocket: Vec, r: float) -> np.ndarray:
    """큐볼이 맞는 순간 있어야 할 위치: 목적구에서 포켓 반대쪽으로 2r."""
    return np.asarray(obj, np.float64) - 2 * r * unit(np.subtract(pocket, obj))


def angle_between(a: Vec, b: Vec) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def cut_angle(cue: Vec, ghost: Vec, obj: Vec, pocket: Vec) -> float:
    """큐볼 진행 방향(큐→고스트)과 목적구 진행 방향(목적구→포켓) 사이 각도. 0 = 정면 샷."""
    return angle_between(np.subtract(ghost, cue), np.subtract(pocket, obj))


def path_blocked(p1: Vec, p2: Vec, balls: np.ndarray, r: float, exclude: Iterable[int] = ()) -> bool:
    """반지름 r 공이 p1→p2 로 굴러갈 때 다른 공(중심 목록)과 부딪히면 True (중심 거리 < 2r)."""
    keep = np.ones(len(balls), bool)
    keep[list(exclude)] = False
    q = np.asarray(balls, np.float64)[keep]
    if len(q) == 0:
        return False
    p1, d = np.asarray(p1, np.float64), np.subtract(p2, p1)
    t = np.clip((q - p1) @ d / max(float(d @ d), 1e-9), 0.0, 1.0)
    return bool((np.linalg.norm(p1 + t[:, None] * d - q, axis=1) < 2 * r).any())


def entry_angle(obj: Vec, pocket: Vec, pocket_dir: Vec) -> float:
    """목적구 진행 방향과 포켓 입구 방향 사이 각도. 0 = 입구 정면으로 들어감."""
    return angle_between(np.subtract(pocket, obj), pocket_dir)


def entry_penalty(angle: float, free: float, limit: float) -> float | None:
    """free 이하 0, limit 까지 선형으로 1, limit 초과면 None (못 넣음)."""
    if angle > limit:
        return None
    return max(0.0, angle - free) / max(limit - free, 1e-9)
