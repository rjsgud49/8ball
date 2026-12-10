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


def _rails(corners: np.ndarray, r: float) -> list[tuple]:
    """쿠션 4개: (a, b, 변 방향 e, 안쪽 법선 n, r 만큼 안으로 민 시작점). 공 중심은 쿠션에서 r 안쪽까지만 감."""
    c = np.asarray(corners, np.float64)
    center = c.mean(0)
    out = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        e = unit(b - a)
        n = np.array([-e[1], e[0]])
        if n @ (center - a) < 0:
            n = -n
        out.append((a, b, e, n, a + r * n))
    return out


def _mirror(pt: np.ndarray, rail: tuple) -> np.ndarray:
    n, a_in = rail[3], rail[4]
    return pt - 2 * ((pt - a_in) @ n) * n


def _rail_hit(start: np.ndarray, toward: np.ndarray, rail: tuple, pockets: np.ndarray, r: float) -> np.ndarray | None:
    """start 에서 toward(거울상) 로 갈 때 이 쿠션에 닿는 점. 쿠션 쪽으로 안 가거나 접점이 포켓 입구면 None."""
    a, b, e, n, a_in = rail
    d = toward - start
    if d @ n >= 0:
        return None
    hit = start + (-((start - a_in) @ n) / (d @ n)) * d
    u = (hit - a) @ e
    if not (3 * r <= u <= np.linalg.norm(b - a) - 3 * r):
        return None  # 코너 포켓 입구
    if np.linalg.norm(pockets - hit, axis=1).min() < 3 * r:
        return None  # 중간 포켓 입구
    return hit


def bank_routes(obj: Vec, pocket: Vec, corners: np.ndarray, pockets: np.ndarray, r: float,
                max_banks: int = 1) -> list[tuple[np.ndarray, tuple]]:
    """쿠션 1~max_banks(최대 2)번 맞고 포켓으로 가는 경로들 → [(목적구를 보낼 점 = 거울상 포켓, (목적구, 접점들..., 포켓))].
    반사선 = 쿠션 변을 r 만큼 안으로 민 선 (공 굵기 반영). 2번이면 포켓을 마지막 쿠션, 첫 쿠션 순으로 두 번 비춤."""
    obj, pocket = np.asarray(obj, np.float64), np.asarray(pocket, np.float64)
    pockets = np.asarray(pockets, np.float64)
    rails = _rails(corners, r)
    out = []
    for j, last in enumerate(rails):
        if abs((pocket - last[0]) @ last[3]) < 2 * r:
            continue  # 포켓이 이 쿠션 위에 있음 (그 쿠션으로는 포켓에 못 들어감)
        m = _mirror(pocket, last)
        hit = _rail_hit(obj, m, last, pockets, r)
        if hit is not None:
            out.append((m, (obj, hit, pocket)))
        if max_banks < 2:
            continue
        for i, first in enumerate(rails):
            if i == j:
                continue
            m2 = _mirror(m, first)
            h1 = _rail_hit(obj, m2, first, pockets, r)
            h2 = None if h1 is None else _rail_hit(h1, m, last, pockets, r)
            if h2 is not None:
                out.append((m2, (obj, h1, h2, pocket)))
    return out


def cushion_segments(corners: np.ndarray, pockets: np.ndarray, r: float, corner_jaw: float, side_jaw: float) -> np.ndarray:
    """쿠션을 포켓 입구에서 끊은 선분들 (N,2,2). 선분 끝 = 포켓 모서리(조, jaw).
    corner_jaw: 코너에서 쿠션이 시작되는 거리, side_jaw: 중간 포켓 입구 반폭 (픽셀)."""
    c = np.asarray(corners, np.float64)
    sides = np.asarray(pockets, np.float64)[4:]
    segs = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        e = (b - a) / L
        cuts = [corner_jaw]
        for s in sides:  # 중간 포켓이 이 변 위에 있으면 그 자리를 비움
            u = float((s - a) @ e)
            if 0 < u < L and np.linalg.norm(a + u * e - s) < 3 * side_jaw:
                cuts += [u - side_jaw, u + side_jaw]
        cuts.append(L - corner_jaw)
        segs += [(a + u0 * e, a + u1 * e) for u0, u1 in zip(cuts[::2], cuts[1::2]) if u1 > u0]
    return np.array(segs, np.float64)


def _pt_seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """점 p (…,2) 와 선분들 a→b (N,2) 사이 거리 (N,)."""
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def reaches_pocket(start: Vec, pocket: Vec, cushions: np.ndarray, r: float) -> bool:
    """start → pocket 으로 굴러가는 공(반지름 r)이 쿠션이나 포켓 모서리(조)에 걸리지 않으면 True.
    공 중심 경로(선분)가 모든 쿠션 선분(끝점 = 조 포함)에서 r 이상 떨어져 있어야 함. 선분-선분 거리로 정확히 계산."""
    p0, p1 = np.asarray(start, np.float64), np.asarray(pocket, np.float64)
    a, b = cushions[:, 0], cushions[:, 1]
    dist = np.minimum.reduce([_pt_seg_dist(p0, a, b), _pt_seg_dist(p1, a, b),
                              _pt_seg_dist(a, np.broadcast_to(p0, a.shape), np.broadcast_to(p1, a.shape)),
                              _pt_seg_dist(b, np.broadcast_to(p0, a.shape), np.broadcast_to(p1, a.shape))])

    def side(o, u, v):  # 교차 판정용 외적 부호
        return (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0])
    crosses = (side(a, b, p0) * side(a, b, p1) < 0) & (side(p0[None], p1[None], a) * side(p0[None], p1[None], b) < 0)
    return not (crosses.any() or (dist < 0.95 * r).any())


def pocket_targets(k: int, pocket: Vec, corners: np.ndarray, corner_jaw: float, side_jaw: float) -> list[np.ndarray]:
    """포켓 k 로 보낼 겨냥점들: 포켓 중심 + 양쪽 모서리(조) 사이 입구선 위 점들.
    쿠션에 붙은 공은 중심을 노리면 조에 걸려도 입구 안쪽 끝을 노리면 들어감."""
    pocket = np.asarray(pocket, np.float64)
    c = np.asarray(corners, np.float64)
    if k < 4:  # 코너: 인접한 두 변을 따라 corner_jaw 만큼
        j1, j2 = c[k] + corner_jaw * unit(c[k - 1] - c[k]), c[k] + corner_jaw * unit(c[(k + 1) % 4] - c[k])
    else:  # 중간: 포켓을 가장 가까운 변에 투영한 점에서 변 방향으로 ±side_jaw
        def dist(i: int) -> float:
            e, v = unit(c[(i + 1) % 4] - c[i]), pocket - c[i]
            return abs(e[0] * v[1] - e[1] * v[0])
        i = min(range(4), key=dist)
        e = unit(c[(i + 1) % 4] - c[i])
        m = c[i] + ((pocket - c[i]) @ e) * e
        j1, j2 = m - side_jaw * e, m + side_jaw * e
    m = (j1 + j2) / 2
    return [pocket, m, m + 0.3 * (j1 - m), m + 0.3 * (j2 - m)]
