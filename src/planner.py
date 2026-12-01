"""샷 후보 생성 + 점수화. 모든 (목적구 × 포켓) 조합 중 상위 N개."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from balls import Ball
from geometry import cut_angle, entry_angle, entry_penalty, ghost_ball, path_blocked
from table import Table

GROUPS = ("solid", "stripe", "any")


@dataclass
class Shot:
    number: int
    pocket_index: int
    ghost: np.ndarray
    cue_path: tuple[np.ndarray, np.ndarray]  # 큐볼 → 고스트볼
    obj_path: tuple[np.ndarray, np.ndarray]  # 목적구 → 포켓
    cut: float
    score: float
    power: float  # 0~1


def targets(balls: list[Ball], group: str) -> list[int]:
    kinds = {"solid": ("solid",), "stripe": ("stripe",), "any": ("solid", "stripe")}[group]
    idx = [i for i, b in enumerate(balls) if b.kind in kinds]
    return idx or [i for i, b in enumerate(balls) if b.kind == "eight"]  # 내 공을 다 넣으면 8번


def plan(balls: list[Ball], table: Table, group: str, cfg: dict) -> list[Shot]:
    p = cfg["planner"]
    cue_i = next((i for i, b in enumerate(balls) if b.kind == "cue"), None)
    if cue_i is None:
        return []
    L = table.long_side
    r = float(np.median([b.r for b in balls]))
    centers = np.array([b.pos for b in balls], np.float64)
    cue = centers[cue_i]
    shots: list[Shot] = []
    for oi in targets(balls, group):
        obj = centers[oi]
        for k, (pocket, pdir) in enumerate(zip(table.pockets.astype(np.float64), table.pocket_dirs)):
            corner = k < 4
            pen = entry_penalty(entry_angle(obj, pocket, pdir),
                                p["corner_free_angle" if corner else "side_free_angle"],
                                p["corner_max_angle" if corner else "side_max_angle"])
            if pen is None:
                continue
            ghost = ghost_ball(obj, pocket, r)
            cut = cut_angle(cue, ghost, obj, pocket)
            if cut > p["max_cut_angle"]:
                continue
            if cv2.pointPolygonTest(table.corners, (float(ghost[0]), float(ghost[1])), True) < r * 0.9:
                continue  # 고스트볼 자리가 쿠션 속
            if path_blocked(cue, ghost, centers, r, exclude=(cue_i, oi)):
                continue
            if path_blocked(obj, pocket, centers, r, exclude=(oi,)):
                continue
            d_cue = float(np.linalg.norm(ghost - cue))
            d_obj = float(np.linalg.norm(pocket - obj))
            cos = float(np.cos(np.radians(cut)))
            score = p["w_cut"] * cos - p["w_cue_dist"] * d_cue / L - p["w_obj_dist"] * d_obj / L - p["w_pocket"] * pen
            # 마찰 감속 일정 가정: 큐볼이 d_cue 굴러간 뒤 cos 만큼 속도를 넘겨 목적구가 d_obj 가야 함 → v² ∝ d_cue + d_obj/cos²
            need = (d_cue + d_obj / max(cos, 0.2) ** 2) * p["power_margin"]
            power = float(np.clip(np.sqrt(need / (p["full_power_distance_ratio"] * L)), p["min_power"], 1.0))
            shots.append(Shot(balls[oi].number, k, ghost, (cue, ghost), (obj, pocket), cut, score, power))
    return sorted(shots, key=lambda s: -s.score)[: p["top_n"]]


if __name__ == "__main__":
    import sys

    from balls import detect_balls
    from capture import FileSource
    from config import load_config
    from table import detect_table

    cfg = load_config()
    for name, frame in FileSource(sys.argv[1] if len(sys.argv) > 1 else "samples/"):
        t = detect_table(frame, cfg)
        if t is None:
            print(f"{name}: 테이블 없음")
            continue
        for rank, s in enumerate(plan(detect_balls(frame, t, cfg), t, cfg["planner"]["group"], cfg), 1):
            print(f"{name} #{rank}: {s.number}번 → 포켓{s.pocket_index}  커트 {s.cut:.0f}°  점수 {s.score:.2f}  파워 {s.power:.0%}")
