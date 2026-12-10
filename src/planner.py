"""샷 후보 생성 + 점수화. 모든 (목적구 × 포켓) 조합 중 상위 N개."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from balls import Ball
from geometry import (bank_routes, cushion_segments, cut_angle, entry_angle, entry_penalty, ghost_ball, path_blocked,
                      pocket_targets, reaches_pocket)
from table import Table

GROUPS = ("solid", "stripe", "any")


@dataclass
class Shot:
    number: int
    pocket_index: int
    ghost: np.ndarray
    cue_path: tuple[np.ndarray, np.ndarray]  # 큐볼 → 고스트볼
    obj_path: tuple[np.ndarray, ...]  # 목적구 → (쿠션 접점) → 포켓
    cut: float
    score: float
    power: float  # 0~1


def category(pocket_index: int, bank: int, cut: float) -> str:
    """학습 단위 (shotlog.py): 포켓 종류 | 쿠션 횟수 | 커트각 15° 구간."""
    return f"{'corner' if pocket_index < 4 else 'side'}|{int(bank)}|{int(cut // 15)}"


def targets(balls: list[Ball], group: str) -> list[int]:
    kinds = {"solid": ("solid",), "stripe": ("stripe",), "any": ("solid", "stripe")}[group]
    idx = [i for i, b in enumerate(balls) if b.kind in kinds]
    return idx or [i for i, b in enumerate(balls) if b.kind == "eight"]  # 내 공을 다 넣으면 8번


def _learned_bonus(cfg: dict, cat: str) -> float:
    """사용자가 실제로 친 샷의 이 카테고리 성공률이 쌓였으면 점수 보정 (shotlog.py 가 cfg['learn']['table'] 를 채움)."""
    lc = cfg.get("learn", {})
    made, tried = lc.get("table", {}).get(cat, (0, 0)) if lc.get("enabled") else (0, 0)
    if tried < lc.get("min_samples", 1):
        return 0.0
    return lc["w_learned"] * ((made + 1) / (tried + 2) - 0.5)  # 라플라스 평활: 적은 샘플에 과민하지 않게


def plan(balls: list[Ball], table: Table, group: str, cfg: dict) -> list[Shot]:
    p = cfg["planner"]
    cue_i = next((i for i, b in enumerate(balls) if b.kind == "cue"), None)
    if cue_i is None:
        return []
    L = table.long_side
    r = float(np.median([b.r for b in balls]))
    centers = np.array([b.pos for b in balls], np.float64)
    cue = centers[cue_i]
    cushions = cushion_segments(table.corners, table.pockets, r, p["corner_jaw_ratio"] * r, p["side_jaw_ratio"] * r)
    shots: list[Shot] = []
    for oi in targets(balls, group):
        obj = centers[oi]
        for k, (pocket, pdir) in enumerate(zip(table.pockets.astype(np.float64), table.pocket_dirs)):
            corner = k < 4
            routes = []  # (목적구를 보낼 방향 점, 목적구 경로). 같은 포켓이라도 입구 안 여러 점을 노려 봄
            tgts = pocket_targets(k, pocket, table.corners, p["corner_jaw_ratio"] * r, p["side_jaw_ratio"] * r)
            routes += [(tgt, (obj, tgt)) for tgt in tgts]
            if p["bank_shots"]:  # 뱅크는 입구 가운데만 (느림: 겨냥점마다 하면 계획 시간 3배)
                routes += bank_routes(obj, tgts[1], table.corners, table.pockets, r, p["max_banks"])
            for aim, path in routes:
                bank = len(path) - 2  # 쿠션 맞는 횟수
                pen = entry_penalty(entry_angle(path[-2], path[-1], pdir),
                                    p["corner_free_angle" if corner else "side_free_angle"],
                                    p["corner_max_angle" if corner else "side_max_angle"])
                if pen is None:
                    continue
                ghost = ghost_ball(obj, aim, r)
                cut = cut_angle(cue, ghost, obj, aim)
                if cut > p["max_cut_angle"]:
                    continue
                if cv2.pointPolygonTest(table.corners, (float(ghost[0]), float(ghost[1])), True) < r * 0.9:
                    continue  # 고스트볼 자리가 쿠션 속
                if path_blocked(cue, ghost, centers, r, exclude=(cue_i, oi)):
                    continue
                if any(path_blocked(s, e, centers, r, exclude=(oi,)) for s, e in zip(path, path[1:])):
                    continue
                if not reaches_pocket(path[-2], path[-1], cushions, r):
                    continue  # 공 두께가 쿠션이나 포켓 모서리(조)에 걸림
                d_cue = float(np.linalg.norm(ghost - cue))
                d_obj = sum(float(np.linalg.norm(e - s)) for s, e in zip(path, path[1:]))
                cos = float(np.cos(np.radians(cut)))
                score = (p["w_cut"] * cos - p["w_cue_dist"] * d_cue / L - p["w_obj_dist"] * d_obj / L
                         - p["w_pocket"] * pen - p["w_bank"] * bank)
                score += _learned_bonus(cfg, category(k, bank, cut))
                # 마찰 감속 일정 가정: 큐볼이 d_cue 굴러간 뒤 cos 만큼 속도를 넘겨 목적구가 d_obj 가야 함 → v² ∝ d_cue + d_obj/cos²
                # 쿠션에서 속도가 bank_speed_keep 배가 됨 → 그만큼 더 세게
                need = (d_cue + d_obj / max(cos, 0.2) ** 2 / p["bank_speed_keep"] ** (2 * bank)) * p["power_margin"]
                power = float(np.clip(np.sqrt(need / (p["full_power_distance_ratio"] * L)), p["min_power"], 1.0))
                shots.append(Shot(balls[oi].number, k, ghost, (cue, ghost), tuple(path), cut, score, power))
    best: dict[tuple, Shot] = {}  # 같은 (공, 포켓, 뱅크 여부) 는 겨냥점 중 최고 점수 하나만
    for s in shots:
        key = (s.number, s.pocket_index, len(s.obj_path))
        if key not in best or s.score > best[key].score:
            best[key] = s
    return sorted(best.values(), key=lambda s: -s.score)[: p["top_n"]]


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
