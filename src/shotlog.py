"""사용자가 치는 샷을 지켜보고 기록 → 추천 샷 종류별 실제 성공률을 학습해 planner 점수에 반영.
샷 1회 = 공이 멈춰 있다가(stable) 움직이고 다시 멈춤. 멈춘 상태끼리 비교해서 무슨 일이 있었는지 판단."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from balls import Ball
from config import ROOT
from planner import Shot, category


def _snap(balls: list[Ball]) -> list[list]:
    return [[round(b.x, 1), round(b.y, 1), round(b.r, 1), b.kind, b.number] for b in balls]


def _shot_dict(top: Shot) -> dict:
    return {"number": top.number, "pocket": top.pocket_index, "cut": round(top.cut, 1),
            "bank": len(top.obj_path) - 2, "power": round(top.power, 2),
            "target": [round(float(v), 1) for v in top.obj_path[0]],
            "category": category(top.pocket_index, len(top.obj_path) > 2, top.cut)}


def judge(before: list[list], after: list[list], shot: dict) -> dict:
    """멈춘 두 상태 + 친 시점의 추천 샷 → 추천 공을 쳤는지(followed), 들어갔는지(potted), 스크래치인지."""
    r = float(np.median([b[2] for b in before])) if before else 10.0
    tx, ty = shot["target"]
    after_xy = np.array([[b[0], b[1]] for b in after]).reshape(-1, 2)
    # 같은 번호의 공이 그 자리에 있어야 "그대로" (정면 샷이면 큐볼이 목적구 자리로 굴러가 멈춤)
    near = np.linalg.norm(after_xy - (tx, ty), axis=1) < r if len(after_xy) else np.zeros(0, bool)
    target_stayed = any(b[4] == shot["number"] for b, n in zip(after, near) if n)
    nums_before, nums_after = Counter(b[4] for b in before), Counter(b[4] for b in after)
    potted = (not target_stayed and len(after) < len(before)
              and nums_after[shot["number"]] < nums_before[shot["number"]])
    return {"followed": not target_stayed, "potted": bool(potted),
            "scratch": not any(b[3] == "cue" for b in after)}


def success_table(records: list[dict]) -> dict[str, list[int]]:
    """추천대로 친 샷만: 카테고리 → [성공, 시도]."""
    out: dict[str, list[int]] = {}
    for rec in records:
        if rec["result"]["followed"] and rec.get("my_turn") is not False:  # 상대(봇) 샷은 학습에서 제외
            c = out.setdefault(rec["shot"]["category"], [0, 0])
            c[0] += rec["result"]["potted"]
            c[1] += 1
    return out


class ShotRecorder:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        lc = cfg["learn"]
        self.path = ROOT / lc["log_path"]
        self.stable_frames = lc["stable_frames"]
        self.records = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()] \
            if self.path.exists() else []
        for rec in self.records:  # 판정 규칙이 바뀌어도 예전 기록에 같은 규칙 적용
            rec["result"] = judge(rec["before"], rec["after"], rec["shot"])
        self.prev: np.ndarray | None = None
        self.still = 0
        self.rest: tuple[list, dict | None] | None = None  # 마지막으로 멈춰 있던 상태 (공, 그때 1순위 샷)
        self.turn: bool | None = None  # 멈춰 있는 동안 마지막으로 본 차례 (= 친 사람). 게임은 공이 멈춘 뒤 차례를 넘김
        self._publish()

    def _publish(self) -> None:
        self.cfg["learn"]["table"] = success_table(self.records)
        self.cfg["learn"]["n"] = len(self.records)

    def reset(self) -> None:  # 테이블을 놓침 (창 전환 등) → 이어지는 상태 비교 금지
        self.prev, self.still, self.rest = None, 0, None

    def update(self, balls: list[Ball], shots: list[Shot], my_turn: bool | None = None) -> dict | None:
        """매 프레임. 샷 하나가 끝나 기록되면 그 기록을 반환. my_turn: HUD 로 본 지금 차례 (모르면 None)."""
        pos = np.array([b.pos for b in balls], np.float64).reshape(-1, 2)
        same = self.prev is not None and len(pos) == len(self.prev) and \
            (len(pos) == 0 or np.abs(np.sort(pos, axis=0) - np.sort(self.prev, axis=0)).max() < 1.5)
        self.prev = pos
        self.still = self.still + 1 if same else 0
        if self.still >= self.stable_frames and my_turn is not None:
            self.turn = my_turn
        if self.still != self.stable_frames or not balls:
            return None
        snap = _snap(balls)
        shot = _shot_dict(shots[0]) if shots else None
        rec = None
        if self.rest is not None and self.rest[1] is not None and self._moved(self.rest[0], snap):
            before, s = self.rest
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "before": before, "after": snap, "shot": s,
                   "my_turn": self.turn, "result": judge(before, snap, s)}
            self.records.append(rec)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._publish()
        self.rest = (snap, shot)
        self.turn = my_turn
        return rec

    def set_top(self, top: Shot | None) -> None:
        """멈춘 뒤 1순위 샷이 바뀜 (시뮬이 안 들어가는 샷을 걸러냄) → 화면에 보이는 샷을 기준으로 판정."""
        if self.rest is not None:
            self.rest = (self.rest[0], _shot_dict(top) if top else None)

    @staticmethod
    def _moved(before: list, after: list) -> bool:
        """멈춘 두 상태 사이에 실제로 샷이 있었나: 큐볼이 빠졌거나, 큐볼이 반지름 이상 움직이고 다른 공도 움직였/빠졌음.
        큐볼이 그대로면 공 하나 깜빡임(조준선/큐대가 가림)일 뿐이고, 큐볼만 옮겨졌으면 프리볼 배치."""
        cb, ca = [p for p in before if p[3] == "cue"], [p for p in after if p[3] == "cue"]
        if not cb:
            return False
        if not ca:
            return True
        r = float(np.median([p[2] for p in before]))
        if np.hypot(cb[0][0] - ca[0][0], cb[0][1] - ca[0][1]) <= r:
            return False
        a = np.array([p[:2] for p in before if p[3] != "cue"]).reshape(-1, 2)
        b = np.array([p[:2] for p in after if p[3] != "cue"]).reshape(-1, 2)
        if len(a) == 0:
            return False
        if len(b) == 0:
            return True
        return bool((np.linalg.norm(a[:, None] - b[None], axis=2).min(axis=1) > r).any())

def summary(cfg: dict) -> str:
    lc = cfg["learn"]
    table = lc.get("table", {})
    tried = sum(v[1] for v in table.values())
    made = sum(v[0] for v in table.values())
    rate = f"{made / tried:.0%}" if tried else "-"
    return f"기록 {lc.get('n', 0)}샷 · 추천대로 {tried}샷 중 {made}개 성공 ({rate})"


if __name__ == "__main__":  # python src/shotlog.py : 카테고리별 성공률
    from config import load_config

    cfg = load_config()
    rec = ShotRecorder(cfg)
    print(summary(cfg))
    for k, (s, n) in sorted(cfg["learn"]["table"].items()):
        pocket, bank, cut = k.split("|")
        print(f"  {pocket:6s} {'직접' if bank == '0' else bank + '뱅크'}  커트 {int(cut) * 15:2d}~{int(cut) * 15 + 15}°  {s}/{n}  ({s / n:.0%})")
