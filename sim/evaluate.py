"""평가.
  python sim/evaluate.py vision            # samples/*.json 정답 대비 공 검출/분류 정확도
  python sim/evaluate.py shots --n 200     # 무작위 배치 → 비전 → planner → 물리 시뮬로 1순위 샷 성공률
  python sim/evaluate.py shots --truth     # 비전 대신 정답 좌표 사용 (planner/물리만 평가)
  --detector hough|yolo                     # 공 검출기 선택 (기본: config)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from balls import Ball, detect_balls  # noqa: E402
from config import load_config  # noqa: E402
from table import detect_table  # noqa: E402


def match(truth: list[dict], found: list[Ball], r: float) -> dict:
    """정답-검출 매칭 (0.5r 이내). 반환: tp, fn, fp, 번호/종류 맞은 수"""
    used, tp, num_ok, kind_ok = set(), 0, 0, 0
    for t in truth:
        d = [np.hypot(b.x - t["x"], b.y - t["y"]) if i not in used else np.inf for i, b in enumerate(found)]
        if not d or min(d) > 0.5 * r:
            continue
        i = int(np.argmin(d))
        used.add(i)
        tp += 1
        n = t["number"]
        kind = "cue" if n == 0 else "eight" if n == 8 else "solid" if n < 8 else "stripe"
        num_ok += found[i].number == n
        kind_ok += found[i].kind == kind
    return {"tp": tp, "fn": len(truth) - tp, "fp": len(found) - tp, "num_ok": num_ok, "kind_ok": kind_ok}


def eval_image(img: np.ndarray, truth: dict, cfg: dict) -> dict:
    table = detect_table(img, cfg)
    if not truth["table"]:
        return {"tp": 0, "fn": 0, "fp": 0, "num_ok": 0, "kind_ok": 0, "table_ok": table is None}
    if table is None:
        return {"tp": 0, "fn": len(truth["balls"]), "fp": 0, "num_ok": 0, "kind_ok": 0, "table_ok": False}
    pocket_err = float(np.linalg.norm(table.pockets - np.array(truth["pockets"]), axis=1).max())
    res = match(truth["balls"], detect_balls(img, table, cfg), truth["r"])
    return {**res, "table_ok": pocket_err < truth["r"], "pocket_err": pocket_err}


def summarize(rows: list[dict]) -> dict:
    s = {k: sum(r[k] for r in rows) for k in ("tp", "fn", "fp", "num_ok", "kind_ok", "table_ok")}
    tp = max(s["tp"], 1)
    return {"recall": s["tp"] / max(s["tp"] + s["fn"], 1), "precision": s["tp"] / max(s["tp"] + s["fp"], 1),
            "number_acc": s["num_ok"] / tp, "kind_acc": s["kind_ok"] / tp, "table_acc": s["table_ok"] / len(rows)}


def vision(samples: Path, cfg: dict) -> dict:
    rows = []
    for js in sorted(samples.glob("*.json")):
        img = cv2.imread(str(js.with_suffix(".png")))
        row = eval_image(img, json.loads(js.read_text(encoding="utf-8")), cfg)
        rows.append(row)
        print(f"{js.stem:10s} tp={row['tp']:2d} fn={row['fn']} fp={row['fp']} 번호OK={row['num_ok']:2d} "
              f"테이블={'OK' if row['table_ok'] else 'FAIL'}" + (f" 포켓오차={row['pocket_err']:.1f}px" if "pocket_err" in row else ""))
    return summarize(rows)


def shots(n: int, truth_mode: bool, cfg: dict, seed: int = 1000) -> dict:
    from planner import plan
    from sim.physics import simulate_shot
    from sim.render import Layout, random_balls, render

    lay, rng = Layout(), np.random.default_rng(seed)
    bins = [0, 15, 30, 45, 90]
    stats = {"tried": 0, "no_shot": 0, "ok": 0, "by_cut": {b: [0, 0] for b in bins[:-1]}}
    for i in range(n):
        specs = random_balls(rng, lay)
        img = render(specs, lay, seed=seed + i)
        table = detect_table(img, cfg)
        if table is None:
            stats["no_shot"] += 1
            continue
        if truth_mode:
            balls = [Ball(x, y, lay.r, "cue" if k == 0 else "eight" if k == 8 else "solid" if k < 8 else "stripe", k, 1.0)
                     for x, y, k in specs]
        else:
            balls = detect_balls(img, table, cfg)
        top = plan(balls, table, "any", cfg)
        if not top:
            stats["no_shot"] += 1
            continue
        s = top[0]
        ok = simulate_shot(specs, lay, s.cue_path[1] - s.cue_path[0], s.power, s.number, s.obj_path[-1], cfg)
        stats["tried"] += 1
        stats["ok"] += ok
        b = max(x for x in bins[:-1] if s.cut >= x)
        stats["by_cut"][b][0] += ok
        stats["by_cut"][b][1] += 1
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["vision", "shots"])
    ap.add_argument("--samples", default=str(ROOT / "samples"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--truth", action="store_true")
    ap.add_argument("--detector", choices=["hough", "yolo"])
    args = ap.parse_args()
    cfg = load_config()
    if args.detector:
        cfg["balls"]["detector"] = args.detector
    if args.mode == "vision":
        print({k: round(v, 3) for k, v in vision(Path(args.samples), cfg).items()})
    else:
        st = shots(args.n, args.truth, cfg)
        print(f"샷 시도 {st['tried']}, 성공 {st['ok']} ({st['ok'] / max(st['tried'], 1):.1%}), 샷 없음 {st['no_shot']}")
        for b, (ok, tot) in st["by_cut"].items():
            print(f"  커트각 {b:2d}°+ : {ok}/{tot}" + (f" ({ok / tot:.0%})" if tot else ""))
