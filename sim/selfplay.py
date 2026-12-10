"""스핀 시뮬 자가 대국으로 planner 설정 학습.
무작위 배치에서 1순위 샷을 실수(조준 ±noise_deg, 파워 ±noise_power)를 섞어 계속 쳐서 연속으로 넣은 공 수(런아웃)를 점수로,
설정값을 하나씩 올리고/내려 보며 점수가 오르면 채택 (좌표 탐색). 학습 배치와 다른 검증 배치에서 최종 확인.
  python sim/selfplay.py              # 현재 설정 점수
  python sim/selfplay.py --tune       # 학습 → out/tuned.json (+ --apply 면 config.yaml planner 값 교체)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from balls import Ball  # noqa: E402
from config import CONFIG_PATH, load_config  # noqa: E402
from planner import plan  # noqa: E402
from sim.render import Layout, random_balls  # noqa: E402
from sim.spin import Params, SpinSim  # noqa: E402
from table import Table  # noqa: E402

# (planner 키, 한 번에 바꿀 폭, 곱셈 여부, 최솟값, 최댓값)
KNOBS = [("w_cut", 0.2, False, 0.0, 3.0), ("w_cue_dist", 0.1, False, 0.0, 2.0), ("w_obj_dist", 0.1, False, 0.0, 2.0),
         ("w_pocket", 0.1, False, 0.0, 2.0), ("w_bank", 0.1, False, 0.0, 2.0), ("max_cut_angle", 5, False, 30, 85),
         ("corner_max_angle", 5, False, 30, 80), ("side_max_angle", 5, False, 20, 80),
         ("full_power_distance_ratio", 1.5, True, 1.0, 200.0), ("power_margin", 1.2, True, 1.0, 4.0)]


def _kind(n: int) -> str:
    return "cue" if n == 0 else "eight" if n == 8 else "solid" if n < 8 else "stripe"


def lay_table(lay: Layout) -> Table:
    x0, y0, x1, y1 = lay.play
    s = 0.7071
    return Table(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), lay.pockets.astype(np.float32),
                 np.zeros((1, 1), np.uint8),
                 np.array([[-s, -s], [s, -s], [s, s], [-s, s], [0, -1], [0, 1]], np.float32))


def run_out(pos: dict[int, tuple], lay: Layout, table: Table, cfg: dict, rng: np.random.Generator,
            noise_deg: float, noise_power: float, max_shots: int = 8) -> int:
    """오픈 테이블에서 1순위 샷을 연속으로: 들어간 공 수 (빗나감/스크래치/다른 공 먼저 맞힘이면 끝)."""
    prm = Params.from_cfg(cfg)
    made = 0
    for _ in range(max_shots):
        balls = [Ball(x, y, lay.r, _kind(n), n, 1.0) for n, (x, y) in pos.items()]
        shots = plan(balls, table, "any", cfg)
        if 0 not in pos or not shots:
            break
        s = shots[0]
        d = s.cue_path[1] - s.cue_path[0]
        a = np.radians(rng.normal(0, noise_deg))
        d = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)])
        sim = SpinSim(dict(pos), table.corners, table.pockets, lay.r, prm)
        sim.strike(d, float(np.clip(s.power * (1 + rng.normal(0, noise_power)), 0.02, 1.0)))
        sim.run()
        if sim.first_hit != s.number or s.number not in sim.potted or 0 in sim.potted:
            break
        made += 1
        pos = {n: tuple(p) for n, p in sim.positions().items()}
    return made


def score(cfg: dict, seeds: list[int], noise_deg: float = 0.3, noise_power: float = 0.05) -> float:
    lay = Layout()
    table = lay_table(lay)
    total = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pos = {n: (x, y) for x, y, n in random_balls(rng, lay)}
        total += run_out(pos, lay, table, cfg, rng, noise_deg, noise_power)
    return total / len(seeds)


def tune(cfg: dict, train: list[int], rounds: int = 3) -> tuple[dict, float]:
    cfg = copy.deepcopy(cfg)
    best = score(cfg, train)
    print(f"시작: 평균 런아웃 {best:.2f}개", flush=True)
    steps = {k: s for k, s, *_ in KNOBS}
    for rnd in range(rounds):
        for key, _, mult, lo, hi in KNOBS:
            for sign in (1, -1):
                trial = copy.deepcopy(cfg)
                v = cfg["planner"][key]
                nv = v * steps[key] ** sign if mult else v + sign * steps[key]
                trial["planner"][key] = type(v)(np.clip(nv, lo, hi))
                if trial["planner"][key] == v:
                    continue
                sc = score(trial, train)
                if sc > best + 1e-9:
                    cfg, best = trial, sc
                    print(f"  라운드 {rnd + 1}: {key} {v} → {trial['planner'][key]}  런아웃 {sc:.2f}", flush=True)
                    break
        steps = {k: (s ** 0.5 if mult else s / 2) for (k, _, mult, *_), s in zip(KNOBS, steps.values())}
    return cfg, best


def apply_to_config(planner: dict, path: Path = CONFIG_PATH) -> None:
    """주석을 지키며 planner 섹션의 값만 교체."""
    text = path.read_text(encoding="utf-8")
    for key, v in planner.items():
        text = re.sub(rf"(?m)^(  {key}:\s*)[^#\n]*?(\s*(#.*)?)$", lambda m: f"{m.group(1)}{v}{m.group(2)}", text, count=1)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--apply", action="store_true", help="검증 배치에서 나아졌으면 config.yaml 에 반영")
    ap.add_argument("--n", type=int, default=40, help="학습/검증 배치 수")
    args = ap.parse_args()
    cfg = load_config()
    train, hold = list(range(args.n)), list(range(10_000, 10_000 + args.n))
    t0 = time.time()
    if not args.tune:
        print(f"평균 런아웃 {score(cfg, hold):.2f}개 ({time.time() - t0:.0f}s)")
        sys.exit()
    tuned, tr = tune(cfg, train)
    before, after = score(cfg, hold), score(tuned, hold)
    changed = {k: tuned["planner"][k] for k, *_ in KNOBS if tuned["planner"][k] != cfg["planner"][k]}
    print(f"학습 {tr:.2f} / 검증: 전 {before:.2f} → 후 {after:.2f}  바뀐 값 {changed}  ({time.time() - t0:.0f}s)")
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "out" / "tuned.json").write_text(json.dumps({"before": before, "after": after, "changed": changed},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    if args.apply and after > before and changed:
        apply_to_config(changed)
        print("config.yaml planner 에 반영함")
