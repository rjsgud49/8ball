"""samples/ 에 합성 스크린샷 + 정답 JSON 생성.  python sim/make_samples.py [--n 8]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sim.render import Layout, rack_balls, random_balls, render, render_menu  # noqa: E402


def write(out: Path, name: str, img: np.ndarray, truth: dict) -> None:
    cv2.imwrite(str(out / f"{name}.png"), img)
    (out / f"{name}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")


def truth_of(balls, lay: Layout) -> dict:
    return {"table": True, "r": lay.r, "pockets": lay.pockets.tolist(),
            "balls": [{"x": x, "y": y, "number": n} for x, y, n in balls]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "samples"))
    args = ap.parse_args()
    out, lay = Path(args.out), Layout()
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        rng = np.random.default_rng(i)
        balls = random_balls(rng, lay)
        write(out, f"sample_{i + 1:02d}", render(balls, lay, seed=i), truth_of(balls, lay))
    balls = rack_balls(np.random.default_rng(100), lay)
    write(out, "rack", render(balls, lay, seed=100), truth_of(balls, lay))
    write(out, "menu", render_menu(lay), {"table": False, "balls": []})
    print(f"{args.n + 2}장 생성 → {out}")
