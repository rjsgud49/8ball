"""YOLO 데이터셋 자동 생성: 2단계(Hough) 검출 결과를 라벨로 씀. 테이블 영역만 잘라서 저장.
  python yolo/make_dataset.py                    # 합성 이미지 config yolo.n_images 장
  python yolo/make_dataset.py --images shots/    # 내 스크린샷 폴더도 자동 라벨링해서 추가
라벨 품질 = Hough 결과 품질. 실제 스크린샷을 넣기 전에 debug_view 로 검출이 맞는지 먼저 확인할 것.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from balls import detect_balls  # noqa: E402
from capture import FileSource  # noqa: E402
from config import load_config  # noqa: E402
from sim.render import Layout, rack_balls, random_balls, render  # noqa: E402
from table import detect_table  # noqa: E402
from yolo import table_crop  # noqa: E402

OUT = ROOT / "yolo" / "data"


def label(frame: np.ndarray, cfg: dict) -> tuple[np.ndarray, list[str]] | None:
    hough = {**cfg, "balls": {**cfg["balls"], "detector": "hough"}}
    table = detect_table(frame, cfg)
    if table is None:
        return None
    balls = detect_balls(frame, table, hough)
    crop, ox, oy = table_crop(frame, table, cfg["balls"]["yolo_margin_ratio"])
    h, w = crop.shape[:2]
    rows = [f"{b.number} {(b.x - ox) / w:.6f} {(b.y - oy) / h:.6f} {2 * b.r / w:.6f} {2 * b.r / h:.6f}" for b in balls]
    return crop, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="추가로 자동 라벨링할 스크린샷 폴더")
    ap.add_argument("--n", type=int, help="합성 이미지 수 (기본: config yolo.n_images)")
    args = ap.parse_args()
    cfg = load_config()
    y = cfg["yolo"]
    shutil.rmtree(OUT, ignore_errors=True)
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    def frames():
        lay, n = Layout(), args.n or y["n_images"]
        for i in range(n):
            rng = np.random.default_rng(10_000 + i)
            specs = rack_balls(rng, lay) if rng.random() < y["rack_ratio"] else random_balls(rng, lay)
            yield f"syn_{i:05d}", render(specs, lay, seed=10_000 + i, noise=float(rng.uniform(1, 4)))
        if args.images:
            for name, img in FileSource(args.images):
                yield f"user_{Path(name).stem}", img

    rng, count, boxes = np.random.default_rng(0), 0, 0
    for name, frame in frames():
        res = label(frame, cfg)
        if res is None:
            print(f"[skip] 테이블 없음: {name}")
            continue
        crop, rows = res
        split = "val" if rng.random() < y["val_ratio"] else "train"
        cv2.imwrite(str(OUT / "images" / split / f"{name}.png"), crop)
        (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(rows), encoding="utf-8")
        count, boxes = count + 1, boxes + len(rows)
        if count % 50 == 0:
            print(f"{count}장...")
    names = "\n".join(f"  {i}: ball_{i}" for i in range(16))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8")
    print(f"{count}장, 공 {boxes}개 → {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
