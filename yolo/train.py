"""YOLOv8n 학습 → ONNX 변환 → models/balls.onnx.  python yolo/train.py [--epochs N]
GPU(CUDA) 있으면 자동 사용, 없으면 CPU (16코어 기준 40 epoch 약 수십 분)."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from config import load_config  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    y = cfg["yolo"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=y["epochs"])
    ap.add_argument("--resume", action="store_true", help="중단된 학습을 last.pt 부터 이어서")
    args = ap.parse_args()
    data = ROOT / "yolo" / "data" / "data.yaml"
    if not data.exists():
        raise SystemExit("데이터셋 없음: 먼저 python yolo/make_dataset.py")
    weights = ROOT / "yolo" / "runs" / "balls" / "weights"
    if args.resume:
        YOLO(str(weights / "last.pt")).train(resume=True)  # 저장된 학습 설정 그대로 이어감
    else:
        YOLO(y["weights"]).train(data=str(data), imgsz=y["imgsz"], epochs=args.epochs, batch=y["batch"],
                                 device=0 if torch.cuda.is_available() else "cpu", workers=4,
                                 project=str(ROOT / "yolo" / "runs"), name="balls", exist_ok=True,
                                 degrees=0.0, scale=0.2, mosaic=1.0, fliplr=0.5, hsv_h=0.01, plots=False)  # 색 = 번호라 색조 증강은 약하게
    best = weights / "best.pt"
    onnx = Path(YOLO(str(best)).export(format="onnx", imgsz=y["export_hw"], simplify=True))
    dst = ROOT / cfg["balls"]["yolo_model"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, dst)
    print(f"→ {dst}  (config balls.detector: yolo 로 사용)")
