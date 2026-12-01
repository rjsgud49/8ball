"""6단계: YOLOv8 ONNX 공 검출기 (onnxruntime). 클래스 = 공 번호 0~15 (0 = 큐볼).
테이블 bounding rect 만 잘라서 모델 입력 크기에 맞춤 → 공이 작아지지 않고 연산도 적음."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from config import ROOT
from table import Table


def table_crop(frame: np.ndarray, table: Table, margin_ratio: float) -> tuple[np.ndarray, int, int]:
    x, y, w, h = cv2.boundingRect(table.mask)
    m = int(margin_ratio * table.long_side)
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, frame.shape[1]), min(y + h + m, frame.shape[0])
    return frame[y0:y1, x0:x1], x0, y0


@lru_cache(maxsize=2)
def _session(path: str):
    import onnxruntime as ort

    p = ROOT / path
    if not p.exists():
        raise FileNotFoundError(f"{p} 없음. python yolo/make_dataset.py → python yolo/train.py 로 만들거나 detector: hough 로")
    return ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])


def yolo_detect(frame: np.ndarray, table: Table, cfg: dict) -> list[tuple[float, float, float, int, float]]:
    """[(cx, cy, r, 번호, 신뢰도)] 프레임 좌표."""
    b = cfg["balls"]
    sess = _session(b["yolo_model"])
    inp = sess.get_inputs()[0]
    H, W = inp.shape[2:]
    crop, ox, oy = table_crop(frame, table, b["yolo_margin_ratio"])
    s = min(W / crop.shape[1], H / crop.shape[0])
    nw, nh = round(crop.shape[1] * s), round(crop.shape[0] * s)
    canvas = np.full((H, W, 3), 114, np.uint8)  # 왼쪽 위에 붙여서 패딩 (완전 합성곱이라 위치 무관)
    canvas[:nh, :nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    blob = np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1)[None], np.float32) / 255.0
    pred = sess.run(None, {inp.name: blob})[0][0].T  # (N, 4 + 클래스 수): cx, cy, w, h, 점수들
    cls = pred[:, 4:].argmax(1)
    conf = pred[np.arange(len(pred)), 4 + cls]
    keep = conf > b["yolo_conf"]
    pred, cls, conf = pred[keep], cls[keep], conf[keep]
    if not len(pred):
        return []
    boxes = np.c_[pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2, pred[:, 2], pred[:, 3]]
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), b["yolo_conf"], b["yolo_iou"])  # 클래스 무관 NMS: 한 자리에 공 하나
    return [(float(pred[i, 0] / s + ox), float(pred[i, 1] / s + oy), float((pred[i, 2] + pred[i, 3]) / 4 / s),
             int(cls[i]), float(conf[i])) for i in np.array(idx).reshape(-1)]
