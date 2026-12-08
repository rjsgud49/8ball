"""프레임 공급: 화면(mss) 또는 samples/ 이미지. 둘 다 (이름, BGR 프레임)을 yield."""
from __future__ import annotations

import argparse
import ctypes
import re
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import mss
import numpy as np

from config import CONFIG_PATH, ROOT, load_config

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
Frame = tuple[str, np.ndarray]


def set_dpi_aware() -> None:
    # 125%/150% 배율에서도 mss 캡처 좌표와 (4단계) 오버레이 좌표가 같은 물리 픽셀이 되도록
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass


class FpsMeter:
    def __init__(self, alpha: float = 0.9) -> None:
        self.alpha, self.fps, self._t = alpha, 0.0, None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._t is not None:
            inst = 1.0 / max(now - self._t, 1e-6)
            self.fps = inst if self.fps == 0 else self.alpha * self.fps + (1 - self.alpha) * inst
        self._t = now
        return self.fps


class ScreenSource:
    """백그라운드 스레드가 계속 캡처 → read() 는 새 프레임을 받음. 캡처(~20ms)와 처리가 겹쳐서 FPS 가 오름."""
    live = True

    def __init__(self, region: list[int]) -> None:
        self.region = list(region)
        x, y, w, h = region
        self.mon = {"left": x, "top": y, "width": w, "height": h}
        self._frame: np.ndarray | None = None
        self._cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        with mss.mss() as sct:  # mss 핸들은 만든 스레드에서만 사용 가능
            while True:
                f = cv2.cvtColor(np.asarray(sct.grab(self.mon)), cv2.COLOR_BGRA2BGR)
                with self._cond:
                    self._frame = f
                    self._cond.notify_all()

    def read(self, wait: bool = True) -> np.ndarray | None:
        """새 프레임. wait=False 면 없을 때 None (Qt GUI 스레드는 막으면 안 됨: 화면 캡처가 창 응답을 기다리다 교착)."""
        with self._cond:
            if not wait and self._frame is None:
                return None
            if not self._cond.wait_for(lambda: self._frame is not None, timeout=3.0):
                raise RuntimeError("화면 캡처가 3초간 프레임을 못 받음 (캡처 영역이 화면 밖인지 확인)")
            f, self._frame = self._frame, None
        return f

    def __iter__(self) -> Iterator[Frame]:
        while True:
            yield "screen", self.read()


class FileSource:
    live = False

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        self.files = [p] if p.is_file() else sorted(f for f in p.glob("*") if f.suffix.lower() in IMG_EXT)
        if not self.files:
            raise FileNotFoundError(f"이미지가 없습니다: {p}  (png/jpg/bmp/webp 를 넣어주세요)")

    def __iter__(self) -> Iterator[Frame]:
        for f in self.files:
            img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)  # imread는 한글 경로 실패
            if img is None:
                print(f"[skip] 읽을 수 없음: {f.name}")
                continue
            yield f.name, img


def select_region(monitor: int = 1) -> list[int]:
    with mss.mss() as sct:
        mon = sct.monitors[monitor]
        shot = cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
    x, y, w, h = cv2.selectROI("drag table area, Enter=OK, c=cancel", shot, showCrosshair=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("영역 선택 취소됨")
    return [int(x + mon["left"]), int(y + mon["top"]), int(w), int(h)]


def find_cloth(img: np.ndarray, cfg: dict) -> tuple[list[int], list[int], list[int]] | None:
    """화면에서 테이블 천 찾기 → (프레임 기준 [x,y,w,h], hsv_lower, hsv_upper). config 색 먼저, 안 되면 가장 많은 채도 높은 색상."""
    from table import cloth_mask

    t = cfg["table"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    vivid = (hsv[..., 1] > 80) & (hsv[..., 2] > 60)
    cands = [(list(t["cloth_hsv_lower"]), list(t["cloth_hsv_upper"]))]
    hist = np.bincount(hsv[..., 0][vivid], minlength=180) if vivid.any() else np.zeros(180, int)
    for _ in range(4):  # 많은 색상 순으로 몇 개 시도 (1등은 보통 웹페이지 배경)
        h = int(np.argmax(hist))
        if hist[h] < 0.01 * vivid.size:
            break
        hist[max(h - 15, 0):h + 16] = 0
        # shortcut: 색상환 0/179 경계(빨간 천)는 안 다룸, 빨간 천이 나오면 hue wrap 처리 추가
        band = vivid & (np.abs(hsv[..., 0].astype(int) - h) <= 12)
        v_lo = max(60, int(np.median(hsv[..., 2][band]) * 0.75))  # 같은 색의 더 어두운 쿠션 제외
        cands.append(([max(h - 12, 0), 80, v_lo], [min(h + 12, 179), 255, 255]))
    H, W = img.shape[:2]
    for lo, hi in cands:
        mask = cloth_mask(img, {"table": {**t, "cloth_hsv_lower": lo, "cloth_hsv_upper": hi}})
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in sorted(range(1, len(stats)), key=lambda i: -stats[i][4])[:3]:
            x, y, w, h, area = stats[i]
            if area < 0.03 * mask.size:
                break
            touches_edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1  # 배경/바탕화면, 테이블은 화면 안쪽
            if not touches_edge and area >= 0.6 * w * h:  # 사각형으로 꽉 찬 덩어리만
                # 천 픽셀로 범위를 좁힘: 웹 게임 배경이 천과 색상 차 10 정도라 넓은 범위면 배경까지 붙음
                mh, ms, mv = np.median(hsv[labels == i], axis=0)
                lo = [int(max(mh - 6, 0)), int(ms * 0.6), int(mv * 0.75)]
                hi = [int(min(mh + 6, 179)), 255, int(min(mv * 1.2, 255))]  # 위쪽 V 제한 = 더 밝은 쿠션 제외
                return [int(x), int(y), int(w), int(h)], lo, hi
    return None


def save_region(region: list[int], path: Path = CONFIG_PATH) -> None:
    # yaml.dump 하면 주석이 날아가므로 region 줄만 교체
    text = path.read_text(encoding="utf-8")
    text, n = re.subn(r"(?m)^(\s*region:)[^#\n]*", rf"\g<1> {region}  ", text, count=1)
    if n != 1:
        raise ValueError("config.yaml 에 capture.region 줄이 없습니다")
    path.write_text(text, encoding="utf-8")


def open_source(spec: str, cfg: dict) -> ScreenSource | FileSource:
    if spec != "screen":
        return FileSource(spec)
    region = cfg["capture"]["region"]
    if not region:  # null = 모니터 전체를 캡처하고 테이블은 매 프레임 루프에서 자동으로 찾음 (창 이동도 따라감)
        with mss.mss() as sct:
            mon = sct.monitors[cfg["capture"]["monitor"]]
        region = [mon["left"], mon["top"], mon["width"], mon["height"]]
        cfg["capture"]["auto"] = True
        cfg["table"]["min_area_ratio"] = min(cfg["table"]["min_area_ratio"], 0.03)  # 전체 화면 중 테이블은 작음
    elif region == "drag":  # --reselect: 손으로 지정 후 config 에 고정
        region = select_region(cfg["capture"]["monitor"])
        save_region(region)
        cfg["capture"]["region"] = region
        print(f"캡처 영역 저장: {region}  (자동으로 되돌리려면 config 의 region 을 null 로)")
    return ScreenSource(region)


set_dpi_aware()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="캡처 데모: 프레임 표시 + FPS")
    ap.add_argument("--source", default="samples/", help="'screen' 또는 이미지 폴더/파일")
    ap.add_argument("--reselect", action="store_true", help="캡처 영역 다시 선택")
    args = ap.parse_args()
    cfg = load_config()
    if args.reselect:
        cfg["capture"]["region"] = "drag"
    src, fps = open_source(args.source, cfg), FpsMeter()
    for name, frame in src:
        cv2.putText(frame, f"{name} {frame.shape[1]}x{frame.shape[0]} {fps.tick():.0f}fps",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("capture", frame)
        if cv2.waitKey(1 if src.live else 0) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()
