"""검출 결과 시각화. 파일 모드: 아무 키 = 다음, m = 천 마스크 보기, q/Esc = 종료."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from capture import FpsMeter, open_source
from config import load_config
from table import Table, cloth_mask, detect_table

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_table(img: np.ndarray, table: Table | None) -> np.ndarray:
    out = img.copy()
    if table is None:
        cv2.putText(out, "NO TABLE", (10, 60), FONT, 1.0, (0, 0, 255), 2)
        return out
    cv2.polylines(out, [table.corners.astype(np.int32)], True, (0, 255, 0), 2)
    r = max(4, int(table.long_side * 0.015))
    for i, (x, y) in enumerate(table.pockets.astype(int)):
        cv2.circle(out, (x, y), r, (0, 0, 255), 2)
        cv2.putText(out, str(i), (x + r, y - r), FONT, 0.6, (0, 0, 255), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="samples/", help="'screen' 또는 이미지 폴더/파일")
    ap.add_argument("--save", metavar="DIR", help="결과 이미지를 저장 (창 없이 확인할 때)")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    src, fps = open_source(args.source, cfg), FpsMeter()
    save = Path(args.save) if args.save else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    show_mask = False
    for name, frame in src:
        table = detect_table(frame, cfg)
        vis = draw_table(frame, table)
        cv2.putText(vis, f"{name}  {fps.tick():.0f}fps" if src.live else name, (10, 25), FONT, 0.7, (0, 255, 255), 2)
        if save and not src.live:
            cv2.imwrite(str(save / f"{Path(name).stem}_debug.png"), vis)
            print(f"{name}: {'OK' if table else 'NO TABLE'}")
        if args.no_gui:
            continue
        while True:
            cv2.imshow("debug", cv2.cvtColor(cloth_mask(frame, cfg), cv2.COLOR_GRAY2BGR) if show_mask else vis)
            key = cv2.waitKey(1 if src.live else 0) & 0xFF
            if key in (ord("q"), 27):
                cv2.destroyAllWindows()
                return
            if key == ord("m"):
                show_mask = not show_mask
                if not src.live:
                    continue  # 같은 이미지 다시 표시
            break
    if not args.no_gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
