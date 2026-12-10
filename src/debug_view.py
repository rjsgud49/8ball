"""검출 + 샷 결과 시각화 (cv2 창 또는 이미지 저장).
키: 아무 키/Space = 다음, m = 천 마스크, l = 공 라벨, g = 내 그룹 전환, q/Esc = 종료."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from balls import Ball, BallSmoother
from capture import FpsMeter, open_source
from config import load_config
from pipeline import analyze
from planner import GROUPS, Shot
from table import Table, cloth_mask

FONT = cv2.FONT_HERSHEY_SIMPLEX
KIND_COLOR = {"cue": (255, 255, 255), "eight": (80, 80, 80), "solid": (0, 200, 255), "stripe": (255, 0, 255)}


def _pt(p) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def draw(img: np.ndarray, table: Table | None, balls: list[Ball], shots: list[Shot], labels: bool = True) -> np.ndarray:
    out = img.copy()
    if table is None:
        cv2.putText(out, "NO TABLE", (10, 60), FONT, 1.0, (0, 0, 255), 2)
        return out
    cv2.polylines(out, [table.corners.astype(np.int32)], True, (0, 255, 0), 1)
    pr = max(4, int(table.long_side * 0.015))
    for i, p in enumerate(table.pockets):
        cv2.circle(out, _pt(p), pr, (0, 0, 255), 2)
        cv2.putText(out, str(i), (_pt(p)[0] + pr, _pt(p)[1] - pr), FONT, 0.5, (0, 0, 255), 1)
    for rank, s in reversed(list(enumerate(shots))):
        col, th = ((0, 255, 0), 3) if rank == 0 else ((0, 160, 0), 1)
        cv2.line(out, _pt(s.cue_path[0]), _pt(s.cue_path[1]), col, th, cv2.LINE_AA)
        cv2.polylines(out, [np.array([_pt(q) for q in s.obj_path], np.int32)], False, col, th, cv2.LINE_AA)
        cv2.circle(out, _pt(s.ghost), int(balls[0].r if balls else 10), col, th, cv2.LINE_AA)
        if rank == 0:
            cv2.putText(out, f"#{s.number} cut {s.cut:.0f}deg power {s.power:.0%}", (_pt(s.ghost)[0] + 15, _pt(s.ghost)[1] - 15),
                        FONT, 0.55, (0, 255, 0), 2)
    if labels:
        for b in balls:
            cv2.circle(out, _pt(b.pos), int(b.r) + 2, KIND_COLOR[b.kind], 1)
            cv2.putText(out, str(b.number), (int(b.x - b.r), int(b.y - b.r - 2)), FONT, 0.4, KIND_COLOR[b.kind], 1)
    return out


def run(source: str, cfg: dict, group: str, save: str | None = None, gui: bool = True) -> None:
    src, fps = open_source(source, cfg), FpsMeter()
    smoother = BallSmoother(cfg["balls"]["smooth_frames"]) if src.live else None
    out_dir = Path(save) if save else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    show_mask, labels = False, True
    for name, frame in src:
        t0 = time.perf_counter()
        table, balls, shots = analyze(frame, cfg, group, smoother)
        ms = (time.perf_counter() - t0) * 1000
        status = f"{name}  group={group}  {ms:.0f}ms" + (f"  {fps.tick():.0f}fps" if src.live else "")
        if not src.live:
            best = f"{shots[0].number}->pocket{shots[0].pocket_index} cut {shots[0].cut:.0f} power {shots[0].power:.0%}" if shots else "-"
            print(f"{name}: table={'OK' if table else 'NONE'} balls={len(balls)} best={best} ({ms:.0f}ms)")
        while True:
            vis = draw(frame, table, balls, shots, labels)
            cv2.putText(vis, status, (10, 22), FONT, 0.6, (0, 255, 255), 2)
            if out_dir and not src.live:
                cv2.imwrite(str(out_dir / f"{Path(name).stem}_debug.png"), vis)
            if not gui:
                break
            cv2.imshow("debug", cv2.cvtColor(cloth_mask(frame, cfg), cv2.COLOR_GRAY2BGR) if show_mask else vis)
            key = cv2.waitKey(1 if src.live else 0) & 0xFF
            if key in (ord("q"), 27):
                cv2.destroyAllWindows()
                return
            redraw = {ord("m"), ord("l"), ord("g")}
            if key == ord("m"):
                show_mask = not show_mask
            elif key == ord("l"):
                labels = not labels
            elif key == ord("g"):
                group = GROUPS[(GROUPS.index(group) + 1) % len(GROUPS)]
                _, _, shots = analyze(frame, cfg, group)
                status = f"{name}  group={group}"
            if src.live or key not in redraw:
                break
    if gui:
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="samples/", help="'screen' 또는 이미지 폴더/파일")
    ap.add_argument("--group", choices=GROUPS, help="내 공 그룹 (기본: config planner.group)")
    ap.add_argument("--save", metavar="DIR", help="결과 이미지 저장 (창 없이 확인할 때)")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    run(args.source, cfg, args.group or cfg["planner"]["group"], args.save, not args.no_gui)


if __name__ == "__main__":
    main()
