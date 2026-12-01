"""프레임 1장 처리: table → balls → planner. 파일 모드(debug_view)와 화면 모드(main/overlay)가 공유."""
from __future__ import annotations

import numpy as np

from balls import Ball, BallSmoother, detect_balls
from planner import Shot, plan
from table import Table, detect_table


def analyze(frame: np.ndarray, cfg: dict, group: str, smoother: BallSmoother | None = None,
            table: Table | None = None) -> tuple[Table | None, list[Ball], list[Shot]]:
    """table 을 넘기면 테이블 검출을 건너뜀 (화면 모드에서 몇 프레임마다만 재검출)."""
    table = table or detect_table(frame, cfg)
    if table is None:
        return None, [], []
    balls = detect_balls(frame, table, cfg)
    if smoother is not None:
        balls = smoother.update(balls)
    return table, balls, plan(balls, table, group, cfg)
