"""렌더러로 만든 정답 있는 이미지로 공 검출/분류 정확도 회귀 테스트."""
import numpy as np

from config import load_config
from sim.evaluate import eval_image, summarize
from sim.render import Layout, rack_balls, random_balls, render, render_menu


def truth(balls, lay):
    return {"table": True, "r": lay.r, "pockets": lay.pockets.tolist(),
            "balls": [{"x": x, "y": y, "number": n} for x, y, n in balls]}


def test_detection_and_classification_accuracy():
    cfg, lay = load_config(), Layout()
    rows = []
    for i in range(12):
        b = random_balls(np.random.default_rng(300 + i), lay)
        rows.append(eval_image(render(b, lay, seed=300 + i), truth(b, lay), cfg))
    b = rack_balls(np.random.default_rng(1), lay)
    rows.append(eval_image(render(b, lay, seed=1), truth(b, lay), cfg))
    s = summarize(rows)
    assert s["table_acc"] == 1.0
    assert s["recall"] >= 0.98 and s["precision"] >= 0.98
    assert s["number_acc"] >= 0.97 and s["kind_acc"] >= 0.98


def test_menu_has_no_table():
    assert eval_image(render_menu(), {"table": False, "balls": []}, load_config())["table_ok"]


def test_smoother_reduces_jitter():
    from balls import Ball, BallSmoother
    rng = np.random.default_rng(0)
    sm = BallSmoother(5)
    for _ in range(10):
        out = sm.update([Ball(100 + rng.normal(0, 1), 100 + rng.normal(0, 1), 12, "cue", 0, 1)])
    assert abs(out[0].x - 100) < 1.0
    moved = sm.update([Ball(200, 100, 12, "cue", 0, 1)])[0]  # 크게 움직이면 히스토리 리셋 → 바로 따라감
    assert moved.x == 200
