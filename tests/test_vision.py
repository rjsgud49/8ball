"""렌더러로 만든 정답 있는 이미지로 공 검출/분류 정확도 회귀 테스트."""
import numpy as np
import pytest

from config import ROOT, load_config
from sim.evaluate import eval_image, summarize
from sim.render import Layout, rack_balls, random_balls, render, render_menu


def truth(balls, lay):
    return {"table": True, "r": lay.r, "pockets": lay.pockets.tolist(),
            "balls": [{"x": x, "y": y, "number": n} for x, y, n in balls]}


@pytest.mark.parametrize("detector", ["hough", "yolo"])
def test_detection_and_classification_accuracy(detector):
    cfg, lay = load_config(), Layout()
    if detector == "yolo" and not (ROOT / cfg["balls"]["yolo_model"]).exists():
        pytest.skip("models/balls.onnx 없음 (yolo/train.py)")
    cfg["balls"]["detector"] = detector
    rows = []
    for i in range(12):
        b = random_balls(np.random.default_rng(300 + i), lay)
        rows.append(eval_image(render(b, lay, seed=300 + i), truth(b, lay), cfg))
    b = rack_balls(np.random.default_rng(1), lay)
    rows.append(eval_image(render(b, lay, seed=1), truth(b, lay), cfg))
    s = summarize(rows)
    assert s["table_acc"] == 1.0
    # 기준 = 측정값보다 약간 낮게: Hough 100%/100%, YOLO(25 epoch) 랙에서 일부 놓침 → recall 97%, 번호 94%
    lo = {"hough": (0.98, 0.97), "yolo": (0.93, 0.90)}[detector]
    assert s["recall"] >= lo[0] and s["precision"] >= 0.98
    assert s["number_acc"] >= lo[1] and s["kind_acc"] >= 0.95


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


def test_smoother_many_balls_moving():
    # 회귀: 공 2개 이상 추적 중 remove(==) 가 numpy 배열 비교로 ValueError
    from balls import Ball, BallSmoother

    sm = BallSmoother(5)
    for i, dx in enumerate([0, 1, 2, 30]):
        bs = [Ball(100.0 + dx, 100.0, 10.0, "solid", 1, 1.0), Ball(300.0 - dx, 200.0, 10.0, "stripe", 9, 1.0)]
        out = sm.update(bs[::-1] if i % 2 else bs)  # 검출 순서가 프레임마다 바뀜 = 매칭 트랙이 목록 첫 번째가 아님
        assert len(out) == 2


def test_stripe_seen_band_on_is_not_solid():
    # 띠가 정면이라 흰 캡이 테두리에만 보이는 스트라이프 vs 숫자 원이 테두리 쪽에 있는 솔리드
    import cv2
    import numpy as np

    from balls import classify
    from config import load_config

    cfg = load_config()
    img = np.full((60, 120, 3), (60, 140, 30), np.uint8)
    yy, xx = np.mgrid[:60, :120]
    yellow, white = (0, 210, 250), (255, 255, 255)
    ball = (xx - 30) ** 2 + (yy - 30) ** 2 <= 16 ** 2
    img[ball] = white
    img[ball & (np.abs(xx - 30) <= 12)] = yellow  # 띠 폭 ±0.75r → 흰 캡은 테두리 초승달
    cv2.circle(img, (90, 30), 16, yellow, -1)
    cv2.circle(img, (90 + 9, 30), 6, white, -1)  # 테두리 쪽 숫자 원
    assert classify(img, 30, 30, 16, cfg)[:2] == ("stripe", 9)
    assert classify(img, 90, 30, 16, cfg)[:2] == ("solid", 1)


def test_green_stripe_cap_up_on_green_cloth():
    # 흰 머리가 위로 온 초록 스트라이프: 초록 띠가 천과 섞여 흰 공처럼 보임 → 큐볼/0번이 아니라 14번
    from sim import render as R
    from table import detect_table
    from balls import detect_balls

    cfg = load_config()
    cfg["table"]["cloth_hsv_lower"], cfg["table"]["cloth_hsv_upper"] = [66, 134, 99], [78, 255, 159]
    lay = R.Layout(cloth=(74, 140, 31))
    img = R.render([(400, 300, 0), (800, 300, 1)], lay, seed=1)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    for cx, cy, col, white_r in ((500, 450, (80, 157, 0), 4.5), (700, 450, (80, 157, 0), 9.5)):  # 6번, 14번(캡 위)
        d = np.hypot(xx - cx, yy - cy)
        img[d <= lay.r] = col
        img[d <= white_r] = (240, 240, 240)
    got = {(round(b.x / 10), round(b.y / 10)): b.number for b in detect_balls(img, detect_table(img, cfg), cfg)}
    assert got == {(40, 30): 0, (80, 30): 1, (50, 45): 6, (70, 45): 14}


def test_potted_memory_fixes_lone_twin_color():
    from balls import Ball, PottedMemory

    def b(x, n):
        return Ball(x, 100, 12, "cue" if n == 0 else "solid" if n < 8 else "stripe", n, 1.0)

    m = PottedMemory(stable_frames=2)
    table = [b(100, 0), b(200, 6), b(300, 14), b(400, 3)]
    for _ in range(3):
        m.update(table)
    for _ in range(3):
        m.update([b(100, 0), b(300, 14), b(400, 3)])   # 6번 들어감
    out = m.update([b(100, 0), b(300, 6), b(400, 3)])  # 남은 초록 스트라이프를 6번으로 잘못 읽음
    assert {(x.number, x.kind) for x in out} == {(0, "cue"), (14, "stripe"), (3, "solid")}
    flicker = PottedMemory(stable_frames=2)
    for frame in (table, table, table, table[:2] + table[3:], table, table, table):  # 14번 한 프레임 가려짐
        flicker.update(frame)
    assert not flicker.gone
