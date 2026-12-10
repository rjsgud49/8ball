import colorsys

import numpy as np
import pytest

pytest.importorskip("pooltool")

from sim.pool3d import BALL_RGB, recolor  # noqa: E402


def test_recolor_keeps_number_plate():
    old, cream = (30, 37, 186), (222, 246, 252)  # BGR
    img = np.full((5, 8, 3), old, np.uint8)
    img[0], img[1, 3], img[1, 4] = cream, (0, 0, 0), cream
    out = recolor(img, (0, 0.5, 1))
    assert np.abs(out[2, 5].astype(int) - (0, 127, 255)).max() <= 1
    assert (out[0] == cream).all() and (out[1, 3] == 0).all() and (out[1, 4] == cream).all()


def test_red_orange_brown_differ():
    hsv = {n: colorsys.rgb_to_hsv(*BALL_RGB[n]) for n in (3, 5, 7)}
    hue = lambda a, b: min(abs(hsv[a][0] - hsv[b][0]), 1 - abs(hsv[a][0] - hsv[b][0])) * 360  # noqa: E731
    assert hue(3, 5) > 25 and hue(3, 7) > 20
    assert min(hsv[3][2], hsv[5][2]) > 2 * hsv[7][2]  # 갈색은 훨씬 어둡게
