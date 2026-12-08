from sim.pool3d_ko import tr


def test_exact_and_pattern_translations():
    assert tr("New Game") == "새 게임"
    assert tr("Game Type:") == "게임 종류:"
    assert tr("Game over! AI wins!") == "게임 끝! AI 승리!"
    assert tr("(00:01:23) Illegal shot! Cue ball scratched!") == "(00:01:23) 반칙! 스크래치!"
    assert tr("나 is up! Aiming at: stripes") == "나 차례! 노릴 공: 스트라이프(9~15)"


def test_unknown_and_non_text_pass_through():
    assert tr("7 Ft Showood") == "7 Ft Showood"
    assert tr("") == "" and tr(None) is None
