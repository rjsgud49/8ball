"""처음 켠 PC (pooltool 기본 = 9볼) 에서 8볼로 바꾸는 설정 저장이 죽지 않는지."""
import pytest

pytest.importorskip("pooltool")

import sim.pool3d as M  # noqa: E402
from pooltool.config import settings  # noqa: E402
from pooltool.game.datatypes import GameType  # noqa: E402


def test_force_eight_ball_on_fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "path", tmp_path / "general.yaml")
    keep = settings.gameplay.game_type, settings.gameplay.table_name
    try:
        settings.gameplay.game_type = GameType.NINEBALL
        M.force_eight_ball()
        assert settings.gameplay.game_type is GameType.EIGHTBALL
        assert "table_name: 7 Ft Showood" in (tmp_path / "general.yaml").read_text()
    finally:
        settings.gameplay.game_type, settings.gameplay.table_name = keep
