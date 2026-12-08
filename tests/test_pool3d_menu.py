"""게임 안 메뉴: 멀티플레이 허용 조건(인증된 계정만)과 게스트 닉네임."""
import pytest

pytest.importorskip("pooltool")
from sim import pool3d_menu as M  # noqa: E402
from sim.pool3d_auth import Account  # noqa: E402


class FakeAuth:
    def __init__(self):
        self.refreshed = 0

    def refresh(self, rt):
        self.refreshed += 1
        return Account("a@b.c", "nick", True, "new-token", rt)

    def verify_peer(self, token):
        return Account("p@b.c", "peer", True, token, "") if token == "good" else None


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "GUEST", tmp_path / "guest.txt")
    monkeypatch.setattr(M, "S", M.SimpleNamespace(auth=None, acct=None, msg="", start=None, host=None))


def test_no_key_means_no_account_check():
    assert M.net_auth() == (None, None)


@pytest.mark.parametrize("acct", [None, Account("a@b.c", "n", False, "t", "r")])
def test_net_needs_verified_account(acct):
    M.S.auth, M.S.acct = FakeAuth(), acct
    with pytest.raises(PermissionError):
        M.net_auth()


def test_net_refreshes_token_and_verifies_peer():
    M.S.auth, M.S.acct = FakeAuth(), Account("a@b.c", "n", True, "old", "r")
    token, verify = M.net_auth()
    assert token == "new-token" and M.S.auth.refreshed == 1
    assert verify("good") == "peer" and verify("forged") is None and verify(None) is None


def test_guest_name_default_and_saved():
    assert M.my_name() == "플레이어"
    M.GUEST.write_text("철수", encoding="utf-8")
    assert M.my_name() == "철수"
    M.S.acct = Account("a@b.c", "계정닉", True, "t", "r")
    assert M.my_name() == "계정닉"  # 로그인하면 계정 닉네임
