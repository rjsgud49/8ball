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


def test_options_saved_and_bad_values_ignored(tmp_path, monkeypatch):
    import pooltool.ani.camera._camera as cam
    import pooltool.ani.constants as c

    from sim import pool3d_options as o

    monkeypatch.setattr(o, "PATH", tmp_path / "options.json")
    monkeypatch.setattr(o, "O", {"aim": 1.0, "stroke": 1.0, "display": "full"})
    o.PATH.write_text('{"aim": 99, "stroke": 0.5, "display": "bogus"}', encoding="utf-8")
    o.load()
    assert o.O == {"aim": o.SENS[1], "stroke": 0.5, "display": "full"}
    o.apply_sensitivity()
    o.apply_sensitivity()  # 여러 번 불러도 곱해지지 않음
    assert cam.rotate_sensitivity_x == c.rotate_sensitivity_x * o.SENS[1]
    o.save()
    o.O.update(aim=1.0, stroke=1.0)
    o.load()
    assert o.O["stroke"] == 0.5
    o.O.update(aim=1.0, stroke=1.0)
    o.apply_sensitivity()
    o.PATH.write_text("[]", encoding="utf-8")
    o.load()  # 깨진 파일이어도 안 죽음


def test_main_menu_lines():
    rules = {k: v[1][0][0] for k, v in M.RULE_CHOICES.items()}
    assert M.rules_summary(rules) == "기본 규칙"
    assert M.rules_summary({k: v[1][-1][0] for k, v in M.RULE_CHOICES.items()}).endswith("외 3개")
    assert M.rules_summary(rules | {"call_shot": False, "cloth": "fast"}) == "콜샷 끔 · 당구대 천 빠름"
    M.S.auth, M.S.acct = FakeAuth(), Account("a@b.c", "닉", True, "t", "r")
    assert M.account_button() == "닉"  # 이메일은 메인 화면에 안 보임
    M.S.acct = None
    assert "로그인" in M.account_button()


def test_check_rules_rejects_bad_values():
    """상대가 보낸 룰도 메뉴에 있는 값만 (이상하면 그 항목은 기본)."""
    base = M.check_rules(None)
    assert M.check_rules({"cloth": "fast", "cushion": "rocket", "x": 1}) == base | {"cloth": "fast"}
    assert M.check_rules("garbage") == base


def test_host_sends_guide_setting(monkeypatch):
    """친구와 대전: 방장의 가이드라인 설정도 룰과 함께 감. 안 보낸 방장(v1.0.4 이하)이면 끔. 룰 검사에는 영향 없음."""
    monkeypatch.setitem(M.options.O, "guide", False)
    sent = M.host_rules()
    assert sent["guide"] is False and not M.guide_of(sent)
    monkeypatch.setitem(M.options.O, "guide", True)
    assert M.guide_of(M.host_rules())
    assert not M.guide_of(M.load_rules()) and not M.guide_of(None) and not M.guide_of({"guide": "yes"})
    assert M.check_rules(M.host_rules()) == M.load_rules()
