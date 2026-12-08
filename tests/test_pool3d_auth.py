"""Firebase 인증: 실제 네트워크 대신 가짜 Firebase 로 흐름 확인."""
import json
import threading
import urllib.error

import pytest

from sim import pool3d_auth as A


class FakeFirebase:
    def __init__(self):
        self.users = {}   # email -> dict
        self.sent = []    # (requestType, email)

    def __call__(self, url, body, form=False):
        method = url.split("accounts:")[-1].split("?")[0] if "accounts:" in url else "token"
        if method == "signUp":
            if body["email"] in self.users:
                raise A.AuthError(A.ERRORS["EMAIL_EXISTS"])
            self.users[body["email"]] = {"email": body["email"], "pw": body["password"], "emailVerified": False}
            return {"idToken": "tok:" + body["email"], "refreshToken": "ref:" + body["email"]}
        if method == "signInWithPassword":
            u = self.users.get(body["email"])
            if not u or u["pw"] != body["password"]:
                raise A.AuthError(A.ERRORS["INVALID_LOGIN_CREDENTIALS"])
            return {"idToken": "tok:" + u["email"], "refreshToken": "ref:" + u["email"]}
        if method == "token":
            email = body["refresh_token"].split(":", 1)[1]
            return {"id_token": "tok:" + email, "refresh_token": "ref:" + email}
        email = body.get("idToken", ":").split(":", 1)[1] or body.get("email")
        if method == "update":
            self.users[email]["displayName"] = body["displayName"]
            return {}
        if method == "sendOobCode":
            self.sent.append((body["requestType"], email))
            return {}
        if method == "lookup":
            if email not in self.users:
                raise A.AuthError("INVALID_ID_TOKEN")
            return {"users": [dict(self.users[email])]}
        raise AssertionError(method)


@pytest.fixture
def fb(monkeypatch):
    f = FakeFirebase()
    monkeypatch.setattr(A, "_post", f)
    return f


def test_signup_verify_login_and_autologin(fb, tmp_path):
    auth = A.Auth("KEY", tmp_path / "acct.json")
    a = auth.sign_up("me@x.com", "secret1", "큐대장")
    assert (a.nickname, a.verified) == ("큐대장", False) and fb.sent == [("VERIFY_EMAIL", "me@x.com")]
    assert auth.verify_peer(a.id_token) is None       # 인증 전엔 멀티 상대로 인정 안 함
    fb.users["me@x.com"]["emailVerified"] = True       # 메일 링크 클릭
    assert auth.refresh(a.refresh_token).verified
    assert A.Auth("KEY", tmp_path / "acct.json").load().nickname == "큐대장"  # 다음 실행: 자동 로그인
    assert auth.verify_peer("tok:me@x.com").nickname == "큐대장"
    with pytest.raises(A.AuthError, match="틀렸습니다"):
        auth.sign_in("me@x.com", "wrong")
    auth.sign_out()
    assert auth.load() is None


def test_http_error_is_translated(monkeypatch):
    class Resp:
        def read(self):
            return json.dumps({"error": {"message": "WEAK_PASSWORD : Password should be at least 6 characters"}}).encode()

    def boom(*a, **k):
        raise urllib.error.HTTPError("u", 400, "bad", {}, Resp())

    monkeypatch.setattr(A.urllib.request, "urlopen", boom)
    with pytest.raises(A.AuthError, match="6자 이상"):
        A._post("http://x", {})


def test_api_key_from_file_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv("FIREBASE_API_KEY", raising=False)
    assert A.api_key(tmp_path) is None
    (tmp_path / "firebase_api_key.txt").write_text(" AIza123 \n", encoding="utf-8")
    assert A.api_key(tmp_path) == "AIza123"
    monkeypatch.setenv("FIREBASE_API_KEY", "envkey")
    assert A.api_key(tmp_path) == "envkey"


def test_handshake_rejects_unverified_peer():
    from sim import pool3d_net as net
    from tests.test_pool3d_net import _free_port

    p1, p2 = _free_port(), _free_port()

    ok = {"good": "인증된닉"}
    verify = lambda t: ok.get(t)  # noqa: E731
    res = {}
    th = threading.Thread(target=lambda: res.update(h=net.host("방장", port=p1, timeout=10, token="good", verify=verify)))
    th.start()
    threading.Event().wait(0.5)
    g = net.join("127.0.0.1", "가짜이름", port=p1, token="good", verify=verify)
    th.join()
    assert res["h"].peer_name == "인증된닉" and g.peer_name == "인증된닉"  # 보낸 이름이 아니라 계정 닉네임
    res["h"].close(), g.close()

    err = {}

    def host_bad():
        try:
            net.host("방장", port=p2, timeout=10, token="good", verify=verify)
        except ConnectionError as e:
            err["e"] = e

    th = threading.Thread(target=host_bad)
    th.start()
    threading.Event().wait(0.5)
    try:
        net.join("127.0.0.1", "손님", port=p2, token="forged", verify=verify)
    except (ConnectionError, OSError):
        pass
    th.join()
    assert "인증" in str(err["e"])
