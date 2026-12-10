"""Firebase 인증 (이메일 + 비밀번호 + 인증 메일, 닉네임 = displayName). REST API 를 urllib 로 직접 호출 (의존성 없음).
웹 API 키는 공개돼도 되는 값 (Firebase 문서). 키 위치: 환경변수 FIREBASE_API_KEY 또는 firebase_api_key.txt (exe/프로젝트 폴더).
로그인 상태(refresh token)는 ~/.config/pool3d/account.json 에 저장 → 다음 실행부터 자동 로그인.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

IDT = "https://identitytoolkit.googleapis.com/v1/accounts:{}?key={}"
STS = "https://securetoken.googleapis.com/v1/token?key={}"
STATE = Path.home() / ".config" / "pool3d" / "account.json"

ERRORS = {  # Firebase 오류 코드 → 사용자 메시지
    "EMAIL_EXISTS": "이미 가입된 이메일입니다. 로그인하세요.",
    "INVALID_EMAIL": "이메일 형식이 틀렸습니다.",
    "WEAK_PASSWORD": "비밀번호는 6자 이상이어야 합니다.",
    "EMAIL_NOT_FOUND": "가입되지 않은 이메일입니다.",
    "INVALID_PASSWORD": "비밀번호가 틀렸습니다.",
    "INVALID_LOGIN_CREDENTIALS": "이메일 또는 비밀번호가 틀렸습니다.",
    "USER_DISABLED": "사용이 중지된 계정입니다.",
    "TOO_MANY_ATTEMPTS_TRY_LATER": "시도가 너무 많습니다. 잠시 뒤 다시 하세요.",
    "OPERATION_NOT_ALLOWED": "Firebase 콘솔에서 이메일/비밀번호 로그인을 켜야 합니다.",
    "PASSWORD_LOGIN_DISABLED": "Firebase 콘솔에서 이메일/비밀번호 로그인을 켜야 합니다.",
    "API_KEY_INVALID": "Firebase API 키가 틀렸습니다.",
}


class AuthError(Exception):
    pass


def api_key(root: Path) -> str | None:
    key = os.environ.get("FIREBASE_API_KEY")
    if key:
        return key.strip()
    f = root / "firebase_api_key.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def _post(url: str, body: dict, form: bool = False) -> dict:
    data = urllib.parse.urlencode(body).encode() if form else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/x-www-form-urlencoded" if form else "application/json",
        "X-Firebase-Locale": "ko"})  # 인증/재설정 메일을 한국어 템플릿으로
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            code = json.loads(e.read())["error"]["message"]
        except (ValueError, KeyError):
            code = f"HTTP {e.code}"
        code = code.split(" ")[0].split(":")[0]  # "WEAK_PASSWORD : Password should be..." → 코드만
        raise AuthError(ERRORS.get(code, code)) from None
    except urllib.error.URLError as e:
        raise AuthError(f"인터넷 연결 실패: {e.reason}") from None


@dataclass
class Account:
    email: str
    nickname: str
    verified: bool
    id_token: str
    refresh_token: str


class Auth:
    def __init__(self, key: str, state: Path = STATE) -> None:
        self.key, self.state = key, state

    def _idt(self, method: str, body: dict) -> dict:
        return _post(IDT.format(method, self.key), body)

    def _account(self, id_token: str, refresh_token: str) -> Account:
        u = self._idt("lookup", {"idToken": id_token})["users"][0]
        return Account(u["email"], u.get("displayName") or u["email"].split("@")[0], bool(u.get("emailVerified")),
                       id_token, refresh_token)

    def sign_up(self, email: str, password: str, nickname: str) -> Account:
        """가입 + 닉네임 설정 + 인증 메일 발송. 메일 링크를 누른 뒤 refresh() 하면 verified."""
        r = self._idt("signUp", {"email": email, "password": password, "returnSecureToken": True})
        self._idt("update", {"idToken": r["idToken"], "displayName": nickname, "returnSecureToken": False})
        self.send_verification(r["idToken"])
        return self._save(self._account(r["idToken"], r["refreshToken"]))

    def set_nickname(self, a: Account, nickname: str) -> Account:
        self._idt("update", {"idToken": a.id_token, "displayName": nickname, "returnSecureToken": False})
        return self._save(self._account(a.id_token, a.refresh_token))

    def send_verification(self, id_token: str) -> None:
        self._idt("sendOobCode", {"requestType": "VERIFY_EMAIL", "idToken": id_token})

    def sign_in(self, email: str, password: str) -> Account:
        r = self._idt("signInWithPassword", {"email": email, "password": password, "returnSecureToken": True})
        return self._save(self._account(r["idToken"], r["refreshToken"]))

    def reset_password(self, email: str) -> None:
        self._idt("sendOobCode", {"requestType": "PASSWORD_RESET", "email": email})

    def refresh(self, refresh_token: str) -> Account:
        """저장된 로그인으로 새 토큰 (인증 메일을 누른 뒤 verified 갱신도 이걸로)."""
        r = _post(STS.format(self.key), {"grant_type": "refresh_token", "refresh_token": refresh_token}, form=True)
        return self._save(self._account(r["id_token"], r["refresh_token"]))

    def load(self) -> Account | None:
        """저장된 로그인이 있으면 자동 로그인 (실패하면 None)."""
        try:
            return self.refresh(json.loads(self.state.read_text(encoding="utf-8"))["refresh_token"])
        except (OSError, ValueError, KeyError, AuthError):
            return None

    def verify_peer(self, id_token: str) -> Account | None:
        """상대가 보낸 토큰을 Firebase 에 조회 → 인증된 계정이면 Account (토큰 위조/만료면 None)."""
        try:
            a = self._account(id_token, "")
        except (AuthError, KeyError, IndexError):
            return None
        return a if a.verified else None

    def sign_out(self) -> None:
        self.state.unlink(missing_ok=True)

    def _save(self, a: Account) -> Account:
        self.state.parent.mkdir(parents=True, exist_ok=True)
        self.state.write_text(json.dumps({"email": a.email, "refresh_token": a.refresh_token}), encoding="utf-8")
        return a
