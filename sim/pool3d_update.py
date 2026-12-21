"""자동 업데이트 (exe 만): GitHub 최신 릴리스 확인 → 메뉴에서 누르면 zip 을 받아 체크섬 비교 → 새 파일로 바꾸고 다시 켬.
실행 중인 exe 는 자기 파일을 못 바꿈 → 새 exe 를 <게임 폴더>/_update 에 풀어 `--finish-update <게임 폴더>` 로 켜고 끝남.
새 exe 가 자기 파일을 복사해 두고, 예전 게임이 꺼지면 이름만 바꿔 넣음 (실패하면 되돌림). out/ 등 zip 에 없는 것은 그대로.
릴리스할 때: VERSION 을 태그와 같게. 에셋 이름은 ASSET, 그 안은 pool3d/ 폴더 하나."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

VERSION = "1.3.0"
API = "https://api.github.com/repos/rjsgud49/8ball/releases/latest"
PAGE = "github.com/rjsgud49/8ball/releases"
ASSET, FOLDER, EXE = "pool3d-win64.zip", "pool3d", "pool3d.exe"
WAIT = 60.0  # 초: 예전 게임이 꺼지길 기다림 (백신이 잠깐 잡고 있는 파일도)
MUTEX = "Local\\pool3d_updating"

U = SimpleNamespace(new=None, state="", pct=0, err="")  # new = 새 릴리스, state = "" | "down" | "ready" | "fail"
_cleaner: threading.Timer | None = None


def _num(tag) -> tuple | None:
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", str(tag))
    return tuple(map(int, m.groups())) if m else None


def newer(rel: dict) -> dict | None:
    """GitHub 릴리스 정보 → 지금보다 새 버전이면 {"tag", "url", "size", "sha"}. 체크섬이 없으면 안 씀."""
    v = _num(rel.get("tag_name"))
    if v is None or v <= _num(VERSION):
        return None
    for a in rel.get("assets", []):
        kind, _, sha = str(a.get("digest")).partition(":")
        if a.get("name") == ASSET and kind == "sha256" and sha:
            return {"tag": rel["tag_name"], "url": a["browser_download_url"], "size": int(a["size"]), "sha": sha.lower()}
    return None


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pool3d"}), timeout=20)


def check() -> None:
    """새 버전이 있으면 U.new 에. 인터넷이 안 되거나 응답이 이상하면 조용히 넘어감."""
    try:
        with _open(API) as r:
            U.new = newer(json.loads(r.read()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass


def fetch(new: dict, root: Path) -> None:
    """zip 을 받아 확인하고 root/_update/pool3d 에 풂."""
    tmp = root / "_update"
    _remove(tmp)
    tmp.mkdir()
    if shutil.disk_usage(tmp).free < new["size"] * 7:  # zip + 푼 것(약 2.4배) + 복사본
        raise OSError(f"디스크 공간 부족 ({new['size'] * 7 / 1e9:.1f}GB 필요)")
    z, sha, got = tmp / ASSET, hashlib.sha256(), 0
    with _open(new["url"]) as r, open(z, "wb") as f:
        while data := r.read(1 << 18):
            f.write(data)
            sha.update(data)
            got += len(data)
            U.pct = min(99, got * 100 // new["size"])
    if sha.hexdigest() != new["sha"]:
        raise OSError("받은 파일이 온전하지 않음")
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp)
    z.unlink()
    if not (tmp / FOLDER / EXE).is_file() or not (tmp / FOLDER / "_internal").is_dir():
        raise OSError("받은 파일의 구성이 다름")


def start(root: Path) -> None:
    """메뉴의 '업데이트': 뒤에서 받음. 진행은 U.pct, 끝나면 U.state = ready / fail."""
    if U.state == "down":
        return
    U.state, U.pct, U.err = "down", 0, ""

    def work():
        try:
            if _cleaner is not None:  # 지난 업데이트 청소가 같은 폴더를 지우지 않게
                _cleaner.cancel()
                _cleaner.join()
            fetch(U.new, root)
            U.state = "ready"
        except Exception as e:  # noqa: BLE001  (어떤 실패든 메뉴에 글로)
            U.state, U.err = "fail", str(e)

    threading.Thread(target=work, daemon=True).start()


def _spawn(exe: Path, *args: str) -> None:
    subprocess.Popen([str(exe), *args], cwd=exe.parent, close_fds=True,
                     env=os.environ | {"PYINSTALLER_RESET_ENVIRONMENT": "1"})  # 지금 exe 의 PyInstaller 설정을 물려받지 않게


def launch(root: Path) -> None:
    """받은 새 exe 에게 바꾸기를 맡김. 부른 쪽은 바로 게임을 끝내야 함."""
    _spawn(root / "_update" / FOLDER / EXE, "--finish-update", str(root))


def _remove(p: Path) -> None:
    if p.is_dir():
        shutil.rmtree(p)
    else:
        p.unlink(missing_ok=True)


def _rename(a: Path, b: Path) -> None:
    end = time.monotonic() + WAIT
    while True:
        try:
            a.rename(b)
            return
        except OSError:
            if time.monotonic() > end:
                raise
            time.sleep(0.3)


def swap(new: Path, root: Path) -> None:
    """new 폴더의 것들로 root 의 같은 이름을 바꿈. 하나라도 안 되면 모두 되돌리고 OSError."""
    names = sorted((p.name for p in new.iterdir() if p.name != "out"),
                   key=lambda n: (n != "_internal", n == EXE))  # _internal 먼저: 게임이 켜져 있으면 여기서 막힘
    side = lambda n, ext: root / (n + ext)  # noqa: E731
    done = []
    try:
        for n in names:
            _remove(side(n, ".new"))
            _remove(side(n, ".old"))
            (shutil.copytree if (new / n).is_dir() else shutil.copy2)(new / n, side(n, ".new"))
        for n in names:
            if (root / n).exists():
                _rename(root / n, side(n, ".old"))
            done.append(n)
            _rename(side(n, ".new"), root / n)
    except OSError:
        for n in reversed(done):
            if not side(n, ".new").exists():
                _rename(root / n, side(n, ".new"))
            if side(n, ".old").exists():
                _rename(side(n, ".old"), root / n)
        raise


def finish(new: Path, root: Path) -> None:
    """새 exe 쪽 (--finish-update): 바꾸고 게임을 다시 켬. 남은 .old/.new/_update 는 다시 켜진 게임이 청소."""
    import ctypes

    k = ctypes.windll.kernel32
    k.CreateMutexW.restype = ctypes.c_void_p
    lock = k.CreateMutexW(None, False, MUTEX)
    args = []
    try:
        swap(new, root)
    except OSError as e:
        args = ["--update-failed", str(e)]
    finally:
        k.CloseHandle(ctypes.c_void_p(lock))
    _spawn(root / EXE, *args)


def updating() -> bool:
    import ctypes

    k = ctypes.windll.kernel32
    k.OpenMutexW.restype = ctypes.c_void_p
    h = k.OpenMutexW(0x100000, False, MUTEX)  # SYNCHRONIZE
    if h:
        k.CloseHandle(ctypes.c_void_p(h))
    return bool(h)


def clean(root: Path) -> None:
    """지난 업데이트가 남긴 것만 지움."""
    if updating():
        return
    left = [p for ext in (".old", ".new") for p in root.glob("*" + ext) if (root / p.name[:-4]).exists()]
    for p in [root / "_update", *left]:
        try:
            _remove(p)
        except OSError:  # 다음에 켤 때 다시
            pass


def begin(root: Path) -> None:
    """게임이 켜질 때 (exe 만): 새 버전 확인 + 잠시 뒤 청소 (바꾸던 새 exe 가 끝난 뒤)."""
    global _cleaner
    threading.Thread(target=check, daemon=True).start()
    _cleaner = threading.Timer(20, clean, [root])
    _cleaner.daemon = True
    _cleaner.start()
