"""자동 업데이트: 새 버전 고르기, 받아서 확인, 바꿔 넣기와 되돌리기 (네트워크 없이)."""
import hashlib
import zipfile

import pytest

from sim import pool3d_update as up


def rel(tag, name=up.ASSET, digest="sha256:AB"):
    return {"tag_name": tag, "assets": [{"name": name, "digest": digest, "size": 5, "browser_download_url": "u"}]}


def test_newer_compares_numbers_and_needs_checksum(monkeypatch):
    monkeypatch.setattr(up, "VERSION", "1.9.0")
    assert up.newer(rel("v1.10.0")) == {"tag": "v1.10.0", "url": "u", "size": 5, "sha": "ab"}
    for r in (rel("v1.9.0"), rel("v1.8.9"), rel("beta"), rel("v2.0.0", digest=None), rel("v2.0.0", name="x.zip"), {}):
        assert up.newer(r) is None


def make(d, text):
    (d / "_internal" / "sub").mkdir(parents=True)
    (d / "_internal" / "sub" / "a.dll").write_text(text)
    (d / up.EXE).write_text(text)
    (d / "relay.txt").write_text(text)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(up, "WAIT", 0.5)
    new, root = tmp_path / "new", tmp_path / "게임 폴더"
    make(new, "new")
    make(root, "old")
    (root / "out").mkdir()
    (root / "out" / "ai.json").write_text("mine")
    return new, root


def texts(root):
    return [(root / p).read_text() for p in ("_internal/sub/a.dll", up.EXE, "relay.txt")]


def test_swap_replaces_and_keeps_records(dirs):
    new, root = dirs
    (new / "added.txt").write_text("new")
    up.swap(new, root)
    assert texts(root) == ["new"] * 3 and (root / "added.txt").exists()
    up.clean(root)
    assert sorted(p.name for p in root.iterdir()) == sorted(["_internal", "added.txt", "out", up.EXE, "relay.txt"])
    assert (root / "out" / "ai.json").read_text() == "mine"


@pytest.mark.parametrize("busy", ["_internal/sub/a.dll", up.EXE])
def test_swap_rolls_back_when_a_file_is_in_use(dirs, busy):
    new, root = dirs
    with open(root / busy), pytest.raises(OSError):
        up.swap(new, root)
    assert texts(root) == ["old"] * 3


def test_fetch_checks_the_file(tmp_path, monkeypatch):
    src = tmp_path / "src"
    make(src, "new")
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in src.rglob("*"):
            f.write(p, f"{up.FOLDER}/{p.relative_to(src).as_posix()}")
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(up, "_open", lambda url: open(z, "rb"))
    info = {"url": "u", "size": z.stat().st_size, "sha": hashlib.sha256(z.read_bytes()).hexdigest()}
    up.fetch(info, root)
    assert texts(root / "_update" / up.FOLDER) == ["new"] * 3 and not (root / "_update" / up.ASSET).exists()
    with pytest.raises(OSError):
        up.fetch(info | {"sha": "00"}, root)
    assert not (root / "_update" / up.FOLDER).exists()


def test_check_is_quiet_offline(monkeypatch):
    def fail(url):
        raise OSError

    monkeypatch.setattr(up, "_open", fail)
    monkeypatch.setattr(up.U, "new", None)
    up.check()
    assert up.U.new is None
