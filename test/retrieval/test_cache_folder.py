"""The cache folder: SIIBRA_CACHEDIR is used as given, the default may fall back to a temporary folder."""

import os
import subprocess
import sys

import pytest

from siibra.retrieval.cache import CACHE, CacheFolderError, _user_cache_folder, assert_folder


def test_user_folder_is_created(tmp_path):
    folder = tmp_path / "a" / "b"
    assert _user_cache_folder(str(folder)) == str(folder)
    assert folder.is_dir()


def test_user_folder_is_expanded_and_absolute(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Windows
    monkeypatch.chdir(tmp_path)
    assert _user_cache_folder("~/siibra") == str(tmp_path / "home" / "siibra")
    assert _user_cache_folder("relative/cache") == str(tmp_path / "relative" / "cache")


def test_user_folder_that_is_a_file_raises(tmp_path):
    (tmp_path / "cache").write_text("a file, not a folder")
    with pytest.raises(CacheFolderError, match="SIIBRA_CACHEDIR is set to"):
        _user_cache_folder(str(tmp_path / "cache"))


def test_user_folder_that_cannot_be_created_raises(tmp_path):
    (tmp_path / "blocker").write_text("x")
    with pytest.raises(CacheFolderError, match="SIIBRA_CACHEDIR is set to"):
        _user_cache_folder(str(tmp_path / "blocker" / "cache"))


def test_unusable_default_folder_falls_back_to_a_temporary_one(tmp_path, caplog):
    (tmp_path / "blocker").write_text("x")
    folder = assert_folder(str(tmp_path / "blocker" / "cache"))
    assert os.path.isdir(folder) and "siibra-cache-" in folder
    assert "temporary cache directory" in caplog.text


def test_clear_keeps_the_cache_in_its_folder(tmp_path, monkeypatch):
    folder = tmp_path / "cache"
    folder.mkdir()
    (folder / "cached-file").write_text("x")
    monkeypatch.setattr(CACHE, "folder", str(folder))
    CACHE.clear()
    assert CACHE.folder == str(folder)
    assert folder.is_dir() and list(folder.iterdir()) == []


def run_import(cachedir: str):
    env = {**os.environ, "SIIBRA_CACHEDIR": cachedir, "SKIP_CACHEINIT_MAINTENANCE": "1"}
    code = "from siibra.retrieval.cache import CACHE; print('FOLDER=' + CACHE.folder)"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


def test_import_uses_the_set_folder(tmp_path):
    result = run_import(str(tmp_path / "mycache"))
    assert result.returncode == 0, result.stderr
    assert f"FOLDER={tmp_path / 'mycache'}" in result.stdout


def test_import_fails_clearly_for_an_unusable_set_folder(tmp_path):
    (tmp_path / "file").write_text("x")
    result = run_import(str(tmp_path / "file"))
    assert result.returncode != 0
    assert "CacheFolderError" in result.stderr and "SIIBRA_CACHEDIR is set to" in result.stderr
    assert "temporary cache directory" not in result.stderr
