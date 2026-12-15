"""SIIBRA_CACHEDIR is used as given."""

import os
import subprocess
import sys
from pathlib import Path

REPOSITORY = str(Path(__file__).resolve().parents[2])


def cache_folder_at_import(env: dict, cwd=None):
    pythonpath = os.pathsep.join(filter(None, [REPOSITORY, os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "SKIP_CACHEINIT_MAINTENANCE": "1", "PYTHONPATH": pythonpath, **env}
    code = "from siibra.retrieval.cache import CACHE; print('FOLDER=' + CACHE.folder)"
    return subprocess.run([sys.executable, "-c", code], env=env, cwd=cwd, capture_output=True, text=True, timeout=300)


def test_set_folder_is_used_and_created(tmp_path):
    result = cache_folder_at_import({"SIIBRA_CACHEDIR": str(tmp_path / "a" / "b")})
    assert result.returncode == 0, result.stderr
    assert f"FOLDER={tmp_path / 'a' / 'b'}" in result.stdout
    assert (tmp_path / "a" / "b").is_dir()


def test_home_is_expanded_and_the_path_made_absolute(tmp_path):
    home = tmp_path / "home"
    env = {"HOME": str(home), "USERPROFILE": str(home)}
    result = cache_folder_at_import({**env, "SIIBRA_CACHEDIR": "~/siibra"})
    assert f"FOLDER={home / 'siibra'}" in result.stdout, result.stderr
    result = cache_folder_at_import({"SIIBRA_CACHEDIR": "relative/cache"}, cwd=tmp_path)
    assert f"FOLDER={tmp_path / 'relative' / 'cache'}" in result.stdout, result.stderr


def test_folder_that_cannot_be_created_fails_instead_of_a_temporary_folder(tmp_path):
    (tmp_path / "file").write_text("x")
    result = cache_folder_at_import({"SIIBRA_CACHEDIR": str(tmp_path / "file" / "cache")})
    assert result.returncode != 0
    assert str(tmp_path / "file") in result.stderr
    assert "temporary cache directory" not in result.stderr
