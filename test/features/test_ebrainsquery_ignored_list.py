"""The EBRAINS live query writes its list of ignored datasets into the siibra cache."""

import os

import pytest

from siibra.livequeries import ebrains as ebrains_query
from siibra.retrieval.cache import CACHE


@pytest.fixture
def cache_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(CACHE, "folder", str(tmp_path))
    return tmp_path


def test_ignored_datasets_are_listed_in_the_cache(cache_folder):
    ignored = {"id-2": "Dataset Zwei (µm)", "id-1": "Dataset one"}
    path = ebrains_query._write_ignored_datasets(ignored)
    assert os.path.dirname(path) == str(cache_folder)
    with open(path, encoding="utf-8") as f:
        assert sorted(f.read().splitlines()) == ["id-1 Dataset one", "id-2 Dataset Zwei (µm)"]


def test_same_list_reuses_the_file(cache_folder):
    first = ebrains_query._write_ignored_datasets({"a": "A", "b": "B"})
    second = ebrains_query._write_ignored_datasets({"b": "B", "a": "A"})
    other = ebrains_query._write_ignored_datasets({"c": "C"})
    assert first == second != other
    assert len([f for f in os.listdir(cache_folder) if f.endswith(".txt")]) == 2


def test_no_file_in_the_system_temp_folder():
    assert not hasattr(ebrains_query, "NamedTemporaryFile")
