from unittest.mock import patch

import pytest

from siibra.configuration.factory import Factory
from siibra.volumes.volume import Volume

from .test_point_distribution import MOUSE_SPACE, build, make_spec, write_tables

IMAGE_PATCH = {"@type": "siibra/volume/v0.0.1", "name": "image patch", "providers": {"nii": "tiamat://patch-1.png"}}
LAYER_MAP = {"@type": "siibra/volume/v0.0.1", "name": "layer map", "providers": {"nii": "tiamat://layers-1.png"}}


@pytest.fixture
def repo(tmp_path):
    return write_tables(tmp_path)


def test_volumes_by_name_in_the_space_of_the_points(repo):
    first, second = build(make_spec(repo, volumes={"1": [IMAGE_PATCH, LAYER_MAP]}))
    volumes = first.volumes
    assert list(volumes) == ["image patch", "layer map"]
    assert all(isinstance(v, Volume) for v in volumes.values())
    assert all(v._space_spec == {"@id": MOUSE_SPACE} for v in volumes.values())
    assert second.volumes == {}  # sample "2" has none


def test_volume_names_add_the_feature_id(repo):
    feature = build(make_spec(repo, volumes={"1": [IMAGE_PATCH]}))[0]
    assert feature.volumes["image patch"].name == f"image patch ({feature.id})"


def test_volumes_are_built_once_when_first_accessed(repo):
    with patch.object(Factory, "build_volume", wraps=Factory.build_volume) as build_volume:
        feature = build(make_spec(repo, volumes={"1": [IMAGE_PATCH, LAYER_MAP]}))[0]
        build_volume.assert_not_called()
        assert feature.volumes["image patch"] is feature.volumes["image patch"]
        assert build_volume.call_count == 2


def test_the_volume_specs_are_not_mutated(repo):
    spec = make_spec(repo, volumes={"1": [IMAGE_PATCH]})
    build(spec)[0].volumes
    assert spec["volumes"]["1"][0] == IMAGE_PATCH


@pytest.mark.parametrize("volumes, message", [
    ({"3": [IMAGE_PATCH]}, "not in 'files'"),
    ({"1": [IMAGE_PATCH, IMAGE_PATCH]}, "unique names"),
    ({"1": [{**IMAGE_PATCH, "name": ""}]}, "unique names"),
    ({"1": [{**IMAGE_PATCH, "space": {"@id": MOUSE_SPACE}}]}, "take no 'space'"),
])
def test_invalid_volumes(repo, volumes, message):
    with pytest.raises(ValueError, match=message):
        build(make_spec(repo, volumes=volumes))
