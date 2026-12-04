import pytest

from siibra.configuration.factory import Factory
from siibra.features.feature import Compoundable, CompoundFeature
from siibra.features.tabular.point_distribution import CellDistribution

from .test_point_distribution import make_spec, write_tables

CELL_TYPE = "siibra/feature/point_distribution/cell_distribution/v0.1"


@pytest.fixture
def repo(tmp_path):
    return write_tables(tmp_path)


def cell_spec(repo_folder, **overrides):
    return make_spec(repo_folder, **{"@type": CELL_TYPE, **overrides})


def test_one_cell_distribution_per_sample(repo):
    features = Factory.from_json(cell_spec(repo))
    assert all(isinstance(f, CellDistribution) for f in features)
    assert [f.sample for f in features] == ["1", "2"]
    assert features[0].modality == "cell distribution"
    assert features[0].name == "Cell Distribution in Accessory olfactory bulb, sample: 1"


def test_whole_brain_tables_need_no_region(repo):
    spec = cell_spec(repo)
    del spec["region"]
    features = Factory.from_json(spec)
    assert [f.sample for f in features] == ["1", "2"]
    assert features[0].name == "Cell Distribution, sample: 1"


def test_samples_may_be_patches(repo):
    spec = cell_spec(repo, files={"sub-01_sample-s1036_chunk-01": "sub-1_desc-aob.tsv"})
    (feature,) = Factory.from_json(spec)
    assert feature.sample == "sub-01_sample-s1036_chunk-01"
    assert feature.name == "Cell Distribution in Accessory olfactory bulb, sample: sub-01_sample-s1036_chunk-01"


def test_cell_distributions_are_not_compounded(repo):
    features = Factory.from_json(cell_spec(repo)) + Factory.from_json(cell_spec(repo, region="Anterior olfactory nucleus"))
    assert not issubclass(CellDistribution, Compoundable)
    assert CompoundFeature._compound(features, None) == features
