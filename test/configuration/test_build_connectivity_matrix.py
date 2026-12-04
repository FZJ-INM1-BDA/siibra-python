import copy
from unittest.mock import patch

import numpy as np
import pytest

from siibra.configuration.factory import Factory
from siibra.features.connectivity_features import StreamlineCounts
from siibra.features.feature import CompoundFeature
from siibra.retrieval import repositories

JULICH_BRAIN_3_1 = "minds/core/parcellationatlas/v1.0.0/94c1125b-b87e-45e4-901c-00daee7f2579-310"
REGIONS = [
    "Area hOc1 (V1, 17, CalcS) left",
    "Area hOc1 (V1, 17, CalcS) right",
    "Area hOc2 (V2, 18) left",
]
GROUP_FILES = {
    "sex-group-mean-female": "group_meas-sift2_desc-sex-group-mean-female_relmat.dense.tsv",
    "sex-group-mean-male": "group_meas-sift2_desc-sex-group-mean-male_relmat.dense.tsv",
}
MATRICES = {
    GROUP_FILES["sex-group-mean-female"]: np.array([[10.0, 4.0, 2.0], [4.0, 10.0, 1.0], [2.0, 1.0, 10.0]]),
    GROUP_FILES["sex-group-mean-male"]: np.array([[20.0, 2.0, 6.0], [2.0, 20.0, 3.0], [6.0, 3.0, 20.0]]),
}


def make_spec(**overrides):
    """A spec like the one of the group-level 1000BRAINS matrices for Julich-Brain 3.1."""
    spec = {
        "@type": "siibra/feature/connectivitymatrix/v0.3",
        "modality": "StreamlineCounts",
        "cohort": "1000brains",
        "parcellation": {"@id": JULICH_BRAIN_3_1},
        "ebrains": {
            "openminds/Species": "97c070c6-8e1f-4ee8-9d28-18c7945921dd",
            "openminds/Dataset": "dec1d1e5-dc79-4fa2-b031-2dced0b6bdcd",
        },
        "repository": {
            "@type": "siibra/repository/dataproxy/v1.0.0",
            "bucketname": "ebrains2-t13-1000-brains-connectivity-ma",
            "folder": "derivatives/dwi_pipeline/group",
        },
        "decoder": {"@type": "siibra/decoder/csv", "delimiter": "\\s+", "engine": "python", "header": None},
        "regions": REGIONS,
        "files": GROUP_FILES,
        "files_indexed_by": "group",
    }
    spec.update(overrides)
    return spec


@pytest.fixture
def connector():
    """Data proxy access mocked: listing fails the test, files come from MATRICES."""
    def get(self, filename, folder="", decode_func=None):
        return MATRICES[filename]

    with patch.object(repositories, "BucketApiClient") as client, \
            patch.object(repositories.DataProxyConnector, "get", autospec=True, side_effect=get) as get_mock:
        yield get_mock
    client.assert_not_called()  # files are linked exactly, nothing is listed


def test_groups_are_subjects_marked_as_group_level(connector):
    features = Factory.build_connectivity_matrix(make_spec())
    assert all(isinstance(f, StreamlineCounts) for f in features)
    assert [f.subject for f in features] == list(GROUP_FILES)
    assert all(f._group_level for f in features)
    assert all(f.feature is None for f in features)
    assert features[0].name.startswith("sex-group-mean-female - ")
    assert features[0].cohort == "1000BRAINS"


def test_group_matrix_is_loaded_from_its_file(connector):
    female = Factory.build_connectivity_matrix(make_spec())[0]
    data = female.data
    assert np.array_equal(data.to_numpy(), MATRICES[GROUP_FILES["sex-group-mean-female"]])
    assert [r.name for r in data.index] == REGIONS
    (call,) = connector.call_args_list
    assert call.args[1] == GROUP_FILES["sex-group-mean-female"]


@pytest.mark.parametrize("indexed_by, subjects, features", [
    ("subject", list(GROUP_FILES), [None, None]),
    ("feature", ["average", "average"], list(GROUP_FILES)),
])
def test_existing_indexing_is_unchanged(connector, indexed_by, subjects, features):
    built = Factory.build_connectivity_matrix(make_spec(files_indexed_by=indexed_by))
    assert [f.subject for f in built] == subjects
    assert [f.feature for f in built] == features
    assert not any(f._group_level for f in built)


def test_subject_is_the_default_index(connector):
    spec = make_spec()
    del spec["files_indexed_by"]
    built = Factory.build_connectivity_matrix(spec)
    assert [f.subject for f in built] == list(GROUP_FILES)
    assert not any(f._group_level for f in built)


def test_ids_derive_from_spec_id_and_file_key(connector):
    built = Factory.build_connectivity_matrix(make_spec(**{"@id": "abc"}))
    assert [f.id for f in built] == ["abc--sex-group-mean-female", "abc--sex-group-mean-male"]


def test_unknown_index_is_rejected(connector):
    with pytest.raises(ValueError, match="files_indexed_by"):
        Factory.build_connectivity_matrix(make_spec(files_indexed_by="desc"))


def test_spec_is_not_changed(connector):
    spec = make_spec()
    expected = copy.deepcopy(spec)
    Factory.build_connectivity_matrix(spec)
    assert spec == expected


def without_datasets(**overrides):
    """Compounds read the descriptions of datasets from EBRAINS: leave them out."""
    return make_spec(ebrains={"openminds/Species": "97c070c6-8e1f-4ee8-9d28-18c7945921dd"}, **overrides)


def test_groups_compound_by_group_but_are_not_averaged(connector):
    (compound,) = CompoundFeature._compound(Factory.build_connectivity_matrix(without_datasets()), None)
    assert compound.indices == list(GROUP_FILES)
    assert compound.get_element("sex-group-mean-male").subject == "sex-group-mean-male"
    with pytest.raises(ValueError, match="not averaged.*sex-group-mean-female, sex-group-mean-male"):
        compound.data
    connector.assert_not_called()  # refused before loading anything


def test_subjects_are_still_averaged(connector):
    (compound,) = CompoundFeature._compound(
        Factory.build_connectivity_matrix(without_datasets(files_indexed_by="subject")), None
    )
    expected = np.mean(list(MATRICES.values()), axis=0)
    assert np.array_equal(compound.data.to_numpy(), expected)
