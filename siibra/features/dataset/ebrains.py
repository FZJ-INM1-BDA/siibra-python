# Copyright 2018-2021
# Institute of Neuroscience and Medicine (INM-1), Forschungszentrum Jülich GmbH

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Non-preconfigured data features hosted at EBRAINS."""

from zipfile import ZipFile
from .. import anchor as _anchor
from .. import feature

from ...retrieval import datasets

DOI_TMPL = """
doi
---
{doi}
"""


class EbrainsDataFeature(feature.Feature, category="other"):
    def __init__(self, dataset_version_id: str, anchor: _anchor.AnatomicalAnchor):
        feature.Feature.__init__(
            self,
            modality=None,  # lazy implementation below
            description=None,  # lazy implementation below
            anchor=anchor,
            datasets=[datasets.EbrainsV3DatasetVersion(id=dataset_version_id)],
        )
        self.version = None
        self._next = None
        self._prev = None

    @property
    def id(self):
        return self._dataset.id

    @property
    def _dataset(self) -> datasets.EbrainsV3DatasetVersion:
        assert len(self.datasets) == 1
        return self.datasets[0]

    @property
    def description(self) -> str:
        return self._dataset.description

    @property
    def name(self):
        if self._dataset.name.startswith(" "):
            return f"Ebrains Dataset: {self._dataset.is_version_of[0].name}"
        else:
            return f"Ebrains Dataset: {self._dataset.name}"

    @property
    def version_identifier(self):
        return self._dataset.version_identifier

    @property
    def version_history(self):
        return self._dataset.version_changes

    @property
    def url(self):
        return self._dataset.ebrains_page

    def __hash__(self):
        return hash(self._dataset)

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, EbrainsDataFeature):
            return False
        return self._dataset == o._dataset

    def _export(self, fh: ZipFile):
        super()._export(fh)
        fh.writestr("doi.md", DOI_TMPL.format(doi=self.url))


class BaseGeometryDataFeature(feature.Feature, configuration_folder="features/geometry", category="other"):
    
    def __new__(cls, dataset_version_id=None, *args, **kwargs):
        if dataset_version_id and cls is BaseGeometryDataFeature:
            # dispatch to the Ebrains-backed subclass; Python will then call
            # EbrainsGeometryDataFeature.__init__ with the original args
            return super().__new__(EbrainsGeometryDataFeature)
        return super().__new__(cls)

    def __init__(self, name, modality, anchor, prerelease=False, id=None, category="other", **kwargs):
        super().__init__(modality, "", anchor, [], prerelease, id)
        self._name = name
        self._category = category
    
    @property
    def name(self):
        return self._name
    
    @property
    def category(self):
        return self._category


class EbrainsGeometryDataFeature(BaseGeometryDataFeature, EbrainsDataFeature):
    def __init__(self, dataset_version_id, anchor, id: str, name: str, modality: str = "other", category="other", **kwargs):
        EbrainsDataFeature.__init__(self, dataset_version_id, anchor)
        self._id = id
        self._name = name
        self._modality = modality
        self._category = category

    @property
    def id(self):
        return self._id

    @property
    def modality(self):
        return self._modality
    
    @property
    def name(self):
        return self._name
    
    @property
    def category(self):
        return self._category
