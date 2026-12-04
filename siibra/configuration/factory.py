# Copyright 2018-2026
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

from os import path
import json
from typing import List, Dict, Callable, NamedTuple, Optional
from functools import partial, wraps

import numpy as np

from ..commons import logger, Species
from ..features import anchor, connectivity_features
from ..features.tabular import (
    tabular,
    receptor_density_profile,
    receptor_density_fingerprint,
    cell_density_profile,
    layerwise_cell_density,
    regional_timeseries_activity,
    point_distribution,
    regional_functional_activation,
)
from ..features.image import image, sections, volume_of_interest
from ..core import atlas, parcellation, space, region
from ..locations import point, pointcloud, boundingbox
from ..retrieval.requests import Decoder, FileLoader, HttpRequest, find_suitable_decoder
from ..retrieval import datasets, repositories, bids
from ..volumes import volume, sparsemap, parcellationmap
from ..volumes.providers.provider import VolumeProvider


_registered_build_fns: Dict[str, Callable] = {}


def build_type(type_str: str):
    def outer(fn):
        _registered_build_fns[type_str] = fn

        @wraps(fn)
        def inner(*args, **kwargs):
            return fn(*args, **kwargs)

        return inner

    return outer


class SpecFile(NamedTuple):
    """One entry of the `files` of a spec that builds one feature per file."""

    key: str
    """Key of the entry in `files`, e.g. a subject."""
    filename: str
    """Path of the file in the repository, as given in `files`."""
    connector: repositories.RepositoryConnector
    """Connector of the repository of the spec, shared by all its files."""
    decode_func: Optional[Decoder]
    """Decoder for the file, from the `decoder` of the spec and the file name."""
    id: Optional[str]
    """Id of the feature, if the spec has an `@id`."""


def extract_bids_info(
    repository: repositories.RepositoryConnector,
    suffix: str,
    extension: Optional[str] = None,
    folder: str = "",
) -> Dict[str, bids.BIDSFileInfo]:
    """
    Find all files with a given BIDS suffix in a BIDS repository, with their parsed BIDS info.

    Parameters
    ----------
    repository : RepositoryConnector
        Repository holding the BIDS dataset.
    suffix : str
        BIDS suffix to look for, e.g. ``"bold"``, ``"T1w"`` or ``"dseg"``.
    extension : str, optional
        Restrict to one extension, e.g. ``".nii.gz"``. By default all
        extensions are included except JSON sidecars.
    folder : str, default ""
        Folder to search in, relative to the repository root. Searched recursively.

    Returns
    -------
    dict of str to BIDSFileInfo
        Maps each matching file's path (relative to the repository root)
        to its BIDS info, sorted by path.
    """
    # The repository can only filter on the end of the filename, so pre-filter
    # there when the extension is known and check the BIDS suffix exactly below.
    name_ending = f"{suffix}{extension}" if extension else None
    paths = repository.search_files(folder=folder, suffix=name_ending, recursive=True)

    files: Dict[str, bids.BIDSFileInfo] = {}
    for p in sorted(paths):
        info = bids.parse_bids_filename(p)
        if info.suffix != suffix:
            continue
        if extension is None:
            if info.extension == bids.SIDECAR_EXTENSION:
                continue
        elif info.extension != extension:
            continue
        files[p] = info
    return files


class Factory:

    _warnings_issued = []

    @classmethod
    def extract_datasets(cls, spec):
        result = []
        if "minds/core/dataset/v1.0.0" in spec.get("ebrains", {}):
            result.append(
                datasets.EbrainsDataset(id=spec["ebrains"]["minds/core/dataset/v1.0.0"])
            )
        if "openminds/DatasetVersion" in spec.get("ebrains", {}):
            result.append(
                datasets.EbrainsV3DatasetVersion(
                    id=spec["ebrains"]["openminds/DatasetVersion"]
                )
            )
        if "openminds/Dataset" in spec.get("ebrains", {}):
            result.append(
                datasets.EbrainsV3Dataset(id=spec["ebrains"]["openminds/Dataset"])
            )
        if "publications" in spec:
            result.extend(
                datasets.GenericDataset(
                    name=pub["name"],
                    contributors=pub["authors"],
                    url=pub["url"],
                    description=pub["description"],
                    license=pub.get("license"),
                )
                for pub in spec["publications"]
                if pub.get("name")
            )
        return result

    @classmethod
    def extract_volumes(
        cls, spec, space_id: str = None, names: List[str] = None, name_prefix: str = ""
    ):
        volume_specs = spec.get("volumes", [])
        if names:
            if len(names) != len(volume_specs) and len(names) == 1:
                variants = [vol["variant"] for vol in volume_specs]
                names = [f"{name_prefix}{names[0]} {var} variant" for var in variants]
        else:
            names = [f"{name_prefix} - volume {i}" for i in range(len(volume_specs))]
        for i, vspec in enumerate(volume_specs):
            if space_id:
                if "space" in vspec:
                    assert (
                        vspec["space"]["@id"] == space_id
                    ), "Space spec {vspec['space']} in volume field must be the same with space field in the configuration."
                vspec["space"] = {"@id": space_id}
            if (
                names and vspec.get("name") is None
            ):  # only use provided name if the volume has no specific name
                vspec["name"] = names[i]
        return list(map(cls.build_volume, volume_specs))

    @classmethod
    def extract_anchor(cls, spec, space=None):
        """
        The anatomical anchor of a spec: its region (or parcellation) and its
        location, and the given space, if any. One of them is required.
        """
        if spec.get("region"):
            region = spec["region"]
        elif spec.get("parcellation", {}).get("@id"):
            # a parcellation is a special region,
            # and can be used if no region is found
            region = spec["parcellation"]["@id"]
        elif spec.get("parcellation", {}).get("name"):
            region = spec["parcellation"]["name"]
        else:
            region = None

        if "location" in spec:
            location = cls.from_json(spec["location"])
        else:
            location = None

        if (region is None) and (location is None) and (space is None):
            raise RuntimeError(
                "Spec provides neither region, location nor space - no anchor can be extracted."
            )

        if "species" in spec:
            species = Species.decode(spec["species"])
        elif "ebrains" in spec:
            species = Species.decode(spec["ebrains"])
        else:
            raise ValueError(f"No species information found in spec {spec}")

        return anchor.AnatomicalAnchor(
            region=region, location=location, species=species, space=space
        )

    @classmethod
    def extract_connector(cls, spec):
        repospec = spec.get("repository", {})
        spectype = repospec["@type"]
        if spectype == "siibra/repository/zippedfile/v1.0.0":
            return repositories.ZipfileConnector(repospec["url"])
        if spectype == "siibra/repository/localfolder/v1.0.0":
            return repositories.LocalFileRepository(repospec["folder"])
        if spectype == "siibra/repository/gitlab/v1.0.0":
            return repositories.GitlabConnector(
                server=repospec["server"],
                project=repospec["project"],
                reftag=repospec["branch"],
            )
        if spectype == "siibra/repository/dataproxy/v1.0.0":
            return repositories.DataProxyConnector(
                repospec["bucketname"],
                main_folder=repospec.get("folder", ""),
            )

        logger.warning(
            "Do not know how to create a repository "
            f"connector from specification type {spectype}."
        )
        return None

    @classmethod
    def expand_files(cls, spec) -> List[SpecFile]:
        """
        One entry per file in the `files` of a spec, for builders that create
        one feature per file.

        The files are linked exactly, relative to the `repository` of the
        spec; nothing is listed. If the spec has an `@id`, each entry gets the
        id `<@id>--<key>`, so that features of one spec never share an id.

        Raises
        ------
        ValueError
            If the spec has no repository, or one no connector can be created
            for.
        """
        if "base_url" in spec:
            raise ValueError(
                f"{spec.get('@type')}: 'base_url' is not supported anymore. Give the "
                "location of the files as a 'repository', e.g. of type "
                "siibra/repository/dataproxy/v1.0.0."
            )
        if not spec.get("repository"):
            raise ValueError(f"{spec.get('@type')}: the spec needs a 'repository' for its files.")
        connector = cls.extract_connector(spec)
        if connector is None:
            raise ValueError(
                f"{spec.get('@type')}: no connector for repository type "
                f"{spec['repository'].get('@type')}."
            )
        spec_id = spec.get("@id")
        return [
            SpecFile(
                key=key,
                filename=filename,
                connector=connector,
                decode_func=find_suitable_decoder(filename, spec.get("decoder")),
                id=None if spec_id is None else f"{spec_id}--{key}",
            )
            for key, filename in spec.get("files", {}).items()
        ]

    @classmethod
    @build_type("juelich/iav/atlas/v1.0.0")
    def build_atlas(cls, spec):
        a = atlas.Atlas(
            spec["@id"],
            spec["name"],
            species=Species.decode(spec.get("species")),
            prerelease=spec.get("prerelease", False),
        )
        for space_id in spec["spaces"]:
            a._register_space(space_id)
        for parcellation_id in spec["parcellations"]:
            a._register_parcellation(parcellation_id)
        return a

    @classmethod
    @build_type("siibra/space/v0.0.1")
    def build_space(cls, spec):
        return space.Space(
            identifier=spec["@id"],
            name=spec["name"],
            species=Species.decode(spec.get("species")),
            volumes=cls.extract_volumes(
                spec, space_id=spec.get("@id"), names=[spec.get("name")]
            ),
            shortname=spec.get("shortName", ""),
            description=spec.get("description"),
            modality=spec.get("modality"),
            publications=spec.get("publications", []),
            datasets=cls.extract_datasets(spec),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    def build_region(cls, spec):
        return region.Region(
            name=spec["name"],
            children=map(cls.build_region, spec.get("children", [])),
            shortname=spec.get("shortname", ""),
            description=spec.get("description", ""),
            publications=spec.get("publications", []),
            datasets=cls.extract_datasets(spec),
            rgb=spec.get("rgb", None),
            spec=spec,
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/parcellation/v0.0.1")
    def build_parcellation(cls, spec):
        regions = []
        for regionspec in spec.get("regions", []):
            try:
                regions.append(cls.build_region(regionspec))
            except Exception as e:
                print(regionspec)
                raise e
        p = parcellation.Parcellation(
            identifier=spec["@id"],
            name=spec["name"],
            species=Species.decode(spec.get("species")),
            regions=regions,
            shortname=spec.get("shortName", ""),
            description=spec.get("description", ""),
            modality=spec.get("modality", ""),
            publications=spec.get("publications", []),
            datasets=cls.extract_datasets(spec),
            prerelease=spec.get("prerelease", False),
        )

        # add version object, if any is specified
        versionspec = spec.get("@version", None)
        if versionspec is not None:
            version = parcellation.ParcellationVersion(
                name=versionspec.get("name", None),
                parcellation=p,
                collection=versionspec.get("collectionName", None),
                prev_id=versionspec.get("@prev", None),
                next_id=versionspec.get("@next", None),
                deprecated=versionspec.get("deprecated", False),
            )
            p.version = version

        return p

    @classmethod
    def build_volumeproviders(cls, provider_specs: Dict) -> List["VolumeProvider"]:
        providers: List[VolumeProvider] = []
        for srctype, provider_spec in provider_specs.items():
            for ProviderType in VolumeProvider._SUBCLASSES:
                if srctype == ProviderType.srctype:
                    providers.append(ProviderType(provider_spec))
                    break
            else:
                if srctype not in cls._warnings_issued:
                    logger.warning(
                        f"No provider defined for volume Source type {srctype}"
                    )
                    cls._warnings_issued.append(srctype)
        assert all([isinstance(p, VolumeProvider) for p in providers])
        return providers

    @classmethod
    @build_type("siibra/volume/v0.0.1")
    def build_volume(cls, spec):
        result = volume.Volume(
            space_spec=spec.get("space", {}),
            providers=cls.build_volumeproviders(spec.get("providers")),
            name=spec.get("name", ""),
            variant=spec.get("variant"),
            datasets=cls.extract_datasets(spec),
            bbox=cls.build_boundingbox(spec),
        )
        if result._boundingbox is not None:
            assert (
                result._boundingbox._space_spec == result._space_spec
            ), "BoundingBox of a volume cannot be in a different space than the volume's space."

        return result

    @classmethod
    @build_type("siibra/map/v0.0.1")
    def build_map(cls, spec):
        # maps have no configured identifier - we require the spec filename to build one
        identifier = spec.get("@id")
        volumes = cls.extract_volumes(
            spec, space_id=spec["space"].get("@id"), name_prefix=identifier
        )

        if spec.get("represented_as_sparsemap", False):
            Maptype = sparsemap.SparseMap
        else:
            Maptype = parcellationmap.Map
        return Maptype(
            identifier=identifier,
            name=spec.get("name"),
            space_spec=spec.get("space", {}),
            parcellation_spec=spec.get("parcellation", {}),
            indices=spec.get("indices", {}),
            volumes=volumes,
            shortname=spec.get("shortName", ""),
            description=spec.get("description"),
            modality=spec.get("modality"),
            publications=spec.get("publications", []),
            datasets=cls.extract_datasets(spec),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/snapshots/ebrainsquery/v1")
    def build_ebrains_dataset(cls, spec):
        return datasets.EbrainsDataset(
            id=spec["id"],
            name=spec["name"],
            embargo_status=spec["embargoStatus"],
            cached_data=spec,
        )

    @classmethod
    @build_type("https://openminds.ebrains.eu/sands/CoordinatePoint")
    @build_type("siibra/location/point/v0.1")
    def build_point(cls, spec):
        if spec.get("@type") == "https://openminds.ebrains.eu/sands/CoordinatePoint":
            space_id = spec["coordinateSpace"]["@id"]
            coord = list(np.float16(c["value"]) for c in spec["coordinates"])
            assert all(c["unit"]["@id"] == "id.link/mm" for c in spec["coordinates"])
        elif spec.get("@type") == "siibra/location/point/v0.1":
            space_id = spec.get("space").get("@id")
            coord = spec.get("coordinate")
        else:
            raise ValueError(f"Unknown point specification: {spec}")
        return point.Point(
            coordinatespec=coord,
            space=space_id,
        )

    @classmethod
    @build_type("tmp/poly")
    @build_type("siibra/location/pointcloud/v0.1")
    def build_pointcloud(cls, spec):
        if spec.get("@type") == "tmp/poly":
            space_id = spec["coordinateSpace"]["@id"]
            coords = []
            for coord in spec["coordinates"]:
                assert all(c["unit"]["@id"] == "id.link/mm" for c in coord)
                coords.append(list(np.float16(c["value"]) for c in coord))
        elif spec.get("@type") == "siibra/location/pointcloud/v0.1":
            space_id = spec.get("space").get("@id")
            coords = [tuple(c) for c in spec.get("coordinates")]
        return pointcloud.PointCloud(coords, space=space_id)

    @classmethod
    @build_type("siibra/location/boundingbox/v0.1")
    def build_boundingbox(cls, spec):
        """
        Build the bounding box of a spec: the spec itself if it is a bounding
        box, e.g. a 'location', or else its 'boundingbox', e.g. of a volume.
        """
        if spec.get("@type") == "siibra/location/boundingbox/v0.1":
            bboxspec = spec
        else:
            bboxspec = spec.get("boundingbox", None)
        if bboxspec is None:
            return None
        space_spec = bboxspec.get("space")
        coords = [tuple(c) for c in bboxspec.get("coordinates")]
        return boundingbox.BoundingBox(coords[0], coords[1], space=space_spec)

    @classmethod
    @build_type("siibra/feature/fingerprint/receptor/v0.1")
    def build_receptor_density_fingerprint(cls, spec):
        return receptor_density_fingerprint.ReceptorDensityFingerprint(
            tsvfile=spec["file"],
            anchor=cls.extract_anchor(spec),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id", None),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/feature/tabular/v0.1")
    def build_generic_tabular(cls, spec):
        return tabular.Tabular(
            file=spec["file"],
            decoder=find_suitable_decoder(spec["file"], spec.get("decoder")),
            description=spec.get("description"),
            modality=spec.get("modality"),
            anchor=cls.extract_anchor(spec),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id", None),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/feature/tabular/regional_functional_activation/v0.1")
    def build_regional_functional_activation(cls, spec):
        return regional_functional_activation.RegionalFunctionalActivation(
            file=spec["file"],
            decoder=find_suitable_decoder(spec["file"], spec.get("decoder")),
            description=spec.get("description", ""),
            modality=spec.get("modality", "regional functional activation"),
            anchor=cls.extract_anchor(spec),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id", None),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/feature/fingerprint/celldensity/v0.1")
    def build_cell_density_fingerprint(cls, spec):
        return layerwise_cell_density.LayerwiseCellDensity(
            segmentfiles=spec["segmentfiles"],
            layerfiles=spec["layerfiles"],
            anchor=cls.extract_anchor(spec),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id", None),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/feature/profile/receptor/v0.1")
    def build_receptor_density_profile(cls, spec):
        return receptor_density_profile.ReceptorDensityProfile(
            receptor=spec["receptor"],
            tsvfile=spec["file"],
            anchor=cls.extract_anchor(spec),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id", None),
            prerelease=spec.get("prerelease", False),
            decoder_func=find_suitable_decoder(spec["file"], spec.get("decoder", None)),
        )

    @classmethod
    @build_type("siibra/feature/profile/celldensity/v0.1")
    def build_cell_density_profile(cls, spec):
        return cell_density_profile.CellDensityProfile(
            section=spec["section"],
            patch=spec["patch"],
            url=spec["file"],
            anchor=cls.extract_anchor(spec),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id", None),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    @build_type("siibra/feature/section/v0.1")
    def build_section(cls, spec):
        kwargs = {
            "name": spec.get("name"),
            "region": spec.get("region", None),
            "space_spec": spec.get("space"),
            "providers": cls.build_volumeproviders(spec.get("providers")),
            "datasets": cls.extract_datasets(spec),
            "bbox": cls.build_boundingbox(spec),
            "id": spec.get("@id", None),
            "prerelease": spec.get("prerelease", False),
        }
        modality = spec.get("modality", "")
        if modality == "cell body staining":
            return sections.CellbodyStainedSection(**kwargs)
        elif "autoradiography" in modality:
            return sections.AutoradiographySection(**kwargs)
        else:
            logger.debug(f"No defined feature type for {modality}. Creating a generic image feature.")
            kwargs["modality"] = spec.get("modality")
            return image.Image(**kwargs)

    @classmethod
    @build_type("siibra/feature/voi/v0.1")
    def build_volume_of_interest(cls, spec):
        kwargs = {
            "name": spec.get("name"),
            "region": spec.get("region", None),
            "space_spec": spec.get("space"),
            "providers": cls.build_volumeproviders(spec.get("providers")),
            "datasets": cls.extract_datasets(spec),
            "bbox": cls.build_boundingbox(spec),
            "id": spec.get("@id", None),
            "prerelease": spec.get("prerelease", False),
        }
        modality = spec.get("modality", "")
        if modality == "cell body staining":
            return volume_of_interest.CellBodyStainedVolumeOfInterest(**kwargs)
        elif modality == "blockface":
            return volume_of_interest.BlockfaceVolumeOfInterest(**kwargs)
        elif modality == "PLI HSV fibre orientation map":
            return volume_of_interest.PLIVolumeOfInterest(
                modality="HSV fibre orientation map", **kwargs
            )
        elif modality == "transmittance":
            return volume_of_interest.PLIVolumeOfInterest(
                modality="transmittance", **kwargs
            )
        elif modality == "XPCT":
            return volume_of_interest.XPCTVolumeOfInterest(modality="XPCT", **kwargs)
        elif "DTI" in modality.upper():
            return volume_of_interest.DTIVolumeOfInterest(modality=modality, **kwargs)
        # elif modality == "segmentation":
        #     return volume_of_interest.SegmentedVolumeOfInterest(**kwargs)
        elif "fMRI" in modality:
            return volume_of_interest.FMRIVolumeOfInterest(
                modality=modality, time=spec.get("time"), **kwargs
            )
        elif "MRI" in modality:
            return volume_of_interest.MRIVolumeOfInterest(modality=modality, **kwargs)
        elif modality == "LSFM":
            return volume_of_interest.LSFMVolumeOfInterest(
                modality="Light Sheet Fluorescence Microscopy", **kwargs
            )
        elif modality == "morphometry":
            return volume_of_interest.MorphometryVolumeOfInterest(
                modality="Morphometry", **kwargs
            )
        elif "autoradiography" in modality.lower():
            return volume_of_interest.AutoradiographyVolumeOfInterest(modality=modality, **kwargs)
        else:
            logger.debug(f"No defined feature type for {modality}. Creating a generic image feature.")
            kwargs["modality"] = spec.get("modality")
            return image.Image(**kwargs)

    @classmethod
    @build_type("siibra/feature/connectivitymatrix/v0.3")
    def build_connectivity_matrix(cls, spec):
        modality = spec["modality"]
        try:
            conn_cls = getattr(connectivity_features, modality)
        except Exception:
            raise ValueError(
                f"No method for building connectivity matrix of type {modality}."
            )

        kwargs = {
            "cohort": spec.get("cohort", ""),
            "modality": modality,
            "regions": spec["regions"],
            "anchor": cls.extract_anchor(spec),
            "description": spec.get("description", ""),
            "datasets": cls.extract_datasets(spec),
            "prerelease": spec.get("prerelease", False),
        }
        paradigm = spec.get("paradigm")
        if paradigm:
            kwargs["paradigm"] = paradigm
        # The keys of `files` name subjects, features, or groups of subjects.
        # A group is stored as the subject, marked as group-level so that
        # compounds of groups are not averaged.
        files_indexed_by = spec.get("files_indexed_by", "subject")
        if files_indexed_by not in ("subject", "feature", "group"):
            raise ValueError(
                f"files_indexed_by must be 'subject', 'feature' or 'group', not '{files_indexed_by}'."
            )
        indexed_by_feature = files_indexed_by == "feature"
        return [
            conn_cls(
                **kwargs,
                filename=entry.filename,
                subject="average" if indexed_by_feature else entry.key,
                feature=entry.key if indexed_by_feature else None,
                group_level=files_indexed_by == "group",
                connector=entry.connector,
                decode_func=entry.decode_func,
                id=entry.id,
            )
            for entry in cls.expand_files(spec)
        ]

    @classmethod
    @build_type("siibra/feature/timeseries/activity/v0.1")
    def build_activity_timeseries(cls, spec):
        modality = spec["modality"]
        try:
            timeseries_cls = getattr(regional_timeseries_activity, modality)
        except Exception:
            raise ValueError(f"No method for building signal table of type {modality}.")

        kwargs = {
            "cohort": spec.get("cohort", ""),
            "modality": modality,
            "regions": spec["regions"],
            "anchor": cls.extract_anchor(spec),
            "description": spec.get("description", ""),
            "datasets": cls.extract_datasets(spec),
            "timestep": spec.get("timestep"),
            "prerelease": spec.get("prerelease", False),
        }
        paradigm = spec.get("paradigm")
        if paradigm:
            kwargs["paradigm"] = paradigm
        return [
            timeseries_cls(
                **kwargs,
                filename=entry.filename,
                subject=entry.key,
                connector=entry.connector,
                decode_func=entry.decode_func,
                id=entry.id,
            )
            for entry in cls.expand_files(spec)
        ]

    @classmethod
    def _build_point_distributions(cls, spec, feature_cls) -> List["point_distribution.PointDistribution"]:
        """
        One feature per file of the spec, each with a loader of exactly that
        file. The key of the file in `files` is the feature's sample.
        """
        if "space" not in spec:
            raise ValueError("A point distribution spec needs the reference space of its points in 'space'.")
        volume_builders = cls._extract_point_distribution_volumes(spec)
        # one anchor and one list of datasets for all features of the spec;
        # the anchor's space is the space of the points
        common = {
            "anchor": cls.extract_anchor(spec, space=spec["space"]["@id"]),
            "affine": (spec.get("transform") or {}).get("affine"),
            "modality": spec.get("modality"),
            "description": spec.get("description", ""),
            "datasets": cls.extract_datasets(spec),
            "prerelease": spec.get("prerelease", False),
        }
        return [
            feature_cls(
                **common,
                sample=entry.key,
                loader=entry.connector.get_loader(entry.filename, decode_func=entry.decode_func),
                id=entry.id,
                volumes=volume_builders.get(entry.key),
            )
            for entry in cls.expand_files(spec)
        ]

    @classmethod
    def _extract_point_distribution_volumes(cls, spec) -> Dict[str, Dict[str, Callable]]:
        """
        For each sample with volumes, a function per volume name that builds
        the volume in the spec's space, given the volume's full name.
        """
        volumes = spec.get("volumes") or {}
        unknown = set(volumes) - set(spec.get("files", {}))
        if unknown:
            raise ValueError(f"'volumes' has samples that are not in 'files': {sorted(unknown)}")
        builders = {}
        for sample, volume_specs in volumes.items():
            names = [volume_spec.get("name") for volume_spec in volume_specs]
            if not all(names) or len(set(names)) != len(names):
                raise ValueError(f"The volumes of sample '{sample}' need unique names, not {names}.")
            if any("space" in volume_spec for volume_spec in volume_specs):
                raise ValueError(
                    f"The volumes of sample '{sample}' are in the space of the points; they take no 'space'."
                )
            builders[sample] = {
                volume_spec["name"]: partial(cls._build_named_volume, {**volume_spec, "space": spec["space"]})
                for volume_spec in volume_specs
            }
        return builders

    @classmethod
    def _build_named_volume(cls, spec, name: str) -> "volume.Volume":
        return cls.build_volume({**spec, "name": name})

    @classmethod
    @build_type("siibra/feature/point_distribution/cell_distribution/v0.1")
    def build_cell_distribution(cls, spec):
        return cls._build_point_distributions(spec, point_distribution.CellDistribution)

    @classmethod
    @build_type("siibra/feature/point_distribution/tracer_distribution/v0.1")
    def build_tracer_distribution(cls, spec):
        if not (spec.get("region") or spec.get("location")):
            raise ValueError("A tracer distribution spec needs its injection site as a 'region' or 'location'.")
        return cls._build_point_distributions(spec, point_distribution.TracerDistribution)

    @build_type("siibra/feature/streamlinefiberbundles/v0.2")
    def build_streamline_fiber_bundles(cls, spec):
        # Anchored to species only: such features are found by querying their
        # space, and filtered by region through BundleFilterQuery.
        if "species" in spec:
            species = Species.decode(spec["species"])
        elif "ebrains" in spec:
            species = Species.decode(spec["ebrains"])
        else:
            species = space.Space.get_instance(spec["space"]["@id"]).species
        src = spec["file"]
        decoder = find_suitable_decoder(src)
        loader = FileLoader(src, func=decoder) if path.exists(src) else HttpRequest(src, func=decoder)
        return connectivity_features.StreamlineFiberBundles(
            modality=spec["modality"],
            space_spec=spec["space"],
            loader=loader,
            anchor=anchor.AnatomicalAnchor(species=species),
            name=spec.get("name", ""),
            description=spec.get("description", ""),
            datasets=cls.extract_datasets(spec),
            id=spec.get("@id"),
            prerelease=spec.get("prerelease", False),
        )

    @classmethod
    def from_json(cls, spec: dict):

        if isinstance(spec, str):
            if path.isfile(spec):
                with open(spec, "r") as f:
                    spec = json.load(f)
            else:
                spec = json.loads(spec)

        spectype = spec.get("@type", None)
        if spectype in _registered_build_fns:
            return _registered_build_fns[spectype](cls, spec)
        else:
            raise RuntimeError(f"No factory method for specification type {spectype}.")
