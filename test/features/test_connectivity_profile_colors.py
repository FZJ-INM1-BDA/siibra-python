from unittest.mock import patch

import matplotlib
import numpy as np
import pytest
from matplotlib import colormaps
from plotly.colors import sample_colorscale

from siibra.configuration.factory import Factory
from siibra.features.feature import CompoundFeature
from siibra.retrieval import repositories

matplotlib.use("Agg")

JULICH_BRAIN_3_1 = "minds/core/parcellationatlas/v1.0.0/94c1125b-b87e-45e4-901c-00daee7f2579-310"
REGIONS = [
    "Area hOc1 (V1, 17, CalcS) left",
    "Area hOc1 (V1, 17, CalcS) right",
    "Area hOc2 (V2, 18) left",
]
# Profile of hOc1 left, sorted: 10, 4, 2 -> normalized 1.0, 0.4, 0.2 on a scale anchored at 0.
MATRIX = np.array([[10.0, 4.0, 2.0], [4.0, 10.0, 1.0], [2.0, 1.0, 10.0]])
EXPECTED_ORDER = [REGIONS[0], REGIONS[1], REGIONS[2]]
NORMALIZED = [1.0, 0.4, 0.2]


def build(matrices):
    files = {f"sub-{i}": f"sub-{i}.tsv" for i in range(len(matrices))}
    spec = {
        "modality": "StreamlineCounts",
        "cohort": "test",
        "parcellation": {"@id": JULICH_BRAIN_3_1},
        "ebrains": {"openminds/Species": "97c070c6-8e1f-4ee8-9d28-18c7945921dd"},
        "repository": {"@type": "siibra/repository/dataproxy/v1.0.0", "bucketname": "some-bucket"},
        "regions": REGIONS,
        "files": files,
        "files_indexed_by": "subject",
    }
    arrays = dict(zip(files.values(), matrices))
    return Factory.build_connectivity_matrix(spec), arrays


@pytest.fixture
def feature():
    features, arrays = build([MATRIX])
    with patch.object(
        repositories.DataProxyConnector, "get", autospec=True,
        side_effect=lambda self, filename, folder="", decode_func=None: arrays[filename],
    ):
        yield features[0]


def rgb255(colors):
    return [tuple(int(round(ch * 255)) for ch in rgb[:3]) for rgb in colors]


EXPECTED_COLORS = {
    "plotly": lambda values: rgb255(sample_colorscale("jet", values, colortype="tuple")),
    "matplotlib": lambda values: rgb255(colormaps["jet"](values)),
}


@pytest.mark.parametrize("backend", ["plotly", "matplotlib"])
def test_colorscale_of_each_backend(feature, backend):
    regions, colors = zip(*feature.get_profile_colorscale(REGIONS[0], backend=backend))
    assert [r.name for r in regions] == EXPECTED_ORDER
    assert list(colors) == EXPECTED_COLORS[backend](NORMALIZED)
    assert all(isinstance(ch, int) and 0 <= ch <= 255 for c in colors for ch in c)


def test_plotly_is_the_default_backend(feature):
    assert list(feature.get_profile_colorscale(REGIONS[0])) == list(
        feature.get_profile_colorscale(REGIONS[0], backend="plotly")
    )


@pytest.mark.parametrize("backend, gradient", [("plotly", "Viridis"), ("matplotlib", "viridis")])
def test_gradient_is_taken_from_the_backend(feature, backend, gradient):
    colors = [c for _, c in feature.get_profile_colorscale(REGIONS[0], colorgradient=gradient, backend=backend)]
    expected = (
        rgb255(sample_colorscale(gradient, NORMALIZED, colortype="tuple"))
        if backend == "plotly" else rgb255(colormaps[gradient](NORMALIZED))
    )
    assert colors == expected


@pytest.mark.parametrize("backend", ["plotly", "matplotlib"])
def test_negative_values_extend_the_scale(backend):
    matrix = np.array([[10.0, -10.0, 0.0], [-10.0, 10.0, 1.0], [0.0, 1.0, 10.0]])
    features, arrays = build([matrix])
    with patch.object(
        repositories.DataProxyConnector, "get", autospec=True,
        side_effect=lambda self, filename, folder="", decode_func=None: arrays[filename],
    ):
        colors = [
            c for _, c in features[0].get_profile_colorscale(
                REGIONS[0], min_connectivity=-np.inf, backend=backend
            )
        ]
    # 10, 0, -10 on a scale from -10 to 10
    assert colors == EXPECTED_COLORS[backend]([1.0, 0.5, 0.0])


def test_unknown_backend_is_rejected(feature):
    with pytest.raises(ValueError, match="Unknown backend 'bokeh'"):
        feature.get_profile_colorscale(REGIONS[0], backend="bokeh")


def test_colorscale_of_an_averaged_compound():
    # merged features have a 'std' column next to 'mean'; only 'mean' is coloured
    features, arrays = build([MATRIX, MATRIX * 3])
    with patch.object(
        repositories.DataProxyConnector, "get", autospec=True,
        side_effect=lambda self, filename, folder="", decode_func=None: arrays[filename],
    ):
        (compound,) = CompoundFeature._compound(features, None)
        merged = compound._get_merged_feature()
        assert list(merged.get_profile(REGIONS[0]).data.columns) == ["mean", "std"]
        colors = [c for _, c in merged.get_profile_colorscale(REGIONS[0], backend="matplotlib")]
    assert colors == EXPECTED_COLORS["matplotlib"](NORMALIZED)


def test_matplotlib_profile_bars_are_coloured(feature):
    ax = feature.plot(REGIONS[0], backend="matplotlib")
    bars = ax.patches
    assert len(bars) == 3
    expected = [tuple(ch / 255 for ch in rgb) for rgb in EXPECTED_COLORS["matplotlib"](NORMALIZED)]
    facecolors = [bar.get_facecolor()[:3] for bar in bars]
    assert np.allclose(facecolors, expected)
    # horizontal bars stay the default: widths carry the values
    assert [bar.get_width() for bar in bars] == [10.0, 4.0, 2.0]


def test_matplotlib_profile_keeps_a_given_colour(feature):
    ax = feature.plot(REGIONS[0], backend="matplotlib", color="red")
    assert all(tuple(bar.get_facecolor()[:3]) == (1.0, 0.0, 0.0) for bar in ax.patches)
