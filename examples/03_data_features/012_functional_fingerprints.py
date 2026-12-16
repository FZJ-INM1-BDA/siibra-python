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

"""
.. _012_functional_fingerprints
:bdg-secondary:`Intermediate`

Regional functional activation and functional fingerprints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`siibra` provides the mean activation of 300 task-fMRI activation maps from
the Individual Brain Charting (IBC) project within every region of each
labelled parcellation map in MNI152 space. For one activation map, this gives
a value per region, which can colorize the parcellation. For one region, it
gives the region's functional fingerprint across all activation maps.
"""

# %%
import siibra

# %%
# We start with the whole parcellation. Querying Julich-Brain v3.1 for
# regional functional activation returns one feature whose data has
# activation maps as rows and regions as columns.
julich_brain = siibra.parcellations.get("julich 3.1")
julichbrain_func_activation = siibra.features.get(
    julich_brain, siibra.features.functional.RegionalFunctionalActivation
)[0]
print(julichbrain_func_activation.name)