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
"""Exceptions concerning file retrieval processes."""


class NoSiibraConfigMirrorsAvailableException(Exception):
    pass


class TagNotFoundException(Exception):
    pass


class EbrainsAuthenticationError(Exception):
    pass


class EbrainsLoginNotCompletedError(EbrainsAuthenticationError):
    """
    The interactive EBRAINS login was started, but the user did not complete
    it: it timed out, or the user refused it. Not raised for errors of the
    network or of EBRAINS IAM.
    """
    pass
