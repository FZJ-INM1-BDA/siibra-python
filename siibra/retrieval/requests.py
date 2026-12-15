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
"""Request files with decoders, lazy loading, and caching."""

from .cache import CACHE
from .exceptions import EbrainsAuthenticationError
from ..commons import (
    logger,
    HBP_AUTH_TOKEN,
    KEYCLOAK_CLIENT_ID,
    KEYCLOAK_CLIENT_SECRET,
    siibra_tqdm,
    SIIBRA_USE_LOCAL_SNAPSPOT,
    SIIBRA_FRONTEND,
)
from .. import __version__

import json
from zipfile import ZipFile
import requests
import os
from nibabel import Nifti1Image, GiftiImage, streamlines, freesurfer
from skimage import io as skimage_io
import gzip
from io import BytesIO
import urllib.parse
import pandas as pd
import numpy as np
from typing import List, Callable, Any, Optional, Set, Tuple, TYPE_CHECKING
from enum import Enum
from functools import wraps
from time import sleep, time
import re
import threading
import sys
import platform
import h5py

if platform.system() == "Linux":
    from filelock import FileLock as Lock
else:
    from filelock import SoftFileLock as Lock

if TYPE_CHECKING:
    from .repositories import GitlabConnector

USER_AGENT_HEADER = {"User-Agent": f"siibra-python/{__version__}"}


def read_as_bytesio(function: Callable, suffix: str, bytesio: BytesIO):
    """
    Helper method to provide BytesIO to methods that only takes file path and
    cannot handle BytesIO normally (e.g., `nibabel.freesurfer.read_annot()`).

    Writes the bytes to a temporary file on cache and reads with the
    original function.

    Parameters
    ----------
    function : Callable
    suffix : str
        Must match the suffix expected by the function provided.
    bytesio : BytesIO

    Returns
    -------
    Return type of the provided function.
    """
    tempfile = CACHE.build_filename(f"temp_{suffix}") + suffix
    with open(tempfile, "wb") as bf:
        bf.write(bytesio.getbuffer())
    result = function(tempfile)
    os.remove(tempfile)
    return result


DECODERS = {
    ".nii": lambda b: Nifti1Image.from_bytes(b),
    ".gii": lambda b: GiftiImage.from_bytes(b),
    ".json": lambda b: json.loads(b.decode()),
    ".tck": lambda b: streamlines.load(BytesIO(b)),
    ".csv": lambda b: pd.read_csv(BytesIO(b)),
    ".tsv": lambda b: pd.read_csv(BytesIO(b), delimiter="\t").dropna(axis=0, how="all"),
    ".txt": lambda b: pd.read_csv(BytesIO(b), delimiter=" ", header=None),
    ".zip": lambda b: ZipFile(BytesIO(b)),
    ".png": lambda b: skimage_io.imread(BytesIO(b)),
    ".npy": lambda b: np.load(BytesIO(b)),
    ".annot": lambda b: read_as_bytesio(freesurfer.read_annot, '.annot', BytesIO(b)),
    ".h5": lambda b: h5py.File(BytesIO(b)),
    ".nwb": lambda b: h5py.File(BytesIO(b)),
}


def find_suitiable_decoder(url: str) -> Callable:
    """
    By supplying a url or a filename, obtain a suitable decoder function
    for siibra to digest based on predifined DECODERS. An extra layer of 
    gzip decompresser automatically added for gzipped files.

    Parameters
    ----------
    url : str
        The url or filename with extension.

    Returns
    -------
    Callable or None
    """
    urlpath = urllib.parse.urlsplit(url).path
    if urlpath.endswith(".gz"):
        dec = find_suitiable_decoder(urlpath[:-3])
        if dec is None:
            return lambda b: gzip.decompress(b)
        else:
            return lambda b: dec(gzip.decompress(b))

    suitable_decoders = [
        dec for sfx, dec in DECODERS.items() if urlpath.endswith(sfx)
    ]
    if len(suitable_decoders) > 0:
        assert len(suitable_decoders) == 1
        return suitable_decoders[0]
    else:
        return None


class SiibraHttpRequestError(Exception):
    def __init__(self, url: str, status_code: int, msg="Cannot execute http request."):
        self.url = url
        self.status_code = status_code
        self.msg = msg
        Exception.__init__(self)

    def __str__(self):
        return f"{self.msg}\n\tStatus code: {self.status_code}\n\tUrl: {self.url:76.76}"


class EbrainsAccessDeniedError(SiibraHttpRequestError, EbrainsAuthenticationError):
    """
    A private EBRAINS data-proxy bucket refused the deployment's service
    account (SIIBRA_FRONTEND=noninteractive): the account has no access to
    it. Both a `SiibraHttpRequestError` and an `EbrainsAuthenticationError`.
    """
    def __init__(self, url: str, msg: str, status_code: int = 403):
        SiibraHttpRequestError.__init__(self, url=url, status_code=status_code, msg=msg)


class HttpRequest:
    def __init__(
        self,
        url: str,
        func: Callable = None,
        msg_if_not_cached: str = None,
        refresh=False,
        post=False,
        **kwargs,
    ):
        """
        Initialize a cached http data loader.
        It takes a URL and optional data conversion function.
        For loading, the http request is only performed if the
        result is not yet available in the disk cache.
        Leaves the interpretation of the returned content to the caller.

        Parameters
        ----------
        url : string, or None
            URL for loading raw data, which is then fed into `func`
            for creating the output.
            If None, `func` will be called without arguments.
        func : function pointer
            Function for constructing the output data
            (called on the data retrieved from `url`, if supplied)
        refresh : bool, default: False
            If True, a possibly cached content will be ignored and refreshed
        post: bool, default: False
            perform a post instead of get
        """
        assert url is not None
        self.url = url
        self._set_decoder_func(func)
        self.kwargs = kwargs
        self.cachefile = CACHE.build_filename(self.url + json.dumps(kwargs))
        self.msg_if_not_cached = msg_if_not_cached
        self.refresh = refresh
        self.post = post

    def _set_decoder_func(self, func: Callable = None):
        """
        Sets the decoder function of the HttpRequest. If `func` is None,
        it will try to find a suitable decoder.

        Parameters
        ----------
        func : Callable, default: None
        """
        self.func = func or find_suitiable_decoder(self.url)

    @property
    def cached(self):
        return os.path.isfile(self.cachefile)

    def _retrieve(self, block_size=1024, min_bytesize_with_no_progress_info=2e8):
        """
        Populates the file cache with the data from http if required.
        noop if 1/ data is already cached and 2/ refresh flag not set
        The caller should load the cachefile after _retrieve successfuly executes
        """
        if self.cached and not self.refresh:
            return

        # not yet in cache, perform http request.
        if self.msg_if_not_cached is not None:
            logger.debug(self.msg_if_not_cached)

        headers = self.kwargs.get("headers", {})
        other_kwargs = {
            key: self.kwargs[key] for key in self.kwargs if key != "headers"
        }

        http_method = requests.post if self.post else _get
        r = http_method(
            self.url,
            headers={
                **USER_AGENT_HEADER,
                **headers,
            },
            **other_kwargs,
            stream=True,
        )

        if not r.ok:
            if r.status_code == 401 and _bucket_of(self.url):
                if FRONTEND == "noninteractive":  # only a POST gets here
                    msg = (
                        "This EBRAINS data-proxy bucket is not publicly accessible, and siibra "
                        "reads private buckets with GET only."
                    )
                else:
                    msg = (
                        "This EBRAINS data-proxy bucket is not publicly accessible. siibra 0.4 "
                        "reads private buckets only in deployments set up with "
                        "SIIBRA_FRONTEND=noninteractive."
                    )
                raise SiibraHttpRequestError(status_code=401, url=self.url, msg=msg)
            raise SiibraHttpRequestError(status_code=r.status_code, url=self.url)

        size_bytes = int(r.headers.get("content-length", 0))
        if size_bytes > min_bytesize_with_no_progress_info:
            progress_bar = siibra_tqdm(
                total=size_bytes,
                unit="iB",
                unit_scale=True,
                position=0,
                leave=True,
                desc=f"Downloading {os.path.split(self.url)[-1]} ({size_bytes / 1024**2:.1f} MiB)",
            )
        temp_cachefile = f"{self.cachefile}_temp"
        lock = Lock(f"{temp_cachefile}.lock")

        with lock:
            with open(temp_cachefile, "wb") as f:
                for data in r.iter_content(block_size):
                    if size_bytes > min_bytesize_with_no_progress_info:
                        progress_bar.update(len(data))
                    f.write(data)
            if size_bytes > min_bytesize_with_no_progress_info:
                progress_bar.close()
            if self.refresh and os.path.isfile(self.cachefile):
                os.remove(self.cachefile)
            self.refresh = False
            os.rename(temp_cachefile, self.cachefile)

    def get(self):
        self._retrieve()
        with open(self.cachefile, "rb") as f:
            data = f.read()
        try:
            return data if self.func is None else self.func(data)
        except Exception as e:
            # if network error results in bad cache, it may get raised here
            # e.g. BadZipFile("File is not a zip file")
            # if that happens, remove cachefile and
            try:
                os.unlink(self.cachefile)
            except Exception:
                pass
            raise e

    @property
    def data(self):
        # for backward compatibility with old LazyHttpRequest class
        return self.get()


class ZipfileRequest(HttpRequest):
    def __init__(self, url, filename, func=None, refresh=False):
        HttpRequest.__init__(
            self, url, refresh=refresh,
            func=func or find_suitiable_decoder(filename)
        )
        self.filename = filename

    def get(self):
        self._retrieve()
        zipfile = ZipFile(self.cachefile)
        filenames = zipfile.namelist()
        matches = [fn for fn in filenames if fn.endswith(self.filename)]
        if len(matches) == 0:
            raise RuntimeError(
                f"Requested filename {self.filename} not found in archive at {self.url}"
            )
        if len(matches) > 1:
            raise RuntimeError(
                f'Requested filename {self.filename} was not unique in archive at {self.url}. Candidates were: {", ".join(matches)}'
            )
        with zipfile.open(matches[0]) as f:
            data = f.read()
        return data if self.func is None else self.func(data)


class EbrainsRequest(HttpRequest):
    """
    Implements lazy loading of HTTP Knowledge graph queries.
    """

    _KG_API_TOKEN: str = None
    _IAM_ENDPOINT: str = "https://iam.ebrains.eu/auth/realms/hbp"
    _IAM_DEVICE_ENDPOINT: str = None
    _IAM_DEVICE_MAXTRIES = 12
    _IAM_DEVICE_POLLING_INTERVAL_SEC = 5
    _IAM_DEVICE_FLOW_CLIENTID = "siibra"

    keycloak_endpoint = (
        "https://iam.ebrains.eu/auth/realms/hbp/protocol/openid-connect/token"
    )
    # init_oidc() may replace it by the one IAM announces; without this default,
    # kg_token failed with $KEYCLOAK_CLIENT_ID/_SECRET unless the device flow ran first
    _IAM_TOKEN_ENDPOINT: str = keycloak_endpoint

    def __init__(
        self, url, decoder=None, params={}, msg_if_not_cached=None, post=False
    ):
        """Construct an EBRAINS request."""
        # NOTE: we do not pass params and header here,
        # since we want to evaluate them late in the get() method.
        # This is nice because it allows to set env. variable KG_TOKEN only when
        # really needed, and not necessarily on package initialization.
        self.params = params
        HttpRequest.__init__(self, url, decoder, msg_if_not_cached, post=post)

    @classmethod
    def init_oidc(cls):
        resp = requests.get(f"{cls._IAM_ENDPOINT}/.well-known/openid-configuration")
        json_resp = resp.json()
        if "token_endpoint" in json_resp:
            logger.debug(
                f"token_endpoint exists in .well-known/openid-configuration. Setting _IAM_TOKEN_ENDPOINT to {json_resp.get('token_endpoint')}"
            )
            cls._IAM_TOKEN_ENDPOINT = json_resp.get("token_endpoint")
        else:
            logger.warning(
                "expect token endpoint in .well-known/openid-configuration, but was not present"
            )

        if "device_authorization_endpoint" in json_resp:
            logger.debug(
                f"device_authorization_endpoint exists in .well-known/openid-configuration. setting _IAM_DEVICE_ENDPOINT to {json_resp.get('device_authorization_endpoint')}"
            )
            cls._IAM_DEVICE_ENDPOINT = json_resp.get("device_authorization_endpoint")
        else:
            logger.warning(
                "expected device_authorization_endpoint in .well-known/openid-configuration, but was not present"
            )

    @classmethod
    def fetch_token(cls, **kwargs):
        """
        Fetch an EBRAINS token using commandline-supplied username/password
        using the data proxy endpoint.


        :ref:`Details on how to access EBRAINS are here.<accessEBRAINS>`
        """
        cls.device_flow(**kwargs)

    @classmethod
    def device_flow(cls, **kwargs):
        if all(
            [
                not sys.__stdout__.isatty(),  # if is tty, do not raise
                not any(
                    k in ["JPY_INTERRUPT_EVENT", "JPY_PARENT_PID"] for k in os.environ
                ),  # if is notebook environment, do not raise
                not os.getenv(
                    "SIIBRA_ENABLE_DEVICE_FLOW"
                ),  # if explicitly enabled by env var, do not raise
            ]
        ):
            raise EbrainsAuthenticationError(
                "sys.stdout is not tty, SIIBRA_ENABLE_DEVICE_FLOW is not set,"
                "and not running in a notebook. Are you running in batch mode?"
            )

        cls.init_oidc()

        def get_scope() -> str:
            scope = kwargs.get("scope")
            if not scope:
                return None
            if not isinstance(scope, list):
                logger.warning("scope needs to be a list, is but is not... skipping")
                return None
            if not all(isinstance(scope, str) for scope in scope):
                logger.warning("scope needs to be all str, but is not")
                return None
            if len(scope) == 0:
                logger.warning("provided empty list as scope... skipping")
                return None
            return "+".join(scope)

        scope = get_scope()

        data = {"client_id": cls._IAM_DEVICE_FLOW_CLIENTID}

        if scope:
            data["scope"] = scope

        resp = requests.post(url=cls._IAM_DEVICE_ENDPOINT, data=data)
        resp.raise_for_status()
        resp_json = resp.json()
        logger.debug("device flow, request full json:", resp_json)

        assert "verification_uri_complete" in resp_json
        assert "device_code" in resp_json

        device_code = resp_json.get("device_code")

        print("***")
        print(f"To continue, please go to {resp_json.get('verification_uri_complete')}")
        print("***")

        attempt_number = 0
        sleep_timer = cls._IAM_DEVICE_POLLING_INTERVAL_SEC
        while True:
            # TODO the polling is a little busted at the moment.
            # need to speak to axel to shorten the polling duration
            sleep(sleep_timer)

            logger.debug("Calling endpoint")
            if attempt_number > cls._IAM_DEVICE_MAXTRIES:
                message = (
                    f"exceeded max attempts: {cls._IAM_DEVICE_MAXTRIES}, aborting..."
                )
                logger.error(message)
                raise EbrainsAuthenticationError(message)
            attempt_number += 1
            resp = requests.post(
                url=cls._IAM_TOKEN_ENDPOINT,
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "client_id": cls._IAM_DEVICE_FLOW_CLIENTID,
                    "device_code": device_code,
                },
            )

            if resp.status_code == 200:
                json_resp = resp.json()
                logger.debug("Device flow sucessful:", json_resp)
                cls._KG_API_TOKEN = json_resp.get("access_token")
                print("ebrains token successfuly set.")
                break

            if resp.status_code == 400:
                json_resp = resp.json()
                error = json_resp.get("error")
                if error == "slow_down":
                    sleep_timer += 1
                logger.debug(f"400 error: {resp.content}")
                continue

            raise EbrainsAuthenticationError(resp.content)

    @classmethod
    def set_token(cls, token):
        logger.info("Setting EBRAINS Knowledge Graph authentication token.")
        cls._KG_API_TOKEN = token

    @property
    def kg_token(self):
        # token is available, return it
        if self.__class__._KG_API_TOKEN is not None:
            return self.__class__._KG_API_TOKEN

        # See if a token is directly provided in  $HBP_AUTH_TOKEN
        if HBP_AUTH_TOKEN:
            self.__class__._KG_API_TOKEN = HBP_AUTH_TOKEN
            return self.__class__._KG_API_TOKEN

        # try KEYCLOAK. Requires the following environment variables set:
        # KEYCLOAK_ENDPOINT, KEYCLOAK_CLIENT_ID, KEYCLOAK_CLIENT_SECRET

        if KEYCLOAK_CLIENT_ID is not None and KEYCLOAK_CLIENT_SECRET is not None:
            logger.info("Getting an EBRAINS token via keycloak client configuration...")
            result = requests.post(
                self.__class__._IAM_TOKEN_ENDPOINT,
                data=(
                    f"grant_type=client_credentials&client_id={KEYCLOAK_CLIENT_ID}"
                    f"&client_secret={KEYCLOAK_CLIENT_SECRET}"
                    "&scope=kg-nexus-role-mapping%20kg-nexus-service-account-mock"
                ),
                headers={
                    "content-type": "application/x-www-form-urlencoded",
                    **USER_AGENT_HEADER,
                },
            )
            try:
                content = json.loads(result.content.decode("utf-8"))
            except json.JSONDecodeError as error:
                logger.error(f"Invalid json from keycloak:{error}")
                self.__class__._KG_API_TOKEN = None
            if "error" in content:
                logger.error(content["error_description"])
                self.__class__._KG_API_TOKEN = None
            self.__class__._KG_API_TOKEN = content["access_token"]

        if self.__class__._KG_API_TOKEN is None:
            # No success getting the token
            raise RuntimeError(
                "No access token for EBRAINS Knowledge Graph found. "
                "If you do not have an EBRAINS account, please first register at "
                "https://ebrains.eu/register. Then, use one of the following option: "
                "\n 1. Let siibra get you a token by using siibra.fetch_ebrains_token() and follow the prompt."
                "\n 2. If you know how to get a token yourself, set it as $HBP_AUTH_TOKEN or siibra.set_ebrains_token()"
                "\n 3. If you are an application developer, you might configure keycloak access by setting $KEYCLOAK_CLIENT_ID"
                "and $KEYCLOAK_CLIENT_SECRET."
            )

        return self.__class__._KG_API_TOKEN

    @property
    def auth_headers(self):
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.kg_token}",
        }

    def get(self):
        """Evaluate KG Token is evaluated only on execution of the request."""
        self.kwargs = {"headers": self.auth_headers, "params": self.params}
        return super().get()


# Whether siibra reads private EBRAINS data-proxy buckets, see
# SIIBRA_FRONTEND in siibra.commons. Read at import; a module attribute
# only so that tests can change it.
FRONTEND = SIIBRA_FRONTEND

_BUCKETS_PREFIX = "https://data-proxy.ebrains.eu/api/v1/buckets/"
_BUCKET_URL = re.compile(r"^https://data-proxy\.ebrains\.eu/api/v1/buckets/(?P<bucket>[^/?#]+)")
_private_buckets: Set[str] = set()


class _ServiceAccount:
    """
    The deployment's own EBRAINS identity in noninteractive mode: a service
    account, logged in with client credentials ($KEYCLOAK_CLIENT_ID and
    $KEYCLOAK_CLIENT_SECRET). Its token is shared by all threads of the
    process and renewed shortly before it expires.
    """

    # "team" puts the account's collab roles into the token, which the
    # data-proxy needs to grant access to collab buckets.
    SCOPE = "openid team"
    RENEW_BEFORE_EXPIRY_SEC = 60
    # the login runs while holding the lock, so it must not hang
    LOGIN_TIMEOUT_SEC = 30

    _token: Optional[str] = None
    _expires_at: float = 0.0
    _lock = threading.Lock()

    @classmethod
    def token(cls) -> str:
        with cls._lock:
            if cls._token is None or time() >= cls._expires_at - cls.RENEW_BEFORE_EXPIRY_SEC:
                cls._token, cls._expires_at = cls._login()
            return cls._token

    @classmethod
    def _login(cls) -> Tuple[str, float]:
        r = requests.post(
            EbrainsRequest.keycloak_endpoint,
            data={
                "grant_type": "client_credentials",
                "client_id": KEYCLOAK_CLIENT_ID,
                "client_secret": KEYCLOAK_CLIENT_SECRET,
                "scope": cls.SCOPE,
            },
            headers=USER_AGENT_HEADER,
            timeout=cls.LOGIN_TIMEOUT_SEC,
        )
        try:
            body = r.json()
        except requests.exceptions.JSONDecodeError:
            body = {}
        if not r.ok or "access_token" not in body:
            reason = body.get("error_description") or body.get("error") or f"status {r.status_code}"
            raise EbrainsAuthenticationError(
                f"The EBRAINS login of the service account for SIIBRA_FRONTEND=noninteractive "
                f"failed: {reason}"
            )
        # without "expires_in", renew on every use rather than risk an expired token
        lifetime = float(body.get("expires_in", 0))
        return body["access_token"], time() + lifetime


def _bucket_of(url: str) -> Optional[str]:
    """The data-proxy bucket that `url` points into, if any."""
    match = _BUCKET_URL.match(url) if isinstance(url, str) else None
    return None if match is None else match.group("bucket")


def _failure_detail(r: requests.Response, limit: int = 300) -> str:
    """The reason the data-proxy gave for refusing a request, shortened for error messages."""
    try:
        body = r.json()
        text = body.get("detail", r.text) if isinstance(body, dict) else r.text
    except requests.exceptions.JSONDecodeError:
        text = r.text
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[:limit] + "..."
    return f"status {r.status_code}: {text}" if text else f"status {r.status_code}"


def _temporary_link(get: Callable[..., requests.Response], url: str, bucket: str, kwargs: dict) -> str:
    """
    Ask the data-proxy, with the service account's token, for a temporary
    download link to `url` (`redirect=false`), using `get`.
    """
    r = get(
        url,
        params={**dict(kwargs.get("params") or {}), "redirect": "false"},
        headers={**USER_AGENT_HEADER, "Authorization": f"Bearer {_ServiceAccount.token()}"},
        allow_redirects=False,  # a redirect must not carry the token along
        timeout=kwargs.get("timeout"),
    )
    try:
        if r.is_redirect:  # the data-proxy redirected anyway
            # an absolute Location replaces the URL; a relative one is resolved against it
            link = urllib.parse.urljoin(url, r.headers["Location"])
        elif r.ok:
            try:
                body = r.json()
            except requests.exceptions.JSONDecodeError:
                body = None
            link = body.get("url") if isinstance(body, dict) else None
            if not link:
                raise SiibraHttpRequestError(
                    url=url, status_code=r.status_code,
                    msg="The EBRAINS data-proxy answered without a download link.",
                )
        elif r.status_code in (401, 403):
            raise EbrainsAccessDeniedError(
                url=url, status_code=r.status_code,
                msg=(
                    f"The EBRAINS data-proxy refused the service account "
                    f"(SIIBRA_FRONTEND=noninteractive) for the private bucket '{bucket}' "
                    f"({_failure_detail(r)})."
                ),
            )
        else:
            raise SiibraHttpRequestError(
                url=url, status_code=r.status_code,
                msg=f"The EBRAINS data-proxy gave no download link ({_failure_detail(r)}).",
            )
        if urllib.parse.urlsplit(link).scheme != "https":
            raise SiibraHttpRequestError(
                url=url, status_code=r.status_code,
                msg="The EBRAINS data-proxy gave a download link without https, which siibra does not use.",
            )
        return link
    finally:
        r.close()


def _download(get: Callable[..., requests.Response], link: str, url: str, kwargs: dict) -> requests.Response:
    """
    Download a temporary link with `get`, without a token. The caller's
    other headers, e.g. a byte range, and arguments, e.g. `stream`, are kept.
    """
    headers = {key: val for key, val in (kwargs.get("headers") or {}).items() if key.lower() != "authorization"}
    other_kwargs = {key: val for key, val in kwargs.items() if key not in ("headers", "params", "auth")}
    r = get(link, headers=headers, **other_kwargs)
    if r.ok:
        return r
    r.close()
    # status only: object stores may echo parts of the signed link in their answers
    status = f"status {r.status_code} {r.reason}" if r.reason else f"status {r.status_code}"
    raise SiibraHttpRequestError(
        url=url, status_code=r.status_code,
        msg=f"The download link from the EBRAINS data-proxy failed at {urllib.parse.urlsplit(link).netloc} ({status}).",
    )


def with_service_account(get: Callable[..., requests.Response]) -> Callable[..., requests.Response]:
    """
    Decorate a GET function that takes a URL and keyword arguments, such as
    `requests.get` or a session's `get`.

    In noninteractive mode, a GET that an EBRAINS data-proxy bucket answers
    with 401 is repeated with the deployment's service account, and the
    bucket is remembered as private, so that later GETs to it skip the
    anonymous attempt. Like the official EBRAINS client (ebrains-storage),
    `get` asks the data-proxy for a temporary download link with the token,
    without following redirects, then downloads the link without the token.
    As all requests go through `get`, a session's `get` reuses its
    connections. Everything else, and everything in "off" mode, is `get`
    unchanged.
    """
    @wraps(get)
    def get_with_service_account(url: str, **kwargs) -> requests.Response:
        bucket = _bucket_of(url)
        if FRONTEND != "noninteractive" or bucket is None:
            return get(url, **kwargs)
        if bucket not in _private_buckets:
            r = get(url, **kwargs)
            if r.status_code != 401:
                return r
            r.close()
            _private_buckets.add(bucket)
            logger.info(f"The EBRAINS data-proxy bucket '{bucket}' is private; reading it with the service account.")
        link = _temporary_link(get, url, bucket, kwargs)
        return _download(get, link, url, kwargs)

    return get_with_service_account


@with_service_account
def _get(url: str, **kwargs) -> requests.Response:
    """The GET of HttpRequest: plain `requests.get`, which reads private buckets in noninteractive mode."""
    return requests.get(url, **kwargs)


def try_all_connectors():
    def outer(fn):
        @wraps(fn)
        def inner(self: "GitlabProxyEnum", *args, **kwargs):
            exceptions = []
            for connector in self.connectors:
                try:
                    return fn(self, *args, connector=connector, **kwargs)
                except Exception as e:
                    exceptions.append(e)
            else:
                for exc in exceptions:
                    logger.error(exc)
                raise Exception("try_all_connectors failed")

        return inner

    return outer


class GitlabProxyEnum(Enum):
    DATASET_V1 = "DATASET_V1"
    PARCELLATIONREGION_V1 = "PARCELLATIONREGION_V1"
    DATASET_V3 = "DATASET_V3"
    DATASETVERSION_V3 = "DATASETVERSION_V3"

    @property
    def connectors(self) -> List["GitlabConnector"]:
        servers = [
            ("https://jugit.fz-juelich.de", 7846),
            ("https://gitlab.ebrains.eu", 421),
        ]
        from .repositories import GitlabConnector, LocalFileRepository

        if SIIBRA_USE_LOCAL_SNAPSPOT:
            logger.info(f"Using localsnapshot at {SIIBRA_USE_LOCAL_SNAPSPOT}")
            return [LocalFileRepository(SIIBRA_USE_LOCAL_SNAPSPOT)]
        return [
            GitlabConnector(server[0], server[1], "master", archive_mode=True)
            for server in servers
        ]

    @try_all_connectors()
    def search_files(
        self,
        folder: str,
        suffix=None,
        recursive=True,
        *,
        connector: "GitlabConnector" = None,
    ) -> List[str]:
        assert connector
        return connector.search_files(folder, suffix=suffix, recursive=recursive)

    @try_all_connectors()
    def get(self, filename, decode_func=None, *, connector: "GitlabConnector" = None):
        assert connector
        return connector.get(filename, "", decode_func)


class GitlabProxy(HttpRequest):
    folder_dict = {
        GitlabProxyEnum.DATASET_V1: "ebrainsquery/v1/dataset",
        GitlabProxyEnum.DATASET_V3: "ebrainsquery/v3/Dataset",
        GitlabProxyEnum.DATASETVERSION_V3: "ebrainsquery/v3/DatasetVersion",
        GitlabProxyEnum.PARCELLATIONREGION_V1: "ebrainsquery/v1/parcellationregions",
    }

    def __init__(
        self,
        flavour: GitlabProxyEnum,
        instance_id=None,
        postprocess: Callable[["GitlabProxy", Any], Any] = (
            lambda proxy, obj: obj
            if hasattr(proxy, "instance_id") and proxy.instance_id
            else {"results": obj}
        ),
    ):
        if flavour not in GitlabProxyEnum:
            raise RuntimeError("Can only proxy enum members")

        self.flavour = flavour
        self.folder = self.folder_dict[flavour]
        self.postprocess = postprocess
        self.instance_id = instance_id
        self._cached_files = None

    def get(self):
        if self.instance_id:
            return self.postprocess(
                self, self.flavour.get(f"{self.folder}/{self.instance_id}.json")
            )
        return self.postprocess(self, self.flavour.get(f"{self.folder}/_all.json"))


class MultiSourceRequestException(Exception):
    pass


class MultiSourcedRequest:
    requests: List[HttpRequest] = []

    def __init__(self, requests: List[HttpRequest]) -> None:
        self.requests = requests

    def get(self):
        exceptions = []
        for req in self.requests:
            try:
                return req.get()
            except Exception as e:
                exceptions.append(e)
        else:
            raise MultiSourceRequestException(
                "All requests failed:\n" + "\n".join(str(exc) for exc in exceptions)
            )

    @property
    def data(self):
        return self.get()
