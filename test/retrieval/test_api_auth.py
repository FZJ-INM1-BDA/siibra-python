"""SIIBRA_FRONTEND=api: private data-proxy buckets read with the deployment's service account."""

import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile

import pytest
import requests_mock
from neuroglancer_scripts.accessor import DataAccessError

from siibra.commons import _read_auth_mode
from siibra.retrieval import requests as req_module
from siibra.retrieval.cache import CACHE
from siibra.retrieval.exceptions import EbrainsAuthenticationError
from siibra.retrieval.requests import (
    EbrainsAccessDeniedError,
    EbrainsRequest,
    HttpRequest,
    SiibraHttpRequestError,
    ZipfileRequest,
    _ServiceAccount,
)
from siibra.volumes.neuroglancer import _SiibraHttpAccessor, _accessor_for

BUCKET = "private-test-bucket"
BASE = f"https://data-proxy.ebrains.eu/api/v1/buckets/{BUCKET}"
CSV_URL = f"{BASE}/table.csv"
CSV = b"a,b\n1,2\n3,4\n"
STORE = "https://object.example.org"
IAM = EbrainsRequest.keycloak_endpoint
CLIENT_ID, CLIENT_SECRET = "siibra-api-private", "SECRET-VALUE-1234"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Fresh cache folder, no known private buckets, no token; api mode with credentials."""
    folder = tmp_path / "cache"
    folder.mkdir()
    monkeypatch.setattr(CACHE, "folder", str(folder))
    monkeypatch.setattr(req_module, "AUTH_MODE", "noninteractive")
    monkeypatch.setattr(req_module, "_private_buckets", set())
    monkeypatch.setattr(req_module, "KEYCLOAK_CLIENT_ID", CLIENT_ID)
    monkeypatch.setattr(req_module, "KEYCLOAK_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setattr(_ServiceAccount, "_token", None)
    monkeypatch.setattr(_ServiceAccount, "_expires_at", 0.0)
    return folder


def serve_iam(m, expires_in=300):
    """Mock the EBRAINS login: each client-credentials login hands out a new token."""
    issued = []

    def login(request, context):
        issued.append(f"service-token-{len(issued) + 1}")
        return {"access_token": issued[-1], "expires_in": expires_in, "token_type": "Bearer"}

    m.post(IAM, json=login)
    return issued


def serve_private(m, url, content, valid_tokens=None):
    """
    Mock a private data-proxy object: 401 without a token, 403 for a token
    without access, a JSON temporary link with redirect=false, else a
    redirect. The object store refuses requests that carry the token.
    """
    link = f"{STORE}/swift/{url.rsplit('/', 1)[-1]}?temp_url_sig=sig"

    def dataproxy(request, context):
        auth = request.headers.get("Authorization")
        if auth is None:
            context.status_code = 401
            return b'{"detail": "Not authenticated"}'
        if valid_tokens is not None and auth[len("Bearer "):] not in valid_tokens():
            context.status_code = 403
            return b'{"detail": "You are not granted access to the requested resource."}'
        if request.qs.get("redirect") == ["false"]:
            context.headers["Content-Type"] = "application/json"
            return json.dumps({"url": link}).encode()
        context.status_code = 307
        context.headers["Location"] = link
        return b""

    def store(request, context):
        if "Authorization" in request.headers:
            context.status_code = 401
            return b"token sent to the object store"
        return content

    m.get(url, content=dataproxy)
    m.get(link, content=store)
    return link


def to_dataproxy(m):
    return [r for r in m.request_history if r.hostname == "data-proxy.ebrains.eu"]


def not_to_dataproxy_or_iam(m):
    return [r for r in m.request_history if r.hostname not in ("data-proxy.ebrains.eu", "iam.ebrains.eu")]


# --- SIIBRA_FRONTEND takes exactly "off" or "noninteractive" ------------------------------------------

@pytest.mark.parametrize("value", [None, ""])
def test_unset_mode_is_off(value):
    assert _read_auth_mode(value, None, None) == "off"


def test_valid_modes():
    assert _read_auth_mode("off", None, None) == "off"
    assert _read_auth_mode("noninteractive", "id", "secret") == "noninteractive"


@pytest.mark.parametrize("value", ["noninteractive", "noninteractive", " api", "on", "1", "memory", "cache"])
def test_any_other_value_raises(value):
    with pytest.raises(ValueError, match="must be 'off' or 'api'"):
        _read_auth_mode(value, "id", "secret")


@pytest.mark.parametrize("client_id, client_secret", [(None, None), ("id", None), (None, "secret"), ("", "")])
def test_api_mode_without_credentials_raises(client_id, client_secret):
    with pytest.raises(ValueError, match="KEYCLOAK_CLIENT_ID and KEYCLOAK_CLIENT_SECRET"):
        _read_auth_mode("noninteractive", client_id, client_secret)


def run_import(env):
    env = {**os.environ, "SKIP_CACHEINIT_MAINTENANCE": "1", **env}
    for key in ("KEYCLOAK_CLIENT_ID", "KEYCLOAK_CLIENT_SECRET"):
        if env.get(key) is None:
            env.pop(key, None)
    code = "from siibra.retrieval import requests; print('MODE=' + requests.AUTH_MODE)"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


def test_import_fails_for_an_invalid_mode():
    result = run_import({"SIIBRA_FRONTEND": "noninteractive"})
    assert result.returncode != 0 and "must be 'off' or 'api'" in result.stderr


def test_import_fails_for_api_mode_without_credentials():
    result = run_import({"SIIBRA_FRONTEND": "noninteractive", "KEYCLOAK_CLIENT_ID": None, "KEYCLOAK_CLIENT_SECRET": None})
    assert result.returncode != 0 and "KEYCLOAK_CLIENT_ID" in result.stderr


def test_import_with_api_mode_and_credentials():
    result = run_import({"SIIBRA_FRONTEND": "noninteractive", "KEYCLOAK_CLIENT_ID": "id", "KEYCLOAK_CLIENT_SECRET": "s"})
    assert result.returncode == 0, result.stderr
    assert "MODE=api" in result.stdout


# --- off: as before, with a clearer error -------------------------------------------------

def test_off_mode_raises_a_clear_error_and_uses_no_token(monkeypatch):
    monkeypatch.setattr(req_module, "AUTH_MODE", "off")
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, CSV_URL, CSV)
        with pytest.raises(SiibraHttpRequestError, match="SIIBRA_FRONTEND=api") as e:
            HttpRequest(CSV_URL).get()
        assert e.value.status_code == 401
        assert m.call_count == 1 and "Authorization" not in m.request_history[0].headers


def test_off_mode_leaves_neuroglancer_chunks_as_before(monkeypatch):
    monkeypatch.setattr(req_module, "AUTH_MODE", "off")
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, f"{BASE}/volume/1_1_1/0-64_0-64_0-64", b"chunk")
        with pytest.raises(DataAccessError):
            _SiibraHttpAccessor(f"{BASE}/volume").fetch_file("1_1_1/0-64_0-64_0-64")
        assert m.call_count == 1


# --- api: the service account reads private buckets --------------------------------------

def test_private_object_is_read_with_the_service_account_and_cached(isolated):
    with requests_mock.Mocker() as m:
        issued = serve_iam(m)
        serve_private(m, CSV_URL, CSV)
        df = HttpRequest(CSV_URL).get()
        login = [r for r in m.request_history if r.url == IAM][0]
        calls = m.call_count
        assert HttpRequest(CSV_URL).get().equals(df)  # from the cache
        assert m.call_count == calls
    assert df.to_dict() == {"a": {0: 1, 1: 3}, "b": {0: 2, 1: 4}}
    assert login.text.count("grant_type=client_credentials") == 1
    assert f"client_id={CLIENT_ID}" in login.text and "scope=openid+team" in login.text
    authorized = [r for r in to_dataproxy(m) if "Authorization" in r.headers]
    assert len(authorized) == 1 and authorized[0].headers["Authorization"] == f"Bearer {issued[0]}"
    assert authorized[0].qs["redirect"] == ["false"]
    assert os.path.isfile(HttpRequest(CSV_URL).cachefile)  # the normal cache


def test_known_private_bucket_skips_the_anonymous_request():
    other = f"{BASE}/other.csv"
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, CSV_URL, CSV)
        serve_private(m, other, CSV)
        HttpRequest(CSV_URL).get()
        HttpRequest(other).get()
        to_other = [r for r in to_dataproxy(m) if r.url.split("?")[0] == other]
    assert len(to_other) == 1 and "Authorization" in to_other[0].headers


def test_token_is_reused_and_renewed_before_it_expires(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(req_module, "time", lambda: clock[0])
    urls = [f"{BASE}/t{i}.csv" for i in range(3)]
    with requests_mock.Mocker() as m:
        issued = serve_iam(m, expires_in=300)
        for url in urls:
            serve_private(m, url, CSV)
        HttpRequest(urls[0]).get()
        HttpRequest(urls[1]).get()
        assert len(issued) == 1
        clock[0] += 300 - _ServiceAccount.RENEW_BEFORE_EXPIRY_SEC
        HttpRequest(urls[2]).get()
        assert len(issued) == 2


def test_a_refused_token_is_renewed_once():
    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"
    with requests_mock.Mocker() as m:
        issued = serve_iam(m)
        _ServiceAccount.token()  # the first token, which the data-proxy then refuses

        def dataproxy(request, context):
            if request.headers.get("Authorization") in (None, f"Bearer {issued[0]}"):
                context.status_code = 401
                return b""
            context.headers["Content-Type"] = "application/json"
            return json.dumps({"url": link}).encode()

        m.get(CSV_URL, content=dataproxy)
        m.get(link, content=CSV)
        assert list(HttpRequest(CSV_URL).get().columns) == ["a", "b"]
    assert len(issued) == 2


def test_account_without_access_raises_access_denied():
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, CSV_URL, CSV, valid_tokens=lambda: [])
        with pytest.raises(EbrainsAccessDeniedError, match="not granted access") as e:
            HttpRequest(CSV_URL).get()
    assert e.value.status_code == 403
    assert isinstance(e.value, SiibraHttpRequestError) and isinstance(e.value, EbrainsAuthenticationError)


def test_failed_login_says_why_without_the_secret():
    with requests_mock.Mocker() as m:
        m.post(IAM, status_code=401, json={"error": "unauthorized_client", "error_description": "Invalid client secret"})
        serve_private(m, CSV_URL, CSV)
        with pytest.raises(EbrainsAuthenticationError, match="Invalid client secret") as e:
            HttpRequest(CSV_URL).get()
    assert CLIENT_SECRET not in str(e.value)


def test_parallel_requests_log_in_once():
    urls = [f"{BASE}/chunk{i}.csv" for i in range(8)]
    with requests_mock.Mocker() as m:
        issued = serve_iam(m)
        for url in urls:
            serve_private(m, url, CSV)
        with ThreadPoolExecutor(8) as ex:
            assert len(list(ex.map(lambda u: HttpRequest(u).get(), urls))) == 8
    assert len(issued) == 1


# --- the token goes to the data-proxy only ------------------------------------------------

def test_download_link_is_fetched_without_the_token():
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, CSV_URL, CSV)
        HttpRequest(CSV_URL).get()
        assert len(not_to_dataproxy_or_iam(m)) == 1
        assert "Authorization" not in not_to_dataproxy_or_iam(m)[0].headers


@pytest.mark.parametrize("ignore_redirect_param", [True, False])
def test_token_is_not_sent_to_a_link_on_the_same_host(ignore_redirect_param):
    link = f"{BASE}-store/table.csv?temp_url_sig=sig"

    def dataproxy(request, context):
        if "Authorization" not in request.headers:
            context.status_code = 401
            return b""
        if ignore_redirect_param:
            context.status_code = 302
            context.headers["Location"] = link
            return b""
        context.headers["Content-Type"] = "application/json"
        return json.dumps({"url": link}).encode()

    def store(request, context):
        context.status_code = 401 if "Authorization" in request.headers else 200
        return CSV

    with requests_mock.Mocker() as m:
        serve_iam(m)
        m.get(CSV_URL, content=dataproxy)
        m.get(link, content=store)
        assert list(HttpRequest(CSV_URL).get().columns) == ["a", "b"]


def test_download_link_without_https_is_refused():
    with requests_mock.Mocker() as m:
        serve_iam(m)
        m.get(CSV_URL, [
            {"status_code": 401},
            {"headers": {"Content-Type": "application/json"}, "json": {"url": "http://object.example.org/x"}},
        ])
        with pytest.raises(SiibraHttpRequestError, match="without https"):
            HttpRequest(CSV_URL).get()
        assert all(r.scheme == "https" for r in m.request_history)


def test_object_store_errors_quote_only_the_status():
    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"
    with requests_mock.Mocker() as m:
        serve_iam(m)
        m.get(CSV_URL, [{"status_code": 401}, {"headers": {"Content-Type": "application/json"}, "json": {"url": link}}])
        m.get(link, status_code=403, reason="Forbidden", text="<SignatureProvided>sig</SignatureProvided>")
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(CSV_URL).get()
    assert "object.example.org" in str(e.value) and "status 403 Forbidden" in str(e.value)
    assert "temp_url_sig" not in str(e.value) and "SignatureProvided" not in str(e.value)


def test_callers_authorization_header_is_replaced():
    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"
    with requests_mock.Mocker() as m:
        issued = serve_iam(m)

        def dataproxy(request, context):  # 401 for anything but the service account
            if request.headers.get("Authorization") not in [f"Bearer {t}" for t in issued]:
                context.status_code = 401
                return b""
            context.headers["Content-Type"] = "application/json"
            return json.dumps({"url": link}).encode()

        m.get(CSV_URL, content=dataproxy)
        m.get(link, content=CSV)
        HttpRequest(CSV_URL, headers={"Authorization": "Bearer someone-elses-token"}).get()
        after_first = [r.headers.get("Authorization") for r in m.request_history[1:] if r.url != IAM]
    assert after_first == [f"Bearer {issued[0]}", None]  # the service account, then the link without a token


def test_unauthorized_outside_dataproxy_buckets_does_not_log_in():
    url = "https://example.org/private/table.csv"
    with requests_mock.Mocker() as m:
        issued = serve_iam(m)
        m.get(url, status_code=401)
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(url).get()
    assert e.value.status_code == 401 and issued == []
    assert "SIIBRA_FRONTEND" not in str(e.value)


def test_public_bucket_endpoint_is_not_a_private_bucket():
    assert req_module._bucket_of(f"https://data-proxy.ebrains.eu/api/v1/public/buckets/{BUCKET}/x.csv") is None
    assert req_module._bucket_of(CSV_URL) == BUCKET


def test_private_zip_member_is_read():
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("inner/table.csv", CSV)
    url = f"{BASE}/archive.zip"
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, url, archive.getvalue())
        assert list(ZipfileRequest(url, "inner/table.csv").get().columns) == ["a", "b"]


# --- neuroglancer volumes ------------------------------------------------------------

def test_neuroglancer_accessor_reads_private_chunks():
    with requests_mock.Mocker() as m:
        serve_iam(m)
        serve_private(m, f"{BASE}/volume/info", b'{"x": 1}')
        serve_private(m, f"{BASE}/volume/1_1_1/0-64_0-64_0-64", b"chunk")
        accessor = _SiibraHttpAccessor(f"{BASE}/volume")
        assert accessor.fetch_file("info") == b'{"x": 1}'
        assert accessor.fetch_file("1_1_1/0-64_0-64_0-64") == b"chunk"
        anonymous = [r for r in to_dataproxy(m) if "Authorization" not in r.headers]
    assert len(anonymous) == 1  # only the first, before the bucket was known private


def test_accessor_choice_keeps_other_accessors(tmp_path):
    with requests_mock.Mocker() as m:
        m.get("https://example.org/volume/info", json={"scales": []})
        assert type(_accessor_for("https://example.org/volume")) is _SiibraHttpAccessor
    assert not isinstance(_accessor_for(f"file://{tmp_path}"), _SiibraHttpAccessor)


# --- tokens stay out of the logs -----------------------------------------------------

def test_set_token_does_not_log_the_token(caplog, monkeypatch):
    monkeypatch.setattr(EbrainsRequest, "_KG_API_TOKEN", None)
    caplog.set_level(logging.DEBUG, logger="siibra")
    EbrainsRequest.set_token("USER-TOKEN-1234")
    assert "USER-TOKEN-1234" not in caplog.text
