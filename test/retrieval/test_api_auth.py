"""SIIBRA_FRONTEND=noninteractive: private data-proxy buckets read with the deployment's service account."""

import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile

import pytest
import requests
import requests_mock
from neuroglancer_scripts.accessor import DataAccessError
from neuroglancer_scripts.http_accessor import HttpAccessor

from siibra.commons import _read_frontend_mode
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
    with_service_account,
)
from siibra.volumes.neuroglancer import _accessor_for

BUCKET = "private-test-bucket"
BUCKETS = "https://data-proxy.ebrains.eu/api/v1/buckets/"
BASE = f"{BUCKETS}{BUCKET}"
CSV_URL = f"{BASE}/table.csv"
CSV = b"a,b\n1,2\n3,4\n"
STORE = "https://object.example.org"
IAM = EbrainsRequest.keycloak_endpoint
CLIENT_ID, CLIENT_SECRET = "siibra-api-private", "SECRET-VALUE-1234"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Fresh cache folder, no known private buckets, no token; noninteractive mode with credentials."""
    folder = tmp_path / "cache"
    folder.mkdir()
    monkeypatch.setattr(CACHE, "folder", str(folder))
    monkeypatch.setattr(req_module, "FRONTEND", "noninteractive")
    monkeypatch.setattr(req_module, "_private_buckets", set())
    monkeypatch.setattr(req_module, "KEYCLOAK_CLIENT_ID", CLIENT_ID)
    monkeypatch.setattr(req_module, "KEYCLOAK_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setattr(_ServiceAccount, "_token", None)
    monkeypatch.setattr(_ServiceAccount, "_expires_at", 0.0)
    return folder


@pytest.fixture(autouse=True)
def m():
    """Mock servers for every request in a test."""
    with requests_mock.Mocker() as mocker:
        yield mocker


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


def to_store(m):
    return [r for r in m.request_history if r.hostname == "object.example.org"]


def logins(m):
    return [r for r in m.request_history if r.url == IAM]


# --- SIIBRA_FRONTEND takes exactly "off" or "noninteractive" ----------------------------------

@pytest.mark.parametrize("value", [None, ""])
def test_unset_mode_is_off(value):
    assert _read_frontend_mode(value, None, None) == "off"


def test_valid_modes():
    assert _read_frontend_mode("off", None, None) == "off"
    assert _read_frontend_mode("noninteractive", "id", "secret") == "noninteractive"


@pytest.mark.parametrize("value", ["NONINTERACTIVE", "Noninteractive", " noninteractive", "api", "on", "1", "cache"])
def test_any_other_value_raises(value):
    with pytest.raises(ValueError, match="must be 'off' or 'noninteractive'"):
        _read_frontend_mode(value, "id", "secret")


@pytest.mark.parametrize("client_id, client_secret", [(None, None), ("id", None), (None, "secret"), ("", "")])
def test_noninteractive_mode_without_credentials_raises(client_id, client_secret):
    with pytest.raises(ValueError, match="KEYCLOAK_CLIENT_ID and KEYCLOAK_CLIENT_SECRET"):
        _read_frontend_mode("noninteractive", client_id, client_secret)


def run_import(env):
    env = {**os.environ, "SKIP_CACHEINIT_MAINTENANCE": "1", **env}
    for key in ("KEYCLOAK_CLIENT_ID", "KEYCLOAK_CLIENT_SECRET"):
        if env.get(key) is None:
            env.pop(key, None)
    code = "from siibra.retrieval import requests; print('MODE=' + requests.FRONTEND)"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)


def test_import_fails_for_an_invalid_mode():
    result = run_import({"SIIBRA_FRONTEND": "Noninteractive"})
    assert result.returncode != 0 and "must be 'off' or 'noninteractive'" in result.stderr


def test_import_fails_for_noninteractive_mode_without_credentials():
    result = run_import({"SIIBRA_FRONTEND": "noninteractive", "KEYCLOAK_CLIENT_ID": None, "KEYCLOAK_CLIENT_SECRET": None})
    assert result.returncode != 0 and "KEYCLOAK_CLIENT_ID" in result.stderr


def test_import_with_noninteractive_mode_and_credentials():
    result = run_import({"SIIBRA_FRONTEND": "noninteractive", "KEYCLOAK_CLIENT_ID": "id", "KEYCLOAK_CLIENT_SECRET": "s"})
    assert result.returncode == 0, result.stderr
    assert "MODE=noninteractive" in result.stdout


# --- off: as before, with a clearer error -------------------------------------------------

def test_off_mode_raises_a_clear_error_and_uses_no_token(m, monkeypatch):
    monkeypatch.setattr(req_module, "FRONTEND", "off")
    serve_iam(m)
    serve_private(m, CSV_URL, CSV)
    with pytest.raises(SiibraHttpRequestError, match="SIIBRA_FRONTEND=noninteractive") as e:
        HttpRequest(CSV_URL).get()
    assert e.value.status_code == 401
    assert len(m.request_history) == 1 and "Authorization" not in m.request_history[0].headers


def test_off_mode_leaves_neuroglancer_chunks_as_before(m, monkeypatch):
    monkeypatch.setattr(req_module, "FRONTEND", "off")
    serve_iam(m)
    serve_private(m, f"{BASE}/volume/info", b'{"scales": []}')
    serve_private(m, f"{BASE}/volume/1_1_1/0-64_0-64_0-64", b"chunk")
    with pytest.raises(DataAccessError):
        _accessor_for(f"{BASE}/volume").fetch_file("1_1_1/0-64_0-64_0-64")
    assert logins(m) == []


# --- noninteractive: the service account reads private buckets ---------------------------

def test_private_object_is_read_with_the_service_account_and_cached(m):
    issued = serve_iam(m)
    serve_private(m, CSV_URL, CSV)
    df = HttpRequest(CSV_URL).get()
    calls = len(m.request_history)
    assert HttpRequest(CSV_URL).get().equals(df)  # from the cache
    assert len(m.request_history) == calls
    assert df.to_dict() == {"a": {0: 1, 1: 3}, "b": {0: 2, 1: 4}}
    login = logins(m)[0]
    assert login.timeout == _ServiceAccount.LOGIN_TIMEOUT_SEC
    assert "grant_type=client_credentials" in login.text
    assert f"client_id={CLIENT_ID}" in login.text and "scope=openid+team" in login.text
    authorized = [r for r in to_dataproxy(m) if "Authorization" in r.headers]
    assert len(authorized) == 1 and authorized[0].headers["Authorization"] == f"Bearer {issued[0]}"
    assert authorized[0].qs["redirect"] == ["false"]
    assert os.path.isfile(HttpRequest(CSV_URL).cachefile)  # the normal cache


def test_known_private_bucket_skips_the_anonymous_request(m):
    other = f"{BASE}/other.csv"
    serve_iam(m)
    serve_private(m, CSV_URL, CSV)
    serve_private(m, other, CSV)
    HttpRequest(CSV_URL).get()
    HttpRequest(other).get()
    to_other = [r for r in to_dataproxy(m) if r.url.split("?")[0] == other]
    assert len(to_other) == 1 and "Authorization" in to_other[0].headers


def test_token_is_reused_and_renewed_before_it_expires(m, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(req_module, "time", lambda: clock[0])
    urls = [f"{BASE}/t{i}.csv" for i in range(3)]
    issued = serve_iam(m, expires_in=300)
    for url in urls:
        serve_private(m, url, CSV)
    HttpRequest(urls[0]).get()
    HttpRequest(urls[1]).get()
    assert len(issued) == 1
    clock[0] += 300 - _ServiceAccount.RENEW_BEFORE_EXPIRY_SEC
    HttpRequest(urls[2]).get()
    assert len(issued) == 2


def test_refused_service_account_raises_access_denied(m):
    serve_iam(m)
    serve_private(m, CSV_URL, CSV, valid_tokens=lambda: [])
    with pytest.raises(EbrainsAccessDeniedError, match="refused the service account") as e:
        HttpRequest(CSV_URL).get()
    assert e.value.status_code == 403
    assert "not granted access" in str(e.value) and BUCKET in str(e.value)
    # callers catching either of the general errors still catch it
    assert isinstance(e.value, SiibraHttpRequestError)
    assert isinstance(e.value, EbrainsAuthenticationError)


def test_access_denied_is_importable_from_the_retrieval_package():
    from siibra.retrieval import EbrainsAccessDeniedError as exported
    assert exported is EbrainsAccessDeniedError


def test_failed_login_says_why_without_the_secret(m):
    m.post(IAM, status_code=401, json={"error": "unauthorized_client", "error_description": "Invalid client secret"})
    serve_private(m, CSV_URL, CSV)
    with pytest.raises(EbrainsAuthenticationError, match="Invalid client secret") as e:
        HttpRequest(CSV_URL).get()
    assert CLIENT_SECRET not in str(e.value)


def test_parallel_requests_log_in_once(m):
    urls = [f"{BASE}/chunk{i}.csv" for i in range(8)]
    issued = serve_iam(m)
    for url in urls:
        serve_private(m, url, CSV)
    with ThreadPoolExecutor(8) as ex:
        assert len(list(ex.map(lambda u: HttpRequest(u).get(), urls))) == 8
    assert len(issued) == 1


def test_private_zip_member_is_read(m):
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("inner/table.csv", CSV)
    url = f"{BASE}/archive.zip"
    serve_iam(m)
    serve_private(m, url, archive.getvalue())
    assert list(ZipfileRequest(url, "inner/table.csv").get().columns) == ["a", "b"]


def test_post_to_a_private_bucket_is_refused_without_a_token(m):
    issued = serve_iam(m)
    m.post(CSV_URL, status_code=401)
    with pytest.raises(SiibraHttpRequestError, match="with GET only") as e:
        HttpRequest(CSV_URL, post=True).get()
    assert e.value.status_code == 401
    assert issued == [] and all("Authorization" not in r.headers for r in m.request_history)


# --- the token goes to the data-proxy only ------------------------------------------------

def test_download_link_is_fetched_without_the_token(m):
    serve_iam(m)
    serve_private(m, CSV_URL, CSV)
    HttpRequest(CSV_URL).get()
    assert len(to_store(m)) == 1 and "Authorization" not in to_store(m)[0].headers


@pytest.mark.parametrize("ignore_redirect_param", [True, False])
def test_token_is_not_sent_to_a_link_on_the_same_host(m, ignore_redirect_param):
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

    serve_iam(m)
    m.get(CSV_URL, content=dataproxy)
    m.get(link, content=store)
    assert list(HttpRequest(CSV_URL).get().columns) == ["a", "b"]


def test_absolute_location_on_another_host_is_followed_without_the_token(m):
    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"

    def dataproxy(request, context):  # ignores redirect=false and redirects
        if "Authorization" not in request.headers:
            context.status_code = 401
            return b""
        context.status_code = 307
        context.headers["Location"] = link
        return b""

    serve_iam(m)
    m.get(CSV_URL, content=dataproxy)
    m.get(link, content=CSV)
    assert list(HttpRequest(CSV_URL).get().columns) == ["a", "b"]
    assert len(to_store(m)) == 1 and "Authorization" not in to_store(m)[0].headers


def test_download_link_without_https_is_refused(m):
    serve_iam(m)
    m.get(CSV_URL, [
        {"status_code": 401},
        {"headers": {"Content-Type": "application/json"}, "json": {"url": "http://object.example.org/x"}},
    ])
    with pytest.raises(SiibraHttpRequestError, match="without https"):
        HttpRequest(CSV_URL).get()
    assert all(r.scheme == "https" for r in m.request_history)


def test_invalid_json_from_the_dataproxy_is_a_clear_error(m):
    serve_iam(m)
    m.get(CSV_URL, [
        {"status_code": 401},
        {"headers": {"Content-Type": "application/json"}, "text": "not json"},
    ])
    with pytest.raises(SiibraHttpRequestError, match="without a download link"):
        HttpRequest(CSV_URL).get()


def test_object_store_errors_quote_only_the_status(m):
    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"
    serve_iam(m)
    m.get(CSV_URL, [{"status_code": 401}, {"headers": {"Content-Type": "application/json"}, "json": {"url": link}}])
    m.get(link, status_code=403, reason="Forbidden", text="<SignatureProvided>sig</SignatureProvided>")
    with pytest.raises(SiibraHttpRequestError) as e:
        HttpRequest(CSV_URL).get()
    assert "object.example.org" in str(e.value) and "status 403 Forbidden" in str(e.value)
    assert "temp_url_sig" not in str(e.value) and "SignatureProvided" not in str(e.value)


def test_callers_authorization_header_is_replaced(m):
    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"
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


def test_byte_ranges_go_to_the_download_only(m):
    serve_iam(m)
    link = serve_private(m, CSV_URL, CSV)
    assert req_module._get(CSV_URL, headers={"Range": "bytes=0-3"}).content == CSV
    link_request = [q for q in to_dataproxy(m) if "Authorization" in q.headers][0]
    download = [q for q in m.request_history if q.url == link][0]
    assert "Range" not in link_request.headers and download.headers["Range"] == "bytes=0-3"


def test_everything_else_passes_through_unchanged(m):
    issued = serve_iam(m)
    m.get("https://example.org/private", status_code=401)
    m.get(f"{BUCKETS}public-bucket/x.csv", text="public")
    with pytest.raises(SiibraHttpRequestError) as e:
        HttpRequest("https://example.org/private").get()
    assert e.value.status_code == 401 and "SIIBRA_FRONTEND" not in str(e.value)
    assert HttpRequest(f"{BUCKETS}public-bucket/x.csv", func=lambda b: b.decode()).get() == "public"
    assert issued == [] and all("Authorization" not in r.headers for r in m.request_history)


def test_public_bucket_endpoint_is_not_a_private_bucket():
    assert req_module._bucket_of(f"https://data-proxy.ebrains.eu/api/v1/public/buckets/{BUCKET}/x.csv") is None
    assert req_module._bucket_of(CSV_URL) == BUCKET


def test_decorator_keeps_the_wrapped_function():
    decorated = with_service_account(requests.get)
    assert decorated.__wrapped__ is requests.get
    assert decorated.__name__ == "get" and decorated.__doc__ == requests.get.__doc__


# --- neuroglancer volumes ------------------------------------------------------------

def test_neuroglancer_accessor_reads_private_chunks_through_its_session(m, monkeypatch):
    used = []
    original = requests.Session.request

    def record(session, method, url, *args, **kwargs):
        token_request = (kwargs.get("params") or {}).get("redirect") == "false"
        used.append((id(session), token_request or url.startswith(STORE)))
        return original(session, method, url, *args, **kwargs)

    monkeypatch.setattr(requests.Session, "request", record)
    serve_iam(m)
    serve_private(m, f"{BASE}/volume/info", b'{"scales": []}')
    serve_private(m, f"{BASE}/volume/1_1_1/0-64_0-64_0-64", b"chunk")
    accessor = _accessor_for(f"{BASE}/volume")
    assert type(accessor) is HttpAccessor  # neuroglancer_scripts' own accessor
    assert accessor._session.get.__wrapped__ is not None
    assert accessor.fetch_file("info") == b'{"scales": []}'
    assert accessor.fetch_file("1_1_1/0-64_0-64_0-64") == b"chunk"
    anonymous = [r for r in to_dataproxy(m) if "Authorization" not in r.headers]
    # neuroglancer_scripts' sharding check, then the first read before the bucket was known private
    assert len(anonymous) == 2
    # the token requests and the downloads reuse the accessor's session and its connections
    private_steps = [sid for sid, private_step in used if private_step]
    assert len(private_steps) == 4 and set(private_steps) == {id(accessor._session)}


def test_accessor_without_session_is_left_alone(tmp_path):
    accessor = _accessor_for(f"file://{tmp_path}")
    assert not hasattr(accessor, "_session")


# --- EbrainsRequest with the service account's credentials ------------------------------

def test_kg_token_works_with_keycloak_credentials_without_the_device_flow(m, monkeypatch):
    monkeypatch.setattr(EbrainsRequest, "_KG_API_TOKEN", None)
    monkeypatch.setattr(req_module, "HBP_AUTH_TOKEN", None)
    m.post(IAM, json={"access_token": "kg-service-token"})
    assert EbrainsRequest("https://core.kg.example.org/v3/x").kg_token == "kg-service-token"
    assert "grant_type=client_credentials" in logins(m)[0].text


# --- tokens stay out of the logs -----------------------------------------------------

def test_set_token_does_not_log_the_token(caplog, monkeypatch):
    monkeypatch.setattr(EbrainsRequest, "_KG_API_TOKEN", None)
    caplog.set_level(logging.DEBUG, logger="siibra")
    EbrainsRequest.set_token("USER-TOKEN-1234")
    assert "USER-TOKEN-1234" not in caplog.text
