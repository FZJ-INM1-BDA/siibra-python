"""Objects in private EBRAINS data-proxy buckets, read with the user's EBRAINS token."""

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from time import sleep, time

import numpy as np
import pytest
import requests_mock
from neuroglancer_scripts.accessor import DataAccessError

import siibra
from siibra.retrieval import requests as req_module
from siibra.retrieval.exceptions import EbrainsLoginNotCompletedError
from siibra.retrieval.requests import (
    CACHE,
    DECODERS,
    EbrainsAccessDeniedError,
    EbrainsLoginRequiredError,
    EbrainsRequest,
    HttpRequest,
    SiibraHttpRequestError,
)
from siibra.volumes.providers.neuroglancer import NeuroglancerVolume

BUCKET = "d-private-test"
BASE = f"https://data-proxy.ebrains.eu/api/v1/buckets/{BUCKET}"
CSV_URL = f"{BASE}/table.csv"
CSV = b"a,b\n1,2\n3,4\n"
STORE = "https://object.example.org"


def make_jwt(expires_in_sec: float, **claims) -> str:
    def b64(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()
    return f"{b64({'alg': 'none'})}.{b64({'exp': time() + expires_in_sec, **claims})}.sig"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Fresh cache folder, no tokens, no known private buckets, interactive."""
    folder = tmp_path / "cache"
    folder.mkdir()
    monkeypatch.setattr(CACHE, "folder", str(folder))
    monkeypatch.setattr(EbrainsRequest, "_private_buckets", set())
    monkeypatch.setattr(EbrainsRequest, "_KG_API_TOKEN", None)
    monkeypatch.setattr(EbrainsRequest, "_last_login_error", None)
    monkeypatch.setattr(EbrainsRequest, "_login_not_completed", None)
    monkeypatch.delenv("HBP_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(EbrainsRequest, "_device_flow_allowed", staticmethod(lambda: True))
    return folder


@pytest.fixture
def device_flow(monkeypatch):
    """Fake device flow that logs the user in, counting its calls."""
    calls = []

    def fake(cls, **kwargs):
        calls.append(threading.get_ident())
        sleep(0.05)
        cls._KG_API_TOKEN = make_jwt(3600)

    monkeypatch.setattr(EbrainsRequest, "device_flow", classmethod(fake))
    return calls


def serve_private_object(m, url: str, content: bytes, has_access=lambda token: True, link_host: str = STORE):
    """
    Mock an object in a private data-proxy bucket. Without a token, the
    data-proxy answers 401, and 403 for tokens without access. With
    `redirect=false` it answers a JSON temporary link, else it redirects to
    the link. The object store refuses the link if the request carries the
    token, as the real one does according to the official client
    (ebrains-storage).
    """
    link = f"{link_host}/swift/{url.rsplit('/', 1)[-1]}?temp_url_sig=sig"

    def dataproxy(request, context):
        auth = request.headers.get("Authorization")
        if auth is None:
            context.status_code = 401
            return json.dumps({"detail": "Not authenticated"}).encode()
        if not has_access(auth[len("Bearer "):]):
            context.status_code = 403
            return json.dumps({"detail": "Forbidden"}).encode()
        if request.qs.get("redirect") == ["false"]:
            context.status_code = 200
            context.headers["Content-Type"] = "application/json"
            return json.dumps({"url": link}).encode()
        context.status_code = 307
        context.headers["Location"] = link
        return b""

    def store(request, context):
        if "Authorization" in request.headers:
            context.status_code = 401
            return b"token sent to the object store"
        context.status_code = 200
        return content

    m.get(url, content=dataproxy)
    m.get(link, content=store)
    return link


def to_dataproxy(m):
    return [r for r in m.request_history if r.hostname == "data-proxy.ebrains.eu"]


def to_store(m):
    return [r for r in m.request_history if r.hostname != "data-proxy.ebrains.eu"]


# --- reading private objects ------------------------------------------------------

def test_login_then_read_and_cache_like_any_other_data(device_flow, caplog):
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV)
        df = HttpRequest(CSV_URL).get()
        assert len(device_flow) == 1
        assert "not publicly accessible, please login" in caplog.text
        requests_so_far = m.call_count
        assert HttpRequest(CSV_URL).get().equals(df)
        assert m.call_count == requests_so_far  # from the cache
    assert df.to_dict() == {"a": {0: 1, 1: 3}, "b": {0: 2, 1: 4}}
    assert HttpRequest(CSV_URL).cached


def test_public_objects_are_read_as_before(device_flow):
    with requests_mock.Mocker() as m:
        m.get(CSV_URL, content=CSV)
        assert list(HttpRequest(CSV_URL).get().columns) == ["a", "b"]
        assert m.call_count == 1 and "Authorization" not in m.request_history[0].headers
    assert device_flow == []


def test_known_private_bucket_skips_anonymous_request(device_flow):
    other_url = f"{BASE}/other.csv"
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV)
        serve_private_object(m, other_url, CSV)
        HttpRequest(CSV_URL).get()
        HttpRequest(other_url).get()
        to_other = [r for r in to_dataproxy(m) if r.url.split("?")[0] == other_url]
    assert len(to_other) == 1 and "Authorization" in to_other[0].headers
    assert len(device_flow) == 1


def test_download_link_is_fetched_without_token(device_flow):
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV)
        HttpRequest(CSV_URL).get()
        authorized = [r for r in to_dataproxy(m) if "Authorization" in r.headers]
        assert len(authorized) == 1 and authorized[0].qs["redirect"] == ["false"]
        assert len(to_store(m)) == 1 and "Authorization" not in to_store(m)[0].headers
        assert to_store(m)[0].headers["User-Agent"].startswith("siibra-python/")


@pytest.mark.parametrize("ignore_redirect_param", [True, False])
def test_token_is_not_sent_to_a_link_on_the_same_host(device_flow, ignore_redirect_param):
    """requests keeps the token on same-host redirects, so siibra must not follow them with it."""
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
        m.get(CSV_URL, content=dataproxy)
        m.get(link, content=store)
        assert list(HttpRequest(CSV_URL).get().columns) == ["a", "b"]


def test_tokens_only_travel_through_the_auth_session(monkeypatch, device_flow):
    seen = {"shared": [], "auth": []}
    for name, session in (("shared", req_module._SESSION), ("auth", EbrainsRequest._AUTH_SESSION)):
        original = session.request

        def request(method, url, *args, _original=original, _name=name, **kwargs):
            seen[_name].append(dict(kwargs.get("headers") or {}))
            return _original(method, url, *args, **kwargs)

        monkeypatch.setattr(session, "request", request)

    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV)
        HttpRequest(CSV_URL).get()
    assert len(seen["shared"]) == 1 and "Authorization" not in seen["shared"][0]
    assert [("Authorization" in h) for h in seen["auth"]] == [True, False]


def test_download_link_without_https_is_refused(device_flow):
    with requests_mock.Mocker() as m:
        m.get(CSV_URL, [
            {"status_code": 401},
            {"headers": {"Content-Type": "application/json"}, "json": {"url": "http://object.example.org/x"}},
        ])
        m.get("http://object.example.org/x", text="a,b")
        with pytest.raises(SiibraHttpRequestError, match="without https"):
            HttpRequest(CSV_URL).get()
        assert all(r.scheme == "https" for r in m.request_history)


def test_unauthorized_outside_dataproxy_does_not_log_in(device_flow):
    url = "https://example.org/private/table.csv"
    with requests_mock.Mocker() as m:
        m.get(url, status_code=401)
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(url).get()
    assert not isinstance(e.value, (EbrainsLoginRequiredError, EbrainsAccessDeniedError))
    assert device_flow == []


def test_post_is_not_retried_with_the_token(device_flow):
    with requests_mock.Mocker() as m:
        m.post(CSV_URL, status_code=401)
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(CSV_URL, post=True).get()
        assert m.call_count == 1
    assert e.value.status_code == 401 and device_flow == []


def test_only_bucket_urls_are_private_bucket_urls():
    assert EbrainsRequest._bucket_of(CSV_URL) == BUCKET
    assert EbrainsRequest._bucket_of(f"https://data-proxy.ebrains.eu/api/v1/public/buckets/{BUCKET}/table.csv") is None
    assert EbrainsRequest._bucket_of("https://example.org/api/v1/buckets/b/x.csv") is None
    assert EbrainsRequest._bucket_of(f"http://data-proxy.ebrains.eu/api/v1/buckets/{BUCKET}/x.csv") is None


def test_token_is_only_sent_to_bucket_urls():
    EbrainsRequest.set_token(make_jwt(3600))
    with requests_mock.Mocker() as m:
        with pytest.raises(ValueError, match="Not an object in an EBRAINS data-proxy bucket"):
            EbrainsRequest._fetch_private_object("https://example.org/api/v1/buckets/b/x.csv")
        assert m.call_count == 0


def test_neuroglancer_reads_private_chunks(device_flow):
    url = f"{BASE}/volume"
    info = {
        "type": "image", "data_type": "uint8", "num_channels": 1,
        "scales": [{
            "key": "1_1_1", "size": [4, 4, 4], "resolution": [1, 1, 1], "voxel_offset": [0, 0, 0],
            "chunk_sizes": [[4, 4, 4]], "encoding": "raw",
        }],
    }
    chunk = np.arange(64, dtype=np.uint8)
    with requests_mock.Mocker() as m:
        serve_private_object(m, f"{url}/info", json.dumps(info).encode())
        serve_private_object(m, f"{url}/1_1_1/0-4_0-4_0-4", chunk.tobytes())
        data = NeuroglancerVolume(url).io.read_chunk("1_1_1", (0, 4, 0, 4, 0, 4))
        anonymous = [r for r in to_dataproxy(m) if "Authorization" not in r.headers]
    assert np.array_equal(data.ravel(), chunk)
    assert len(anonymous) == 1  # only the first, before the bucket was known private
    assert len(device_flow) == 1


# --- the user's token, and the login ------------------------------------------------

def test_user_token_is_used_without_login(monkeypatch, device_flow):
    token = make_jwt(3600)
    monkeypatch.setenv("HBP_AUTH_TOKEN", token)
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV)
        HttpRequest(CSV_URL).get()
        assert to_dataproxy(m)[-1].headers["Authorization"] == f"Bearer {token}"
    assert device_flow == []


def test_hbp_auth_token_set_after_import_is_used(monkeypatch, device_flow):
    first, second = make_jwt(3600), make_jwt(7200)
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV)
        monkeypatch.setenv("HBP_AUTH_TOKEN", first)
        HttpRequest(CSV_URL).get()
        monkeypatch.setenv("HBP_AUTH_TOKEN", second)
        HttpRequest(CSV_URL, refresh=True).get()
        sent = [r.headers["Authorization"] for r in to_dataproxy(m) if "Authorization" in r.headers]
    assert sent == [f"Bearer {first}", f"Bearer {second}"]
    assert device_flow == []
    assert EbrainsRequest._KG_API_TOKEN is None  # not copied, so a later change takes effect


def test_a_valid_token_wins_over_an_expired_one(monkeypatch):
    fresh, expired = make_jwt(3600), make_jwt(-60)
    EbrainsRequest.set_token(expired)
    monkeypatch.setenv("HBP_AUTH_TOKEN", fresh)
    assert EbrainsRequest._user_token() == fresh
    EbrainsRequest.set_token(fresh)
    monkeypatch.setenv("HBP_AUTH_TOKEN", expired)
    assert EbrainsRequest._user_token() == fresh


def test_expired_tokens_lead_to_one_login(monkeypatch, device_flow):
    EbrainsRequest.set_token(make_jwt(-60))
    monkeypatch.setenv("HBP_AUTH_TOKEN", make_jwt(-60))
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV, has_access=lambda t: not EbrainsRequest._token_expired(t))
        HttpRequest(CSV_URL).get()
    assert len(device_flow) == 1


def test_valid_token_without_access_raises_without_login(device_flow):
    EbrainsRequest.set_token(make_jwt(3600))
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV, has_access=lambda t: False)
        with pytest.raises(EbrainsAccessDeniedError, match="no access") as e:
            HttpRequest(CSV_URL).get()
    assert e.value.status_code == 403
    assert "Forbidden" in str(e.value)  # what the data-proxy said
    assert device_flow == []


def test_login_required_and_access_denied_are_told_apart(monkeypatch):
    monkeypatch.setattr(EbrainsRequest, "_device_flow_allowed", staticmethod(lambda: False))
    with requests_mock.Mocker() as m:
        serve_private_object(m, CSV_URL, CSV, has_access=lambda t: False)
        with pytest.raises(EbrainsLoginRequiredError, match="non-interactive") as no_login:
            HttpRequest(CSV_URL).get()
        EbrainsRequest.set_token(make_jwt(3600))
        with pytest.raises(EbrainsAccessDeniedError) as denied:
            HttpRequest(CSV_URL).get()
    for error in (no_login.value, denied.value):
        # code that skips data it cannot download keeps working
        assert isinstance(error, SiibraHttpRequestError)
        assert isinstance(error, req_module._exceptions.EbrainsAuthenticationError)
    assert siibra.retrieval.EbrainsLoginRequiredError is EbrainsLoginRequiredError
    assert siibra.retrieval.EbrainsAccessDeniedError is EbrainsAccessDeniedError


def test_parallel_requests_log_in_once(device_flow):
    urls = [f"{BASE}/chunk{i}.csv" for i in range(8)]
    with requests_mock.Mocker() as m:
        for url in urls:
            serve_private_object(m, url, CSV)
        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(lambda u: HttpRequest(u).get(), urls))
    assert len(results) == 8
    assert len(device_flow) == 1


def test_parallel_requests_share_a_failed_login(monkeypatch):
    calls = []

    def failing(cls, **kwargs):
        calls.append(1)
        sleep(0.05)
        raise req_module._exceptions.EbrainsAuthenticationError("timed out")

    monkeypatch.setattr(EbrainsRequest, "device_flow", classmethod(failing))
    urls = [f"{BASE}/chunk{i}.csv" for i in range(6)]

    def get(url):
        try:
            HttpRequest(url).get()
        except EbrainsLoginRequiredError as e:
            return str(e)

    with requests_mock.Mocker() as m:
        for url in urls:
            serve_private_object(m, url, CSV)
        with ThreadPoolExecutor(6) as ex:
            errors = list(ex.map(get, urls))
    assert all("timed out" in e for e in errors)
    assert len(calls) == 1


def test_errors_say_who_refused_and_why(device_flow):
    with requests_mock.Mocker() as m:
        m.get(CSV_URL, [
            {"status_code": 401},
            {"status_code": 404, "json": {"detail": "Object table.csv not found"}},
        ])
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(CSV_URL).get()
    assert e.value.status_code == 404
    assert "data-proxy" in str(e.value) and "Object table.csv not found" in str(e.value)

    link = f"{STORE}/swift/table.csv?temp_url_sig=sig"
    with requests_mock.Mocker() as m:
        m.get(CSV_URL, headers={"Content-Type": "application/json"}, json={"url": link})
        m.get(link, status_code=403, reason="Forbidden", text="<SignatureProvided>sig</SignatureProvided>")
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(CSV_URL).get()
    assert e.value.status_code == 403
    assert "Forbidden (from the download link at object.example.org)" in str(e.value)
    # nothing of the signed link: not its query, nor what the store echoes of it
    assert "temp_url_sig" not in str(e.value) and "SignatureProvided" not in str(e.value)


def test_token_expiry():
    assert EbrainsRequest._token_expired(make_jwt(-1))
    assert not EbrainsRequest._token_expired(make_jwt(3600))
    assert not EbrainsRequest._token_expired("not-a-jwt")


def test_set_token_logs_no_token(caplog):
    caplog.set_level("DEBUG", logger="siibra")
    siibra.set_ebrains_token("SECRET-TOKEN-1234")
    assert EbrainsRequest._user_token() == "SECRET-TOKEN-1234"
    assert "SECRET-TOKEN-1234" not in caplog.text
    assert siibra.fetch_ebrains_token == EbrainsRequest.fetch_token


# --- Knowledge Graph tokens ----------------------------------------------------------

def test_kg_requests_prefer_the_user_token(monkeypatch):
    token = make_jwt(3600)
    monkeypatch.setenv("HBP_AUTH_TOKEN", token)
    with requests_mock.Mocker() as m:
        m.get("https://core.kg.example.org/q", json={"data": 1})
        assert EbrainsRequest("https://core.kg.example.org/q", DECODERS[".json"]).get() == {"data": 1}
        assert m.request_history[0].headers["Authorization"] == f"Bearer {token}"


# --- device flow ---------------------------------------------------------------------

IAM = "https://iam.example.org/realms/test"


@pytest.fixture
def iam(monkeypatch):
    """Mock EBRAINS IAM for the device flow. Returns the mocker and the token it hands out."""
    monkeypatch.setattr(EbrainsRequest, "_IAM_ENDPOINT", IAM)
    monkeypatch.setattr(EbrainsRequest, "_IAM_DEVICE_POLLING_INTERVAL_SEC", 0)
    monkeypatch.setattr(EbrainsRequest, "_IAM_DEVICE_ENDPOINT", None)
    monkeypatch.setattr(EbrainsRequest, "_IAM_TOKEN_ENDPOINT", None, raising=False)
    issued = {"token": make_jwt(3600)}
    with requests_mock.Mocker() as m:
        m.get(f"{IAM}/.well-known/openid-configuration", json={
            "token_endpoint": f"{IAM}/token",
            "device_authorization_endpoint": f"{IAM}/device",
        })
        m.post(f"{IAM}/device", json={"verification_uri_complete": f"{IAM}/verify", "device_code": "dc"})
        m.post(f"{IAM}/token", json={"access_token": issued["token"]})
        yield m, issued


def device_requests(m):
    return [r for r in m.request_history if r.url == f"{IAM}/device"]


def test_device_flow_requests_team_scope(iam):
    m, issued = iam
    EbrainsRequest.device_flow()
    assert device_requests(m)[0].text.count("scope=openid+team") == 1  # spaces, not "%2B"
    assert EbrainsRequest._user_token() == issued["token"]


def test_device_flow_joins_given_scopes_with_spaces(iam):
    m, _ = iam
    EbrainsRequest.device_flow(scope=["openid", "team", "collab.drive"])
    assert "scope=openid+team+collab.drive" in device_requests(m)[0].text


def test_warns_when_team_scope_is_not_granted(iam, caplog):
    m, issued = iam
    issued["token"] = make_jwt(3600, scope="openid profile")
    m.post(f"{IAM}/token", json={"access_token": issued["token"]})
    EbrainsRequest.device_flow()
    assert "did not grant the scopes ['team']" in caplog.text


def test_device_flow_logs_no_device_code_or_tokens(iam, caplog):
    m, issued = iam
    m.post(f"{IAM}/device", json={"verification_uri_complete": f"{IAM}/verify", "device_code": "DEVICE-CODE-1234"})
    m.post(f"{IAM}/token", json={"access_token": issued["token"], "refresh_token": "REFRESH-TOKEN-1234"})
    caplog.set_level("DEBUG", logger="siibra")
    EbrainsRequest.device_flow()
    for record in caplog.records:
        logged = f"{record.getMessage()} {record.args!r}"
        assert "DEVICE-CODE-1234" not in logged
        assert "REFRESH-TOKEN-1234" not in logged
        assert issued["token"] not in logged


# --- failures of private objects: handled like those of public ones -----------------

VOLUME = f"{BASE}/volume"
CHUNK = f"{VOLUME}/1_1_1/0-4_0-4_0-4"
VOLUME_INFO = {
    "type": "image", "data_type": "uint8", "num_channels": 1,
    "scales": [{
        "key": "1_1_1", "size": [4, 4, 4], "resolution": [1, 1, 1], "voxel_offset": [0, 0, 0],
        "chunk_sizes": [[4, 4, 4]], "encoding": "raw",
    }],
}


def read_private_chunk():
    return NeuroglancerVolume(VOLUME).io.read_chunk("1_1_1", (0, 4, 0, 4, 0, 4))


def test_missing_private_chunk_is_a_data_access_error_like_a_public_one(device_flow):
    # siibra skips chunks that raise DataAccessError: sparse volumes leave empty chunks unwritten
    with requests_mock.Mocker() as m:
        serve_private_object(m, f"{VOLUME}/info", json.dumps(VOLUME_INFO).encode())
        m.get(CHUNK, status_code=404, json={"detail": "Object not found"})  # no link for a missing object
        with pytest.raises(DataAccessError) as e:
            read_private_chunk()
    assert "Object not found" in str(e.value)


def test_failed_private_download_is_a_data_access_error_without_the_signed_link(device_flow):
    link = f"{STORE}/swift/chunk?temp_url_sig=sig"
    with requests_mock.Mocker() as m:
        serve_private_object(m, f"{VOLUME}/info", json.dumps(VOLUME_INFO).encode())
        m.get(CHUNK, headers={"Content-Type": "application/json"}, json={"url": link})
        m.get(link, status_code=404, reason="Not Found", text="<SignatureProvided>sig</SignatureProvided>")
        with pytest.raises(DataAccessError) as e:
            read_private_chunk()
    message = f"{e.value} {e.value.__cause__}"
    assert "404" in message and CHUNK in message
    assert "temp_url_sig" not in message and "SignatureProvided" not in message


def test_no_access_to_a_private_volume_is_not_a_data_access_error(device_flow):
    # siibra would skip it silently as an empty chunk; the user has to act instead
    with requests_mock.Mocker() as m:
        serve_private_object(m, f"{VOLUME}/info", b"{}", has_access=lambda token: False)
        with pytest.raises(EbrainsAccessDeniedError):
            NeuroglancerVolume(VOLUME).io


def test_missing_private_object_fails_like_a_public_one(device_flow):
    with requests_mock.Mocker() as m:
        m.get(CSV_URL, [{"status_code": 401}, {"status_code": 404, "json": {"detail": "Object not found"}}])
        with pytest.raises(SiibraHttpRequestError) as e:
            HttpRequest(CSV_URL).get()
    assert e.value.status_code == 404 and not isinstance(e.value, EbrainsAccessDeniedError)


# --- a login the user did not complete -------------------------------------------------

@pytest.fixture
def abandoned_login(monkeypatch):
    """Fake device flow that the user does not complete, counting its calls."""
    calls = []

    def abandoned(cls, **kwargs):
        calls.append(1)
        raise EbrainsLoginNotCompletedError("exceeded max attempts: 12, aborting...")

    monkeypatch.setattr(EbrainsRequest, "device_flow", classmethod(abandoned))
    return calls


def read_csvs(m, n: int):
    """Read n private objects one after another; the errors they raise."""
    errors = []
    for i in range(n):
        url = f"{BASE}/t{i}.csv"
        serve_private_object(m, url, CSV)
        try:
            HttpRequest(url).get()
        except EbrainsLoginRequiredError as e:
            errors.append(e)
    return errors


def test_an_uncompleted_login_is_not_started_again(abandoned_login):
    with requests_mock.Mocker() as m:
        errors = read_csvs(m, 3)
    assert len(errors) == 3
    assert len(abandoned_login) == 1
    assert "siibra.fetch_ebrains_token()" in str(errors[-1])
    assert isinstance(errors[-1].__cause__, EbrainsLoginNotCompletedError)


def test_a_token_given_after_an_uncompleted_login_is_used(abandoned_login, monkeypatch):
    with requests_mock.Mocker() as m:
        assert len(read_csvs(m, 1)) == 1
        siibra.set_ebrains_token(make_jwt(3600))
        assert read_csvs(m, 2) == []
        EbrainsRequest._KG_API_TOKEN = None
        monkeypatch.setenv("HBP_AUTH_TOKEN", make_jwt(3600))
        assert read_csvs(m, 3) == []
    assert len(abandoned_login) == 1


def test_set_token_and_fetch_token_allow_the_login_again(abandoned_login):
    with requests_mock.Mocker() as m:
        read_csvs(m, 2)
        with pytest.raises(EbrainsLoginNotCompletedError):
            siibra.fetch_ebrains_token()  # an explicit login is always started
        read_csvs(m, 2)  # and private objects may prompt again afterwards
        siibra.set_ebrains_token(make_jwt(-3600))  # expired, so a login is needed
        read_csvs(m, 2)
    assert len(abandoned_login) == 4


def test_other_login_failures_are_tried_again(monkeypatch):
    calls = []

    def unreachable(cls, **kwargs):
        calls.append(1)
        raise req_module._exceptions.EbrainsAuthenticationError("503 Service Unavailable")

    monkeypatch.setattr(EbrainsRequest, "device_flow", classmethod(unreachable))
    with requests_mock.Mocker() as m:
        assert len(read_csvs(m, 2)) == 2
    assert len(calls) == 2


@pytest.mark.parametrize("error", ["access_denied", "expired_token"])
def test_device_flow_stops_when_the_login_is_refused_or_expires(iam, error):
    m, _ = iam
    m.post(f"{IAM}/token", status_code=400, json={"error": error})
    with pytest.raises(EbrainsLoginNotCompletedError, match=error):
        EbrainsRequest.device_flow()
    assert len([r for r in m.request_history if r.url == f"{IAM}/token"]) == 1


def test_device_flow_that_times_out_is_not_completed(iam, monkeypatch):
    m, _ = iam
    monkeypatch.setattr(EbrainsRequest, "_IAM_DEVICE_MAXTRIES", 2)
    m.post(f"{IAM}/token", status_code=400, json={"error": "authorization_pending"})
    with pytest.raises(EbrainsLoginNotCompletedError):
        EbrainsRequest.device_flow()
