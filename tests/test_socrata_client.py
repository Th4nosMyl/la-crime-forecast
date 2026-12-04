"""Tests for ingestion.socrata_client. No network — a scripted transport
adapter intercepts requests.Session.send() and returns canned responses or
raises canned exceptions, so assertions run against the *actual*
PreparedRequest (url, query params, headers) that requests would have put
on the wire, not just against mocked return values.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from ingestion.socrata_client import APP_TOKEN_ENV_VAR, SocrataClient, SocrataError

CONFIG = {
    "domain": "data.lacity.org",
    "dataset_id": "2nrs-mtv8",
    "page_size": 2,
    "order_by": ":id",
    "connect_timeout_seconds": 10,
    "read_timeout_seconds": 60,
    "max_retries": 3,
    "backoff_base_seconds": 1,
    "backoff_max_seconds": 10,
}


class ScriptedAdapter(requests.adapters.BaseAdapter):
    """Replays a scripted sequence of responses/exceptions, one per send().

    Each item in `steps` is either a requests.Response (returned) or an
    Exception instance (raised). Records every PreparedRequest and the
    kwargs passed to send(), so tests assert on the real outgoing request.
    """

    def __init__(self, steps: list[requests.Response | Exception]) -> None:
        super().__init__()
        self._steps = list(steps)
        self.requests: list[requests.PreparedRequest] = []
        self.send_kwargs: list[dict] = []

    def send(self, request: requests.PreparedRequest, **kwargs) -> requests.Response:
        self.requests.append(request)
        self.send_kwargs.append(kwargs)
        if not self._steps:
            raise AssertionError("ScriptedAdapter ran out of scripted steps")
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    def close(self) -> None:  # pragma: no cover - required by BaseAdapter
        pass


def _response(status_code: int, payload=None, headers: dict[str, str] | None = None):
    resp = requests.Response()
    resp.status_code = status_code
    resp.headers.update(headers or {})
    resp._content = json.dumps(payload).encode("utf-8") if payload is not None else b""
    resp.url = "https://data.lacity.org/resource/2nrs-mtv8.json"
    return resp


def _malformed_json_response(status_code: int = 200) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = b'{"truncated": '
    resp.url = "https://data.lacity.org/resource/2nrs-mtv8.json"
    return resp


def _query_params(prepared_request: requests.PreparedRequest) -> dict[str, list[str]]:
    return parse_qs(urlsplit(prepared_request.url).query)


# Deliberately far above anything a test dataset produces — the point of
# this default is to stay out of the way except in tests that target the
# guard rail itself (see test_fetch_all_..._max_accumulated_rows below).
DEFAULT_MAX_ACCUMULATED_ROWS = 1_000_000


def _client(
    steps: list[requests.Response | Exception],
    config: dict = CONFIG,
    max_accumulated_rows: int = DEFAULT_MAX_ACCUMULATED_ROWS,
) -> tuple[SocrataClient, ScriptedAdapter, list[float]]:
    session = requests.Session()
    adapter = ScriptedAdapter(steps)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    sleeps: list[float] = []
    client = SocrataClient(config, max_accumulated_rows, session=session, sleep_func=sleeps.append)
    return client, adapter, sleeps


@pytest.fixture(autouse=True)
def _no_app_token(monkeypatch):
    monkeypatch.delenv(APP_TOKEN_ENV_VAR, raising=False)


# --- fetch_all: request params and offset arithmetic ------------------------


def test_fetch_all_sends_expected_query_params_and_timeout_each_page():
    page1 = [{"dr_no": "1"}, {"dr_no": "2"}]
    page2 = [{"dr_no": "3"}]  # short page: 1 row for a $limit=2 request
    page3: list[dict] = []
    client, adapter, _ = _client(
        [_response(200, page1), _response(200, page2), _response(200, page3)]
    )

    records = client.fetch_all()

    assert records == page1 + page2
    assert len(adapter.requests) == 3

    # offset must advance by len(page), not by the requested $limit —
    # page2 returned only 1 row, so the next request is at offset=3, not 4.
    expected_offsets = ["0", "2", "3"]
    for prepared, expected_offset, send_kwargs in zip(
        adapter.requests, expected_offsets, adapter.send_kwargs, strict=True
    ):
        params = _query_params(prepared)
        assert params["$order"] == [":id"]
        assert params["$limit"] == ["2"]
        assert params["$offset"] == [expected_offset]
        assert "$where" not in params
        assert send_kwargs["timeout"] == (10, 60)


def test_fetch_all_stops_on_empty_first_page():
    client, adapter, _ = _client([_response(200, [])])

    records = client.fetch_all()

    assert records == []
    assert len(adapter.requests) == 1
    params = _query_params(adapter.requests[0])
    assert params["$offset"] == ["0"]
    assert "$where" not in params


def test_fetch_all_rejects_dict_payload_on_200_instead_of_silently_corrupting_bronze():
    """Socrata error responses are a bare JSON object (e.g. {"error": true,
    "message": "..."}), served with status 200. A dict is truthy, so a naive
    `if not page: break` would treat it as one non-empty page and extend()
    would append its *keys* as if they were row dicts — silent corruption."""
    client, adapter, _ = _client([_response(200, {"error": True, "message": "internal error"})])

    with pytest.raises(SocrataError):
        client.fetch_all()

    assert len(adapter.requests) == 1


def test_fetch_all_stops_once_max_accumulated_rows_is_exceeded():
    """Guards against a server that ignores $offset and keeps re-serving the
    same non-empty page — without this, fetch_all's `while True` never
    terminates."""
    page = [{"dr_no": "1"}, {"dr_no": "2"}]
    client, adapter, _ = _client(
        [_response(200, page), _response(200, page)], max_accumulated_rows=3
    )

    with pytest.raises(SocrataError, match="exceeding the configured"):
        client.fetch_all()

    # 2 rows after page 1 (within the limit) -> 4 rows after page 2 (over it) -> abort
    assert len(adapter.requests) == 2


def test_fetch_all_short_page_mid_stream_does_not_skip_rows():
    """A page shorter than $limit that is NOT the last page (more data follows
    at the real next offset) must not cause the row at that offset to be
    skipped. Regression test for offset += page_size (wrong) vs
    offset += len(page) (correct)."""
    steps = [
        _response(200, [{"dr_no": "1"}, {"dr_no": "2"}]),  # offset=0, full page (2)
        _response(200, [{"dr_no": "3"}]),  # offset=2, short page (1, not 2)
        _response(200, [{"dr_no": "4"}]),  # offset=3 — would be skipped by the old bug
        _response(200, []),  # offset=4, end
    ]
    client, adapter, _ = _client(steps)

    records = client.fetch_all()

    assert records == [{"dr_no": "1"}, {"dr_no": "2"}, {"dr_no": "3"}, {"dr_no": "4"}]
    offsets = [_query_params(r)["$offset"][0] for r in adapter.requests]
    assert offsets == ["0", "2", "3", "4"]


# --- pages_fetched -----------------------------------------------------------


def test_pages_fetched_counts_once_despite_retry():
    """A page that fails with 503 and succeeds on retry must still count as
    one page — retries are transparent inside _request_with_retry."""
    client, adapter, _ = _client(
        [_response(503), _response(200, [{"dr_no": "1"}]), _response(200, [])]
    )

    client.fetch_all()

    assert client.pages_fetched == 1
    assert len(adapter.requests) == 3  # 503 + retry + terminal empty page


def test_pages_fetched_resets_between_fetch_all_calls():
    """Two consecutive fetch_all() calls on the same client must not
    accumulate pages_fetched across calls. Also locks in, via the second
    call's result, that the terminal empty page never counts: the second
    call sees exactly 1 real page + 1 empty page and must end at 1, not 2 —
    if the empty page counted, this would be 2 instead."""
    client, adapter, _ = _client(
        [
            # first call: 2 real pages + empty terminator
            _response(200, [{"dr_no": "1"}]),
            _response(200, [{"dr_no": "2"}]),
            _response(200, []),
            # second call: 1 real page + empty terminator
            _response(200, [{"dr_no": "3"}]),
            _response(200, []),
        ]
    )

    client.fetch_all()
    assert client.pages_fetched == 2

    client.fetch_all()
    assert client.pages_fetched == 1  # not 3 (2 + 1), and not 2 (empty page counted)


# --- retry behaviour: retryable HTTP statuses --------------------------------


def test_retry_on_429_respects_retry_after_header_before_backoff():
    client, adapter, sleeps = _client(
        [
            _response(429, None, headers={"Retry-After": "5"}),
            _response(200, [{"dr_no": "1"}]),
            _response(200, []),
        ]
    )

    records = client.fetch_all()

    assert records == [{"dr_no": "1"}]
    assert sleeps == [5.0]
    # the retried request re-sends the same page (offset unchanged), not the next one
    assert _query_params(adapter.requests[0])["$offset"] == ["0"]
    assert _query_params(adapter.requests[1])["$offset"] == ["0"]


def test_retry_after_http_date_format_is_parsed_into_seconds():
    target = datetime.now(UTC) + timedelta(seconds=5)
    client, _, sleeps = _client(
        [
            _response(429, None, headers={"Retry-After": format_datetime(target, usegmt=True)}),
            _response(200, []),
        ]
    )

    client.fetch_all()

    assert len(sleeps) == 1
    # allow slack for test execution time between building `target` and the sleep call
    assert 3.0 <= sleeps[0] <= 6.0


def test_retry_after_unparseable_value_falls_back_to_exponential_backoff(caplog):
    with caplog.at_level("WARNING"):
        client, _, sleeps = _client(
            [
                _response(429, None, headers={"Retry-After": "not-a-valid-value"}),
                _response(200, []),
            ]
        )
        client.fetch_all()

    assert sleeps == [1.0]  # backoff_base * 2**0
    assert any("not-a-valid-value" in record.message for record in caplog.records)


def test_retry_after_value_above_backoff_max_is_clamped(caplog):
    with caplog.at_level("WARNING"):
        client, _, sleeps = _client(
            [_response(429, None, headers={"Retry-After": "3600"}), _response(200, [])]
        )
        client.fetch_all()

    assert sleeps == [10.0]  # clamped to backoff_max_seconds
    assert any("clamping" in record.message for record in caplog.records)


def test_retry_after_negative_value_is_clamped_to_zero(caplog):
    with caplog.at_level("WARNING"):
        client, _, sleeps = _client(
            [_response(429, None, headers={"Retry-After": "-1"}), _response(200, [])]
        )
        client.fetch_all()

    assert sleeps == [0.0]
    assert any("clamping" in record.message for record in caplog.records)


def test_retry_after_infinite_value_is_rejected_and_falls_back_to_backoff(caplog):
    with caplog.at_level("WARNING"):
        client, _, sleeps = _client(
            [_response(429, None, headers={"Retry-After": "inf"}), _response(200, [])]
        )
        client.fetch_all()

    # rejected outright, not clamped to backoff_max — falls back to exponential backoff
    assert sleeps == [1.0]
    assert any(
        "neither a finite delta-seconds value" in record.message for record in caplog.records
    )


def test_retry_on_5xx_falls_back_to_exponential_backoff_without_retry_after():
    client, _, sleeps = _client(
        [_response(503), _response(200, [{"dr_no": "1"}]), _response(200, [])]
    )

    records = client.fetch_all()

    assert records == [{"dr_no": "1"}]
    # backoff_base(1) * 2**(attempt-1=0) = 1.0 — no Retry-After header present
    assert sleeps == [1.0]


def test_retry_backoff_grows_exponentially_and_is_capped_at_backoff_max():
    capped_config = {**CONFIG, "backoff_max_seconds": 3, "max_retries": 4}
    steps = [_response(503) for _ in range(4)] + [_response(200, [])]
    client, _, sleeps = _client(steps, config=capped_config)

    client.fetch_all()

    # 1*2^0=1, 1*2^1=2, 1*2^2=4->capped 3, 1*2^3=8->capped 3 — the cap is actually hit
    assert sleeps == [1.0, 2.0, 3.0, 3.0]


def test_exceeds_max_retries_raises_socrata_error_with_bounded_attempts():
    steps = [_response(503) for _ in range(CONFIG["max_retries"] + 1)]
    client, adapter, _ = _client(steps)

    with pytest.raises(SocrataError):
        client.fetch_all()

    # exactly max_retries+1 attempts — proof the loop is bounded, not infinite
    assert len(adapter.requests) == CONFIG["max_retries"] + 1


def test_non_retryable_4xx_status_fails_immediately_without_retry():
    client, adapter, sleeps = _client([_response(404)])

    with pytest.raises(requests.exceptions.HTTPError):
        client.fetch_all()

    assert len(adapter.requests) == 1
    assert sleeps == []


def test_2xx_non_200_status_raises_socrata_error_without_retry():
    """204/202/etc. pass raise_for_status() (only raises on 4xx/5xx) but are
    not a status this client knows how to treat as a JSON payload — must not
    silently fall through into the retry loop."""
    client, adapter, sleeps = _client([_response(204)])

    with pytest.raises(SocrataError):
        client.fetch_all()

    assert len(adapter.requests) == 1
    assert sleeps == []


# --- retry behaviour: transport errors and invalid JSON bodies --------------


def test_connection_error_is_retried_and_recovers():
    client, adapter, sleeps = _client(
        [requests.exceptions.ConnectionError("dropped"), _response(200, [])]
    )

    records = client.fetch_all()

    assert records == []
    assert len(adapter.requests) == 2
    assert sleeps == [1.0]


def test_timeout_error_is_retried():
    client, adapter, sleeps = _client(
        [requests.exceptions.Timeout("read timed out"), _response(200, [])]
    )

    records = client.fetch_all()

    assert records == []
    assert len(adapter.requests) == 2
    assert sleeps == [1.0]


def test_non_transport_request_exception_fails_immediately_without_retry():
    client, adapter, sleeps = _client([requests.exceptions.InvalidURL("bad url")])

    with pytest.raises(requests.exceptions.InvalidURL):
        client.fetch_all()

    assert len(adapter.requests) == 1
    assert sleeps == []


def test_truncated_json_body_on_200_is_retried_as_transient_failure():
    client, adapter, sleeps = _client([_malformed_json_response(200), _response(200, [])])

    records = client.fetch_all()

    assert records == []
    assert len(adapter.requests) == 2
    assert sleeps == [1.0]
    # the retry re-requests the exact same page
    assert (
        _query_params(adapter.requests[0])["$offset"]
        == _query_params(adapter.requests[1])["$offset"]
    )


# --- count query --------------------------------------------------------------


def test_get_total_count_sends_only_select_count_param():
    client, adapter, _ = _client([_response(200, [{"count": "1004847"}])])

    total = client.get_total_count()

    assert total == 1004847
    assert len(adapter.requests) == 1
    params = _query_params(adapter.requests[0])
    assert params == {"$select": ["count(1)"]}
    assert "$where" not in params
    assert "$order" not in params


def test_get_total_count_accepts_count_1_key():
    """Socrata's SoQL 2.1 endpoint names the count(1) column `count_1`, not
    `count`, on some resources — the client must not assume the key name."""
    client, _, _ = _client([_response(200, [{"count_1": "1004847"}])])

    assert client.get_total_count() == 1004847


@pytest.mark.parametrize(
    "payload",
    [
        [],
        [{"count": "1"}, {"count": "2"}],
        [{"count": "1", "extra": "2"}],
    ],
    ids=["empty_list", "multiple_rows", "multiple_keys"],
)
def test_get_total_count_rejects_unexpected_response_shape(payload):
    client, _, _ = _client([_response(200, payload)])

    with pytest.raises(SocrataError):
        client.get_total_count()


def test_get_total_count_rejects_dict_payload_instead_of_raising_keyerror():
    """Same Socrata bare-object error-payload shape as fetch_all — must raise
    a clear SocrataError, not an opaque KeyError/IndexError from indexing
    into a dict as if it were a list."""
    client, _, _ = _client([_response(200, {"error": True, "message": "internal error"})])

    with pytest.raises(SocrataError):
        client.get_total_count()


# --- app token handling --------------------------------------------------------


def test_missing_app_token_omits_header_and_logs_warning(caplog):
    with caplog.at_level("WARNING"):
        client, adapter, _ = _client([_response(200, [])])
        client.fetch_all()

    assert "X-App-Token" not in adapter.requests[0].headers
    assert any(APP_TOKEN_ENV_VAR in record.message for record in caplog.records)


def test_present_app_token_is_included_in_every_request_header(monkeypatch):
    monkeypatch.setenv(APP_TOKEN_ENV_VAR, "secret-token")
    client, adapter, _ = _client([_response(200, [{"dr_no": "1"}] * 2), _response(200, [])])

    client.fetch_all()

    assert len(adapter.requests) == 2
    for prepared in adapter.requests:
        assert prepared.headers["X-App-Token"] == "secret-token"


def test_token_never_appears_in_raised_error_message(monkeypatch):
    monkeypatch.setenv(APP_TOKEN_ENV_VAR, "secret-token")
    steps = [_response(503) for _ in range(CONFIG["max_retries"] + 1)]
    client, _, _ = _client(steps)

    with pytest.raises(SocrataError) as exc_info:
        client.fetch_all()

    assert "secret-token" not in str(exc_info.value)


def test_client_does_not_mutate_caller_supplied_session_headers(monkeypatch):
    monkeypatch.setenv(APP_TOKEN_ENV_VAR, "secret-token")
    session = requests.Session()

    SocrataClient(CONFIG, DEFAULT_MAX_ACCUMULATED_ROWS, session=session, sleep_func=lambda _: None)

    assert "X-App-Token" not in session.headers
