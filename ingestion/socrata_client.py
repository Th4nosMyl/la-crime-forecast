"""Paginated, retrying HTTP client for a single Socrata dataset resource.

Full-snapshot pulls only — no incremental/watermark logic. The source
dataset (`2nrs-mtv8`) is effectively frozen, not literally static (see
ADR-003 §B1: a live `$select=count(1)` on 2026-07-24 measured +47 rows vs.
the 2025-01-17 CSV vintage, most likely retro-edits within the existing
`DATE OCC` range — see also §Data provenance and discontinuity for why
`DATE OCC` itself does not extend past 2024-12-30). Occasional revisions
like that aren't a "newer" row in the sense a watermark could exploit —
there's no ongoing occurrence-time stream to catch up on — so every call
still fetches the entire dataset from offset 0.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import requests

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Only network-transport failures are worth retrying — a connection drop or
# read timeout mid-pagination shouldn't kill a ~21-page pull. Other
# RequestException subclasses (MissingSchema, InvalidURL, TooManyRedirects,
# ...) are code/config errors: retrying them just delays an unavoidable
# failure by max_retries * backoff_max.
_RETRYABLE_TRANSPORT_ERRORS = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
APP_TOKEN_ENV_VAR = "SOCRATA_APP_TOKEN"


class SocrataError(RuntimeError):
    """Raised when a Socrata request cannot succeed after exhausting retries,
    or when a response has a shape the client does not know how to handle."""


class SocrataClient:
    """Client for one Socrata dataset, built from the `socrata:` section of
    `conf/ingestion.yml`.

    The app token is read from the `SOCRATA_APP_TOKEN` environment variable,
    never from config or a config file (rate-limit credential, not a pinned
    parameter — keeping it out of conf/ also keeps it out of git history).
    Sent as a per-request header rather than mutated onto the given
    `session.headers`, so a caller-supplied session is never side-effected.
    """

    def __init__(
        self,
        config: dict[str, Any],
        max_accumulated_rows: int,
        session: requests.Session | None = None,
        sleep_func: Callable[[float], None] = time.sleep,
    ) -> None:
        """
        Args:
            config: the `socrata:` section of `conf/ingestion.yml`.
            max_accumulated_rows: hard cap on rows collected by `fetch_all()`.
                Not part of `config` because it isn't a Socrata request
                parameter — it's a caller-supplied safety bound, sourced from
                `conf/ingestion.yml`'s `expected_row_count.max` (e.g. `* 2`)
                by whoever constructs this client (`ingestion/bronze.py`).
                Guards against a server that ignores `$offset` and re-serves
                the same non-empty page forever (see `fetch_all()`).
        """
        self._domain = config["domain"]
        self._dataset_id = config["dataset_id"]
        self._page_size = config["page_size"]
        self._order_by = config["order_by"]
        self._timeout = (config["connect_timeout_seconds"], config["read_timeout_seconds"])
        self._max_retries = config["max_retries"]
        self._backoff_base = config["backoff_base_seconds"]
        self._backoff_max = config["backoff_max_seconds"]
        self._max_accumulated_rows = max_accumulated_rows
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep_func

        # Public: how many pages fetch_all() actually pulled data from, reset
        # at the start of each fetch_all() call. See fetch_all() for the exact
        # counting semantics (the terminal empty page does not count, a
        # retried page counts once) — used by ingestion/bronze.py's manifest
        # `query_params.pages_fetched`.
        self.pages_fetched: int = 0

        app_token = os.environ.get(APP_TOKEN_ENV_VAR)
        if app_token:
            self._request_headers = {"X-App-Token": app_token}
        else:
            self._request_headers = {}
            logger.warning(
                "%s is not set — requests will be unauthenticated and subject to "
                "Socrata's stricter throttling limits for anonymous callers.",
                APP_TOKEN_ENV_VAR,
            )

    @property
    def _resource_url(self) -> str:
        return f"https://{self._domain}/resource/{self._dataset_id}.json"

    def get_total_count(self) -> int:
        """Return the dataset's total row count via `$select=count(1)`.

        Used as the completeness anchor for `fetch_all()` (`docs/01-plan.md`,
        Phase 1, Acceptance §2(δ): accumulated row count must equal this
        value). Socrata's response key for `count(1)` is not assumed by name:
        confirmed live on this resource (2026-07-24) that it is `count_1`,
        not `count` — the single value of the single-key response row is
        used, whatever it's called, rather than hardcoding either name.
        """
        payload = self._request_with_retry({"$select": "count(1)"})
        if len(payload) != 1 or len(payload[0]) != 1:
            raise SocrataError(f"Unexpected count(1) response shape: {payload!r}")
        (value,) = payload[0].values()
        return int(value)

    def fetch_all(self) -> list[dict[str, Any]]:
        """Pull every row of the dataset via offset pagination, in stable `:id` order.

        The offset advances by the number of rows actually returned
        (`len(page)`), not by the requested `$limit` — Socrata may cap a page
        below the requested limit depending on endpoint version/load. Advancing
        by the requested limit would silently skip the un-returned rows.

        `self.pages_fetched` is reset to 0 here and counts pages that
        returned >=1 row. The terminal empty page (the signal that
        pagination is done) is NOT counted — it carries no data, it's the
        stop condition. A page slot that needed a retry (transport error,
        5xx, invalid JSON) still counts once: retries happen inside
        `_request_with_retry` and are transparent to this loop, which only
        ever sees one successful return per page slot.
        """
        self.pages_fetched = 0
        records: list[dict[str, Any]] = []
        offset = 0
        while True:
            params = {
                "$order": self._order_by,
                "$limit": self._page_size,
                "$offset": offset,
            }
            page = self._request_with_retry(params)
            if not page:
                break
            records.extend(page)
            self.pages_fetched += 1
            if len(records) > self._max_accumulated_rows:
                # A server that ignores $offset and keeps re-serving the same
                # non-empty page would otherwise loop until memory runs out —
                # fail loudly instead of hanging.
                raise SocrataError(
                    f"Accumulated {len(records)} rows, exceeding the configured "
                    f"hard limit of {self._max_accumulated_rows} — the server may be "
                    "ignoring $offset and re-serving pages; aborting instead of "
                    "looping indefinitely."
                )
            logger.info(
                "Fetched page at offset=%d (%d rows this page, %d rows total so far)",
                offset,
                len(page),
                len(records),
            )
            offset += len(page)
        return records

    def _request_with_retry(self, params: dict[str, Any]) -> Any:
        """Send one request, retrying on transport errors, invalid JSON bodies,
        and retryable HTTP statuses. Returns the parsed JSON payload."""
        attempt = 0
        while True:
            try:
                response = self._session.get(
                    self._resource_url,
                    params=params,
                    timeout=self._timeout,
                    headers=self._request_headers,
                )
            except _RETRYABLE_TRANSPORT_ERRORS as exc:
                attempt = self._retry_after_transient_failure(
                    attempt, exc, "connection/timeout error"
                )
                continue

            if response.status_code == 200:
                try:
                    payload = response.json()
                except requests.exceptions.JSONDecodeError as exc:
                    attempt = self._retry_after_transient_failure(
                        attempt, exc, "invalid JSON response body"
                    )
                    continue
                self._validate_payload_shape(payload)
                return payload

            if response.status_code not in _RETRYABLE_STATUS_CODES:
                response.raise_for_status()
                # raise_for_status() only raises for 4xx/5xx — reaching this
                # point means a non-200, non-retryable, non-error status
                # (e.g. 202, 204, an unexpected 3xx): not a shape this client
                # knows how to treat as a successful JSON payload.
                raise SocrataError(
                    f"Socrata returned unexpected non-error status {response.status_code}"
                )

            attempt += 1
            if attempt > self._max_retries:
                raise SocrataError(
                    f"Socrata request failed after {self._max_retries} retries: "
                    f"last status {response.status_code}"
                )
            delay = self._retry_after_delay(response)
            if delay is None:
                delay = self._backoff_delay(attempt)
            logger.warning(
                "Retryable response (status=%d), attempt %d/%d, sleeping %.1fs",
                response.status_code,
                attempt,
                self._max_retries,
                delay,
            )
            self._sleep(delay)

    @staticmethod
    def _validate_payload_shape(payload: Any) -> None:
        """Both callers (`fetch_all`'s pages and `get_total_count`'s row) expect
        a JSON array of objects — Socrata's own error responses are a bare
        object (e.g. `{"error": true, "message": "..."}"`), which is truthy
        and would otherwise silently corrupt bronze (its keys iterated and
        appended as if they were row dicts) or crash downstream with a
        confusing KeyError/IndexError instead of a clear SocrataError."""
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise SocrataError(
                "Unexpected Socrata response shape (expected a JSON list of "
                f"objects): {str(payload)[:200]!r}"
            )

    def _retry_after_transient_failure(self, attempt: int, exc: Exception, category: str) -> int:
        """Shared bookkeeping for transport-error / invalid-JSON retries:
        bump the attempt counter, raise once the budget is exhausted, else
        sleep with exponential backoff. Returns the updated attempt count."""
        attempt += 1
        if attempt > self._max_retries:
            raise SocrataError(
                f"Socrata request failed after {self._max_retries} retries ({category}): {exc}"
            ) from exc
        delay = self._backoff_delay(attempt)
        logger.warning(
            "%s on attempt %d/%d, sleeping %.1fs: %s",
            category.capitalize(),
            attempt,
            self._max_retries,
            delay,
            exc,
        )
        self._sleep(delay)
        return attempt

    def _backoff_delay(self, attempt: int) -> float:
        return min(self._backoff_base * (2 ** (attempt - 1)), self._backoff_max)

    def _retry_after_delay(self, response: requests.Response) -> float | None:
        """Parse Retry-After as delta-seconds or an HTTP-date (RFC 9110 §10.2.3),
        then clamp into [0, backoff_max] — the header is server-controlled input
        and must not be able to force an unbounded or negative sleep."""
        retry_after = response.headers.get("Retry-After")
        if retry_after is None:
            return None
        retry_after = retry_after.strip()

        delay = self._parse_retry_after_seconds(retry_after)
        if delay is None or not math.isfinite(delay):
            logger.warning(
                "Retry-After header %r is neither a finite delta-seconds value nor a "
                "valid HTTP-date; falling back to exponential backoff.",
                retry_after,
            )
            return None

        clamped = min(max(delay, 0.0), self._backoff_max)
        if clamped != delay:
            logger.warning(
                "Retry-After delay %.1fs outside [0, %.1fs], clamping to %.1fs",
                delay,
                self._backoff_max,
                clamped,
            )
        return clamped

    @staticmethod
    def _parse_retry_after_seconds(value: str) -> float | None:
        try:
            return float(value)
        except ValueError:
            pass
        try:
            target = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        return (target - datetime.now(UTC)).total_seconds()
