"""
HTTP retry + failure tracking shared by the GTFS generator scripts.

  * request() retries network errors, retryable HTTP statuses, unparseable
    bodies and bodies rejected by `validate`, all within the current run.
    The waits grow from seconds to minutes, so a short outage is ridden out
    (about 9 minutes per request by default) with no need to re-run.
  * A request that still fails is recorded, so a caller that carries on
    cannot lose it silently: abort_if_failed() (called before any output is
    written) stops the run and leaves the previous feed untouched.

Env overrides:
  GTFS_HTTP_RETRY_DELAYS              seconds before each retry, comma separated
                                      (default 2,5,15,30,60,120,300)
  GTFS_HTTP_MAX_CONSECUTIVE_FAILURES  give up on a host after this many (default 10)
  GTFS_ALLOW_PARTIAL=1                write the feed even though requests failed
"""

import json
import logging
import os
import random
import tempfile
import threading
import time
from urllib.parse import urlsplit

import requests

RETRY_DELAYS = [float(s) for s in os.getenv("GTFS_HTTP_RETRY_DELAYS", "2,5,15,30,60,120,300").split(",")]
RETRIES = len(RETRY_DELAYS) + 1  # attempts per request
MAX_CONSECUTIVE_FAILURES = int(os.getenv("GTFS_HTTP_MAX_CONSECUTIVE_FAILURES", "10"))
SUSPECT_ATTEMPTS = 3
_RETRYABLE_4XX = {401, 403, 408, 425, 429}

logger = logging.getLogger()

_lock = threading.Lock()
_failures: list[str] = []
_streak: dict[str, int] = {}  # host -> consecutive requests that exhausted retries


class FetchError(requests.exceptions.RequestException):
    """A request failed for good. Required requests are already recorded."""


def record_failure(label: str, error) -> None:
    logger.error(f"FAILED: {label}: {error}")
    with _lock:
        _failures.append(f"{label}: {error}")


def record_exception(label: str, error: Exception) -> None:
    """For catch-all handlers: record anything request() hasn't already."""
    if not isinstance(error, FetchError):
        record_failure(label, f"{type(error).__name__}: {error}")


def abort_if_failed() -> None:
    """Call before writing output. Exits non-zero if any data is missing."""
    with _lock:
        failures = list(_failures)
    if not failures:
        return
    logger.error(f"{len(failures)} fetch failure(s):")
    for line in failures[:30]:
        logger.error(f"  {line}")
    if len(failures) > 30:
        logger.error(f"  ... and {len(failures) - 30} more (see the log)")
    if os.getenv("GTFS_ALLOW_PARTIAL") == "1":
        logger.warning("GTFS_ALLOW_PARTIAL=1: writing an INCOMPLETE feed")
        return
    raise SystemExit(
        f"Aborting: {len(failures)} request(s) failed, so the feed would be incomplete. "
        "They were still failing after all retries. No output was written. "
        "Set GTFS_ALLOW_PARTIAL=1 to publish without the missing data."
    )


def _delay(attempt: int, resp) -> float:
    delay = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS)) - 1] + random.uniform(0, 0.5)
    retry_after = resp.headers.get("Retry-After", "") if resp is not None else ""
    if retry_after.isdigit():
        delay = max(delay, min(int(retry_after), 300))
    return delay


def request(label, url, send, *, parse=None, validate=None, suspect=None,
            fallback=None, absent_statuses=(), required=True, retries=None):
    """
    Run `send(attempt) -> requests.Response` until it yields a good value.

    parse     Response -> value (default: resp.json())
    validate  value -> bool; False means the response is an error: retry, then fail
    suspect   value -> bool; empty-looking but possibly genuine: retry a few
              times, then use it (or the fallback) without failing the run
    fallback  () -> older cached value or None, used when the live request fails
    absent_statuses  statuses meaning "there is no such data"; returns None
    required  False for optional data: raise FetchError without recording it
    """
    host = urlsplit(url).netloc
    retries = retries or RETRIES
    error = None

    with _lock:
        host_down = _streak.get(host, 0) >= MAX_CONSECUTIVE_FAILURES
    if host_down:
        error = f"not attempted, {host} failed {MAX_CONSECUTIVE_FAILURES} requests in a row"
        retries = 0

    for attempt in range(1, retries + 1):
        resp = None
        try:
            resp = send(attempt)
            if resp.status_code in absent_statuses:
                with _lock:
                    _streak[host] = 0
                logger.warning(f"{label}: HTTP {resp.status_code}, treating as no data")
                return None
            resp.raise_for_status()
            value = parse(resp) if parse else resp.json()
            if validate is not None and not validate(value):
                raise ValueError(f"error payload: {resp.text[:200]!r}")
        except (requests.exceptions.RequestException, ValueError) as e:
            error = e
            status = resp.status_code if resp is not None else 0
            if 400 <= status < 500 and status not in _RETRYABLE_4XX:
                break  # retrying cannot help
        else:
            with _lock:
                _streak[host] = 0
            if suspect is None or not suspect(value):
                return value
            if attempt >= min(SUSPECT_ATTEMPTS, retries):
                older = fallback() if fallback else None
                if older is not None:
                    logger.warning(f"{label}: empty response, using older cached data")
                    return older
                logger.warning(f"{label}: still empty after {attempt} attempts, accepting as no data")
                return value
            error = "empty response"
        if attempt < retries:
            delay = _delay(attempt, resp)
            logger.warning(f"{label}: attempt {attempt}/{retries} failed ({error}); retrying in {delay:.1f}s")
            time.sleep(delay)
    else:
        if retries:
            with _lock:
                _streak[host] = _streak.get(host, 0) + 1

    older = fallback() if fallback else None
    if older is not None:
        logger.warning(f"{label}: live request failed ({error}), using older cached data")
        return older
    if required:
        record_failure(label, error)
    raise FetchError(f"{label}: {error}")


def write_json_atomic(path, obj) -> None:
    """Write via a temp file so an interrupted run never leaves half an entry."""
    directory = os.path.dirname(os.fspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
