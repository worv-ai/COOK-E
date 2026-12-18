"""Bounded retry of one model request after a transient provider failure (overloaded, 5xx, timeout, rate limit).

A single "servers are currently overloaded" error can otherwise end an episode. Only the network request is
repeated; a request that returned a malformed or wrong tool call is never retried here (the drivers' own
second-chance rule handles that). The wall-clock waits are recorded in the decision metadata so measured-latency
runs can subtract them.
"""

import time
import math
import random
import urllib.error

DELAYS_S = (5.0, 15.0, 45.0)
TRANSIENT_CODES = {"provider_error", "server_error", "internal_error", "overloaded", "overloaded_error", "rate_limit_exceeded", "timeout"}
TRANSIENT_TEXT = ("overloaded", "temporarily unavailable", "server error", "timed out", "timeout")


def is_transient(exc):
    """True for provider errors that a later identical request can fix."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
        return True
    if getattr(exc, "code", None) in ("insufficient_quota", "usage_limit_reached", "billing_hard_limit_reached"):
        return False
    name = type(exc).__name__
    if name in (
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
        "OverloadedError",
        "ServiceUnavailableError",
    ):
        return True
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if isinstance(status, int) and (status >= 500 or status in (408, 429)):
        return True
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in TRANSIENT_CODES:
        return True
    if name == "APIError":
        text = str(exc).lower()
        return any(word in text for word in TRANSIENT_TEXT)
    return False


def call_with_retry(request_once, delays=DELAYS_S, sleep=time.sleep, jitter=0.2):
    """Run ``request_once() -> (action, metadata)``; retry transient failures with the given waits.

    Returns the action and the metadata with ``transient_retries`` (one entry per failed attempt) added.
    """
    retries = []
    for attempt in range(len(delays) + 1):
        try:
            action, metadata = request_once()
        except Exception as exc:  # noqa: BLE001 - classified below; anything not transient is re-raised unchanged
            if attempt == len(delays) or not is_transient(exc):
                exc.transient_retries = retries
                raise
            retry_after = getattr(exc, "retry_after", None)
            if retry_after is None:
                retry_after = (getattr(exc, "headers", None) or {}).get("Retry-After")
            try:
                retry_after = float(retry_after)
                if not math.isfinite(retry_after) or retry_after < 0:
                    retry_after = 0.0
            except (TypeError, ValueError):
                retry_after = 0.0
            delay = max(float(delays[attempt]), retry_after)
            delay += random.SystemRandom().uniform(0, float(delays[attempt]) * jitter)
            retries.append(dict(error=type(exc).__name__, code=getattr(exc, "code", None), wait_s=delay))
            sleep(delay)
            continue
        metadata = dict(metadata or {})
        metadata["transient_retries"] = retries
        metadata["transient_wait_s"] = sum(r["wait_s"] for r in retries)
        return action, metadata
    raise AssertionError("unreachable")
