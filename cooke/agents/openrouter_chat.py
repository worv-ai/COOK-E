"""OpenRouter chat completions with structured output for the live Qwen human (``qwen/qwen3.8-27b``).

A separate, small adapter next to ``openrouter_provider.py`` (the Astra route, Responses API, function tools), which it
reuses without editing: ``read_key``, ``SpendMeter``, ``SpendCapReached``, ``OpenRouterError``, ``APITimeoutError``,
``APIConnectionError``, ``normalize_usage(..., "chat")`` and ``transient_retry.call_with_retry``.

**Request** (``POST https://openrouter.ai/api/v1/chat/completions``, stateless; plan section 5.3): the provider-neutral
messages of ``human_policy.QwenHuman`` (system, then multi-turn user/assistant; a user turn is text plus its JPEGs as
``image_url`` data URLs), ``response_format`` = strict ``json_schema`` named ``human_decision``, ``temperature``,
``max_tokens``, ``reasoning``, ``provider.require_parameters`` (only providers that honour every parameter, structured
outputs included), ``prompt_cache_key`` and ``session_id`` (one per adapter, i.e. per session, so requests stick to
one upstream and its prompt cache), ``usage.include``. The constructor's defaults are temperature 0 (greedy),
``max_tokens`` 768 and thinking off; they are not what the H+R evaluation sends. Its shared human
(``human_policy.OpenRouterClient``, on every task) passes the ``human`` block of configs/benchmark/settings.yaml:
model, ``reasoning``, the per-request ``max_tokens`` (``max_new_tokens``), ``sampling`` (its temperature replaces
the default) and ``provider``.

**Unverified knobs, explicit for the paid probe** (plan section 9): how this provider disables Qwen's thinking and
whether explicit cache marks are honoured. ``reasoning``: ``"off"`` sends ``reasoning: {"enabled": false}`` (default),
``"on"`` ``reasoning: {"enabled": true}`` (with ``reasoning_tokens``: its ``max_tokens`` budget; the thinking comes back
in ``message.reasoning``, the answer alone in ``content``), ``"no_think"`` appends Qwen's ``/no_think`` switch to the
system prompt instead, ``"off+no_think"`` both, ``"default"`` neither. ``sampling`` (Qwen profiles):
``temperature``, ``top_p``, ``top_k``, ``min_p``, ``presence_penalty``, ``repetition_penalty``, checked by
:func:`check_sampling` and sent as top-level body fields (its ``temperature`` replaces ``temperature``); ``prices``: the
model's list prices for the estimate below. ``cache``: ``"cache_control"`` marks the system text part
``cache_control: {"type": "ephemeral"}`` (default; providers without it ignore it), ``"explicit"`` the verified
GPT-6 route (``prompt_cache_breakpoint`` on the system part and the last assistant reply,
``prompt_cache_options.mode = explicit``), ``"none"`` a plain string.
``drop_schema_keywords`` removes schema keywords a provider rejects (e.g. ``("maxLength",)``; the local check in
human_policy still enforces them). ``require_parameters`` and ``provider`` (extra routing fields) are plain options.

**Key**: ``~/.config/openrouter/api_key`` (else ``OPENROUTER_API_KEY``), only ever put in the Authorization header of
requests to openrouter.ai (a localhost base URL is allowed for test fakes). It is never part of the body, the logged
raw response, metadata or an exception message.

**Accounting**: every call adds its tokens and OpenRouter's ``cost`` (USD) to a ``SpendMeter`` (one per session; cap
``--qwen-max-cost-usd``, default 5). A reply without ``cost`` is charged at the list prices below
(``cost_estimated``), so the cap holds either way. The meter is checked before every POST: at the cap
``SpendCapReached`` is raised and no request is sent; HTTP 402 (credits exhausted) raises it too. Transient failures
(5xx, 408, 429, timeouts, connection errors) are retried with transient_retry.py. ``prices`` (default :data:`PRICES`,
the 27B's) prices the estimate; another model passes its own.
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

from .openrouter_provider import (
    API_BASE,
    APIConnectionError,
    APITimeoutError,
    OpenRouterError,
    SpendCapReached,
    SpendMeter,
    normalize_usage,
    read_key,
)
from .transient_retry import DELAYS_S, call_with_retry
from cooke.runtime import replay_source

PERSON_URL_ENV = "HRC_PERSON_URL"

QWEN_MODEL = "qwen/qwen3.8-27b"
DEFAULT_MAX_COST_USD = 5.0
MAX_OUTPUT_TOKENS = 768
MAX_TOKENS_LIMIT = 32768
REASONING_MODES = ("on", "off", "no_think", "off+no_think", "default")
CACHE_MODES = ("cache_control", "explicit", "none")
SAMPLING_BOUNDS = dict(temperature=(0, 2), top_p=(0, 1), min_p=(0, 1), presence_penalty=(-2, 2),
                       repetition_penalty=(0, 2))  # fmt: skip
PRICES = dict(input=0.425e-6, cached_input=0.085e-6, cache_write=0.425e-6, output=2.55e-6)
CREDIT_FEE = 0.055
NO_THINK = "/no_think"


def estimate_cost(usage: dict, prices: dict = PRICES) -> float:
    """List-price USD of one call from normalized usage (uncached input, cached input, cache writes, output)."""
    cached, written = int(usage.get("cached_input") or 0), int(usage.get("cache_write") or 0)
    uncached = max(0, int(usage.get("input") or 0) - cached - written)
    return (
        uncached * prices["input"]
        + cached * prices["cached_input"]
        + written * prices["cache_write"]
        + int(usage.get("output") or 0) * prices["output"]
    )


def check_sampling(sampling) -> dict:
    """A copy of ``sampling`` (None: {}) once every setting is known and within SAMPLING_BOUNDS; else ValueError."""
    if sampling is None:
        return {}
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    for name, value in sampling.items():
        if name == "top_k":
            if type(value) is not int or value < 1:
                raise ValueError("top_k must be a positive integer")
        elif name not in SAMPLING_BOUNDS:
            raise ValueError(f"unsupported sampling setting: {name}")
        elif (type(value) not in (int, float) or not math.isfinite(value)
              or not SAMPLING_BOUNDS[name][0] <= value <= SAMPLING_BOUNDS[name][1]):  # fmt: skip
            raise ValueError(f"invalid sampling setting: {name}")
    return dict(sampling)


def _drop_keywords(schema, keywords):
    if isinstance(schema, dict):
        return {k: _drop_keywords(v, keywords) for k, v in schema.items() if k not in keywords}
    if isinstance(schema, list):
        return [_drop_keywords(v, keywords) for v in schema]
    return schema


def _data_url(path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _content_text(content) -> str:
    """Chat message content as text (a string, or a list of text parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


class OpenRouterChat:
    """``complete(messages, schema)`` over OpenRouter chat completions; thread-safe per call, one call at a time."""

    endpoint = "openrouter"
    command_source = "qwen"

    def __init__(
        self,
        model: str = QWEN_MODEL,
        max_tokens: int = MAX_OUTPUT_TOKENS,
        temperature: float = 0.0,
        reasoning: str = "off",
        reasoning_tokens: int | None = None,
        sampling: dict | None = None,
        cache: str = "cache_control",
        meter: SpendMeter | None = None,
        max_cost_usd: float = DEFAULT_MAX_COST_USD,
        key: str | None = None,
        base_url: str = API_BASE,
        timeout_s: float = 120.0,
        session=None,
        require_parameters: bool = True,
        provider: dict | None = None,
        drop_schema_keywords=(),
        image_detail: str = "auto",
        retry_delays=DELAYS_S,
        sleep=time.sleep,
        prices: dict | None = None,
        use_person_endpoint: bool = True,
    ):
        if reasoning not in REASONING_MODES:
            raise ValueError(f"reasoning must be one of {REASONING_MODES}")
        if cache not in CACHE_MODES:
            raise ValueError(f"cache must be one of {CACHE_MODES}")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("API timeout must be finite and positive")
        if not 1 <= int(max_tokens) <= MAX_TOKENS_LIMIT:
            raise ValueError(f"max_tokens must be in [1, {MAX_TOKENS_LIMIT}]")
        local = os.environ.get(PERSON_URL_ENV, "").strip() if use_person_endpoint and base_url == API_BASE else ""
        if local:
            if not local.startswith(("http://127.0.0.1:", "http://localhost:")):
                raise ValueError(f"{PERSON_URL_ENV} must be a local http://127.0.0.1:<port> server")
            import requests

            base_url, self.endpoint = local, "local-standin"
            session = requests.Session() if session is None else session
            key = "local-standin" if key is None else key
        if not str(base_url).startswith(("https://openrouter.ai/", "http://127.0.0.1:", "http://localhost:")):
            raise ValueError("the OpenRouter key is only ever sent to openrouter.ai")
        self.model, self.max_tokens, self.temperature = model, int(max_tokens), float(temperature)
        self._chat_id, self._posts = replay_source.next_chat_id(), 0
        self.sampling = check_sampling(sampling)
        self.temperature = float(self.sampling.pop("temperature", self.temperature))
        if reasoning_tokens is not None and (type(reasoning_tokens) is not int or reasoning_tokens <= 0):
            raise ValueError("reasoning_tokens must be a positive integer")
        self.reasoning, self.reasoning_tokens, self.cache = reasoning, reasoning_tokens, cache
        self.prices = dict(prices or PRICES)
        self.meter = meter if meter is not None else SpendMeter(max_cost_usd)
        self.base_url, self.timeout_s = str(base_url).rstrip("/"), float(timeout_s)
        self.require_parameters, self.provider = bool(require_parameters), dict(provider or {})
        self.drop_schema_keywords = tuple(drop_schema_keywords)
        self.image_detail = image_detail
        self.retry_delays, self.sleep = tuple(retry_delays), sleep
        self._key = key if key is not None else read_key()
        if session is None:
            from .inference_queue import make_session

            session = make_session()
        self.session = session
        self.cache_key = uuid.uuid4().hex
        self.calls = 0

    def __repr__(self):
        return f"OpenRouterChat(model={self.model!r}, reasoning={self.reasoning!r}, cache={self.cache!r})"

    def _wire_messages(self, messages) -> list[dict]:
        wire = []
        last_assistant = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
        for i, message in enumerate(messages):
            role, content = message["role"], message.get("content") or ""
            if role == "system":
                if self.reasoning in ("no_think", "off+no_think"):
                    content = content + "\n\n" + NO_THINK
                if self.cache == "none":
                    wire.append({"role": "system", "content": content})
                    continue
                part = {"type": "text", "text": content}
                if self.cache == "cache_control":
                    part["cache_control"] = {"type": "ephemeral"}
                else:
                    part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                wire.append({"role": "system", "content": [part]})
            elif role == "user":
                parts = [{"type": "text", "text": content}]
                parts += [
                    {"type": "image_url", "image_url": {"url": _data_url(path), "detail": self.image_detail}}
                    for path in message.get("images") or ()
                ]
                wire.append({"role": "user", "content": parts})
            elif role == "assistant":
                if self.cache == "explicit" and i == last_assistant:
                    part = {"type": "text", "text": content, "prompt_cache_breakpoint": {"mode": "explicit"}}
                    wire.append({"role": "assistant", "content": [part]})
                else:
                    wire.append({"role": "assistant", "content": content})
            else:
                raise ValueError(f"unknown message role {role!r}")
        return wire

    def request_body(self, messages, schema, *, seed=None) -> dict:
        """The request body (fixed key order; the key is never part of it)."""
        wire_schema = _drop_keywords(schema, self.drop_schema_keywords) if self.drop_schema_keywords else schema
        body = dict(
            model=self.model,
            messages=self._wire_messages(messages),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "human_decision", "strict": True, "schema": wire_schema},
            },
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if seed is not None:
            body["seed"] = int(seed)
        body.update(self.sampling)
        if self.reasoning in ("off", "off+no_think"):
            body["reasoning"] = {"enabled": False}
        elif self.reasoning == "on":
            body["reasoning"] = {"enabled": True}
            if self.reasoning_tokens is not None:
                body["reasoning"]["max_tokens"] = self.reasoning_tokens
        provider = dict(self.provider)
        skip, self._skip_provider = getattr(self, "_skip_provider", None), None
        if skip and len([p for p in provider.get("only") or provider.get("order") or [] if p.lower() != skip]) > 0:
            provider["ignore"] = sorted(set(provider.get("ignore") or []) | {skip})
        if self.require_parameters:
            provider["require_parameters"] = True
        if provider:
            body["provider"] = provider
        body.update(prompt_cache_key=self.cache_key, session_id=self.cache_key, usage={"include": True})
        if self.cache == "explicit":
            body["prompt_cache_options"] = {"mode": "explicit"}
        return body

    def complete(self, messages, schema, observation=None, *, seed=None):
        """(reply text, meta) of one completion; transient failures retried, the spend cap checked first."""

        def once():
            self.meter.check()
            return self._complete_once(messages, schema, seed=seed)

        return call_with_retry(once, delays=self.retry_delays, sleep=self.sleep)

    def _post(self, body) -> dict:
        """The reply payload of one request (``_post_wire``), recorded with ``COOKE_CHAT_LOG`` and answered from the
        recording in a replay (replay_source)."""
        n, self._posts = self._posts, self._posts + 1
        replay, actor = replay_source.source(), getattr(self, "record_actor", None)
        if replay is not None:
            try:
                return replay.chat(self._chat_id, n, body)
            except Exception as exc:
                self._skip_provider = getattr(exc, "skip_provider", None)
                raise
        try:
            payload = self._post_wire(body)
        except Exception as exc:
            skip = getattr(self, "_skip_provider", None)
            replay_source.record_chat(self._chat_id, n, body, error=exc, actor=actor, skip_provider=skip)
            raise
        replay_source.record_chat(self._chat_id, n, body, payload=payload, actor=actor)
        return payload

    def _post_wire(self, body) -> dict:
        import requests

        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "X-Title": "COOK-E Qwen human",
        }
        try:
            response = self.session.post(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body, allow_nan=False),
                headers=headers,
                timeout=self.timeout_s,
            )
        except requests.Timeout:
            raise APITimeoutError("OpenRouter request timed out; no command executed", code="timeout") from None
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            raise APIConnectionError("OpenRouter connection failed; no command executed") from None
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code != 200 or not isinstance(payload, dict):
            error = self._error(response.status_code, payload)
            error.retry_after = (getattr(response, "headers", None) or {}).get("Retry-After")
            raise error
        if payload.get("error"):
            raise self._error(None, payload)
        return payload

    def _error(self, status, payload):
        error = (payload or {}).get("error") if isinstance(payload, dict) else None
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        message = str(error.get("message") or "")[:300]
        if self._key:
            message = message.replace(self._key, "<key>")
        if status == 402 or code == 402:
            return SpendCapReached(
                "OpenRouter credits exhausted (HTTP 402); no command executed",
                dict(self.meter.summary(), http_status=402),
            )
        if isinstance(code, int) and status is None:
            status = code
        meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        upstream = str(meta.get("provider_name") or "").strip()
        if upstream or meta.get("raw"):
            raw = str(meta.get("raw") or "")[:240]
            if self._key:
                raw = raw.replace(self._key, "<key>")
            message = f"{message} [provider {upstream or '?'}: {raw}]"
        provider_failed = status == 400 and "provider returned error" in message.lower()
        self._skip_provider = upstream.lower() if provider_failed and upstream else None
        return OpenRouterError(
            f"OpenRouter error (HTTP {status}, code {code}): {message}; no command executed",
            status_code=status,
            code="provider_error" if provider_failed else (code if isinstance(code, str) else None),
        )

    def _complete_once(self, messages, schema, *, seed=None):
        body = self.request_body(messages, schema, seed=seed)
        started = time.monotonic()
        payload = self._post(body)
        latency = time.monotonic() - started
        self.calls += 1
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = _content_text(message.get("content"))
        usage = normalize_usage(payload.get("usage"), "chat")
        estimated = usage["cost_usd"] is None
        if estimated:
            usage["cost_usd"] = estimate_cost(usage, self.prices)
        run = self.meter.add(usage)
        if choice.get("error") or choice.get("finish_reason") == "error":
            error = choice.get("error")
            error = dict(error) if isinstance(error, dict) else {}
            error.setdefault("code", 502)
            error.setdefault("message", "Provider generation failed before a complete answer")
            raise self._error(None, {"error": error})
        reasoning_text = message.get("reasoning") or ""
        meta = dict(
            raw=payload,
            usage={k: v for k, v in usage.items() if k != "cost_usd"},
            cost_usd=usage["cost_usd"],
            cost_estimated=estimated,
            run_spend=run,
            latency_s=round(latency, 3),
            finish_reason=choice.get("finish_reason"),
            model=payload.get("model"),
            provider=payload.get("provider"),
            request_seed=body.get("seed"),
            request_provider=body.get("provider"),
            request_temperature=body["temperature"],
            request_sampling={k: body[k] for k in ("temperature", *self.sampling)},
            request_reasoning=body.get("reasoning"),
            request_max_tokens=body["max_tokens"],
            request_schema=body["response_format"]["json_schema"]["schema"],
            reasoning_chars=len(reasoning_text) if isinstance(reasoning_text, str) else None,
            think_in_content=bool(re.search(r"</?think>", text or "")),
        )
        return text, meta

    def metadata(self) -> dict:
        return dict(
            endpoint=self.endpoint,
            provider="openrouter",
            model=self.model,
            request_format="openrouter-chat-completions-json_schema-v1",
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            sampling=dict(self.sampling),
            reasoning=self.reasoning,
            reasoning_tokens=self.reasoning_tokens,
            cache=self.cache,
            require_parameters=self.require_parameters,
            provider_routing=dict(self.provider),
            drop_schema_keywords=list(self.drop_schema_keywords),
            image_detail=self.image_detail,
            prices_usd_per_token=dict(self.prices),
            max_cost_usd=self.meter.cap_usd,
            authentication="openrouter-api-key",
        )

    def spend_summary(self) -> dict:
        return self.meter.summary()
