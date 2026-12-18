"""openrouter: GPT-6 Astra billed per token through OpenRouter, as a drop-in for ``AstraPolicy.decide_tool``.

Rule: the Astra runs go through OpenRouter (pay per token). Policy name
``astra-openrouter`` in ``sandwich_dual.POLICY_CHOICES`` (model ``openai/gpt-6-astra``, reasoning effort medium);
usable wherever ``AstraPolicy`` is (L1 named skills, the human driver, ``@l2``, ``@eefabs``).

**Request** (OpenRouter Responses API, ``POST https://openrouter.ai/api/v1/responses``, stateless): the same
instructions, the same strict ``act`` function (inside the ``embodied`` namespace wrapper; if
OpenRouter rejects the wrapper with HTTP 400, the plain function is sent from then on and the run's metadata lists
that as a transport deviation), the same user content (text, then the camera JPEGs as base64 data URLs with
``detail: auto``), ``reasoning.effort``, ``parallel_tool_calls: false``,
``store: false``. A ``PackedPrompt`` (sandwich_panda_eefabs, cache-friendly packaging) is sent as two text parts,
the append-only history then the image index, so consecutive requests share a byte-identical prefix (OpenAI caches
prompts automatically from 1024 tokens). ``prompt_cache_key`` and ``session_id`` (one random id per provider object,
i.e. per driver and run) keep the requests on the same upstream so the cache can hit; neither reaches the model.
``api="chat"`` sends the same content through ``/chat/completions`` instead (fallback only).

**Key**: ``~/.config/openrouter/api_key`` (else ``OPENROUTER_API_KEY``). It is only ever put in the Authorization
header of requests to openrouter.ai; it is never stored in metadata, logs, exceptions or recorded requests.

**Accounting**: every call records input, cached input, cache-write, output and reasoning tokens and the ``cost`` (USD)
OpenRouter returns, plus the run's running total. ``RUN_SPEND`` (one per process = one run) sums
every OpenRouter call of the run (both bodies); when its total reaches the cap
(``--max-cost-usd``, default 80) the next call raises ``SpendCapReached``: the run ends cleanly, marked
``spend_cap`` / invalid, not counted as a model failure. HTTP 402 (credits exhausted) ends it the same way.
Transient failures (5xx, 408, 429, timeouts, connection errors, a failed response with ``server_error``) are retried
with transient_retry.py. Opt-in (``SpendMeter(reserve_calls=3, require_cost=True)``, the Kitchen Cleanup H-R runner):
the next call is refused once the spend plus the largest of the last calls' costs reaches the cap (a cap checked on the
spend alone overshoots by one call), and a call that comes back without a ``cost`` is priced from its tokens at the
model's list prices (``GET /api/v1/models``, fetched once, kept in the metadata) or, with no prices either, ends the
run (``CostUnknown``): a cap that never sees a cost never fires.

**Gemini** (``api="chat"``): the request asks for the usage block (``usage: {include: true}``: cost and cached tokens);
a ``FixedCachePrompt`` sends the static goal as its own text part with ``cache_control: {type: ephemeral}`` and the
rest as one part (the ``explicit-fixed`` cache mode; OpenAI's ``prompt_cache_breakpoint`` is never sent to Gemini).
No upstream is pinned (configs/benchmark/settings.yaml: OpenRouter routes; ``provider_only`` pins one for a caller).

**Claude** (``anthropic/claude-opus-5.5``, ``anthropic/claude-fable-5.2``; ``api="chat"``): a CachedPrompt's breakpoints
become ``cache_control: {type: ephemeral}`` (5-minute cache; OpenRouter lists no implicit caching for these models).
Both models refuse forced tool use (HTTP 400 for ``tool_choice`` ``any`` / a named tool), so the request offers the one
``act`` function with ``tool_choice: "auto"`` (still strict, one call at most) and records that as a transport
deviation; a reply without the ``act`` call is the same unusable answer as before (no action executed).
"""

import base64
import copy
import re
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path

from .transient_retry import call_with_retry

API_BASE = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-6-astra"
ROBOT_ENDPOINT_ENV, ROBOT_KEY_FILE_ENV = "HRC_ROBOT_ENDPOINT", "HRC_ROBOT_KEY_FILE"


def team_robot_endpoint() -> bool:
    """Whether this submitted robot uses its own transport and credentials."""
    return bool(os.environ.get("HRC_ROBOT_SPEC_SHA256") and os.environ.get(ROBOT_ENDPOINT_ENV, "").strip())


def robot_endpoint():
    """(base URL, key) of a submitted robot's own endpoint, or None (the robot calls OpenRouter)."""
    url = os.environ.get(ROBOT_ENDPOINT_ENV, "").strip()
    if not url:
        return None
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"{ROBOT_ENDPOINT_ENV} must be an http(s) URL")
    selected = os.environ.get(ROBOT_KEY_FILE_ENV)
    key = Path(selected).read_text().strip() if selected and Path(selected).is_file() else ""
    return url.rstrip("/"), key or "none"
KEY_FILE = Path.home() / ".config/openrouter/api_key"
DEFAULT_MAX_COST_USD = 80.0
MAX_OUTPUT_TOKENS = 32000
NAMESPACE_DESCRIPTION = "Commands for the controlled body in the current observation."
PLAIN_TOOL_DEVIATION = (
    "OpenRouter receives act as a plain function tool with the standard tool name, description and schema."
)
PRICES = dict(input=10e-6, cached_input=1e-6, cache_write=12.5e-6, output=50e-6)
CREDIT_FEE = 0.055

PRICE_FIELDS = dict(input="prompt", cached_input="input_cache_read", cache_write="input_cache_write", output="completion")
AUTO_TOOL_CHOICE_MODELS = ("anthropic/claude-opus-5.5", "anthropic/claude-fable-5.1", "anthropic/claude-fable-5.2")
AUTO_TOOL_DEVIATION = (
    "openrouter transport: tool_choice auto with the act function as the only tool (this model refuses a forced tool "
    "choice); a reply without the act call executes nothing"
)
DECODED_DEVIATION = (
    "openrouter transport: tool arguments the schema types as an object or array that came back as a JSON string "
    "holding one (stray closing brackets after it dropped) are decoded (Claude through OpenRouter, no strict schema "
    "decoding); meta.decoded_arguments lists them"
)


def decode_nested(value, schema) -> tuple:
    """(``value`` with every string that stands where ``schema`` allows an object or an array but no string, and that
    is one JSON value of that kind followed by nothing but closing brackets, replaced by that value; the dotted paths of
    those replaced)."""
    decoded = []

    def walk(v, s, path):
        if not isinstance(s, dict):
            return v
        kinds = s.get("type")
        kinds = set(kinds) if isinstance(kinds, list) else ({kinds} if kinds else set())
        if isinstance(v, str) and kinds & {"object", "array"} and "string" not in kinds:
            text = v.strip()
            try:
                parsed, end = json.JSONDecoder().raw_decode(text)
            except ValueError:
                return v
            if text[end:].strip(" \t\r\n}]") or not (
                (isinstance(parsed, dict) and "object" in kinds) or (isinstance(parsed, list) and "array" in kinds)
            ):
                return v
            decoded.append(path or "$")
            v = parsed
        if isinstance(v, dict):
            props = s.get("properties") or {}
            v = dict(v)
            for k, x in list(v.items()):
                kinds_k = (props.get(k) or {}).get("type") if isinstance(props.get(k), dict) else None
                kinds_k = set(kinds_k) if isinstance(kinds_k, list) else ({kinds_k} if kinds_k else set())
                if not (isinstance(x, str) and "object" in kinds_k and "string" not in kinds_k):
                    continue
                try:
                    parent = json.loads('{"' + k + '": ' + x.strip())
                except ValueError:
                    continue
                extra = [e for e in parent if e != k]
                if (isinstance(parent.get(k), dict) and extra
                        and all(e in props and e not in v for e in extra)):  # fmt: skip
                    v[k] = parent[k]
                    v.update({e: parent[e] for e in extra})
                    decoded.append((f"{path}.{k}" if path else k) + "+" + ",".join(extra))
            return {k: walk(x, props.get(k), f"{path}.{k}" if path else k) for k, x in v.items()}
        if isinstance(v, list) and isinstance(s.get("items"), dict):
            return [walk(x, s["items"], f"{path}[{i}]") for i, x in enumerate(v)]
        return v

    return walk(value, schema, ""), decoded


class CachedPrompt(str):
    """A prompt in append-only blocks with explicit cache breakpoints (OpenRouter prompt caching, GPT-5.6 and later).

    A paid mobile run sent the history as one growing text part
    under OpenAI-managed caching: every call re-wrote the whole prompt to the cache (1.25x the input price) and read
    back only the 1868-token instructions. Here each history block is its own text part, ``breakpoints`` (block
    indices) carry ``prompt_cache_breakpoint`` and the request sets ``prompt_cache_options.mode = explicit``, so a call
    reads the previous call's history from the cache and writes only what is new. ``index`` (the image list) and the
    images follow the last block, outside every cached prefix. ``block_images`` (optional, the flat image window,
    model_robot_providers.windowed_flat): image paths per block index, sent right after that block's text part instead
    of after the index, so an image stays in the cached prefix for as long as its turn keeps it."""

    def __new__(cls, blocks, index, breakpoints, block_images=None):
        value = super().__new__(cls, "\n".join([*blocks, index]))
        value.blocks, value.index, value.breakpoints = tuple(blocks), index, tuple(breakpoints)
        value.block_images = {int(k): tuple(v) for k, v in (block_images or {}).items() if v}
        return value

    def __reduce__(self):
        return CachedPrompt, (self.blocks, self.index, self.breakpoints, self.block_images)

    def __deepcopy__(self, memo):
        return self


class FixedCachePrompt(str):
    """A prompt as two text parts for Gemini's explicit caching through OpenRouter (``cache_mode="explicit-fixed"``,
    model_robot_providers): ``fixed`` (the conversation's static goal block) carries ``cache_control: {type:
    ephemeral}`` and ends the cached prefix (tools, system message, goal); ``rest`` (the history after it and the image
    index) follows, uncached. The text is the same as the CachedPrompt's it is made from."""

    def __new__(cls, fixed, rest):
        value = super().__new__(cls, f"{fixed}\n{rest}")
        value.fixed, value.rest = str(fixed), str(rest)
        return value

    def __reduce__(self):
        return FixedCachePrompt, (self.fixed, self.rest)

    def __deepcopy__(self, memo):
        return self


class SpendCapReached(RuntimeError):
    """The run's OpenRouter spend reached its cap (or credits are exhausted); no request was sent."""

    code = "spend_cap"

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = dict(details or {})


class CostUnknown(SpendCapReached):
    """A call came back without a cost and no price list prices it (``SpendMeter(require_cost=True)``): the run stops,
    since a cap that never sees a cost never fires (model_robot: ``cost_unknown``)."""

    code = "cost_unknown"


class OpenRouterError(RuntimeError):
    """An OpenRouter failure with only allow-listed fields (status, code, error type, a short server message)."""

    def __init__(self, message, status_code=None, code=None, error_type=None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.error_type = error_type


class UnusableAnswer(ValueError):
    """A billed reply that executes nothing (no single completed tool call, text only, bad arguments). ``meta``: what
    the reply cost and why it ended (tokens: input, cached, output, reasoning; finish_reason; cost), so a failed call's
    row keeps its usage (failed calls are billed; without this they were stored without usage)."""

    def __init__(self, message, meta=None):
        super().__init__(message)
        self.meta = dict(meta or {})


class APIConnectionError(OpenRouterError):
    pass


class APITimeoutError(OpenRouterError):
    pass


class SpendMeter:
    """Running OpenRouter totals of one run (thread-safe: both bodies may call at once).

    ``reserve_calls`` (default 0: the cap is checked on the spend alone, as before): the next call is refused once the
    spend plus the largest cost of the last ``reserve_calls`` calls reaches the cap, so a run stops under its cap
    instead of one call past it. ``require_cost`` (default False: a call without a cost is only counted in
    ``unknown_cost_calls``): such a call is priced from its tokens at ``prices`` (estimate_cost's keys, USD per token;
    the policy fetches them once, ``OpenRouterPolicy.list_prices``) and counted in ``estimated_cost_calls``; with no
    prices :meth:`add` raises ``CostUnknown`` (the call's tokens still counted)."""

    def __init__(self, cap_usd=DEFAULT_MAX_COST_USD, reserve_calls=0, require_cost=False):
        self.cap_usd = float(cap_usd)
        self.reserve_calls = int(reserve_calls)
        self.require_cost = bool(require_cost)
        self.prices = None
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.calls = 0
        self.tokens = dict(input=0, cached_input=0, cache_write=0, output=0, reasoning=0)
        self.cost_usd = 0.0
        self.unknown_cost_calls = 0
        self.estimated_cost_calls = 0
        self.recent: list[float] = []

    def reserve_usd(self) -> float:
        """The largest cost of the last ``reserve_calls`` calls (0 without a reserve or before any call)."""
        return max(self.recent[-self.reserve_calls :], default=0.0) if self.reserve_calls > 0 else 0.0

    def check(self):
        with self.lock:
            reserve = self.reserve_usd()
            if self.cap_usd > 0 and self.cost_usd + reserve >= self.cap_usd:
                held = f" (+ {reserve:.2f} held for the next call)" if reserve else ""
                raise SpendCapReached(
                    f"OpenRouter spend cap reached: {self.cost_usd:.2f}{held} of {self.cap_usd:.2f} USD; no request "
                    "sent",
                    self.summary_locked(),
                )

    def add(self, usage):
        with self.lock:
            self.calls += 1
            for key in self.tokens:
                self.tokens[key] += int(usage.get(key) or 0)
            cost = usage.get("cost_usd")
            if cost is None and self.require_cost and self.prices:
                cost = estimate_cost(int(usage.get("input") or 0), int(usage.get("cached_input") or 0),
                                     int(usage.get("output") or 0), int(usage.get("cache_write") or 0),
                                     prices=self.prices)  # fmt: skip
                usage["cost_usd"], usage["cost_estimated"] = float(cost), True
                self.estimated_cost_calls += 1
            if cost is None:
                self.unknown_cost_calls += 1
                if self.require_cost:
                    raise CostUnknown(
                        "OpenRouter returned no cost for a call and no price list prices it; the run stops "
                        "(cost_unknown); no action executed",
                        self.summary_locked(),
                    )
            else:
                self.cost_usd += float(cost)
                self.recent.append(float(cost))
            return self.summary_locked()

    def summary_locked(self):
        out = dict(
            calls=self.calls,
            cost_usd=round(self.cost_usd, 6),
            cap_usd=self.cap_usd,
            cap_enabled=self.cap_usd > 0,
            unknown_cost_calls=self.unknown_cost_calls,
            **{f"{k}_tokens": v for k, v in self.tokens.items()},
        )
        if self.reserve_calls > 0:
            out.update(reserve_calls=self.reserve_calls, reserve_usd=round(self.reserve_usd(), 6))
        if self.require_cost:
            out.update(require_cost=True, estimated_cost_calls=self.estimated_cost_calls,
                       prices=dict(self.prices) if self.prices else None)  # fmt: skip
        return out

    def summary(self):
        with self.lock:
            return self.summary_locked()


RUN_SPEND = SpendMeter(float(os.environ.get("SIDEBYSIDE_MAX_COST_USD", DEFAULT_MAX_COST_USD)))


def read_key(path=None):
    """Read a run-selected key file, or the default file and environment fallback."""
    selected = path if path is not None else os.environ.get("OPENROUTER_KEY_FILE")
    path = Path(selected) if selected is not None else KEY_FILE
    if selected is not None and not path.is_file():
        raise RuntimeError(f"Selected OpenRouter key file does not exist: {path}")
    key = path.read_text().strip() if path.is_file() else ""
    if selected is not None and not key:
        raise RuntimeError(f"Selected OpenRouter key file is empty: {path}")
    key = key or os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(f"No OpenRouter key: write it to {path} (chmod 600) or set OPENROUTER_API_KEY")
    return key


def normalize_usage(raw, api="responses"):
    """Token counts and cost from an OpenRouter usage block (Responses or chat completions shape)."""
    raw = raw or {}
    if api == "chat":
        details = raw.get("prompt_tokens_details") or {}
        out_details = raw.get("completion_tokens_details") or {}
        tokens_in, tokens_out = raw.get("prompt_tokens"), raw.get("completion_tokens")
    else:
        details = raw.get("input_tokens_details") or {}
        out_details = raw.get("output_tokens_details") or {}
        tokens_in, tokens_out = raw.get("input_tokens"), raw.get("output_tokens")
    cost = raw.get("cost")
    return dict(
        input=int(tokens_in or 0),
        cached_input=int(details.get("cached_tokens") or 0),
        cache_write=int(details.get("cache_write_tokens") or 0),
        output=int(tokens_out or 0),
        reasoning=int(out_details.get("reasoning_tokens") or 0),
        cost_usd=float(cost) if isinstance(cost, (int, float)) and math.isfinite(cost) else None,
    )


class OpenRouterPolicy:
    """Synchronous, bounded OpenRouter calls; the caller leaves the simulator paused (as AstraPolicy)."""

    def __init__(
        self,
        model=MODEL,
        reasoning_effort="medium",
        timeout_s=180.0,
        tool_namespace="embodied",
        api="responses",
        meter=None,
        key=None,
        base_url=API_BASE,
        session=None,
        provider_only=None,
        **_ignored,
    ):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("API timeout must be finite and positive")
        if reasoning_effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError("Unsupported Astra reasoning effort")
        if api not in ("responses", "chat"):
            raise ValueError("api must be responses or chat")
        team = robot_endpoint() if base_url == API_BASE and key is None else None
        if team is not None:
            import requests

            base_url, key = team
            session = requests.Session() if session is None else session
        elif not str(base_url).startswith(("https://openrouter.ai/", "http://127.0.0.1:", "http://localhost:")):
            raise ValueError("the OpenRouter key is only ever sent to openrouter.ai")
        self.model, self.reasoning_effort, self.timeout_s = model, reasoning_effort, float(timeout_s)
        from cooke.runtime.run_spec import robot_max_output_tokens

        self.max_output_tokens = robot_max_output_tokens()
        if not 1 <= self.max_output_tokens <= MAX_OUTPUT_TOKENS:
            raise ValueError("Output token limit must be between 1 and 32000")
        self.tool_namespace = tool_namespace
        self.api, self.base_url = api, str(base_url).rstrip("/")
        self.meter = RUN_SPEND if meter is None else meter
        self._key = key if key is not None else read_key()
        if session is None:
            from .inference_queue import make_session

            session = make_session()
        self.session = session
        self.cache_key = uuid.uuid4().hex
        self.provider_only = provider_only
        version = re.match(r"openai/gpt-(\d+)(?:\.(\d+))?", model)
        self.explicit_cache = bool(version and tuple(int(v or 0) for v in version.groups()) >= (5, 6))
        self.request_observer = None
        self.response_observer = None
        self.auto_tool_choice = model in AUTO_TOOL_CHOICE_MODELS
        self.decode_nested = model.startswith("anthropic/")
        self.transport_deviations = [AUTO_TOOL_DEVIATION] if self.auto_tool_choice else []
        self.metadata = {
            "provider": "openrouter",
            "model": model,
            "reasoning_effort": reasoning_effort,
            "authentication": "openrouter-api-key",
            "request_format": f"openrouter-{api}-v1",
            "provider_only": self.provider_only,
            "cache_policy": (
                "openai_explicit"
                if self.explicit_cache
                else ("anthropic_breakpoints" if model.startswith("anthropic/") else "implicit")
            ),
            "tool_namespace": tool_namespace,
            "tool_choice": "auto" if self.auto_tool_choice else "forced",
            "max_output_tokens": self.max_output_tokens,
        }
        if team is not None:
            self.metadata.update(provider="team-endpoint", base_url=self.base_url, authentication="team-endpoint-key")

    def _image_part(self, path, api):
        url = "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")
        if api == "chat":
            return {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}
        return {"type": "input_image", "image_url": url, "detail": "auto"}

    def _content(self, observation, image_paths, api):
        kind = "text" if api == "chat" else "input_text"
        if isinstance(observation, (CachedPrompt, FixedCachePrompt)):
            if isinstance(observation, CachedPrompt):
                inline = getattr(observation, "block_images", None) or {}
                parts, at = [], []
                for k, block in enumerate(observation.blocks):
                    at.append(len(parts))
                    parts.append({"type": kind, "text": block})
                    parts += [self._image_part(path, api) for path in inline.get(k, ())]
                for k in observation.breakpoints:
                    part = parts[at[k]]
                    if self.explicit_cache:
                        part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                    elif self.model.startswith("anthropic/"):
                        if api == "chat":
                            part["cache_control"] = {"type": "ephemeral"}
                        else:
                            part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                parts.append({"type": kind, "text": observation.index})
            else:
                parts = [{"type": kind, "text": observation.fixed, "cache_control": {"type": "ephemeral"}},
                         {"type": kind, "text": observation.rest}]  # fmt: skip
            parts += [self._image_part(path, api) for path in image_paths]
            return parts
        if hasattr(observation, "segments"):
            texts = ["\n".join(observation.segments), observation.index]
        else:
            texts = [observation if isinstance(observation, str) else json.dumps(observation, allow_nan=False)]
        images = [
            "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")
            for path in image_paths
        ]
        if api == "chat":
            return [{"type": "text", "text": t} for t in texts] + [
                {"type": "image_url", "image_url": {"url": url, "detail": "auto"}} for url in images
            ]
        return [{"type": "input_text", "text": t} for t in texts] + [
            {"type": "input_image", "image_url": url, "detail": "auto"} for url in images
        ]

    def request(self, observation, tool, instructions, image_paths=(), *, messages=None):
        """The request body (keys in a fixed order: tools, instructions and history first, byte-stable)."""
        function = {k: tool[k] for k in ("type", "name", "description", "parameters", "strict") if k in tool}
        function["type"] = "function"
        if self.api == "chat":
            return dict(
                model=self.model,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            k: function[k] for k in ("name", "description", "parameters", "strict") if k in function
                        },
                    }
                ],
                messages=(
                    copy.deepcopy(messages)
                    if messages is not None
                    else [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": self._content(observation, image_paths, "chat")},
                    ]
                ),
                tool_choice=(
                    "auto" if self.auto_tool_choice else {"type": "function", "function": {"name": tool["name"]}}
                ),
                parallel_tool_calls=False,
                reasoning={"effort": self.reasoning_effort},
                **({"temperature": 0.0} if self.model == "google/gemini-4-argon" else {}),
                max_completion_tokens=self.max_output_tokens,
                prompt_cache_key=self.cache_key,
                session_id=self.cache_key,
                usage={"include": True},
                **self._cache_options(observation, messages),
                **self._provider_pin(),
            )
        if self.tool_namespace:
            tools = [
                {
                    "type": "namespace",
                    "name": self.tool_namespace,
                    "description": NAMESPACE_DESCRIPTION,
                    "tools": [function],
                }
            ]
            choice = "required"
        else:
            tools, choice = [function], {"type": "function", "name": tool["name"]}
        if self.auto_tool_choice:
            choice = "auto"
        return dict(
            model=self.model,
            tools=tools,
            instructions=instructions,
            input=(
                copy.deepcopy(messages)
                if messages is not None
                else [{"role": "user", "content": self._content(observation, image_paths, "responses")}]
            ),
            **({"include": ["reasoning.encrypted_content"]} if messages is not None else {}),
            tool_choice=choice,
            parallel_tool_calls=False,
            reasoning={"effort": self.reasoning_effort},
            max_output_tokens=self.max_output_tokens,
            store=False,
            stream=False,
            prompt_cache_key=self.cache_key,
            session_id=self.cache_key,
            **self._cache_options(observation, messages),
            **self._provider_pin(),
        )

    def _cache_options(self, observation, messages=None):
        """A CachedPrompt (or native messages, which carry their own breakpoints) turns off OpenAI-managed
        breakpoints: only its own prefixes are written."""
        return (
            dict(prompt_cache_options={"mode": "explicit"})
            if self.explicit_cache and (isinstance(observation, CachedPrompt) or messages is not None)
            else {}
        )

    def _provider_pin(self):
        """The request's routing field. ``provider_only`` (constructor): that one upstream, no fallback. None
        (every evaluation run): no routing field."""
        if self.provider_only:
            return dict(provider={"only": [self.provider_only], "allow_fallbacks": False})
        return {}

    def list_prices(self):
        """The model's list prices (estimate_cost's keys, USD per token) from ``GET /models`` (public: sent without
        the key), or None when unavailable. Fetched once by ``_decide_tool_once`` for a ``require_cost`` meter, the
        first time a call comes back without a cost; kept in ``metadata["price_list"]``."""
        try:
            response = self.session.get(f"{self.base_url}/models", timeout=min(self.timeout_s, 30.0))
            rows = ((response.json() or {}).get("data") or []) if response.status_code == 200 else []
            row = next((r for r in rows if isinstance(r, dict) and r.get("id") == self.model), None)
            pricing = (row or {}).get("pricing") or {}
            prices = {key: float(pricing[field]) for key, field in PRICE_FIELDS.items() if field in pricing}
            if "input" not in prices or "output" not in prices:
                raise ValueError(f"no prompt/completion price for {self.model}")
            prices.setdefault("cached_input", prices["input"])
            prices.setdefault("cache_write", prices["input"])
        except Exception as exc:  # noqa: BLE001  any failure: no prices (require_cost then stops the run)
            self.metadata["price_list"] = dict(error=f"{type(exc).__name__}: {exc}"[:200], fetched_at=time.time())
            print(f"  OpenRouter price list for {self.model} unavailable: {self.metadata['price_list']['error']}",
                  flush=True)  # fmt: skip
            return None
        self.metadata["price_list"] = dict(prices, fetched_at=time.time(), source="GET /api/v1/models")
        print(f"  OpenRouter price list for {self.model} (USD/token): {prices}", flush=True)
        return prices

    def decide_tool(self, observation, tool, instructions, image_paths=(), *, messages=None):
        """One strict tool call; transient failures retried (transient_retry.py); the spend cap checked first."""
        self.meter.check()
        return call_with_retry(
            lambda: self._decide_tool_once(observation, tool, instructions, image_paths, messages=messages)
        )

    def _post(self, path, body):
        import requests

        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "X-OpenRouter-Title": "SideBySide benchmark",
        }
        try:
            response = self.session.post(
                f"{self.base_url}/{path}",
                data=json.dumps(body, allow_nan=False),
                headers=headers,
                timeout=self.timeout_s,
            )
        except requests.Timeout:
            raise APITimeoutError("OpenRouter request timed out; no action executed", code="timeout") from None
        except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            raise APIConnectionError("OpenRouter connection failed; no action executed") from None
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code != 200 or not isinstance(payload, dict):
            error = self._error(response.status_code, payload)
            error.retry_after = (getattr(response, "headers", None) or {}).get("Retry-After")
            raise error
        if payload.get("error") and payload.get("status") != "completed":
            raise self._error(None, payload)
        return payload

    def _error(self, status, payload):
        error = (payload or {}).get("error") if isinstance(payload, dict) else None
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        message = str(error.get("message") or "")[:300].replace(self._key, "<key>") if self._key else ""
        error_type = (payload or {}).get("error_type") if isinstance(payload, dict) else None
        if status == 402:
            return SpendCapReached(
                "OpenRouter credits exhausted (HTTP 402); no action executed",
                dict(self.meter.summary(), http_status=402),
            )
        if isinstance(code, int) and status is None:
            status = code
        meta = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        if meta.get("provider_name") or meta.get("raw"):
            raw = str(meta.get("raw") or "")[:300]
            raw = raw.replace(self._key, "<key>") if self._key else raw
            message += f" [provider {meta.get('provider_name') or '?'}: {raw}]"
        text = f"OpenRouter error (HTTP {status}, code {code}, type {error_type}): {message}; no action executed"
        return OpenRouterError(
            text, status_code=status, code=code if isinstance(code, str) else None, error_type=error_type
        )

    def _decide_tool_once(self, observation, tool, instructions, image_paths=(), *, messages=None):
        request = self.request(observation, tool, instructions, image_paths, messages=messages)
        request_bytes = len(json.dumps(request, allow_nan=False).encode("utf-8"))
        self.metadata["request_bytes"] = request_bytes
        if self.request_observer is not None:
            self.request_observer(request, image_paths)
        started = time.monotonic()
        try:
            payload = self._post("chat/completions" if self.api == "chat" else "responses", request)
        except Exception as exc:
            if self.response_observer is not None:
                self.response_observer(None, time.monotonic() - started, exc)
            if not isinstance(exc, OpenRouterError):
                raise
            about_tools = any(word in str(exc).lower() for word in ("namespace", "tool"))
            if self.api == "responses" and self.tool_namespace and exc.status_code == 400 and about_tools:
                self.tool_namespace = None
                self.metadata["tool_namespace"] = None
                self.transport_deviations.append(PLAIN_TOOL_DEVIATION)
                return self._decide_tool_once(observation, tool, instructions, image_paths, messages=messages)
            raise
        latency = time.monotonic() - started
        if self.response_observer is not None:
            self.response_observer(payload, latency, None)
        if self.api == "chat":
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            calls = [c.get("function") or {} for c in message.get("tool_calls") or []]
            finish = choice.get("finish_reason")
            status = "completed" if finish in ("tool_calls", "stop") else finish
            names = [c.get("name") for c in calls]
            arguments = calls[0].get("arguments") if calls else None
            namespace = None
        else:
            outputs = [item for item in payload.get("output") or [] if item.get("type") == "function_call"]
            status = payload.get("status")
            finish = (payload.get("incomplete_details") or {}).get("reason") or status
            names = [item.get("name") for item in outputs]
            arguments = outputs[0].get("arguments") if outputs else None
            namespace = outputs[0].get("namespace") if outputs else None
        usage = normalize_usage(payload.get("usage"), self.api)
        if usage["cost_usd"] is None and self.meter.require_cost and self.meter.prices is None:
            if "price_list" not in self.metadata:
                self.meter.prices = self.list_prices()
        run = self.meter.add(usage)
        meta = {
            "response_id": payload.get("id"),
            "upstream_provider": payload.get("provider"),
            "model": payload.get("model"),
            "usage": payload.get("usage"),
            "tokens": usage,
            "cost_usd": usage["cost_usd"],
            "run_spend": run,
            "model_latency_s": latency,
            "request_bytes": request_bytes,
            "tool_namespace": self.tool_namespace,
            "finish_reason": finish,
        }
        failed = {k: meta[k] for k in ("response_id", "model", "tokens", "cost_usd", "finish_reason", "usage")}
        failed["upstream_provider"] = meta["upstream_provider"]
        if self.api == "chat":
            failed["native_finish_reason"] = choice.get("native_finish_reason")
        if self.auto_tool_choice and status == "completed" and not names:
            raise UnusableAnswer(
                "API answered without calling the requested tool (tool_choice auto); no action executed", failed
            )
        if status != "completed" or names != [tool["name"]]:
            raise UnusableAnswer(
                "API did not return exactly one completed requested tool call; no action executed", failed
            )
        if namespace not in (None, self.tool_namespace):
            raise UnusableAnswer("API returned the wrong motion tool namespace; no action executed", failed)
        try:
            value = json.loads(arguments)
        except (TypeError, ValueError):
            raise UnusableAnswer("API returned tool arguments that are not JSON; no action executed", failed) from None
        if self.decode_nested:
            value, decoded = decode_nested(value, tool.get("parameters"))
            if decoded:
                meta["decoded_arguments"] = decoded
                if DECODED_DEVIATION not in self.transport_deviations:
                    self.transport_deviations.append(DECODED_DEVIATION)
        if messages is not None:
            if self.api == "chat":
                meta["assistant_message"] = copy.deepcopy(message)
            else:
                meta["output_items"] = copy.deepcopy(payload.get("output") or [])
        return value, meta

    def spend_summary(self):
        return self.meter.summary()


def estimate_cost(input_tokens, cached_tokens, output_tokens, cache_write_tokens=0, fee=CREDIT_FEE, prices=PRICES):
    """USD at the OpenRouter list prices (uncached input, cached input, cache writes, output) plus the credit fee."""
    uncached = input_tokens - cached_tokens - cache_write_tokens
    usd = (
        uncached * prices["input"]
        + cached_tokens * prices["cached_input"]
        + cache_write_tokens * prices["cache_write"]
        + output_tokens * prices["output"]
    )
    return usd * (1 + fee)
