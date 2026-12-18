"""``robots/<name>/robot.yaml``: the robot adapter standard (robots/README.md).

A team brings only the robot's brain; the simulated robot body, its cameras, action limits, the person and the
kitchen are ours and fixed. Two tracks:

- ``vla``: the team serves ``POST /act`` (the wire of ``scripts/vla_servers/serve_molmoact2.py``: an ``.npz`` with
  three uint8 RGB camera images and the 14-number joint state plus the instruction, answered by an ``.npz`` with
  ``actions`` [N, 14] absolute joint targets and ``infer_s``) and ``GET /health`` (JSON naming its ``backend``). The
  ``profile`` picks the observation layout and the latency-aware charge of configs/benchmark/vla.yaml. The optional
  ``with`` runs the VLA under one of the paper's planners: ``planner`` (the person's Qwen with the State Engine
  summary) or ``astra`` (the agent Astra), both on OpenRouter; without it the VLA runs alone.
- ``agent``: an LLM agent called once per decision with our act tool. Either an OpenRouter model id (billed to the
  team's OpenRouter key), one of the paper's agents by its configs/benchmark/settings.yaml name, or an
  OpenAI-compatible endpoint (``POST {endpoint}/chat/completions`` with the ``act`` function tool; the request shape
  of the paper's OpenAI agent).

Example (VLA)::

    version: 1
    name: my-vla
    track: vla
    vla: {endpoint: "http://127.0.0.1:8202/act", profile: molmoact2}

Example (agent on OpenRouter)::

    version: 1
    name: my-agent
    track: agent
    agent: {openrouter_model: "vendor/model-name", cost_usd: 60}
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import tempfile
from urllib.parse import urlsplit

import yaml

from cooke.submission.common import repo_root, sha256_bytes

MAX_BYTES = 65536
NAME = re.compile(r"^[a-z0-9][a-z0-9._+-]{0,63}$")
OPENROUTER_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
KEY_ENV = re.compile(r"^[A-Z][A-Z0-9_]{0,59}_KEY$")
TOP_KEYS = {"version", "name", "track", "description", "contact", "links", "identity", "vla", "agent"}
IDENTITY_KEYS = {"checkpoint", "inference_code", "api_model"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]{0,127}$")
WEIGHT_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]{0,255}$")
VLA_KEYS = {"endpoint", "profile", "timeout_s", "with"}
AGENT_KEYS = {"settings_agent", "openrouter_model", "endpoint", "model", "key_env", "wire", "cost_usd"}
VLA_PROFILES = ("molmoact2", "pi05")
VLA_PLANNERS = ("planner", "astra")
WIRE_ROUTES = {"openai": "astra", "anthropic": "opus-openrouter", "google": "gemini-openrouter"}
OPENROUTER_ROUTES = ("astra", "gemini-openrouter", "opus-openrouter", "fable-openrouter")
ENDPOINT_COST_CAP_USD = 1000.0
MAX_COST_USD = 1000.0


class RobotSpecError(ValueError):
    pass


def _settings_agents(root: Path) -> dict:
    doc = yaml.safe_load((root / "configs/benchmark/settings.yaml").read_text())
    return doc["agents"]


def _url(value, field: str, *, path_suffix: str | None = None) -> str:
    if not isinstance(value, str) or len(value) > 512 or any(c.isspace() for c in value):
        raise RobotSpecError(f"{field}: a URL string")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise RobotSpecError(f"{field}: an http(s) URL without credentials, not {value!r}")
    if parts.query or parts.fragment:
        raise RobotSpecError(f"{field}: no query or fragment")
    if path_suffix and not parts.path.rstrip("/").endswith(path_suffix):
        raise RobotSpecError(f"{field}: the URL of the server's {path_suffix}")
    return value.rstrip("/")


def _cost(value, field: str, default=None) -> float:
    if value is None and default is not None:
        return float(default)
    if type(value) not in (int, float) or not 0 < float(value) <= MAX_COST_USD:
        raise RobotSpecError(f"{field}: a spending cap in USD per episode, in (0, {MAX_COST_USD:g}]")
    return float(value)


def plain_yaml(data: bytes | str):
    """Read a bounded, ordinary YAML configuration without expansion of references."""
    depth = events = 0
    for event in yaml.parse(data, Loader=yaml.SafeLoader):
        events += 1
        if isinstance(event, yaml.events.CollectionStartEvent):
            depth += 1
        elif isinstance(event, yaml.events.CollectionEndEvent):
            depth -= 1
        if depth > 64 or events > 100000 or isinstance(event, yaml.events.AliasEvent):
            raise RobotSpecError("YAML exceeds the plain configuration format")
    return yaml.safe_load(data)


def key_env_name(name) -> str:
    """``agent.key_env``: the NAME of the environment variable holding an endpoint's key, written ``NAME_KEY`` and
    outside the benchmark's own variable prefixes (the same rule replay-check applies)."""
    from cooke.runtime.run_env import RESULT_PREFIXES

    if not isinstance(name, str) or not KEY_ENV.fullmatch(name) or name.startswith(RESULT_PREFIXES):
        raise RobotSpecError("agent.key_env: the NAME of an environment variable holding the endpoint's key, "
                             "written NAME_KEY (e.g. MY_ROBOT_KEY) and not starting with a benchmark prefix")
    return name


def parse(text: str, root: Path | None = None) -> dict:
    """The checked robot.yaml document (raises RobotSpecError). Only YAML data is read: no tags, no code."""
    root = root or repo_root()
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise RobotSpecError(f"robot.yaml: over {MAX_BYTES} bytes")
    try:
        doc = plain_yaml(text)
    except yaml.YAMLError as error:
        raise RobotSpecError(f"robot.yaml: not valid YAML ({error.__class__.__name__})") from None
    if not isinstance(doc, dict) or doc.get("version") != 1:
        raise RobotSpecError("robot.yaml: a mapping with version: 1")
    if set(doc) - TOP_KEYS:
        raise RobotSpecError(f"robot.yaml: unknown keys {sorted(set(doc) - TOP_KEYS)}")
    if not isinstance(doc.get("name"), str) or not NAME.match(doc["name"]):
        raise RobotSpecError("name: lower case letters, digits and . _ + - (at most 64)")
    for key in ("description", "contact"):
        if key in doc and (not isinstance(doc[key], str) or len(doc[key]) > 2000):
            raise RobotSpecError(f"{key}: a string")
    if "links" in doc and (not isinstance(doc["links"], list) or not all(isinstance(x, str) for x in doc["links"])):
        raise RobotSpecError("links: a list of strings")
    if "identity" in doc:
        doc["identity"] = _identity(doc["identity"])
    track = doc.get("track")
    if track not in ("vla", "agent") or set(doc) & {"vla", "agent"} != {track}:
        raise RobotSpecError("track: vla or agent, with exactly that block (vla: or agent:)")
    block = doc[track]
    if not isinstance(block, dict):
        raise RobotSpecError(f"{track}: a mapping")
    if track == "vla":
        if set(block) - VLA_KEYS:
            raise RobotSpecError(f"vla: unknown keys {sorted(set(block) - VLA_KEYS)}")
        block["endpoint"] = _url(block.get("endpoint"), "vla.endpoint", path_suffix="/act")
        if block.get("profile") not in VLA_PROFILES:
            raise RobotSpecError(f"vla.profile: one of {', '.join(VLA_PROFILES)}")
        if "timeout_s" in block and (type(block["timeout_s"]) not in (int, float) or not 0 < block["timeout_s"] <= 600):
            raise RobotSpecError("vla.timeout_s: seconds in (0, 600]")
        if "with" in block and block["with"] not in VLA_PLANNERS:
            raise RobotSpecError(f"vla.with: one of {', '.join(VLA_PLANNERS)} (or leave it out: the VLA alone)")
        return doc
    if set(block) - AGENT_KEYS:
        raise RobotSpecError(f"agent: unknown keys {sorted(set(block) - AGENT_KEYS)}")
    kinds = [k for k in ("settings_agent", "openrouter_model", "endpoint") if k in block]
    if len(kinds) != 1:
        raise RobotSpecError("agent: exactly one of settings_agent, openrouter_model or endpoint")
    kind = kinds[0]
    if kind == "settings_agent":
        agents = _settings_agents(root)
        entry = agents.get(block["settings_agent"])
        if not entry or entry.get("model") not in OPENROUTER_ROUTES or not entry.get("api_model"):
            names = sorted(n for n, a in agents.items() if a.get("model") in OPENROUTER_ROUTES)
            raise RobotSpecError(f"agent.settings_agent: one of the OpenRouter agents {names}")
        if set(block) != {"settings_agent"}:
            raise RobotSpecError("agent.settings_agent: no other agent keys (its settings.yaml entry is used as is)")
    elif kind == "openrouter_model":
        if not isinstance(block["openrouter_model"], str) or not OPENROUTER_ID.match(block["openrouter_model"]):
            raise RobotSpecError("agent.openrouter_model: an OpenRouter model id, vendor/model")
        if set(block) - {"openrouter_model", "wire", "cost_usd"}:
            raise RobotSpecError("agent.openrouter_model takes only wire and cost_usd besides")
        vendor = block["openrouter_model"].split("/", 1)[0]
        block.setdefault("wire", vendor if vendor in WIRE_ROUTES else "openai")
        if block["wire"] not in WIRE_ROUTES:
            raise RobotSpecError(f"agent.wire: one of {', '.join(WIRE_ROUTES)}")
        block["cost_usd"] = _cost(block.get("cost_usd"), "agent.cost_usd")
    else:
        block["endpoint"] = _url(block["endpoint"], "agent.endpoint")
        if set(block) - {"endpoint", "model", "key_env", "wire", "cost_usd"}:
            raise RobotSpecError("agent.endpoint takes only model, key_env, wire and cost_usd besides")
        if not isinstance(block.get("model"), str) or not OPENROUTER_ID.match(block["model"]):
            raise RobotSpecError("agent.model: the model name sent in each request, written vendor/model")
        if block.setdefault("wire", "openai") != "openai":
            raise RobotSpecError("agent.wire: an endpoint speaks the openai wire (chat completions + act tool)")
        if "key_env" in block:
            key_env_name(block["key_env"])
        block["cost_usd"] = _cost(block.get("cost_usd"), "agent.cost_usd", ENDPOINT_COST_CAP_USD)
    return doc


def load(path: Path, root: Path | None = None) -> tuple[dict, str]:
    """(checked document, sha256 of the file's bytes)."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise RobotSpecError(f"{path}: not a regular file")
    if path.stat().st_size > MAX_BYTES:
        raise RobotSpecError(f"{path}: over {MAX_BYTES} bytes")
    data = path.read_bytes()
    return parse(data.decode("utf-8"), root), sha256_bytes(data)


def kind(spec: dict) -> str:
    """``vla``, ``settings-agent``, ``openrouter`` or ``endpoint``."""
    if spec["track"] == "vla":
        return "vla"
    block = spec["agent"]
    return (
        "settings-agent" if "settings_agent" in block else "openrouter" if "openrouter_model" in block else "endpoint"
    )


def evaluation_agent(spec: dict) -> tuple[str, dict | None]:
    """(agent name, robot block) for run_spec.evaluation_experiment: a settings.yaml agent runs as that agent (robot
    block None); any other robot runs under its own name with its route, model and spending cap."""
    k = kind(spec)
    if k == "vla":
        planner = spec["vla"].get("with")
        return spec["vla"]["profile"] + (f"+{planner}" if planner else ""), None
    block = spec["agent"]
    if k == "settings-agent":
        return block["settings_agent"], None
    if k == "openrouter":
        return spec["name"], dict(
            model=WIRE_ROUTES[block["wire"]], api_model=block["openrouter_model"], cost_usd=block["cost_usd"]
        )
    return spec["name"], dict(model=WIRE_ROUTES["openai"], api_model=block["model"], cost_usd=block["cost_usd"])


def paid_robot(spec: dict) -> bool:
    """Do the robot's calls go to OpenRouter (billed to the key in OPENROUTER_KEY_FILE)?"""
    return kind(spec) in ("settings-agent", "openrouter") or bool(kind(spec) == "vla" and spec["vla"].get("with"))


def run_environment(spec: dict, sha256: str, secrets_dir: Path | None = None, environ=None) -> dict:
    """The variables every episode of this robot needs: the VLA server's URL, or an agent endpoint's URL and a private
    file holding its key (read from ``key_env``; never stored in a record), and the robot file's hash.

    ``HRC_ROBOT_SPEC_SHA256`` marks a run of a submitted robot: the runners accept its model name on any OpenRouter
    route (the paper's agents are pinned to their own)."""
    environ = os.environ if environ is None else environ
    env = {"HRC_ROBOT_SPEC_SHA256": sha256}
    k = kind(spec)
    if k == "vla":
        env["HRC_VLA_URL"] = spec["vla"]["endpoint"]
        if "timeout_s" in spec["vla"]:
            env["HRC_VLA_TIMEOUT_S"] = str(spec["vla"]["timeout_s"])
    elif k == "endpoint":
        block = spec["agent"]
        env["HRC_ROBOT_ENDPOINT"] = block["endpoint"]
        key = environ.get(block["key_env"], "") if "key_env" in block else ""
        if "key_env" in block and not key:
            raise RobotSpecError(f"agent.key_env: the environment variable {block['key_env']} is empty")
        folder = Path(secrets_dir or tempfile.mkdtemp(prefix="cooke-robot-"))
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(stat.S_IRWXU)
        path = folder / "robot_endpoint_key"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(key or "none")
        env["HRC_ROBOT_KEY_FILE"] = str(path)
    return env


def _https(value, where: str) -> str:
    if not isinstance(value, str) or not re.match(r"^https://[^\s/@]+(/\S*)?$", value) or len(value) > 2000:
        raise RobotSpecError(f"{where}: an https URL")
    return value


def _identity(block) -> dict:
    """``identity``: the exact model the robot runs. ``checkpoint`` (``url``, ``revision``: a Hugging Face commit or a
    Git tag or commit, ``weights``: [{``file``, ``sha256``}] of every weight file), ``inference_code``
    (``repository``, ``commit``), or ``api_model`` (a hosted model's id) for a model without public weights."""
    if not isinstance(block, dict) or not block or set(block) - IDENTITY_KEYS:
        raise RobotSpecError(f"identity: a mapping of {sorted(IDENTITY_KEYS)}")
    out = {}
    if "checkpoint" in block:
        c = block["checkpoint"]
        if not isinstance(c, dict) or set(c) != {"url", "revision", "weights"}:
            raise RobotSpecError("identity.checkpoint: url, revision and weights")
        if not isinstance(c["revision"], str) or not REVISION.match(c["revision"]):
            raise RobotSpecError("identity.checkpoint.revision: a commit, tag or revision id")
        weights = c["weights"]
        if not isinstance(weights, list) or not weights or len(weights) > 1000:
            raise RobotSpecError("identity.checkpoint.weights: a list of {file, sha256}")
        for w in weights:
            if not isinstance(w, dict) or set(w) != {"file", "sha256"}:
                raise RobotSpecError("identity.checkpoint.weights: each {file, sha256}")
            if not isinstance(w["file"], str) or not WEIGHT_FILE.match(w["file"]) or ".." in w["file"]:
                raise RobotSpecError("identity.checkpoint.weights.file: a relative file name")
            if not isinstance(w["sha256"], str) or not SHA256.match(w["sha256"]):
                raise RobotSpecError("identity.checkpoint.weights.sha256: 64 lower-case hex digits")
        out["checkpoint"] = dict(url=_https(c["url"], "identity.checkpoint.url"), revision=c["revision"],
                                 weights=[dict(file=w["file"], sha256=w["sha256"]) for w in weights])  # fmt: skip
    if "inference_code" in block:
        c = block["inference_code"]
        if not isinstance(c, dict) or set(c) != {"repository", "commit"}:
            raise RobotSpecError("identity.inference_code: repository and commit")
        if not isinstance(c["commit"], str) or not re.match(r"^[0-9a-f]{40}$", c["commit"]):
            raise RobotSpecError("identity.inference_code.commit: the full 40-digit Git commit")
        out["inference_code"] = dict(repository=_https(c["repository"], "identity.inference_code.repository"),
                                     commit=c["commit"])  # fmt: skip
    if "api_model" in block:
        if not isinstance(block["api_model"], str) or not OPENROUTER_ID.match(block["api_model"]):
            raise RobotSpecError("identity.api_model: a vendor/model id")
        out["api_model"] = block["api_model"]
    return out


def describe(spec: dict) -> dict:
    """What the records say about the robot (no secrets: a key is named by its variable only)."""
    agent, robot = evaluation_agent(spec)
    out = dict(name=spec["name"], track=spec["track"], kind=kind(spec), evaluation_agent=agent)
    if robot:
        out.update(route=robot["model"], api_model=robot["api_model"], cost_usd=robot["cost_usd"])
    if spec["track"] == "vla":
        out.update(endpoint=spec["vla"]["endpoint"], profile=spec["vla"]["profile"], planner=spec["vla"].get("with"))
    elif "endpoint" in spec["agent"]:
        out.update(endpoint=spec["agent"]["endpoint"], key_env=spec["agent"].get("key_env"))
    if "identity" in spec:
        out["identity"] = spec["identity"]
    return out
