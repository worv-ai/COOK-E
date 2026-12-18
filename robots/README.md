# Robot adapters

A COOK-E robot is a **brain only**. The simulated robot body (two YAM arms at the kitchen table), its three cameras,
its action limits, the person, the kitchen and the scorer are fixed by the benchmark. Each robot is one folder:

```
robots/<name>/robot.yaml     the adapter (below)
robots/<name>/README.md      how to start your server or what model it calls (optional, recommended)
```

`python scripts/run/cooke_submission.py check-robot robots/<name>/robot.yaml --out OUT` checks it
(SUBMISSION.md). The checker reads `robot.yaml` as plain YAML data only.

## `robot.yaml`

```yaml
version: 1                  # required
name: my-robot              # required: lower case letters, digits and . _ + - (at most 64)
track: vla                  # required: vla or agent, with the matching block below
description: one line       # optional; also contact:, links: [paper, code] and identity: (below)
vla:
  endpoint: http://127.0.0.1:8202/act   # your server's POST /act (GET /health next to it)
  profile: molmoact2                    # molmoact2 or pi05 (see "VLA track")
  timeout_s: 120                        # optional, per call
  with: planner                         # optional: run the VLA under one of the paper's planners (below)
```

```yaml
track: agent
agent:                      # exactly ONE of settings_agent, openrouter_model, endpoint
  openrouter_model: vendor/model-name   # any OpenRouter model that takes tools; billed to your OpenRouter key
  cost_usd: 60                          # required with openrouter_model: spending cap per episode, USD
  wire: openai                          # optional: openai, anthropic or google request shape (default: the vendor's)
# or
  endpoint: https://your.host/v1        # an OpenAI-compatible base URL: POST {endpoint}/chat/completions
  model: team/agent-v1                  # the model name sent in each request (vendor/model form)
  key_env: MY_ROBOT_KEY                 # optional: the NAME of the variable holding the endpoint's key (ends in _KEY)
  cost_usd: 1000                        # optional runaway cap (USD per episode, from the usage.cost you report)
# or (the paper's agents)
  settings_agent: argon                 # an OpenRouter agent of configs/benchmark/settings.yaml, used as is
```

No key is ever written into `robot.yaml`. The OpenRouter key stays in `~/.config/openrouter/api_key` (or
`OPENROUTER_KEY_FILE`), and an endpoint's key in the variable that `key_env` names. Records keep only the variable's
name.

## VLA track: the `POST /act` contract

The robot calls your server once per action chunk. This is the wire of
`scripts/vla_servers/serve_molmoact2.py` and `serve_pi05.py`, with no pickle on either side.

- **`GET /health`** answers JSON with `"backend": "<profile>"` (for example `{"status": "ok", "backend":
  "molmoact2"}`). A run refuses a server whose backend is not the robot's profile.
- **`POST /act`**, body `Content-Type: application/octet-stream`, an `.npz` (numpy `savez`) holding:

  | key | dtype, shape | what |
  |---|---|---|
  | `top`, `left`, `right` | uint8 [H, W, 3] | RGB frames of the head camera and the two wrist cameras (profile `molmoact2`/`pi05`: 360 x 640, centre-cropped from 640 x 480) |
  | `state` | float32 [14] | per arm (left, then right): 6 joint angles in rad, then the gripper's open fraction 0..1 |
  | `task` | uint8 [n] | the instruction, UTF-8 bytes (the task's goal; in comm-on modes the person's latest line is appended) |
  | `seed` | int64 [] | the call's noise seed, 0 <= seed < 2**31: draw any sampling noise of the call from it, on the CPU (the paper's servers draw the flow-matching noise with a CPU generator seeded by it), so the same request gives the same actions on any device |

- The reply is an `.npz` with `actions` float32 [N, 14] (absolute joint targets in the state's layout, played at
  30 Hz; the profiles play N = 30 steps per call) and `infer_s` float64 [1] (your inference time). Any error: HTTP
  500 with a JSON `{"error": "..."}`; the robot holds and asks again.
- Read the request with `np.load(..., allow_pickle=False)`. Replies over 64 MiB or with non-finite actions are
  refused.
- Ignore request arrays your server does not use: a request may carry more arrays than it needs (such as `seed`).
- **Planners** (`with`, optional): without it the VLA runs alone with the task's instruction. `with: planner` puts
  the paper's planner over it: the person's Qwen 3.5 27B reads the State Engine task state and instructs the VLA with
  `instruct_vla`, thinking off. `with: astra` lets the agent Astra instruct it. Both planners run on OpenRouter
  (paid, billed to your key; caps in `configs/benchmark/settings.yaml` `agents.<profile>+<planner>`). The robot then
  runs as the paper's `<profile>+planner` or `<profile>+astra`.
- **Profiles** (`configs/benchmark/vla.yaml`): `molmoact2` and `pi05` fix the camera crop, the 30-step chunk and the
  latency-aware charge per call (0.16 s and 0.04 s: a fixed simulated time, so your network and GPU load do not change
  the score). A new profile is a benchmark change (a new `cooke_version`).

## `identity`: the exact model

`robot.yaml` names the exact model it runs. The manifest of every bundle records it with the robot file's hash.

```yaml
identity:
  checkpoint:
    url: https://huggingface.co/your-org/your-checkpoint
    revision: 0123456789abcdef0123456789abcdef01234567   # a Hugging Face commit, or a Git tag or commit
    weights:                                            # every weight file, with its sha256
      - {file: model-00001-of-00002.safetensors, sha256: <64 hex digits>}
      - {file: model-00002-of-00002.safetensors, sha256: <64 hex digits>}
  inference_code:
    repository: https://github.com/your-org/your-server
    commit: 0123456789abcdef0123456789abcdef01234567     # the full Git commit
# or, for a hosted model without public weights:
identity:
  api_model: vendor/model-name
```

## What every call records

The bundle keeps the robot's full request and response log:

- VLA calls (`model_policy/layout_<n>/trace.jsonl`, `vla_call` rows): the call number, the sim time asked and
  applied, the wall time asked, the instruction, the state and the returned action chunk (unrounded float32 values),
  the seed, the sha256 of the request (`request_sha256`) and of each camera frame (`image_sha256`), the inference
  and round-trip times; JPEG copies of the frames in `vla_frames/`.
- Agent calls (`model_policy/layout_<n>/requests/calls.jsonl`): every request body as sent (each image replaced by
  `sha256:<hex>` of its JPEG, kept in `inputs/`) and every reply payload or error with its latency and time; the
  decisions in `trace.jsonl`.
- Chat calls of the person and of a planner (`chat_calls.jsonl` per rollout): each request's sha256 and the reply.

## Agent track: the act tool

The robot asks the agent once per decision (every 2 s of simulated time, and after its last motion ended) with one
chat request in the OpenAI chat-completions shape:

- `messages`: a system message (the robot's role, the kitchen, the rules), then one user message per decision turn
  with the turn's observation text (robot state and events, the person's lines in comm-on modes) and the three
  cameras' current JPEG frames as `image_url` data URLs, followed by your earlier replies and their tool results.
  Long histories are compacted (settings.yaml `robot.history`).
- `tools`: one function `act` (its schema is `model_robot_eef.act_schema`: `tool: "move_eef"` and `move_eef:
  {targets: {left_x, ..., right_gripper}, note}`, each target a number or null; in comm-on modes also a line to say).
  `tool_choice` names `act`.
- The reply must hold exactly one call of `act` whose `arguments` are JSON that satisfies the schema. Report
  `usage.cost` (USD) if you bill per call; the episode's cap is `cost_usd`.

An `openrouter_model` runs on our client exactly as the paper's agents do (reasoning effort, output tokens and
history from settings.yaml). An `endpoint` gets the same requests at your URL.

## Reference adapters

| folder | track | what |
|---|---|---|
| `argon`, `astra`, `opus-5.5`, `fable-5.2` | agent | the paper's agents (`settings_agent`), on OpenRouter (paid) |
| `molmoact2`, `pi05` | vla | the paper's VLAs alone; serve them as in the README ("VLA policy") on port 8202 |
| `molmoact2+planner`, `pi05+planner` | vla | the same VLAs under the paper's Qwen planner (`with: planner`; paid) |
| `molmoact2+astra`, `pi05+astra` | vla | the same VLAs under the agent Astra (`with: astra`; paid) |
| `demo-vla` | vla | a free stand-in that holds still (`cooke_submission.py mock-server --port 8302`) |
| `demo-agent` | agent | a free stand-in endpoint that answers "hold still" (same mock server) |
