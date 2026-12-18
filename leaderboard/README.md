# COOK-E leaderboard entries

Every submission to the COOK-E leaderboard is one JSON file in `entries/`, added by a pull request. The file names
your robot and the exact model it runs, the code you ran, how many full evaluation runs you made, and where the
bundle and the videos can be downloaded. How to run the protocol and make the bundle and the videos is in
[SUBMISSION.md](../SUBMISSION.md).

The organisers review every submission and decide whether and how it is listed.

## What a submission includes

- **The bundle** (`<name>-<time>.cooke.tar.gz`, made by `evaluate`): every attempt, failed ones included; the raw
  traces; the simulator states of every rollout; the robot's full request and response log (instructions and
  prompts, image fingerprints, outputs, seeds, times); the metric results (`result.json`); the manifest with the
  code commit, `cooke_version`, robot.yaml and its sha256, the machine (operating system, CPU, memory, GPUs), the
  package versions and the count of evaluate runs in the output folder.
- **The videos** (`<folder>.videos.tar`, made by `render`): a video of every counted rollout.
- **robot.yaml**, with its `identity` block (in the bundle).
- **The exact model**: the checkpoint link, its exact revision (a Hugging Face commit, or a Git tag or commit) and
  the sha256 of every weight file, with the inference code's repository and commit; or, for a hosted model without
  public weights, its model id.
- **The number of full evaluation runs** made for this entry.
- **A paper or method link**, the **base model**, and a **GitHub handle** as contact.

## How to submit

1. Run the protocol, check the bundle and render the videos (SUBMISSION.md, steps 1 to 6).
2. Upload the bundle and the video archive where they can be downloaded with plain https links, and note their
   sha256 (`sha256sum <file>`).
3. Copy the template below into `entries/<model>_<YYYY-MM-DD>.json`: `model` is the `name` of your robot.yaml, the
   date is today's (UTC). Fill every field and leave out `review`.
4. Check the file: `python scripts/run/cooke_submission.py check-entries` must end with `PASS`.
5. Open a pull request that adds only this file. The same check runs on the pull request. Private details (an
   endpoint key, access to a closed checkpoint) go by e-mail to the organisers, never into the pull request.

An entry is not edited after its review; a new run is a new file with a new date.

## Template

```json
{
  "format": "cooke-leaderboard-entry/1",
  "model": "my-robot",
  "date": "2027-01-15",
  "track": "vla",
  "base_model": "the model your robot is built on, with its version",
  "method_url": "https://arxiv.org/abs/0000.00000",
  "contact": "your-github-handle",
  "model_identity": {
    "checkpoint": {
      "url": "https://huggingface.co/your-org/your-checkpoint",
      "revision": "0000000000000000000000000000000000000000",
      "weights": [
        {"file": "model.safetensors", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"}
      ]
    },
    "inference_code": {
      "repository": "https://github.com/your-org/your-server",
      "commit": "0000000000000000000000000000000000000000"
    }
  },
  "robot_yaml_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "code": {
    "commit": "0000000000000000000000000000000000000000",
    "cooke_version": "1.0"
  },
  "bundle": {
    "url": "https://example.org/my-robot-20270115T0000Z.cooke.tar.gz",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  },
  "videos": {
    "url": "https://example.org/videos-my-robot.videos.tar",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  },
  "evaluation_runs": 1
}
```

For a hosted model without public weights, `model_identity` is `{"api_model": "vendor/model-name"}`.

## Fields

| Field | What |
|---|---|
| `format` | always `cooke-leaderboard-entry/1` |
| `model` | the robot's name: `name` in robot.yaml and in the bundle's `manifest.json` (`robot.name`) |
| `date` | the submission date, UTC, `YYYY-MM-DD` |
| `track` | `vla` or `agent`, as in robot.yaml |
| `base_model` | the model the robot is built on, with its version |
| `method_url` | a paper (arXiv) or a public method note (https) |
| `contact` | a GitHub handle only, no e-mail address |
| `model_identity` | `checkpoint` (`url`, `revision`, `weights`: every weight file with its sha256) and `inference_code` (`repository`, `commit`); or `api_model` for a hosted model (agent track). The same as robot.yaml's `identity` |
| `robot_yaml_sha256` | `robot.sha256` in the bundle's `manifest.json` |
| `code.commit`, `code.cooke_version` | `commit` (all 40 characters) and `cooke_version` in `manifest.json` |
| `bundle.url`, `bundle.sha256` | the bundle's download link and its sha256 |
| `videos.url`, `videos.sha256` | the video archive's download link and its sha256 (printed by `render`) |
| `evaluation_runs` | how many full evaluation runs you made for this entry, the submitted one included (the bundle's `manifest.json` counts the evaluate runs of its own output folder in `evaluate_invocations`) |
| `review` | filled by the organisers: `status` (`pending`, `listed`, `not listed`), `reviewed_on`, `note` |

The full format is [schema/entry.schema.json](schema/entry.schema.json).

## The check

`python scripts/run/cooke_submission.py check-entries` checks every file in `entries/`:

- the file name is `<model>_<date>.json`, with the entry's own `model` and `date`, and nothing else is in the folder;
- the fields match the schema, `model_identity` is complete, and no e-mail address appears anywhere;
- a `review` is complete for its status.

On a pull request it also compares the entries with the pull request's base (`--base`). A team may add new entry
files without a review and edit its entries that are still pending. It may not fill or change a `review`, edit a
reviewed entry, or remove or rename an entry. Organisers' pull requests (`--organiser`) may.

The check reads only the entry files and the local Git history: it makes no network call and needs no keys.
