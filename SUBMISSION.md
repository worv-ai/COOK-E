# Submitting a robot to COOK-E

You bring the robot's brain; the simulated robot body, the person, the kitchen and the scorer are fixed. You run
the official protocol on your machine with one command, which packs every rollout into a bundle, render a video of
every counted rollout, and open a pull request with one entry file. The organisers review every submission and
decide whether and how it is listed.

## What a submission includes

- **The bundle** made by `evaluate`: every attempt, failed ones included; the raw traces; the simulator states of
  every rollout; the robot's full request and response log (instructions and prompts, image fingerprints, outputs,
  seeds, times); the metric results (`result.json`); the manifest (the code commit, `cooke_version`, your
  `robot.yaml` and its sha256, the machine: operating system, CPU, memory and GPUs, the package versions, and the
  count of evaluate runs in the output folder).
- **The videos** of every counted rollout, made with the kit's `render` command (a separate download).
- **Your `robot.yaml`** with its `identity` block (robots/README.md), inside the bundle.
- **The exact model**: the checkpoint link, its exact revision (a Hugging Face commit, or a Git tag or commit) and
  the sha256 of every weight file, with the inference code's repository and commit; or, for a hosted model without
  public weights, its model id.
- **The number of full evaluation runs** you made for this entry.
- **A paper or method link**, the **base model**, and a **GitHub handle** as contact.

## What is fixed

- **The code and version.** One commit of this repository; `configs/benchmark/submission.yaml` names its
  `cooke_version`. The exact Git commit is required. Record `git rev-parse HEAD` when you start.
  Each public update replaces the history of `main`. Keep this checkout or save it with
  `git bundle create ../cooke-source.bundle HEAD` in case the organisers ask for it.
- **The protocol.** All 4 modes (`latency-free-comm-on`, `latency-free-comm-off`, `latency-aware-comm-on`,
  `latency-aware-comm-off`) x all 5 tasks x 5 rollouts = 100 H-R episodes. Rollout r runs on the task's r-th public
  seed (`configs/benchmark/references.yaml`).
- **The person.** Qwen 3.5 27B on OpenRouter with the settings of `configs/benchmark/settings.yaml` (`human`),
  thinking **off**. You pay for the person's calls with your OpenRouter key.
- **The score.** S, B, W and C of each episode against the H and H-H references of its own seed. Per mode and
  task, each metric is the mean of the 5 rollouts. Per mode, it is then the mean over the 5 tasks ("3b", as in the
  paper). The episode completion D (the share of episodes that finish the task within the time limit) is reported
  as k / n, in the field `success`.

## Steps

1. **Install** as in the README ("Quick start"), then write a site file for your machine:
   ```sh
   printf '%s\n' "PY=$PWD/.venv-benchmark/bin/python" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa > site.env
   ```
2. **Run the references** (free; the 50 H and H-H episodes; they also prove that your machine reproduces ours):
   ```sh
   V=scripts/verify_refs/verify_refs; C=$(git rev-parse HEAD); REFS=vr-$(git rev-parse --short HEAD)
   $V run --commit "$C" --out "$REFS" --env-file site.env     # add --submit 'sbatch --parsable ...' on Slurm
   $V score --commit "$C" --out "$REFS" --env-file site.env
   $V check --published configs/references/refs-8f1f8d5b9.json --out "$REFS" --scores "$REFS/scores.json" --commit "$C"
   ```
   The check must say `50 PASS, 0 FAIL`. The runs use the benchmark's CPU math mode (x86-64-v3: AVX2 and FMA, no
   AVX-512), which the launchers set on their own; a CPU without AVX2 and FMA cannot pass.
3. **Write your adapter** `robots/<name>/robot.yaml` (robots/README.md: a VLA `POST /act` server, alone or under
   one of the paper's planners, an OpenRouter model id, or an OpenAI-compatible endpoint with our act tool), and
   check it:
   ```sh
   python scripts/run/cooke_submission.py check-robot robots/<name>/robot.yaml --out check-<name> \
     --env-file site.env
   ```
   This checks the interface, then runs one Sandwich episode with the free stand-in person. It must end with `READY`.
4. **Run the protocol** (paid: the person, and your robot if it is on OpenRouter):
   ```sh
   python scripts/run/cooke_submission.py evaluate --robot robots/<name>/robot.yaml --refs "$REFS" \
     --out eval-<name> --env-file site.env --parallel 5 --jobs 4
   ```
   Fruit Skewer runs up to three episodes per campaign. Sandwich starts its own local inference queue when needed.

   If it stops (a crash, a time limit), run the same command with `--resume`: only rollouts without a complete
   attempt run again. Every attempt stays in the bundle.
5. **Check your bundle** (free, no network):
   ```sh
   python scripts/run/cooke_submission.py verify-submission eval-<name>/*.cooke.tar.gz --refs "$REFS"
   ```
   It must say `integrity_ok: true` and `eligible: true`.
6. **Render the videos** of every counted rollout from your own runs (CPU; MuJoCo osmesa):
   ```sh
   python scripts/run/cooke_submission.py render --eval eval-<name> --out videos-<name>
   ```
   It writes `videos-<name>/videos.json` (each video's attempt, task, mode, rollout and sha256), packs
   `videos-<name>.videos.tar` and prints its sha256.
7. **Upload** the bundle `eval-<name>/<name>-<time>.cooke.tar.gz` and `videos-<name>.videos.tar` where they can be
   downloaded with plain https links (no login), and keep them there. Note their sha256 (`sha256sum <file>`).
8. **Open a pull request** that adds one file, `leaderboard/entries/<name>_<YYYY-MM-DD>.json` (the robot's name and
   today's date, UTC). leaderboard/README.md has the template and every field. Leave out `review`. Check the file
   before you push:
   ```sh
   python scripts/run/cooke_submission.py check-entries
   ```
   The same check runs on every pull request that touches `leaderboard/`. Private details (an endpoint key, access
   to a closed checkpoint) go by e-mail to the organisers, never into the pull request.

## Rules

- **Every attempt is kept.** Each rollout gets an attempt id before it starts (`attempts.jsonl`, hash-chained). Gaps,
  duplicates and broken hash chains are rejected. This checks the submitted history. The team is responsible for
  disclosing every attempt.
- **Which attempt counts: the first finished one.** For each condition and rollout, the first *complete* attempt
  counts: its episode finished with a record and without a physics failure. It counts even if the task failed. A
  crashed, killed or physics-failed attempt may be run again (`--resume`); it stays in the bundle and is shown. An
  attempt after a complete one is refused by `evaluate` and rejected by the check. This rule is fixed
  (`retry_rule: first-complete` in `configs/benchmark/submission.yaml`; the kit accepts no other value).
- **Robot thinking time is recorded.** Every robot call is a record with the sim time it was asked, the sim time
  its answer took effect and the thinking time charged. Latency-free answers take effect when asked; latency-aware
  answers no earlier than asked + thinking time. The bundle carries these records and the simulator states of
  every rollout.
- **Policy inputs only.** Your robot sees what the adapter gives it: camera frames, its own state, the instruction,
  and in comm-on modes the person's lines. Your endpoint gets no simulator state or success signal. When you select the
  built-in Qwen planner, that planner also reads the State Engine’s task summary and sends your VLA an instruction.
  Disclose any memory your robot keeps across episodes.
- **No changes to the kit.** The bundle records the commit, the hashes of the code each campaign ran, the
  experiment of every campaign, the env lock and your `robot.yaml`. We compare each of them with ours.
- **Keys.** Never put keys in `robot.yaml` or in the bundle. `evaluate` passes an endpoint's key through a private
  file and never records it.

## The bundle check (`verify-submission`)

`verify-submission` checks a bundle at the exact commit its manifest names. The organisers keep an archive of every
published commit (one `git bundle` per commit), so a bundle made at an earlier release can still be checked after
`main` is replaced.

| Check | What |
|---|---|
| archive | opens safely: files and folders only, no links, no `..`, size and count limits |
| files | every file is in `manifest.json` with its sha256, and nothing else is there |
| version | the same commit, `cooke_version` and env lock as the checker's; no local changes; the machine, package and evaluate-run records are present |
| robot | `robot.yaml` is valid and is the one the manifest names |
| attempts | the ledger's hash chain; numbers 1, 2, 3 ... without gaps or duplicates; every condition covered; no unreported run folder |
| settings | each campaign ran the commit's code with the evaluation's experiment for its task, mode and robot; the person's settings |
| rescore | every counted attempt scored again with our scorer and our references; each row and every mean must be equal |
| timing | every robot call follows its mode's timing rule; the recorded states (read without pickle) are complete, at 10 Hz and span the episode; the thinking-time summary and the states' physics hash are recomputed |
| eligible | the full protocol, the evaluation's person, no stand-in |

## Test plan on a new server (free, no model calls)

A full run-through of the kit with free stand-ins: a VLA that holds still, an agent endpoint that answers "hold
still", and the State Engine stand-in person. Nothing here calls a paid model. Run every step inside a batch job
(or on a machine where running the benchmark is allowed).

1. **Clone and set up**: `git clone ... && cd COOK-E`, then README "Quick start", the shell exports
   under it, and `site.env` (step 1 above).
2. **References, bit-exact (free).** The 10 quick ones (the first seed of each task, H and H-H):
   ```sh
   V=scripts/verify_refs/verify_refs; C=$(git rev-parse HEAD); REFS=vr-$(git rev-parse --short HEAD)
   for t in "sandwich 204" "canape 0" "fruit-skewer 7" "cleanup 401" "smores 0"; do set -- $t
     $V run --commit "$C" --out "$REFS" --tasks "$1" --seeds "$2" --env-file site.env; done
   $V score --commit "$C" --out "$REFS" --env-file site.env
   $V check --published configs/references/refs-8f1f8d5b9.json --out "$REFS" --scores "$REFS/scores.json" \
     --only-present --commit "$C"
   ```
   Expect `10 PASS, 0 FAIL` and exit 0. (All 50: leave out `--tasks/--seeds`; `--submit` sends them to Slurm.)
3. **Stand-in server** (keep it running in another shell or in the background):
   ```sh
   python scripts/run/cooke_submission.py mock-server --port 8302 &
   ```
4. **check-robot**, both tracks:
   ```sh
   S=scripts/run/cooke_submission.py
   python $S check-robot robots/demo-vla/robot.yaml   --out chk-vla   --env-file site.env
   python $S check-robot robots/demo-agent/robot.yaml --out chk-agent --env-file site.env
   ```
   Each prints `PASS` for the interface and the episode, then `READY`. To also exercise the paid person's code path
   for free, add `--person local --person-url http://127.0.0.1:8302/api/v1` (the stand-in server answers the
   person's requests).
5. **evaluate** (a development run: first rollout, all tasks, two modes, the stand-in person; 10 episodes):
   ```sh
   python $S evaluate --robot robots/demo-vla/robot.yaml --refs "$REFS" --out ev-demo --env-file site.env \
     --person standin --rollouts 1 --modes latency-free-comm-off latency-aware-comm-on --parallel 1 --jobs 5
   ```
   It prints the bundle path and the means. `ev-demo/attempts.jsonl` lists 10 attempts. (The full free protocol:
   leave out `--rollouts` and `--modes`; it needs all 50 references.)
6. **verify-submission** of that bundle:
   ```sh
   python $S verify-submission ev-demo/*.cooke.tar.gz --refs "$REFS" --dev --out verdict.json
   ```
   Expect `PASS` for archive, files, version, robot, attempts, settings, rescore and timing, `integrity_ok: true`, and no
   `passed: true` (a development bundle never passes). Without `--dev` it must FAIL with the reasons "not the official
   protocol" and "person: standin".
7. **Tamper test.** Unpack the bundle and change a scored row's `S` in `result.json` (or delete its reservation
   from `attempts.jsonl`). From the parent of the extracted top-level folder, set `top` to its name and run
   `tar --format=pax -czf ../edited.cooke.tar.gz "$top"`. Verify the edited archive as in step 6. The `archive`
   check should pass. With the manifest unchanged, expect `files` and either `rescore` or `attempts` to fail.
8. **Videos** from the checked bundle (our compiled models come from any of our own runs of the tasks, here the
   evaluate folder of step 5, which still has them):
   ```sh
   python $S render-submission --collect-models ev-demo/runs --models models
   python $S render-submission ev-demo/*.cooke.tar.gz --verdict verdict.json --models models --out videos \
     --limit-frames 60
   ```

   For `--skinned`, keep the organiser's original campaign at the path recorded by `--collect-models`.
   The campaign supplies the avatar scene. Keep the organiser's models read-only. Camera views in the
   rendered videos come from the recorded numeric states.

   Each counted rollout gets `videos/<attempt id>_<task>_<mode>_r1_*.mp4`. With `--limit-frames 60`, the
   robot-head video shows up to 60 recorded frames. The composite plays up to 60 frames, then holds its last
   frame for three seconds (90 additional frames at 30 fps).
