<div align="center">

<img src=".github/assets/cooke-logo.png" width="520" alt="COOK·E">

<h3>Beyond Solo Tasks, Towards Human-Robot Collaboration<br>in Long-Horizon Kitchen Tasks</h3>

<p><i>Are current embodied policies ready to collaborate with real humans?</i></p>

<p>
<a href="https://arxiv.org/abs/2612.27404"><img alt="Paper: arXiv 2612.27404" src="https://img.shields.io/badge/Paper-arXiv%3A2612.27404-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white"></a>
<a href="https://worv-ai.github.io/COOK-E/"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-CC372C?style=for-the-badge"></a>
<a href="https://worv-ai.github.io/COOK-E/leaderboard.html"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-4E3227?style=for-the-badge"></a>
<a href="https://worv-ai.github.io/COOK-E/#demo"><img alt="Demo Video" src="https://img.shields.io/badge/Demo_Video-D9822B?style=for-the-badge"></a>
</p>

<p>
<b>5</b> collaborative kitchen tasks &nbsp;•&nbsp; <b>4</b> evaluation modes &nbsp;•&nbsp; <b>6</b> metrics &nbsp;•&nbsp; adaptive human partner
</p>

<a href="https://github.com/worv-ai/COOK-E/actions/workflows/checks.yml"><img alt="checks" src="https://github.com/worv-ai/COOK-E/actions/workflows/checks.yml/badge.svg"></a>
<img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b">
<img alt="MuJoCo 3.13" src="https://img.shields.io/badge/MuJoCo-3.13-475569?style=flat-square&labelColor=64748b">
<img alt="License MIT" src="https://img.shields.io/badge/License-MIT%20%2B%20third--party-475569?style=flat-square&labelColor=64748b">

</div>

We introduce COOK-E (COllaborative Open Kitchen-Evaluation), a human-robot collaboration benchmark comprising five
long-horizon collaborative kitchen tasks designed to capture the diverse challenges of real-world collaboration,
including sequential and parallel collaboration, fine-grained manipulation, time-dependent constraints, and
shared-resource constraints.

## <img src=".github/assets/cooke-cookie.png" height="28" alt="" align="absmiddle"> Overview

<p align="center">
  <img src=".github/assets/cooke-overview.webp" width="100%" alt="COOK·E overview">
</p>

Reliable human-robot collaboration (HRC) requires the joint evaluation of four robot capabilities: manipulation,
planning, communication, and latency. In COOK-E, a robot works with an adaptive simulated human partner in a shared
kitchen workspace. Every human-robot team (H-R) is compared with human references run on the same seed, human-alone
(H) and two humans (H-H):

| Run | Team | Role |
|---|---|---|
| **H** | a human working alone | the human-alone baseline (S = 0) |
| **H-H** | two humans | the two-human reference (S = 1) |
| **H-R** | the adaptive human partner and your robot | the human-robot team that is evaluated |

The benchmark works in three steps:

1. **[Reproduce the human references](#-reproduce-the-references).** H and H-H need no model calls, so they are
   free to run, and they give the same result on your machine, bit for bit. Start here: every metric is computed
   against them.
2. **[Run your robot](#-evaluate-a-robot)** with the adaptive human partner: a generalist embodied agent, a VLA
   model, or your own robot.
3. **[Score](#-score)** the H-R runs against the references of the same seed.

**Five long-horizon kitchen tasks**, each designed to capture a distinct collaborative challenge:

| Task | Collaborative challenge | Subtasks |
|---|---|---|
| Sandwich | sequential collaboration: each layer can be placed only on top of the one below | 11 |
| Canapé | parallel collaboration: six canapés, with many valid divisions of labor | 18 |
| Fruit Skewer | fine-grained manipulation: threading small fruit pieces onto a thin stick | 20 |
| S'mores | time-dependent constraints: marshmallows must be retrieved before they melt | 18 |
| Cleanup | shared-resource constraints: one brush and one towel for both partners | 10 |

**Six metrics**, computed against the human references:

| Metric | Meaning |
|---|---|
| **S** team efficiency | how quickly the team progresses through the task: S = 0 matches H, S = 1 matches H-H, S < 0 is less progress than the human-alone baseline |
| **B** human burden | how much of the work the human performs, relative to H (B = 1 for H) |
| **W** human delayed time | time the robot delays the human: blocked, waiting, or fixing robot errors |
| **C** robot contribution | percentage of the completed subtasks that the robot completed |
| **R** robot response | time the robot needs for one decision |
| **D** episode completion | percentage of episodes that complete the task within the horizon |

- 🧑‍🍳 **Adaptive human partner**: a vision-language model (Qwen 3.5 27B) coupled with a custom-built state engine.
  The state engine tracks the task state, validates each decision and executes it through whole-body skills.
- 🤖 **Embodied policies**: generalist embodied agents (through OpenRouter), VLA models (MolmoAct 2, π0.5) alone,
  with a planner or with an agent, or your own robot through the submission kit ([SUBMISSION.md](SUBMISSION.md)).
- ⏱️ **Four evaluation modes** along two dimensions, inference latency and communication availability: latency-free
  or latency-aware (robot inference delays excluded from or counted in wall-clock time), each with communication on
  or off.

## 🚀 Quick start

You need Linux on an x86-64 CPU with AVX2 and FMA (tested on Ubuntu 22.04), [uv](https://docs.astral.sh/uv/), git, a
C compiler (`cc`) and off-screen OpenGL: OSMesa (CPU, e.g. `libosmesa6`) or EGL (NVIDIA GPU).

```sh
git clone https://github.com/worv-ai/COOK-E.git && cd COOK-E

# one environment, as in the paper (Python 3.11.15, MuJoCo 3.13.0, NumPy 1.26.4, SciPy 1.17.1); it also builds the kitchens
uv venv --python 3.11.15 .venv-benchmark
uv pip install --python .venv-benchmark/bin/python --no-deps -r requirements/benchmark.txt
uv pip install --python .venv-benchmark/bin/python --no-deps -e .
```

In every new shell:

```sh
source .venv-benchmark/bin/activate
export PYTHONPATH=$PWD:$PWD/scripts/run
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa   # with EGL, set both to egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PAIR_PHYSICS_THREADS=1   # the reference settings
```

Your first run: a human working alone (H) on Canapé, seed 0. It is free (no model calls) and takes about
30 minutes:

```sh
python scripts/run/campaign_run.py --task canape --condition solo --seeds 0 --out runs/canape-solo
```

Every task runs the same way: `--task` is `sandwich`, `canape`, `fruit-skewer`, `smores` or `cleanup`, and
`--condition` is `solo` (H) or `pair` (H-H). Without `--seeds`, the task's five reference seeds run
(`configs/benchmark/references.yaml`).

<details>
<summary><b>Setup notes</b></summary>

- Install from this checkout as shown. The benchmark needs the checkout's `configs/`, `scripts/` and `assets/`, so a
  wheel on its own does not work. The Python package is `cooke`.
- If OSMesa is not on the default library path, add its folder to `LD_LIBRARY_PATH`. The C compiler is used once,
  to build a small contact filter.
- The kitchens are built with the RoboCasa code in `third_party/robocasa` (commit pinned in
  `configs/kitchens/dependencies.json`) and robosuite. `--no-deps` is needed because robosuite asks for MuJoCo below
  3.10; the published references used MuJoCo 3.13.0. The five tasks need only the assets already in this repository.
- H and H-H read `configs/tasks/<task>/solo.yaml` and `pair.yaml`; `--experiment` picks another file.
- Optional: `COOKE_RUNTIME=<folder>` for machine files (default `../runtime`), `PAIR_FONT=<.otf/.ttf>` for the
  labels in videos.
- Fruit Skewer runs each episode as its own process with 8 GiB of memory; it waits until 8 GiB are free and needs
  15 GiB of free disk (`COOKE_DISK_FLOOR_GIB`).
- The replay and render tools (e.g. `scripts/tools/render_episode.py`) also need `tyro`:
  `uv pip install --python .venv-benchmark/bin/python tyro==1.0.16`. Videos are drawn with plain MuJoCo; an Isaac
  Sim renderer (`--renderer isaac`, Isaac Sim not included) is optional.

</details>

## 🔁 Reproduce the references

Do this first: every metric is computed against the human references (H and H-H). `verify_refs` reruns them and
compares them with the published file `configs/references/refs-8f1f8d5b9.json`: same simulated time, success,
completion and physics, and the same AUC, S and B. Example: Fruit Skewer seed 7, H and H-H.

```sh
printf '%s\n' "PY=$PWD/.venv-benchmark/bin/python" MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa > site.env
set -e
V=scripts/verify_refs/verify_refs
C=$(git rev-parse HEAD)
OUT="vr-$(git rev-parse --short HEAD)"   # one output folder per commit
$V run   --commit "$C" --out "$OUT" --tasks fruit-skewer --conds "solo pair" --seeds 7 --env-file site.env
$V score --commit "$C" --out "$OUT" --env-file site.env
$V check --published configs/references/refs-8f1f8d5b9.json --out "$OUT" --scores "$OUT/scores.json" \
  --only-present --commit "$C"
```

It must print `2 PASS, 0 FAIL` and exit 0; any failure, missing run or missing score makes it exit non-zero. Use one
`--out` folder per commit; `--submit 'sbatch --parsable ...'` sends each episode to Slurm. Results match bit for bit
on any x86-64 CPU with AVX2 and FMA (Intel Haswell or AMD Zen and later); other CPUs print a warning and will not
match. [configs/references/README.md](configs/references/README.md) describes the file and the commands.

## 🤖 Evaluate a robot

### Embodied agent

An H-R run calls OpenRouter for the robot and for the human partner (paid). Save your key in
`~/.config/openrouter/api_key`, then run:

```sh
install -d -m 700 ~/.config/openrouter
( umask 077; read -rsp 'OpenRouter key: ' key; echo; printf '%s\n' "$key" > ~/.config/openrouter/api_key )
chmod 600 ~/.config/openrouter/api_key

python scripts/run/campaign_run.py --task fruit-skewer --condition collab \
  --eval-mode latency-free-comm-on --robot-agent argon --seeds 7 --out runs/fruit-hr
```

| Option | Values |
|---|---|
| `--eval-mode` | `latency-free-comm-on`, `latency-free-comm-off`, `latency-aware-comm-on`, `latency-aware-comm-off` |
| `--robot-agent` | `argon`, `astra`, `opus-5.5`, `fable-5.2`; the VLAs `molmoact2`, `molmoact2+planner`, `molmoact2+astra`, `pi05`, `pi05+planner`, `pi05+astra` |
| `--seeds` | default: the task's five reference seeds (`configs/benchmark/references.yaml`) |

`configs/benchmark/settings.yaml` holds the settings shared by all tasks (modes, human, robot, limits, each agent's
spending cap); `configs/tasks/<task>/task.yaml` holds each task's scene, recipe and time limit.

> [!IMPORTANT]
> **To compare with the paper**, turn the human partner's reasoning on: set `human.reasoning: 'on'` in
> `configs/benchmark/settings.yaml` (the default here is `'off'`).

<details>
<summary><b>Task notes</b> (Sandwich, Cleanup)</summary>

- Sandwich H-R sends its model calls through a local queue. The run starts it itself (log in `<out>/queue/`);
  `--inference-url URL` uses one you started instead.
- Cleanup reads only `task.scene`, `task.recipe`, `limits.simulation_s` and `limits.wall_minutes` from a solo or pair
  file; its other settings are in `configs/tasks/cleanup/runner_defaults.json`.

</details>

### VLA policy

A VLA model needs a GPU policy server in its own environment.
[scripts/vla_servers/README.md](scripts/vla_servers/README.md) has the setup for the paper's two models, MolmoAct 2
(`allenai/MolmoAct2-BimanualYAM`) and π0.5 (`helen9975/pi05-molmoact-yam`). Each runs three ways: alone
(`molmoact2`, no API call), with a Qwen 3.5 27B planner that reads the task state and instructs it
(`molmoact2+planner`), or instructed by the agent Astra (`molmoact2+astra`); the same goes for `pi05`. The planner
and Astra run on OpenRouter (paid). Start a server, then point the run at its `/act` URL:

```sh
export HRC_VLA_URL=http://127.0.0.1:8202/act
python scripts/run/campaign_run.py --task smores --condition collab --eval-mode latency-aware-comm-off \
  --robot-agent molmoact2 --seeds 0 --parallel 1 --out runs/smores-vla
```

### Your own robot

A robot is one file, `robots/<name>/robot.yaml`: a VLA `POST /act` server (alone or with a planner), an OpenRouter
model, or an OpenAI-compatible endpoint ([robots/README.md](robots/README.md)). The submission kit checks the robot,
runs the full protocol (4 modes x 5 tasks x 5 rollouts) and packs the results; a pull request that adds one entry
file to `leaderboard/entries/` puts it on the leaderboard ([leaderboard/README.md](leaderboard/README.md)).
[SUBMISSION.md](SUBMISSION.md) has every step. To check a robot file (with the `site.env` from its step 1):

```sh
python scripts/run/cooke_submission.py check-robot robots/<name>/robot.yaml --out check-<name> --env-file site.env
```

## 📊 Score

```sh
# a quick score of one finished episode
python -m cooke.evaluation.run_metrics --committed-calibration <episode folder>

# the paper's metrics: each H-R run against the H and H-H references of the same seed
python -m cooke.evaluation.hrc_metrics runs/fruit-hr \
  --refs "vr-$(git rev-parse --short HEAD)" --out metrics.json --tsv metrics.tsv
```

`--refs` takes the scored reference folder from [Reproduce the references](#-reproduce-the-references), with both
solo and pair for every seed of your campaign, or a TSV with one tab-separated line per reference:
`task seed condition folder sim_s` (`condition` is `solo` or `pair`; `sim_s` may be empty). Each seed folder gives
one row. As in the paper, a model's score is the mean of its five rollouts per task, then the mean over the five
tasks.

## 🗂️ Repository structure

```text
cooke/                  the Python package
  tasks/<task>/         one package per task: its rules, state, the human's skills and scene parts
  kitchen/              kitchen and scene building, effects (cut, pour, toast, ...)
  human/, robot/        the simulated human; the dual-arm rig and the model-driven robot (agents, VLAs)
  state_engine/         the state engine: task schema, facts, policy and scheduler
  evaluation/           the scorers and the paper metrics (hrc_metrics)
  submission/           the submission kit: check-robot, evaluate, verify-submission, replay, render
  agents/, runtime/     API clients and the local inference queue; run settings, physics guards, recording
scripts/                run/ (campaign_run.py runs every task), verify_refs/, vla_servers/, tools/
configs/                benchmark/ (settings shared by all tasks), tasks/<task>/, kitchens/, prompts/, references/
robots/                 robot files: the paper's agents and VLAs, free stand-ins
leaderboard/            leaderboard entries (one file per submission) and their schema
assets/, third_party/   object and robot models; RoboCasa and the YAM arm model
tests/                  unit tests (no model calls)
```

## 🧪 Tests

```sh
make setup PYTHON="$PWD/.venv-benchmark/bin/python" CONSTRAINTS=requirements/runtime.txt
make verify   # lint, unit tests, repository checks and the wheel, as CI runs them
```

The tests make no model calls. Some need a renderer or the RoboCasa kitchen assets and skip or fail without them.

## 📝 Citation

If you use COOK-E in your research, please cite the paper:

```bibtex
@misc{kim2026cooke,
  title  = {{COOK-E}: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks},
  author = {Kim, Jin Hyeon and Jeon, Seonghu and Lee, Hyunkoo and Kim, Tongmin and Kim, Junsu and Kim, MinSeo and
            Kang, Jiwon and Choi, Junhyeok and Choi, Suhwan and Jung, Jaeyoon and Cheong, Woojin and Lee, Jaeeun and
            Jang, Kyochul and Han, Jisang and Lee, Hyeongmin and Zhu, Yuke and Xu, Danfei and Wu, Jiajun and
            Pollefeys, Marc and Hong, Sunghwan and Yu, Youngjae and Kim, Seungryong and Lee, Yunsung},
  year   = {2026},
  eprint = {2612.27404},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url    = {https://arxiv.org/abs/2612.27404}
}
```

## 🙏 Acknowledgements

COOK-E builds on [MuJoCo](https://mujoco.org), [RoboCasa](https://robocasa.ai), [robosuite](https://robosuite.ai),
[RoboDojo](https://github.com/robodojo-benchmark/RoboDojo), the [I2RT YAM](https://github.com/i2rt-robotics/i2rt) arm
model, [LeRobot](https://github.com/huggingface/lerobot) and
[MolmoAct 2](https://huggingface.co/allenai/MolmoAct2-BimanualYAM). We thank their authors and maintainers.

## ⚖️ License

The code is under the [MIT License](LICENSE). Third-party parts keep their own licences; [`NOTICE`](NOTICE) lists
every one with its source, including the RoboCasa assets (CC BY 4.0) and the VLA checkpoints you download.

> [!WARNING]
> **Non-commercial RoboDojo parts.** These are under the RoboDojo Non-Commercial Research License (non-commercial
> research, education and evaluation only) and are not covered by the MIT licence:
> - the RoboDojo code in `third_party/RoboDojo/` (`env/`, `env_cfg/`) and its table texture;
> - the models from the RoboDojo dataset: `assets/custom_objects/bread/`, `assets/custom_objects/toaster/` and
>   `assets/custom_objects/bread_shelf/` (bread, toasters and the bread shelf adapted for COOK-E).
