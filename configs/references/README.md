# Frozen reference file

`refs-<sha9>.json` holds every free H (human-alone) and H-H (two humans) reference episode of the benchmark, measured
at code commit `<sha9>`, one row per task x reference seed x condition. It is written by
`scripts/verify_refs/verify_refs publish` and checked by `verify_refs check`. When the references change (a
fix that moves H or H-H), rerun them and add a new file.

**Current file: `refs-8f1f8d5b9.json`** (format `verify_refs/3`). It holds 50 runs: 5 tasks x 5 reference seeds x
{H, H-H}, made in the CPU math mode every run uses, `pin-x86-64-v3` (its `dispatch` field;
`scripts/verify_refs/variants/pin-x86-64-v3.env`), and checked bit-identical on other nodes.

Cleanup's time limit is twice its mean H time in this file (2 x 130.53 s = 261.06 s), and the Cleanup scorer's
calibration (`configs/tasks/cleanup/score.json`) is measured from its Cleanup runs.

```sh
V=scripts/verify_refs/verify_refs
$V run   --commit <sha> --out OUT [--env-file site.env] [--submit 'sbatch --parsable -J {name} --time {hours}:00:00 ...']
$V score --commit <sha> --out OUT
$V check --published configs/references/refs-8f1f8d5b9.json --out OUT --scores OUT/scores.json --commit <sha>
$V publish --commit <sha> --out OUT --scores OUT/scores.json > configs/references/refs-<sha9>.json
```

Every step fails loudly (exit 1):

- `run` when a run fails or cannot be submitted (the others still run); it lists every requested run in
  `OUT/requested.tsv`;
- `score` when a run cannot be scored;
- `check` on any FAIL, any MISSING run, zero runs checked, or a run without a score row.

A subset check (`run --tasks ... --seeds ...`) uses `check --only-present`, which still requires every run in
`OUT/requested.tsv`. `check --physics-only` checks the outcome and physics alone, without scores.

A run set belongs to one commit. `run` refuses an `OUT` made at another commit, or one holding an episode recorded
at another commit, before it writes anything, also with `--force`: use a new `--out` per commit. Episodes already
recorded at the requested commit are kept (resume); `--force` reruns them. Before a run starts or is submitted,
`run` reserves an attempt for it: a folder `OUT/.attempts/<episode>.<token>` with a random run token in its
`commit.txt`, and the episode `OUT/<episode>` becomes a link to it. Each run writes only into its own attempt,
`digest.json` (which records the commit and the token) last, so `check` and `score` read one attempt's files
together. `--force` reserves a new attempt and removes the old one: a run of the old attempt, still queued or going,
prints `SUPERSEDED` and is never read. `score` skips an attempt without `digest.json`, records in every score row the attempts it was scored from (`run`, `inputs.solo`, `inputs.pair`), and writes nothing if an episode was switched to another attempt while it ran. Each `score` works in its own temporary folder, and it holds the set's `.lock` (which `run` takes to switch an episode) from its last link check until its scores are written. `check` and `publish` hold the same lock, shared, while they read a set, so the digests, attempts and scores they read are from one state of it. `check` and `publish` open the lock read-only (they need no write access; `run` and `score` open it read-write, since they change the set), and every command refuses a set it cannot lock; `--snapshot` lets `check` and `publish` read a frozen copy that no run changes without it. `check` and `publish` refuse a score row whose attempts are not the episodes' current ones. `check` fails a set without `commit.txt`, any episode whose `commit.txt` differs from the
set's, and any `digest.json` whose commit or run token is not the episode's (or that lacks them); with `--commit SHA`
it prints `REJECTED` and fails for a set made at another commit.

Format `verify_refs/3`:

| Key | What |
|---|---|
| `commit` | the full code commit the references ran at |
| `settings` | what defines a reference run: one BLAS thread, `PAIR_PHYSICS_THREADS=1`, a fake key, the Sandwich condiment assets, the `campaign_run` call |
| `scoring` | the time limits used to score them, the Fruit skill-check input |
| `made_on` | CPU, kernel, glibc, Python, numpy, mujoco and scipy of the machine |
| `dispatch` | the run-time code paths glibc, numpy and OpenBLAS chose on that CPU; bit-exact reruns need the same ones |
| `checks.exact` | what `check` compares: `sim_s`, `success`, `completion`, each `states.*.physics_sha256` (time, qpos, qvel, act, ctrl, mocap, eq_active of every recorded frame), `AUC`, `S`, `B`, `trace_sha256` |
| `runs[]` | `task`, `seed`, `condition` (`solo` = H, `pair` = H-H), `name`, `sim_s`, `success`, `completion`, `AUC` / `S` / `B` (each seed's H and H-H scored against themselves: S 0 and 1, B 1 for H), `A_H_s` (H's active skill time, B's denominator), `horizon_s` (the AUC integration horizon = the task time limit), `trace_sha256`, `states`, and informational `models` / `files` hashes |

`B` is the paper's human burden, as `hrc_metrics` computes it: `(A + V(s_end)) / A_H`. That is the person's active
skill time plus the unfinished work (at H's step times), over H's active skill time. For H-H it is the first person's.
The H-H means over the five seeds are Sandwich 0.4905 and S'mores 0.4444 (the medians are the same).

`check` also reads files of the older format `verify_refs/1`, whose `B` is the same value.

The seeds are the task's reference seeds (`configs/benchmark/references.yaml`).
