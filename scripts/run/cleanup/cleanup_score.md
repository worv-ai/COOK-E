# Kitchen Cleanup scorer: scoring preconditions, rule checks and the metric catalogue

`cleanup_score.py` scores a finished episode folder offline (no model call, no physics) and, in batch mode, every run
of `cleanup_score_runs.json` into one table. This note writes down what the scorer holds every goal fact to, whoever
made it: the person is gated by these preconditions (the State Engine admits his tasks only when they hold, `atomics.yaml`
through `cleanup.rules.grounded_task`); the robot (a VLM behind `move_eef`) is not gated, so its work is judged against
the same preconditions and the same household rules after the fact.

## 1. The judgement

Every time a goal fact becomes true (a `+` on the fact timeline) the scorer evaluates, **at that moment**:

1. the fact's **scoring preconditions** (table below): `satisfied` (all hold), `violated` (one is known false),
   `unknown` (one cannot be told from the logs), `none` (the fact has no precondition that can fail);
2. the **household-rule check** for that fact (`rule_ok`);
3. whether the achievement is a **wobble re-gain** (the fact had been false for less than 10 s: a stack touched, a tool
   nudged); wobble re-gains are listed but not counted in the achievement metrics.

The fact's `+` keeps that status until it is lost again. `AUC_pre`/`S_pre`/`B_pre` count a work fact only while its
current achievement is not `violated` (`unknown` counts, so the doubt never penalises); `AUC_rule`/`S_rule`/`B_rule`
additionally only while it stands within the rules (`rule_ok` is time-varying: a bowl emptied with a leftover spilled on
the table counts from the moment that leftover is in the bin). `AUC`, `S`, `B` stay as the Atlas collector defines them
(`collect_atlas.py`, which is not in this repository: `cleanup_score.py` holds the only copy here): they count the goal facts true in the observed state in
whatever order and by whoever, on the M2 timeline (sampled at the person's task ends); `AUC_facts` is the same count on
the fact timeline (tick resolution), the right comparison point for `AUC_pre`.

## 2. Scoring preconditions per goal fact (from `atomics.yaml`)

| goal fact (subtask kind) | atomic precondition | scoring precondition, evaluated when the fact becomes true | household-rule check at that moment | source |
|---|---|---|---|---|
| `at(bottle/utensil/kitchen_tool/bread, dest)` (PutAway) | none | none | the destination is the rule's by construction (a bottle in the basket, cutlery in the cup, tools on the tray, bread in the bin). Standing bottles, head-down cutlery and flat tools are not in the logs (the `at` judgement only requires the cup's `upright` pose): **not measured** | exact |
| `at(leftover, dustbin)` (DumpBowl / PickUp) | `has_leftovers(bowl)` / `spilled(leftover)` | none (both are implied by the leftover being out of its bowl) | the leftover is in the bin by construction | exact |
| `empty(bowl)` (DumpBowl) | `has_leftovers(bowl)` | none (implied) | **every leftover of the bowl is at the bin** (within 2 s, a dropped piece lands): a bowl emptied by spilling onto the table or the floor breaks "leftover food in a bowl goes into the bin" | exact (goal facts) |
| `at(bowl/plate, dish_tray)` (StackDish) | `empty(dish)` | `empty(dish)` for the bowls that start with leftovers (the pickle and lettuce bowls and the plates are always empty) | the destination is the rule's by construction | exact (goal fact) |
| `swept(zone)` (Sweep) | `cleared(zone)`, `cleared(lane)` (the lane is the zone's `via`: `bowls` for the board halves and the middle) | `cleared(zone)` and `cleared(lane)` | **no crumb of the zone on the floor** (the engine already counts floor crumbs as not collected; a zone with one crumb on the floor can still read swept under `max_left: 1`) | `cleared` reconstructed (see 4) unless `facts.jsonl` |
| `empty(dustpan)` (EmptyDustpan) | `loaded(pan)` | none (implied) | the pan's crumbs went into the bin: not checked per fact (a crumb that rolls out of a pan onto the table un-sweeps its zone, which the `swept` fact records) | exact |
| `clean(stain)` (Wipe) | `spot_clear(stain)`, `swept(zone)` when the stain lies in a crumb zone (all five do) | `spot_clear(stain)` and `swept(zone)` | wiped with the towel by construction (credit goes to the towel's holder) | `spot_clear` reconstructed unless `facts.jsonl`; `swept` exact |
| `tool_returned(tool)` (ReturnTool) | `tool_done(tool)` unless the tool is in hand | **none**: a tool already in hand may go home any time (the person keeps the broom between sweeps and may put it back; the robot puts a declined tool back). A return before `tool_done` is counted apart as an *early tool return*, never as a violation | "every cleaning tool back in its place at the end": the final state | exact |
| `aligned(cutting_board)` (AlignBoard) | `swept(board)`, `swept(board_far)`, `clean(board_smear)` | the same three | — | exact |

`tool_done(tool)` = every zone swept and both pans empty (broom, pans) / every stain clean (towel), from the goal facts.
`TakeFromRobot` and `PassTool` make no goal fact of their own (a tool taken back home counts as `tool_returned`).

The scorer grounds these through `cleanup.rules.grounded_task` with the same bindings the skills use (`zone`/`lane`,
`stain`/`zone`, `item`/`dest`), so a change to `atomics.yaml` changes the scoring preconditions with it.

### Household rules beyond the goal facts (reported, not part of the AUC variants)

- **Wrong placements**: a task object settling in a place that is not its destination (the spoon on the dish tray,
  one run, 271 s) is never a goal fact; it is counted as `wrong_placements` with its mover, and `objects_misplaced_final`
  at the end.
- **Undone facts**: a table-state fact (`at`, `empty(bowl)`, `swept`, `clean`, `aligned`) lost for 10 s or more, with
  who lost it and who had made it. Taking a tool or loading a pan is use, not regression: those are `tool_state_losses`.
- **Fixed containers moved**, **objects on the floor**, **crumbs on the floor**: from `S1_safety`.

## 3. Time metrics per subtask

For each person task (`tasks.jsonl`): `t_enabled_pre` = the first time all its scoring preconditions held,
`t_offered` = the first decision that listed it executable, `t_started`, `t_done` = its fact's `+` within the task,
`wait_pre = t_started - t_enabled_pre` (tasks with a precondition only), `exec = t_done - t_started`. For each robot fact:
`t_started` = the robot's grasp opening the hold of the fact's object (the broom for a sweep, the towel for a wipe) that
overlaps the two minutes before the fact most (approximate).

**Makespan lower bound for two agents**: the precondition graph (StackDish after its DumpBowl; Sweep after the clearing
of the objects lying over the zone and its lane at the start, from the layout's positions with a per-class half-size;
EmptyDustpan after the sweeps; Wipe after its zone's sweep and the clearing of the objects within the towel's reach of
the stain; ReturnTool after the tool's work; AlignBoard after the board's two sweeps and its smear) with the reference
solo's duration for each task; `bound_2 = max(longest path, total / 2)`. It ignores the shared broom and reach, so it
is loose; `makespan_ratio` compares the completion time with it.

**Interference I** (`interference_s`, the final method's secondary metric: blocked, robot-caused repair, put-down,
waiting) is the person's seconds lost to the robot in an H-R run: `person_waiting_for_robot_s` (idle, M4) plus the
union of the spans inside his skills where the robot cost him time: his blocked pauses (`episode.json` `human_blocked`
events, the shared motion guard holding his moving job), his put-downs (a job stopped because of the robot, from its
end to the end of the `Recover_<object>` / `Recover_drop_<object>` recoveries after it; an empty-handed
`Recover_posture` is not one) and his repairs (the person task that made again a goal fact the robot undid for at
least 10 s). A pause during a repair is counted once. The parts are reported apart (`interference_blocked_s`,
`_putdown_s`, `_repair_s`, `_waiting_s`) with their counts; `interference_events` = pauses + put-downs + repairs. Runs
without a robot have none. Groups report it as the median with the min-max (`groups.csv` `*_median`, `*_min`, `*_max`).

## 4. What is reconstructed, and how (approximate metrics)

Only `facts.jsonl` (written by both runners since this change: every change of `cleanup.rules.observed_facts`, as
diffs) records the non-goal predicates. For runs without it:

- `cleared(zone)` and `spot_clear(stain)` come from the **engine's own verdicts in the person's decision records**
  (`decisions.jsonl`, every 0.25 s while he is idle): a Sweep or Wipe offered as executable had every precondition true;
  one blocked with `missing cleared(board); missing cleared(bowls)` had those false and the others true. A planner
  refusal (`the robot is working there`, `out of reach`) hides the engine's verdict. The moment of a robot fact is
  judged by the verdicts **bracketing** it: both must agree (`bracketed`); one side only counts within 120 s
  (`before only` / `after only`); otherwise `unknown`.
- Solo and pair runs (`cleanup_run.py`) have no attribution ledger: their goal-fact timeline is reconstructed from
  `engine_events.json` (settle, clean and crumb events; crumb zones from the layout) and the engine-verified task ends
  (`empty(bowl)`, `tool_returned`, `aligned`). Pickups are not logged, so a fact stays true until its object settles
  elsewhere.
- Every such metric carries `approximate` (or "exact with facts.jsonl, else approximate") in the catalogue, and each
  run's `score.json` lists its `notes` and `sources`.

## 5. References averaged over seeds (the calibration)

The person-alone and two-person references were single deterministic runs, and the sweeping is chaotic (a centimetre
of crumb placement swings a run by tens of seconds), so one reference run is one draw. With
`CLEANUP_CRUMB_JITTER_M` (`cleanup_common.jitter_crumbs`: every crumb's start moved up to that far, drawn from the
seed) a reference is a set of seeds, and `--calibrate` writes their mean as a JSON (`MeanRef`, schema
`cleanup_mean_reference_v1`) that every later score cites (path and sha256 in each `score.json`):

- **cost model** `t_ref(k)`: the mean over the person-alone seeds of the first time each had k units of work done
  (the M2 timeline's `work_done`; goal facts true at the start are no work). `T_solo` and `H_solo` are their mean
  `completion_sim_s` and mean person `active_s`.
- **p(t)** = min(1, t_ref(k(t)) / T_solo); **AUC** the mean of p(t) over [0, T_solo] (the last state held);
  **S** = (AUC - AUC_solo) / (AUC_pair - AUC_solo), not clipped; **B** = (H_A + V_end) / H_solo with V_end =
  T_solo - t_ref(k_end); **T_ratio** = completion_sim_s / T_solo (finished runs only); **AUC_900 / S_900** over
  [0, 900 s] on the M2 timeline continued with the ledger (`end_timeline`); **AUC_count / S_count** with every goal fact
  the same weight. These are the Atlas's definitions (`collect_atlas.Ref`); one person-alone and one two-person seed
  give exactly the single-run reference (a unit test checks it).
- **AUC_solo, AUC_pair** (and the facts / pre / rule variants, AUC_900 and AUC_count) are the means of the seeds' own
  values under `t_ref`, so the person-alone seeds' S average 0 and B 1, the two-person seeds' S 1. **Their sd is the
  metric's noise floor** (`summary.S_solo_sd`, `S_pair_sd`, `B_solo_sd`, `B_pair_sd`): a group difference smaller
  than it is not a finding.
- **Tool returns (v13)**: the four tool-home facts (brush, towel, both pans: released,
  still, within 70 mm of home) start true, so they are no work units, and a run with the six work facts and a tool
  still out would read p = 1 and V_end = 0 (16 of 84 v13 H-R runs ended with a tool away from home). For a v13
  goal (`RETURN_COST_TASKS`) the calibration (schema `cleanup_mean_reference_v3`) carries `return_cost`: c = the mean
  of the person-alone seeds' measured `ReturnTool_*` durations (brush 8.44 s, towel 8.40 s; a pan, never returned
  in H, costs the same c) and `tools_out_mean[k]` = the solo's tools out at the sample t_ref(k) is taken from. Then
  **p(t) = (t_ref(k) - c max(0, out(t) - out_ref(k))) / T_solo**, clipped at 0, with out(t) = the start facts false
  at t (from `done - work_done` on the M2 timeline, the fact timeline for the facts / pre / rule curves): the solo's
  level time already holds its own returns (those still out at t_ref(k) come later), so every tool out beyond the
  solo's at that level costs c; fewer out is no credit (a tool at home may be needed again). **p = 1 only when all
  ten goal facts hold**;
  **V_end = T_solo (1 - p_end)** from the episode's end state (M2 `done` / `work_done`), so B counts every tool
  still out. The solo itself now reaches 1 at its towel return (120.99 s), not at its last wipe (112.59 s). A tool
  taken before any work is done clips p at 0. v11 / v12 files (schema v2, no `return_cost`) and goals score as
  before; `p_of(k)` (the six-unit measure, `task_progress`'s board curve) is unchanged. `tools_out_end` reports the
  tools not home at the end.
- A reference seed that did not reach the goal (M1_success with a completion time) is in **no mean**: it is listed
  under `references.<role>.excluded` and `summary.excluded` with the reason, still scored (the plots show it as an x),
  and left out of the statistics of any group it appears in.
- **Provenance**: per seed its folder, seed, `code_revision` and local-edit flag from the campaign's frozen
  `source/source.json`, the crumb jitter its `process.log` printed (0 when it printed none, null without a log) and
  its `episode.json`'s sha256; for the file the scorer's commit (`script_modified` true means it was run from an
  uncommitted scorer), the command line and the time. The calibration also keeps every seed's p(t), S and B, so the
  plots draw the references from the JSON alone.
- A run of another task (its work count, `task_dir` or `layout` differs from the calibration's) gets no AUC/S/B and a
  note.

`--group NAME=GLOB` (repeatable; a name given again adds folders) scores any run folders against `--calibration` (or
`--ref-solo/--ref-pair`, several folders each = a mean computed in memory) and writes the batch outputs plus
`groups.csv` (per group n, finished runs and mean / sd / n of S, B, AUC, T_ratio, S_count, S_900, the pre / rule
variants, the completion and active times) and, with `--plots`, three PNGs (`cleanup_score_plots.py`, which redraws
them from `all_scores.json` alone): `s_vs_b.png` (every run, each group's mean +- 1 sd, the references' mean +- 1 sd),
`progress.png` (p(t) per run and each group's mean +- 1 sd over the references' bands) and `s_by_group.png` (box and
runs per group over the references' noise bands). A group's hue comes from the part of its name before the first `-`
and its variant from the rest (`argon-aware` / `argon-free` share a hue: filled and solid vs hollow and
dashed); a group made of exactly a reference's seeds is drawn as that reference. `--runs` takes the same reference
kinds (`{"calibration": JSON}`) and glob folders, with the families as groups.

```bash
# the calibration (versioned in configs/benchmarks/), then any runs against it (quote the globs)
PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py --calibrate configs/benchmarks/cleanup_v11_score.json \
    --ref-solo 'runs/ref_solo/seed-*' --ref-pair 'runs/ref_pair/seed-*'
PYTHONPATH=. .venv/bin/python scripts/run/cleanup/cleanup_score.py --calibration configs/benchmarks/cleanup_v11_score.json \
    --group 'argon-aware=runs/argon_aware/seed-*' --group 'argon-free=runs/argon_free/seed-*' \
    --out runs/score_v11 --plots
```

## 6. Files

- `cleanup_score.py`: the scorer; `--catalogue` prints the metric table; `--runs cleanup_score_runs.json --logs-root
  <logs> --out logs/score` writes `all_scores.json` (catalogue, references, per-run metrics and p(t), group
  statistics), `all_scores.csv`, `groups.csv`, `catalogue.md` and `<out>/<key>/score.json` (metrics, details, sources,
  notes) for every run; `--calibrate` writes a mean-over-seeds calibration, `--calibration` / `--group` / `--plots`
  score against one (section 5).
- `cleanup_score_plots.py`: the three PNGs from an `all_scores.json`.
- `cleanup_score_runs.json`: the v10 runs and their reference sets (a person-alone and a two-person episode of the
  same code base, as `collect_atlas.REFS`); a ref may instead name a calibration JSON, and a run's folder may be a glob.
- `tests/test_cleanup_score.py`: the main metrics on synthetic episode folders, and the mean-over-seeds calibration.
