"""A person-alone fruit-skewer episode end to end through the state engine (free, headless, no model calls).

The scene and physics are the skill check's World (scripts/run/fruit_skewer/skills_world.py: the dual YAM on
its real drives, standing still; the pierce rule once per control tick; the GR1 person with the x4 arm drives). The person
is fruit_skewer.scripted_person.FruitSkewerPerson, the same object ``--gr1-control scripted`` puts in the launcher's autopilot
seat: the skill library, the state engine (fruit_skewer.state) observed every 0.5 s, the episode's target
(fruit_skewer.profile: the usual + k hidden differences, seeded) with its one mid-task surprise
(fruit_skewer.surprise), and the person-alone rule policy (RulePerson: it knows her target and only chooses skills the engine
lists as able to start). The robot never moves (robot off).

Writes ``<out>/<name>/``: ``episode.json`` (profile, surprise, every skill row, decisions, engine events, the final
score and verdict, the progress curve and A), ``engine.jsonl`` (the engine every 0.5 s), ``episode.mp4`` (the
textured human; left a close view, right the person's eyes; captions: the skill, the target, the score and p).

    PYTHONPATH=. MUJOCO_GL=egl python scripts/run/fruit_skewer/person_world.py --seed 3 \\
        [--out logs/cooke_fruit_skewer_v1/day3/person_alone] [--sim-cap-s 900] [--no-video]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.run.fruit_skewer.skills_world import Recorder, World, caption  # noqa: E402


class PersonWorld(World):
    """World whose GR1 is the FruitSkewerPerson (skills + state engine + rule policy) instead of bare FruitSkills."""

    def __init__(self, profile: dict, surprise_plan: dict | None, avatar: bool = True):
        super().__init__(avatar=avatar)
        self.profile, self.surprise_plan = profile, surprise_plan
        self.lines: list[str] = []

    def reset(self, jitter_seed: int | None = None):
        from cooke.tasks.fruit_skewer.scripted_person import FruitSkewerPerson

        super().reset(jitter_seed=jitter_seed)
        self.skills = FruitSkewerPerson(self.model, self.data, self.rule, self.specs, self.profile, self.surprise_plan,
                                     log=self._log)  # fmt: skip
        self.bind_person(self.skills.skills.human)
        self.skills.update({})

    def _log(self, line: str) -> None:
        line = f"t={self.data.time:6.1f}  {line}"
        self.lines.append(line)
        print(line, flush=True)


class EpisodeRecorder(Recorder):
    """Recorder with two more caption lines: her target (in force) and the engine's verdict."""

    def __call__(self, w) -> None:
        if w.data.time < self.next:
            return
        self.next += 1.0 / 12
        frame = self.views()
        person = w.skills
        st = person.engine.state or {}
        v = st.get("verdict") or {}
        target = " | ".join("-".join(k.replace("grape_", "g.") for k in s) for s in person.engine.profile["skewers"])
        lines = [
            self.title,
            f"t={w.data.time:5.1f}s  {person.phase()}",
            f"target: {target}   (no {', '.join(person.engine.profile['must_not'])})",
            f"served {v.get('served', 0)}  score {v.get('headline', 0):.2f}  exact {v.get('exact_skewers', 0)}  "
            f"p {v.get('p', 0):.2f}  V {v.get('V')} s",
        ]
        sur = person.engine.profile.get("surprise")
        if sur and w.data.time - sur["t"] < 15.0:
            lines.append(f"SURPRISE: {sur['note']}")
        self.pipe.stdin.write(caption(frame, lines).tobytes())


def run(seed: int, out: Path, video: bool, sim_cap: float, wall_cap: float, k: int | None = None) -> dict:
    from cooke.tasks.fruit_skewer import score as fscore
    from cooke.tasks.fruit_skewer.profile import resolve_profile
    from cooke.tasks.fruit_skewer.surprise import draw_surprise

    profile, source = resolve_profile(seed, k=k)
    plan = draw_surprise(seed)
    name = f"seed{seed:02d}"
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{name}: target ({source}): {profile['skewers']} must not {profile['must_not']}; differs {profile['differs']}"
          f"; surprise plan {plan['kind']}", flush=True)  # fmt: skip
    started = time.time()
    w = PersonWorld(profile, plan, avatar=video)
    w.reset(jitter_seed=seed)
    rec = None
    if video:
        rec = EpisodeRecorder(w, folder / "episode.mp4", f"fruit skewers, person alone (robot off), {name}")
        w.recorder = rec
    person = w.skills
    t0 = float(w.data.time)
    warnings0 = int(w.data.warning.number.sum())
    stop = ""
    while not person.finished:
        w.tick()
        if w.data.time - t0 > sim_cap:
            stop = f"sim cap {sim_cap:.0f} s"
        elif time.time() - started > wall_cap:
            stop = f"wall cap {wall_cap:.0f} s"
        elif int(w.data.warning.number.sum()) > warnings0 or w.data.time < t0:
            stop = "physics went unstable (MuJoCo reset the simulation)"
        if stop:
            break
    for _ in range(int(1.5 / w.dt)):
        w.tick()
    if rec is not None:
        rec.close()
    summary = person.summary()
    prog = person.progress(T=max(sim_cap, fscore.T_CAP))
    result = dict(
        episode=name,
        seed=seed,
        profile_source=source,
        stopped=stop or "the policy finished",
        sim_s=round(float(w.data.time) - t0, 1),
        wall_s=round(time.time() - started, 1),
        warnings=int(w.data.warning.number.sum()) - warnings0,
        surprise_plan=plan,
        **summary,
        progress=dict(A=prog["A"], T=prog["T"], V0=prog["V0"], points=prog["points"]),
        skill_medians_s=fscore.median_times(summary["skills"]),
        log=w.lines,
        jitter=w.jitter,
    )
    (folder / "episode.json").write_text(json.dumps(result, indent=1, default=float))
    with open(folder / "engine.jsonl", "w") as f:
        for row in person.engine_rows:
            f.write(json.dumps(row, default=float) + "\n")
    v = summary["verdict"]
    print(f"{name}: {result['stopped']}; score {v['headline']:.2f} exact {v['exact_success']} served {v['served']}; "
          f"skills {summary['skill_passes']}; A {prog['A']:.3f}; sim {result['sim_s']} s wall {result['wall_s']} s",
          flush=True)  # fmt: skip
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=None, help="hidden differences (default: drawn, 2 or 3)")
    ap.add_argument("--out", default=str(ROOT / "logs/cooke_fruit_skewer_v1/day3/person_alone"))
    ap.add_argument("--sim-cap-s", type=float, default=900.0)
    ap.add_argument("--wall-cap-s", type=float, default=6 * 3600.0)
    ap.add_argument("--no-video", dest="video", action="store_false")
    a = ap.parse_args()
    run(a.seed, Path(a.out), a.video, a.sim_cap_s, a.wall_cap_s, a.k)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
