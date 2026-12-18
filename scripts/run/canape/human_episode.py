"""Run a Canapé episode with one or two people and record its human bond provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from imageio_ffmpeg import get_ffmpeg_exe

from scripts.run.canape import human_motion, recipe_script
from scripts.run.canape import placement_queries as indexed
from scripts.run.canape.visible_stack.bond_support import HumanBondSupport
from scripts.run.canape.recording import CompressedAvatarRecorder
from cooke.runtime import episode_runtime
from cooke.evaluation import placement


def main(people, run_episode):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sim-cap-s', type=float, default=1800)
    parser.add_argument('--wall-cap-s', type=float, default=40000)
    parser.add_argument('--validate', action='store_true', help='Load the actual scene and check initial assignments only')
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in (args.sim_cap_s, args.wall_cap_s)):
        parser.error('simulation and wall limits must be positive and finite')
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('COOKE_MODEL_CACHE'):
        parser.error('Slurm and explicit model cache required')
    if args.out.exists():
        parser.error('preserve previous attempts: choose a fresh output')
    args.out.mkdir(parents=True)
    for key in ('PAIR_CANAPE_ATOMIC', 'PAIR_CANAPE_ATOMIC_TASKS', 'PAIR_CANAPE_ATOMIC_HOLD_S',
                'PAIR_ATOMIC_INITIAL_VERIFIED_BONDS', 'PAIR_SKILL_PRIORITY',
                'PAIR_ENGINE_SMOKE', 'PAIR_SCENE_ONLY', 'COOKE_ORIGINAL_PNP_OUTPUT', 'COOKE_ORIGINAL_PNP_DIRECT'):
        os.environ.pop(key, None)
    settings = dict(PEOPLE=str(people), BENCHMARK_SEED=str(args.seed), HUMAN_CHOICE_MODE='engine',
        CANAPE_REACHING='canape', PAIR_RACK_CONTACT_AUDIT='0', PAIR_SECOND_ADVANCE_M='0',
        PAIR_SCENARIO=recipe_script.scenario_path(),
        PAIR_SCRIPT=recipe_script.script_path(),
        PAIR_SCENE_XML=str(args.scene), PAIR_OUTPUT_ROOT=str(args.out),
        PAIR_TABLE_EDGE='1.30',
        PAIR_SUCCESS_HOLD_S='30',
        PAIR_CAP=str(args.sim_cap_s), PAIR_WALL_CAP=str(args.wall_cap_s), PAIR_IDLE_CAP_S='60', PAIR_RECORD_VIDEO='0',
        PAIR_FFMPEG=get_ffmpeg_exe())
    os.environ.update(settings)
    if args.validate:
        os.environ.update(PAIR_ENGINE_SMOKE='1', PAIR_ENGINE_SMOKE_RENDER='0')
    sources = [*Path('scripts/run/canape').rglob('*.py'),
               *Path('scripts/run/two_human').glob('*.py'), args.scene,
               Path(settings['PAIR_SCRIPT']), Path(settings['PAIR_SCENARIO']),
               recipe_script.task_dir() / 'task.yaml',
               recipe_script.task_dir() / 'atomics.yaml']
    (args.out / 'launch.json').write_text(json.dumps(dict(
        job=os.environ['SLURM_JOB_ID'], seed=args.seed, people=people, settings=settings,
        initial_layers_seeded=False, candidate_set_restricted=False,
        method=os.environ.get('CANAPE_HUMAN_PROFILE', 'legacy verified human-bond assistance'),
        robot_policy_eligible=False, requested_final_hold_s=30,
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}), indent=2) + '\n')
    support = HumanBondSupport()
    try:
        with (patch.object(placement, 'supported_bodies', support.supported_bodies),
              patch.object(placement, 'contacting_food', indexed.contacting_food),
              patch.object(episode_runtime, 'Recorder', CompressedAvatarRecorder)):
            human_motion.install()
            run_episode(support.make_anchor)
    finally:
        proofs = []
        for anchor in support.anchors:
            for upper, proof in anchor.human_collision_centres.items():
                bond = anchor.bonds.get(upper)
                proofs.append(dict(upper=upper, base=proof['base'],
                    lower=bond.lower if bond is not None else None,
                    verified=bool(proof['verified']),
                    same_active_bond=bond is not None and proof['bond'] is bond,
                    time_s=float(anchor.data.time)))
        (args.out / 'final_human_bond_provenance.json').write_text(json.dumps(
            dict(scope='human assistance only; not strict native support', bonds=proofs), indent=2)+'\n')
        (args.out / 'optimization_scope.json').write_text(json.dumps(dict(
            contact_backend='shared native ContactPolicy', legacy_contact_overrides_installed=False,
            support_query_metrics=dict(support.query_metrics)),
            indent=2) + '\n')
