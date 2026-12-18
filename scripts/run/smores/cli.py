from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--condition", choices=("solo", "pair", "collab", "pair-qwen"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--native-check", action="store_true", help="No model clients; bounded shared Human execution")
    parser.add_argument("--native-models", action="store_true", help="With --native-check: injected local fake clients")
    parser.add_argument("--native-seconds", type=float, default=30)
    parser.add_argument("--native-wall-s", type=float, default=180)
    parser.add_argument("--layout-only", action="store_true",
                        help="Build the scene, record the initial state/texture receipts and stop before any skill")
    live = parser.add_argument_group("live control (development only; marks the episode as a debugging session)")
    live.add_argument("--live-control", action="store_true",
                      help="File command channel under OUT/control: pause, resume, reload, retry, start, stop")
    live.add_argument("--live-pause-on-failure", action="store_true",
                      help="Pause at the next loop boundary when a Human start is rejected or an atomic fails")
    live.add_argument("--live-control-dir", type=Path, default=None)
    live.add_argument("--live-reload-modules", type=lambda v: tuple(p for p in v.split(",") if p),
                      default=None, help="Comma-separated module patterns to reload (fnmatch)")
    live.add_argument("--live-reload-exclude", type=lambda v: tuple(p for p in v.split(",") if p),
                      default=None, help="Comma-separated module patterns never reloaded")
    args = parser.parse_args()
    if args.live_pause_on_failure:
        args.live_control = True
    if args.live_control:
        from scripts.run.smores.live_control import DEFAULT_EXCLUDE, DEFAULT_RELOAD
        args.live_reload_modules = args.live_reload_modules or DEFAULT_RELOAD
        args.live_reload_exclude = args.live_reload_exclude if args.live_reload_exclude is not None else DEFAULT_EXCLUDE
    if args.native_models and (not args.native_check or args.condition != "collab"):
        parser.error("--native-models requires --native-check --condition collab")
    return parser, args
