"""Idle live_worker processes reusable by synchronous candidate searches."""

import atexit
import json
import subprocess
import sys

_IDLE = {}


def stop(worker):
    from .live_skill import stop_worker

    proc = worker["proc"]
    stop_worker(proc)
    proc.stdin.close()
    worker["log"].close()


def acquire(payload, env, folder, index):
    executable = env.get("GR1_PNP_PYTHON", sys.executable)
    key = (executable, index, tuple(sorted((k, v) for k, v in env.items() if not k.startswith("GR1_"))))
    worker = _IDLE.pop(key, None)
    reused = worker is not None and worker["proc"].poll() is None
    if worker is not None and not reused:
        stop(worker)
        worker = None
    if worker is None:
        log = (folder.parent / f"shard-{index:02d}.log").open("w")
        try:
            proc = subprocess.Popen(
                [executable, "-m", "cooke.human.gr1_inside_grasp.live_worker", "--serve"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        except BaseException:
            log.close()
            raise
        worker = dict(proc=proc, log=log, key=key)
    completion = folder.parent / f"shard-{index:02d}-complete.json"
    worker.update(completion=completion, reused=reused)
    try:
        worker["proc"].stdin.write(
            json.dumps(
                dict(
                    request=payload,
                    completion=str(completion),
                    environment={k: v for k, v in env.items() if k.startswith("GR1_")},
                )
            )
            + "\n"
        )
        worker["proc"].stdin.flush()
    except BaseException:
        stop(worker)
        raise
    return worker


def release(worker, keep):
    if keep and worker["proc"].poll() is None:
        previous = _IDLE.pop(worker["key"], None)
        if previous is not None:
            stop(previous)
        _IDLE[worker["key"]] = worker
    else:
        stop(worker)


def close():
    while _IDLE:
        _, worker = _IDLE.popitem()
        stop(worker)


atexit.register(close)
