"""Optional MuJoCo within-step workers; the caller still advances every step."""
import os

import mujoco


def configure(data, workers=0):
    """Attach native worker threads without changing any model/solver option."""
    if type(workers) is not int or workers < 0:
        raise ValueError("physics worker count must be a nonnegative integer")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated:
        cpus = min(cpus, int(allocated))
    if workers and workers >= cpus:
        raise ValueError("physics workers plus the calling thread must fit the CPU allocation")
    if workers:
        create = getattr(mujoco, "mju_threadpool", None)
        if create is None:
            raise RuntimeError("this MuJoCo build does not support within-step workers")
        create(data, workers)
    return dict(worker_threads=workers, calling_threads=1, available_cpus=cpus)
