"""The process environment of a benchmark run: fixed BLAS threads, and a record of the variables that can change it.

Standard library only, so the launchers can call it before numpy is imported.

- :func:`pin_blas_threads`: one BLAS / OpenMP thread. Every H and H-H reference ran this way, and a different thread
  count can change floating point results. The launchers (campaign_run, benchmark_run) call it first.
- :func:`pin_cpu_dispatch`: the same math code on every x86-64 CPU. glibc's libm, numpy and OpenBLAS pick their
  code at run time from the CPU (AVX-512 on one machine, AVX2 on another), and a different pick can round differently.
  The references ran with the x86-64-v3 level (AVX2 + FMA, no AVX-512); the launchers set it for every episode.
- :func:`environment_record`: the run's settings that come from environment variables. The task runners read many
  variables (``CLEANUP_*``, ``PAIR_*``, ``HRC_*``, ``FRUIT_*`` and others). The run record (benchmark.json, Fruit's
  process.json) stores every one that is set, so a result can always be traced back to them. Values whose name looks
  like a credential are never stored.
- :func:`caller_overrides`: the recorded variables a caller set that are not plain machine settings. The launchers
  print them as a warning: an evaluation run should not have any.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sys
from typing import Mapping

BLAS_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
CPU_PIN = {
    "GLIBC_TUNABLES": "glibc.cpu.hwcaps=-AVX512F,-AVX512DQ,-AVX512BW,-AVX512VL,-AVX512CD,-AVX512ER,-AVX512PF,"
                      "-AVX512_4FMAPS,-AVX512_4VNNIW,-AVX512_BF16,-AVX512_FP16,-AVX512_VBMI,-AVX512_VBMI2,"
                      "-AVX512_VNNI,-AVX512_BITALG,-AVX512_IFMA,-AVX512_VPOPCNTDQ",
    "NPY_DISABLE_CPU_FEATURES": "AVX512_SPR AVX512_ICL AVX512_CNL AVX512_CLX AVX512_SKX AVX512CD AVX512F",
    "OPENBLAS_CORETYPE": "Haswell",
}  # fmt: skip

RESULT_PREFIXES = (
    "HRC_", "PAIR_", "CLEANUP_", "FRUIT_", "CANAPE_", "SMORES_", "COOKE_", "GR1_", "SANDWICH_",
    "HUMAN_", "ROBOT_", "BENCHMARK_", "PEOPLE",
)  # fmt: skip
KIT_SWITCHES = frozenset({
    "COOKE_RECORD", "COOKE_CHAT_LOG", "COOKE_WALL_EVENTS",
    "COOKE_REPLAY_ROOT", "COOKE_REPLAY_FROM", "COOKE_REPLAY_HERE", "COOKE_REPLAY_SAVE_REQUESTS", "COOKE_WALL_REPLAY",
})  # fmt: skip
RUN_PLUMBING = frozenset({
    "COOKE_RUNTIME", "COOKE_DISK_FLOOR_GIB", "COOKE_INFERENCE_URL", "COOKE_INFERENCE_TOKEN", "COOKE_EPISODE",
    "COOKE_NATIVE_CACHE", "COOKE_RUNS", "COOKE_ROOT", "COOKE_SOURCE_REVISION", "COOKE_ROBOT_NATIVE_HISTORY",
    "COOKE_TASK", "COOKE_TASK_DIR", "COOKE_ROBOT_API_PROVIDER", "COOKE_KITCHEN_PYTHON",
})  # fmt: skip
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|AUTH", re.I)
MACHINE_SETTINGS = frozenset({
    "PAIR_FONT", "PAIR_FFMPEG", "PAIR_PHYSICS_THREADS", "PAIR_OUTPUT_ROOT", "COOKE_MODEL_CACHE",
    "CLEANUP_SCENE_CACHE", "COOKE_RUNTIME", "COOKE_DISK_FLOOR_GIB", "COOKE_INFERENCE_URL", "COOKE_EPISODE",
    "COOKE_NATIVE_CACHE", "COOKE_TASK", "COOKE_TASK_DIR", "HRC_PY", "HRC_PLANNING_BUDGET_LOG",
    "HRC_CLI_PAUSE_FILE", "HRC_CLI_PLAN_FILE", "COOKE_KITCHEN_PYTHON",
})  # fmt: skip


def pin_blas_threads(env=None) -> dict:
    """Set one BLAS / OpenMP thread in ``env`` (default: this process, before numpy loads; children inherit it).
    Returns {name: old value} of what it changed and says so on stderr."""
    env = os.environ if env is None else env
    changed = {name: env.get(name) for name in BLAS_THREADS if env.get(name) != "1"}
    env.update(dict.fromkeys(BLAS_THREADS, "1"))
    moved = {k: v for k, v in changed.items() if v is not None}
    if moved:
        print(f"run_env: one BLAS thread, as the references ran (was {moved})", file=sys.stderr, flush=True)
    return changed


def pin_cpu_dispatch(env=None, cpu_flags=None) -> dict:
    """Set :data:`CPU_PIN` in ``env`` (default: this process, before numpy loads; children inherit it). A value the
    caller already set is kept, recorded and warned about. Returns {name: value} of the pin in effect. Warns when the
    CPU is not x86-64 with AVX2 and FMA: then the references cannot be reproduced bit for bit."""
    import platform

    env = os.environ if env is None else env
    if cpu_flags is None:
        try:
            text = Path("/proc/cpuinfo").read_text()
            cpu_flags = set(re.search(r"^flags\s*:\s*(.*)$", text, re.M).group(1).split())
        except (OSError, AttributeError):
            cpu_flags = set()
    if platform.machine().lower() not in ("x86_64", "amd64") or not {"avx2", "fma"} <= set(cpu_flags):
        print("WARNING run_env: this CPU is not x86-64 with AVX2 and FMA; results will not match the references bit "
              "for bit", file=sys.stderr, flush=True)  # fmt: skip
    kept = sorted(k for k, v in CPU_PIN.items() if env.get(k) not in (None, v))
    for name, value in CPU_PIN.items():
        env.setdefault(name, value)
    warn_overrides(kept, "run_env (CPU math pin)")
    return {k: env[k] for k in CPU_PIN}


def recorded(name: str) -> bool:
    return name.startswith(RESULT_PREFIXES) and not SECRET.search(name)


def environment_record(env: Mapping[str, str]) -> dict:
    """{name: value} of every result-changing variable set in ``env`` (sorted; no credentials), plus the BLAS threads
    and the CPU math pin."""
    names = sorted(k for k in env if recorded(k) or k in BLAS_THREADS or k in CPU_PIN)
    return {k: env[k] for k in names}


def caller_overrides(caller: Mapping[str, str], effective: Mapping[str, str] | None = None) -> list:
    """The variables a caller set (``caller``) that still reach the runner (``effective``, default the same) with the
    same value and are not machine settings: the overrides a run record should flag."""
    effective = caller if effective is None else effective
    return sorted(
        k for k in caller
        if recorded(k) and k not in MACHINE_SETTINGS and effective.get(k) == caller[k]
    )  # fmt: skip


def warn_overrides(names, where: str) -> None:
    if names:
        print(f"WARNING {where}: environment overrides reach this run and are recorded: {', '.join(names)}",
              file=sys.stderr, flush=True)  # fmt: skip


def runtime_root() -> Path:
    """The machine's runtime folder (fonts, the native contact-filter cache): $COOKE_RUNTIME, else ``runtime/`` next
    to this checkout."""
    return Path(os.environ.get("COOKE_RUNTIME") or Path(__file__).resolve().parents[3] / "runtime")


def ffmpeg_exe() -> str:
    """The ffmpeg binary for episode videos: imageio-ffmpeg's bundled one if installed, else ``ffmpeg`` on PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg") or "ffmpeg"
