"""Machine fingerprint of a reference run (verify_refs env.json): CPU, kernel, glibc, interpreter and library builds,
and the environment settings that define a reference. Standard library, plus numpy / mujoco / scipy when present."""
import json, os, platform, re, subprocess, sys
cpu = open("/proc/cpuinfo").read()
model = re.search(r"^model name\s*:\s*(.*)$", cpu, re.M)
flags = set((re.search(r"^flags\s*:\s*(.*)$", cpu, re.M) or [None, ""])[1].split())
out = dict(host=platform.node(), cpu_model=model.group(1) if model else "?", nproc=os.cpu_count(),
           affinity=len(os.sched_getaffinity(0)), kernel=platform.release(), glibc=" ".join(platform.libc_ver()),
           python=sys.version.split()[0], python_exe=sys.executable,
           simd={f: f in flags for f in ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512_vnni", "amx_tile")})
try:
    import numpy
    out["numpy"] = numpy.__version__
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as feats
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as feats
    out["numpy_cpu_features_on"] = sorted(k for k, v in feats.items() if v)
    try:
        cfg = numpy.show_config(mode="dicts")
        out["numpy_blas"] = (cfg.get("Build Dependencies") or {}).get("blas")
        out["numpy_simd"] = cfg.get("SIMD Extensions")
    except TypeError:
        pass
except Exception as e:
    out["numpy"] = f"error {e}"
for mod in ("mujoco", "scipy"):
    try:
        out[mod] = __import__(mod).__version__
    except Exception as e:
        out[mod] = f"error {e}"
out["env"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "PAIR_PHYSICS_THREADS", "PYTHONHASHSEED", "MUJOCO_GL", "OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES",
              "GLIBC_TUNABLES", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "TZ")}
try:
    diag = subprocess.run(["/lib64/ld-linux-x86-64.so.2", "--list-diagnostics"], capture_output=True, text=True).stdout
    out["glibc_active"] = [l for l in diag.splitlines() if ".active[" in l or "isa_1" in l or "preferred" in l]
except Exception as e:
    out["glibc_active"] = f"error {e}"
try:
    import contextlib, io as _io
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        numpy.show_runtime()
    out["numpy_runtime"] = buf.getvalue()[-3000:]
except Exception as e:
    out["numpy_runtime"] = f"error {e}"
print(json.dumps(out, indent=1))
