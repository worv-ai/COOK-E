"""Load a compiled contact callback with live model masks and pair permissions."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import weakref

import mujoco
import numpy as np


def library():
    source = Path(__file__).with_name("contact_filter.c")
    include = Path(mujoco.__file__).parent / "include"
    digest = hashlib.sha256(source.read_bytes() + mujoco.__version__.encode()).hexdigest()[:16]
    from .run_env import runtime_root

    cache = runtime_root() / "native"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"contacts-{digest}.so"
    with (cache / f"contacts-{digest}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            fd, temporary = tempfile.mkstemp(dir=cache, suffix=".so")
            os.close(fd)
            try:
                subprocess.run(
                    [
                        os.environ.get("CC", "cc"),
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-std=c11",
                        "-D_POSIX_C_SOURCE=200809L",
                        "-pthread",
                        "-I",
                        str(include),
                        str(source),
                        "-o",
                        temporary,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                os.replace(temporary, target)
            finally:
                Path(temporary).unlink(missing_ok=True)
    return ctypes.CDLL(str(target))


class NativeContacts:
    """One installed policy, possibly used by several weakly owned model copies."""

    def __init__(self, arms, actors):
        self.dll = library()
        self.dll.contact_configure.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        self.dll.contact_configure.restype = None
        self.callback = self.dll.contact_filter
        self.callback.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.callback.restype = ctypes.c_int
        self.blocked = np.asarray(
            (arms[:, None] & ~actors[None, :]) | (arms[None, :] & ~actors[:, None]), dtype=np.uint8
        )
        self.models = {}
        self.addresses = np.empty(0, dtype=np.uintp)
        self.active = True

    def configure(self):
        if not self.active:
            return
        previous = self.addresses
        self.addresses = np.array(list(self.models), dtype=np.uintp)
        self.dll.contact_configure(
            self.addresses.ctypes.data, len(self.addresses), self.blocked.ctypes.data, len(self.blocked)
        )
        del previous

    def add(self, model):
        if model.ngeom != len(self.blocked):
            raise ValueError("Contact-policy model copy has a different geometry layout")
        address = model._address

        def remove(_reference):
            self.models.pop(address, None)
            self.configure()

        self.models[address] = weakref.ref(model, remove)
        self.configure()

    def update(self, pairs, policy):
        for first, second in pairs:
            blocked = (first, second) in policy._excluded or (
                policy._environment_pair(first, second) and (first, second) not in policy._permitted
            )
            self.blocked[first, second] = self.blocked[second, first] = blocked

    def close(self):
        self.active = False
        self.models.clear()
