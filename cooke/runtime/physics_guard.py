"""Stop an episode at the first physics failure, at its last valid state, with the real cause on record.

When a body diverges (e.g. a Sandwich pickle that left the finite floor, in two runs), MuJoCo warns
"Nan, Inf or huge value in QACC at DOF n", resets the whole state (``mj_resetData``: the clock goes back to 0) and the
episode used to run on in the reset scene until a later check failed with an unrelated message (the recorder's
"Overlapping applied-control intervals", stop ``infra_error_harness``) or the reset scene was even scored.

Every episode runner steps its physics through one :class:`PhysicsGuard` (``guard.step()`` in place of
``mujoco.mj_step(model, data)``). After each step the guard checks

- MuJoCo's bad-state warning counters ``data.warning[mjWARN_BADQPOS / BADQVEL / BADQACC / BADCTRL].number`` (any
  increase: the first warning of this kind in the step), and
- the simulation clock (``data.time`` below the time before the step: a reset, whatever caused it).

On the first failure it puts back the state copied before the failing step (``mj_getState`` /
``mj_setState`` of ``mjSTATE_INTEGRATION`` and ``mj_forward``), prints one ``PHYSICS_FAILURE {json}`` line, and raises
:class:`PhysicsFailure`. Its ``record`` names the sim time, the warning kind, the DOF (qpos index for BADQPOS, actuator
for BADCTRL) and the joint and body it belongs to. The runner ends the episode with stop ``infra_error_physics``
(:data:`STOP`) and writes the record as ``physics_failure`` in episode.json; the scorers treat the run as invalid
(``evaluation.validity``). The guard only reads the state while the physics is valid, so a run that never fails is
bit-identical to stepping ``mujoco.mj_step`` directly.

``PhysicsFailure`` derives from ``BaseException`` (like ``KeyboardInterrupt``) so that no ``except Exception`` in a
skill, robot or observer swallows it, and the guard stays failed: any later ``step`` raises the same failure again.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from cooke.evaluation.validity import PHYSICS_STOP as STOP

BAD_STATE = ("BADQACC", "BADQVEL", "BADQPOS", "BADCTRL")
TEXT = {
    "BADQACC": "Nan, Inf or huge value in QACC",
    "BADQVEL": "Nan, Inf or huge value in QVEL",
    "BADQPOS": "Nan, Inf or huge value in QPOS",
    "BADCTRL": "Nan, Inf or huge value in CTRL",
    "TIME_REWIND": "the simulation clock moved backwards (the state was reset)",
}
_INDEX = np.array([int(getattr(mujoco.mjtWarning, "mjWARN_" + k)) for k in BAD_STATE], dtype=np.int64)
_ALL = [(k.removeprefix("mjWARN_"), int(v)) for k, v in mujoco.mjtWarning.__members__.items() if k != "mjNWARNING"]


class PhysicsFailure(BaseException):
    """The physics of the episode failed; ``record`` holds the first warning (see the module docstring)."""

    stop = STOP

    def __init__(self, record: dict):
        self.record = record
        super().__init__(record["message"])


def _name(model, kind, index):
    """(joint, body) or (actuator, None) of the index a warning reports."""
    try:
        if kind in ("BADQACC", "BADQVEL") and 0 <= index < model.nv:
            joint, body = int(model.dof_jntid[index]), int(model.dof_bodyid[index])
            return model.joint(joint).name or f"joint {joint}", model.body(body).name or f"body {body}"
        if kind == "BADQPOS" and 0 <= index < model.nq:
            joint = int(np.searchsorted(model.jnt_qposadr, index, side="right")) - 1
            body = int(model.jnt_bodyid[joint])
            return model.joint(joint).name or f"joint {joint}", model.body(body).name or f"body {body}"
        if kind == "BADCTRL" and 0 <= index < model.nu:
            return model.actuator(index).name or f"actuator {index}", None
    except Exception:  # noqa: BLE001  (a name lookup must never hide the failure itself)
        pass
    return None, None


class PhysicsGuard:
    """Step ``data`` of ``model`` and stop at the first physics failure (module docstring).

    ``time_origin_s``: the sim time of the episode start (only for the record's ``episode_time_s``); ``label``: which
    simulation this is (e.g. "settle", "episode"), recorded. ``out``: a folder; the failure record is also written
    there as ``physics_failure.json``."""

    def __init__(self, model, data, *, time_origin_s: float | None = None, label: str = "episode", out=None):
        self.model, self.data, self.label, self.out = model, data, label, out
        self.time_origin_s = time_origin_s
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.saved = np.empty(mujoco.mj_stateSize(model, self.spec))
        self.failure = None
        self.steps = 0
        self.rebase()

    def rebase(self):
        """Take the current counters and clock as valid (after the runner itself resets or rewinds the data)."""
        self.counts = self.data.warning.number[_INDEX].copy()
        self.time = float(self.data.time)

    def step(self, nstep: int = 1):
        """``mujoco.mj_step(model, data)`` ``nstep`` times, checking after each step."""
        if self.failure is not None:
            raise PhysicsFailure(self.failure)
        m, d, saved, spec, index = self.model, self.data, self.saved, self.spec, _INDEX
        for _ in range(nstep):
            before = d.time
            if before < self.time:
                self._fail(self.time, restore=False)
            mujoco.mj_getState(m, d, saved, spec)
            mujoco.mj_step(m, d)
            self.steps += 1
            if d.time < before or (d.warning.number[index] > self.counts).any():
                self._fail(before)
            self.time = d.time

    def check(self):
        """Check after a step taken elsewhere (no restore: the guard holds no copy of the state before it)."""
        if self.failure is not None:
            raise PhysicsFailure(self.failure)
        d = self.data
        if d.time < self.time or (d.warning.number[_INDEX] > self.counts).any():
            self._fail(self.time, restore=False)
        self.time = float(d.time)

    def _fail(self, before, restore=True):
        m, d = self.model, self.data
        reset_to = float(d.time)
        numbers = d.warning.number[_INDEX]
        grew = [i for i in range(len(BAD_STATE)) if numbers[i] > self.counts[i]]
        if grew:
            order = [BAD_STATE.index(k) for k in ("BADQPOS", "BADQVEL", "BADCTRL", "BADQACC")]
            i = next(i for i in order if i in grew)
            kind, index = BAD_STATE[i], int(d.warning[int(_INDEX[i])].lastinfo)
        else:
            kind, index = "TIME_REWIND", None
        name, body = _name(m, kind, index) if index is not None else (None, None)
        where = {"BADQPOS": "qpos index", "BADCTRL": "actuator"}.get(kind, "DOF")
        record = dict(
            stop=STOP,
            invalid=True,
            kind=kind,
            warning=TEXT[kind],
            sim_time_s=round(float(before), 6),
            episode_time_s=(round(float(before) - self.time_origin_s, 6) if self.time_origin_s is not None else None),
            index_kind=where if index is not None else None,
            index=index,
            dof=index if kind in ("BADQACC", "BADQVEL") else None,
            joint=name if kind != "BADCTRL" else None,
            actuator=name if kind == "BADCTRL" else None,
            body=body,
            reset_to_s=round(reset_to, 6),
            warnings={k: int(d.warning[v].number) for k, v in _ALL if int(d.warning[v].number)},
            simulation=self.label,
            steps=self.steps,
        )
        if restore:
            mujoco.mj_setState(m, d, self.saved, self.spec)
            mujoco.mj_forward(m, d)
        record.update(restored=bool(restore), stopped_at_s=round(float(d.time), 6))
        at = f" at {where} {index}" if index is not None else ""
        owner = f" ({'actuator' if kind == 'BADCTRL' else 'joint'} {name}" + (f", body {body})" if body else ")")
        record["message"] = (
            f"physics failure at sim {before:.4f} s"
            + (f" (episode {record['episode_time_s']:.3f} s)" if record["episode_time_s"] is not None else "")
            + f": MuJoCo {kind}: {TEXT[kind]}{at}{owner if name else ''}"
            + (f"; MuJoCo reset the state to t = {reset_to:.4f} s" if reset_to < before else "")
            + ("; MuJoCo zeroed the controls for that step" if kind == "BADCTRL" else "")
            + (f"; stopped at the last valid state, sim {record['stopped_at_s']:.4f} s" if restore else "")
        )
        self.failure = record
        print("PHYSICS_FAILURE " + json.dumps(record), flush=True)
        if self.out is not None:
            try:
                from pathlib import Path

                (Path(self.out) / "physics_failure.json").write_text(json.dumps(record, indent=1) + "\n")
            except OSError:
                pass
        raise PhysicsFailure(record)
