"""Development-only live pause / Human module reload / retry for s'mores episodes.

A file channel under ``<out>/control/`` lets a login-node shell steer a process
running on a compute node without executing code there:

    echo pause            >> OUT/control/commands.jsonl   # any loop boundary
    echo 'pause idle'     >> OUT/control/commands.jsonl   # first boundary with an idle Human executor
    echo 'pause at=12.5'  >> OUT/control/commands.jsonl   # first boundary at sim time >= 12.5 s
    echo reload           >> OUT/control/commands.jsonl   # re-import configured Human modules (idle only)
    echo retry            >> OUT/control/commands.jsonl   # re-start the last failed Human command (idle only)
    echo 'start TakeLoadedSkewer' >> OUT/control/commands.jsonl  # inject a Human command, bypassing the LLM
    echo resume           >> OUT/control/commands.jsonl
    echo stop             >> OUT/control/commands.jsonl
    cat OUT/control/status.json

Lines may also be JSON objects such as ``{"cmd": "pause", "at": 12.5}``.
Commands are executed in order. ``reload``/``retry``/``start`` received while
running first request a pause and then execute at that pause. ``wait <s>``
holds the paused process for that many wall seconds (scripted sequences).

Nothing here rewinds: a retry starts from the current state. Reload and retry
are only accepted while no atomic, motion queue, recovery lease or prepared
recovery is alive, because their state is spread over many Human objects.
Paused wall time is excluded from the episode wall limit and model deadlines.
Episodes produced with this channel are debugging sessions, not evaluations.
"""

from copy import deepcopy
from fnmatch import fnmatch
import hashlib
import importlib
from enum import Enum
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import CellType, FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType

DEFAULT_RELOAD = ("cooke.tasks.smores.*", "scripts.run.smores.native")
DEFAULT_EXCLUDE = ("cooke.tasks.smores.common",)
def _sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def select_modules(patterns, excludes=()):
    names = []
    for name, module in list(sys.modules.items()):
        if not isinstance(module, ModuleType) or not getattr(module, "__file__", None):
            continue
        if any(fnmatch(name, p) for p in patterns) and not any(fnmatch(name, e) for e in excludes):
            names.append(name)
    return sorted(names)


def dependency_order(names):
    """Dependencies first, judged from module-level names (top-level imports)."""
    deps = {name: set() for name in names}
    for name in names:
        for value in vars(sys.modules[name]).values():
            source = value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", None)
            if isinstance(source, str) and source in deps and source != name:
                deps[name].add(source)
    order, remaining = [], {name: set(d) for name, d in deps.items()}
    while remaining:
        ready = sorted(name for name, d in remaining.items() if not d)
        if not ready:
            ready = sorted(remaining)[:1]
        for name in ready:
            order.append(name)
            remaining.pop(name)
            for d in remaining.values():
                d.discard(name)
    return order


_MISSING = object()
_SKIP = frozenset(("__dict__", "__weakref__", "__module__", "__qualname__", "__doc__"))


def _preserved(cls):
    return issubclass(cls, (BaseException, Enum))


def _rebind_closure(fn, old_cls):
    """A copy of ``fn`` whose zero-argument-super ``__class__`` cell names ``old_cls``."""
    if not fn.__closure__ or "__class__" not in fn.__code__.co_freevars:
        return fn
    cells = tuple(CellType(old_cls) if name == "__class__" else cell
                  for name, cell in zip(fn.__code__.co_freevars, fn.__closure__))
    copy = FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, cells)
    copy.__kwdefaults__, copy.__qualname__, copy.__doc__ = fn.__kwdefaults__, fn.__qualname__, fn.__doc__
    copy.__module__ = fn.__module__
    copy.__dict__.update(fn.__dict__)
    return copy


def _patch_function(old, new):
    """Give ``old`` the new code in place, so bound methods, dispatch tables and callbacks
    that captured it run the new code. Closure cells (including ``__class__``) stay old."""
    if old.__code__.co_freevars != new.__code__.co_freevars:
        return False
    old.__code__ = new.__code__
    old.__defaults__, old.__kwdefaults__, old.__doc__ = new.__defaults__, new.__kwdefaults__, new.__doc__
    old.__dict__.update(new.__dict__)
    return True


def _patch_member(old, new):
    if isinstance(old, FunctionType) and isinstance(new, FunctionType):
        return _patch_function(old, new)
    if type(old) is type(new) and isinstance(old, (staticmethod, classmethod)):
        return _patch_function(old.__func__, new.__func__)
    if isinstance(old, property) and isinstance(new, property):
        pairs = [(getattr(old, n), getattr(new, n)) for n in ("fget", "fset", "fdel")]
        if all((a is None) == (b is None) for a, b in pairs):
            return all(a is None or _patch_function(a, b) for a, b in pairs)
    return False


def _adopt(value, old_cls):
    if isinstance(value, FunctionType):
        return _rebind_closure(value, old_cls)
    if isinstance(value, (staticmethod, classmethod)):
        return type(value)(_rebind_closure(value.__func__, old_cls))
    if isinstance(value, property):
        return property(*(None if f is None else _rebind_closure(f, old_cls)
                          for f in (value.fget, value.fset, value.fdel)), value.__doc__)
    return value


def _patch_class(old, new, stats):
    if [b.__qualname__ for b in old.__bases__] != [b.__qualname__ for b in new.__bases__]:
        stats["bases_changed"].append(f"{old.__module__}.{old.__qualname__}")
    for name, value in list(vars(new).items()):
        if name in _SKIP or isinstance(value, (MemberDescriptorType, GetSetDescriptorType)):
            continue
        current = vars(old).get(name, _MISSING)
        if current is not _MISSING and _patch_member(current, value):
            stats["methods_patched"] += 1
            continue
        try:
            setattr(old, name, _adopt(value, old))
            stats["members_set"] += 1
        except (AttributeError, TypeError) as error:
            stats["failures"].append(dict(cls=f"{old.__module__}.{old.__qualname__}", member=name, error=str(error)))
    for name, value in list(vars(old).items()):
        if (name not in _SKIP and name not in vars(new)
                and isinstance(value, (FunctionType, staticmethod, classmethod, property))):
            delattr(old, name)
            stats["members_removed"] += 1


def reload_modules(names, *, previous_sha=None):
    """Re-execute modules in dependency order and update their old classes/functions in place.

    Live objects keep their class identity (``isinstance``, ``except``, stored class
    references and dispatch tables of bound methods stay valid); the methods and
    module functions they reach run the newly loaded code. Exception and Enum classes
    are kept unchanged. A function whose free variables changed cannot be patched in
    place: the module gets the new function, earlier captured references keep the old
    code, and the report lists it.
    """
    started = time.monotonic()
    previous_sha = previous_sha or {}
    order = dependency_order(names)
    files = {name: sys.modules[name].__file__ for name in order}
    for name in order:
        compile(Path(files[name]).read_text(), files[name], "exec")
    common = sys.modules.get("cooke.tasks.smores.common")
    original_register = getattr(common, "register_task", None)

    def register_replace(spec, *, replace=False):
        return original_register(spec, replace=True)

    stats = dict(classes_patched=0, methods_patched=0, members_set=0, members_removed=0, functions_patched=0,
                 functions_replaced=[], preserved_classes=[], bases_changed=[], failures=[])
    if original_register is not None:
        common.register_task = register_replace
    try:
        for name in order:
            module = sys.modules[name]
            old_items = {attr: value for attr, value in vars(module).items()
                         if isinstance(value, (type, FunctionType)) and getattr(value, "__module__", None) == name}
            module = importlib.reload(module)
            for attr, old in old_items.items():
                new = getattr(module, attr, None)
                if new is old or new is None:
                    continue
                if isinstance(old, type) and isinstance(new, type):
                    if _preserved(old):
                        stats["preserved_classes"].append(f"{name}.{attr}")
                    else:
                        _patch_class(old, new, stats)
                        stats["classes_patched"] += 1
                    setattr(module, attr, old)
                elif isinstance(old, FunctionType) and isinstance(new, FunctionType):
                    if _patch_function(old, new):
                        stats["functions_patched"] += 1
                        setattr(module, attr, old)
                    else:
                        stats["functions_replaced"].append(f"{name}.{attr}")
            if getattr(module, "register_task", None) is register_replace:
                module.register_task = original_register
    finally:
        if original_register is not None:
            common.register_task = original_register
    modules = []
    for name in order:
        after = _sha(files[name])
        before = previous_sha.get(name)
        modules.append(dict(module=name, file=files[name], sha256_before=before, sha256_after=after,
                            changed=before is not None and before != after))
    return dict(modules=modules, order=order, wall_s=round(time.monotonic() - started, 3), **stats)


class LiveControl:
    """File-commanded pause/reload/retry at main-loop boundaries."""

    def __init__(self, episode, directory, *, pause_on_failure=False, reload_patterns=DEFAULT_RELOAD,
                 reload_excludes=DEFAULT_EXCLUDE, poll_s=.25):
        self.episode = episode
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.commands_path = self.dir / "commands.jsonl"
        self.commands_path.touch()
        self.status_path = self.dir / "status.json"
        self.pause_on_failure = bool(pause_on_failure)
        self.reload_patterns, self.reload_excludes = tuple(reload_patterns), tuple(reload_excludes)
        self.poll_s = float(poll_s)
        self.offset, self.line_no, self.queue = 0, 0, []
        self.next_poll = self.next_status = 0.
        self.paused, self.pause_request = False, None
        self.pause_reason = None
        self.paused_wall_s, self.pauses = 0., []
        self.last_failure, self.deferred_stop = None, None
        self.active_command, self.active_source = None, None
        self.retry_pending = None
        self.reloads, self.retries, self.history = [], [], []
        self.file_sha = {name: _sha(sys.modules[name].__file__)
                         for name in select_modules(self.reload_patterns, self.reload_excludes)}
        self.write_status("running")

    def sim_time(self):
        return float(self.episode.c.data.time)

    def write_status(self, state):
        ep = self.episode
        current = ep.c.executor.current
        row = dict(state=state, pid=os.getpid(), host=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                   sim_time_s=self.sim_time(), wall_s=round(time.time(), 3), paused_wall_s=round(self.paused_wall_s, 3),
                   pause_reason=self.pause_reason, pause_request=self.pause_request,
                   waiting_failure=self.last_failure is not None and self.paused,
                   last_failure=self.last_failure, deferred_stop=self.deferred_stop,
                   idle=self.idle_reason() is None, idle_reason=self.idle_reason(),
                   running_atomic=current["task"] if current else None,
                   queued_commands=[row["text"] for row in self.queue],
                   reloads=len(self.reloads), retries=len(self.retries), stop=ep.stop,
                   recent_commands=self.history[-12:], commands_file=str(self.commands_path))
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, indent=1, default=str))
        temporary.replace(self.status_path)

    def log(self, kind, /, **payload):
        payload = dict(payload, sim_time_s=self.sim_time(), wall_time=round(time.time(), 3))
        self.episode.recorder.event("live_control_" + kind, self.sim_time(), actor_id="0", live_control=payload)
        return payload

    def idle_reason(self):
        ex = self.episode.c.executor
        human = ex.human
        if ex.current is not None:
            return f"atomic {ex.current['task']} is running"
        if getattr(human, "queue", None) or getattr(human, "frames", None):
            return "Human motion queue is not empty"
        for name in ("recovery_pair_lease",):
            lease = getattr(human, name, None)
            if lease is not None and getattr(lease, "active", True):
                return "Human recovery contact lease is active"
        scope = (getattr(human, "original_action_pair_scope", None) or {}).get("lease")
        if scope is not None and getattr(scope, "active", False):
            return "original action pair lease is active"
        if getattr(human, "prepared_recovery_motion", None) is not None:
            return "a prepared recovery motion is held"
        service = getattr(human, "recovery_motion_service", None)
        if service is not None and getattr(service, "state", "execute") == "execute":
            return "a recovery motion service is active"
        if getattr(ex, "pending_pnp_fallback", None):
            return "a pending PnP fallback is held"
        return None

    def robot_reason(self):
        run = getattr(getattr(self.episode, "robot", None), "run", None)
        if getattr(run, "pending", None) is not None:
            return "Robot response not yet applied"
        return None

    def due(self):
        return self.pause_request is not None or bool(self.queue) or time.monotonic() >= self.next_poll

    def read_commands(self):
        try:
            with self.commands_path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except OSError:
            return
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.offset += end + 1
        for raw in data[:end].decode("utf-8", "replace").splitlines():
            self.line_no += 1
            text = raw.strip()
            if not text or text.startswith("#"):
                continue
            try:
                command = json.loads(text) if text.startswith("{") else self.parse_words(text)
                command["cmd"] = str(command["cmd"]).lower()
            except (ValueError, KeyError) as error:
                self.record(dict(text=text, line=self.line_no), False, f"unparsed: {error}")
                continue
            command.update(text=text, line=self.line_no)
            self.queue.append(command)

    @staticmethod
    def parse_words(text):
        words = text.split()
        command = dict(cmd=words[0])
        positional = []
        for word in words[1:]:
            if "=" in word:
                key, value = word.split("=", 1)
                command[key] = value
            else:
                positional.append(word)
        if command["cmd"] == "start":
            command["task"] = positional[0]
            command["binding"] = positional[1] if len(positional) > 1 else None
        elif command["cmd"] == "pause" and "idle" in positional:
            command["idle"] = True
        elif command["cmd"] == "wait" and positional:
            command["seconds"] = positional[0]
        elif command["cmd"] == "reload" and positional:
            command["modules"] = positional[0]
        return command

    def record(self, command, ok, detail, **extra):
        row = dict(line=command.get("line"), cmd=command.get("text"), ok=bool(ok), detail=detail,
                   sim_time_s=self.sim_time(), **extra)
        self.history.append(row)
        self.log("command", **row)
        print(json.dumps(dict(live_control=row), default=str), flush=True)
        return row

    def request_pause(self, reason, *, at=None, idle=False):
        if self.paused:
            return
        self.pause_request = dict(reason=reason, at=at, idle=idle, requested_sim_s=self.sim_time())

    def pause_ready(self):
        request = self.pause_request
        if request is None:
            return False
        if request.get("at") is not None and self.sim_time() < float(request["at"]) - 1e-9:
            return False
        if request.get("idle") and self.idle_reason() is not None:
            return False
        return self.robot_reason() is None

    def boundary(self):
        """Called at the top of the main loop. Returns False to end the episode."""
        if time.monotonic() >= self.next_poll:
            self.read_commands()
            self.next_poll = time.monotonic() + self.poll_s
            if time.monotonic() >= self.next_status:
                self.next_status = time.monotonic() + 1.
                self.write_status("running")
        while self.queue and not self.paused:
            head = self.queue[0]
            if head["cmd"] == "stop":
                self.queue.pop(0)
                self.record(head, True, "stopping")
                self.episode.stop = "live_stop"
                return False
            if self.pause_request is not None:
                break
            if head["cmd"] == "pause":
                self.queue.pop(0)
                at = head.get("at")
                self.request_pause("operator", at=float(at) if at is not None else None, idle=bool(head.get("idle")))
                self.record(head, True, "pause requested")
                break
            if head["cmd"] in ("reload", "retry", "start", "wait", "status"):
                if self.pause_request is None:
                    self.request_pause("implicit for " + head["cmd"])
                break
            self.queue.pop(0)
            self.record(head, False, "not applicable while running")
        if self.pause_request is not None and self.pause_ready():
            return self.pause_loop()
        return True

    def pause_loop(self):
        request, self.pause_request = self.pause_request, None
        self.paused, self.pause_reason = True, request["reason"]
        entered_wall, entered_sim = time.monotonic(), self.sim_time()
        self.log("paused", reason=request["reason"], request=request, last_failure=self.last_failure)
        print(json.dumps(dict(live_control="paused", sim_s=entered_sim, reason=request["reason"])), flush=True)
        keep_running = True
        try:
            while True:
                self.read_commands()
                self.write_status("paused")
                stopper = getattr(self.episode, "operator_stop", None)
                if stopper is not None and stopper():
                    break
                if not self.queue:
                    time.sleep(self.poll_s)
                    continue
                command = self.queue.pop(0)
                result = self.execute(command)
                if result == "resume":
                    break
                if result == "stop":
                    keep_running = False
                    break
        finally:
            spent = time.monotonic() - entered_wall
            self.paused = False
            self.paused_wall_s += spent
            self.episode.exclude_paused_wall(spent)
            self.pauses.append(dict(sim_s=entered_sim, wall_s=round(spent, 3), reason=request["reason"]))
            self.pause_reason = None
            self.log("resumed", paused_wall_s=round(spent, 3))
            self.next_poll = 0.
            self.write_status("running" if keep_running else "stopping")
        if keep_running and self.deferred_stop is not None:
            self.episode.stop, self.deferred_stop = self.deferred_stop, None
            return False
        return keep_running

    def execute(self, command):
        name = command["cmd"]
        if name == "resume":
            self.record(command, True, "resumed" + (f"; applying deferred stop {self.deferred_stop}"
                                                     if self.deferred_stop else ""))
            return "resume"
        if name == "stop":
            self.episode.stop = "live_stop"
            self.deferred_stop = None
            self.record(command, True, "stopping")
            return "stop"
        if name == "pause":
            self.record(command, True, "already paused")
        elif name == "status":
            self.record(command, True, "status written")
        elif name == "wait":
            seconds = float(command.get("seconds", 0))
            time.sleep(max(0., seconds))
            self.record(command, True, f"waited {seconds:g} wall s")
        elif name == "reload":
            self.do_reload(command)
        elif name in ("retry", "start"):
            self.do_start(command)
        else:
            self.record(command, False, "unknown command")
        return None

    def do_reload(self, command):
        why = self.idle_reason()
        if why is not None:
            return self.record(command, False, "reload refused: " + why)
        patterns = self.reload_patterns
        if command.get("modules"):
            patterns = tuple(p for p in str(command["modules"]).split(",") if p)
        names = select_modules(patterns, self.reload_excludes)
        try:
            report = reload_modules(names, previous_sha=self.file_sha)
        except Exception as error:
            return self.record(command, False, f"reload failed: {type(error).__name__}: {error}")
        for row in report["modules"]:
            self.file_sha[row["module"]] = row["sha256_after"]
        report["sim_time_s"] = self.sim_time()
        self.reloads.append(report)
        self.log("reload", **report)
        changed = [row["module"] for row in report["modules"] if row["changed"]]
        return self.record(command, not report["failures"],
                           f"reloaded {len(report['modules'])} modules; changed={changed}; "
                           f"classes_patched={report['classes_patched']}; methods_patched={report['methods_patched']}; "
                           f"functions_patched={report['functions_patched']}; "
                           f"functions_replaced={report['functions_replaced']}; "
                           f"bases_changed={report['bases_changed']}; failures={report['failures']}")

    def do_start(self, command):
        why = self.idle_reason()
        if why is not None:
            return self.record(command, False, command["cmd"] + " refused: " + why)
        if command["cmd"] == "retry":
            if self.last_failure is None:
                return self.record(command, False, "retry refused: no recorded Human failure")
            human_command = deepcopy(self.last_failure["command"])
            source = "live_retry"
        else:
            human_command = dict(type="start_task", task_id=command["task"], binding=command.get("binding"))
            source = "live_inject"
        attempt = len(self.retries) + 1
        human_command["live_control"] = dict(source=source, attempt=attempt)
        reason = self.episode.live_start(human_command, source)
        row = dict(attempt=attempt, source=source, command=human_command, reason=reason,
                   sim_time_s=self.sim_time(), failure=deepcopy(self.last_failure) if source == "live_retry" else None)
        self.retries.append(row)
        if reason is None:
            self.retry_pending = dict(attempt=attempt, source=source)
            if source == "live_retry":
                self.last_failure = None
                self.deferred_stop = None
        return self.record(command, reason is None, "started" if reason is None else "start rejected: " + str(reason),
                           attempt=attempt, source=source)

    def note_started(self, command, source):
        self.active_command, self.active_source = deepcopy(command), source

    def note_start_rejection(self, command, reason, source):
        self.note_failure(dict(kind="start_rejected", command=self.clean(command), reason=str(reason), source=source))

    def note_atomic_result(self, result):
        """Tag a result started from this channel; return True if it is a failure that pauses."""
        if self.retry_pending is not None:
            result["live_control"] = dict(self.retry_pending)
            self.retry_pending = None
        ok = bool(result.get("ok") and result.get("motion_ok") and result.get("task_satisfied") is True)
        if ok or self.episode.c.executor.current is not None:
            return False
        command = self.clean(self.active_command) or dict(type="start_task", task_id=result.get("task"),
                                                           binding=result.get("item"))
        return self.note_failure(dict(kind="atomic_failed", command=command, reason=str(result.get("result")),
                                      source=self.active_source, result_index=len(self.episode.atomic_results)))

    @staticmethod
    def clean(command):
        if command is None:
            return None
        return {key: deepcopy(command[key]) for key in ("type", "task_id", "binding", "target_mark")
                if command.get(key) is not None}

    def note_failure(self, failure):
        failure["sim_time_s"] = self.sim_time()
        self.last_failure = failure
        self.log("failure", **failure)
        if self.pause_on_failure:
            self.request_pause("human failure: " + failure["kind"])
            return True
        return False

    def metadata(self):
        return dict(debug_session=True, evaluation_result=False,
                    note="live pause/reload/retry debugging session; not an evaluation result",
                    control_dir=str(self.dir), pause_on_failure=self.pause_on_failure,
                    reload_patterns=list(self.reload_patterns), reload_excludes=list(self.reload_excludes),
                    paused_wall_s=round(self.paused_wall_s, 3), pauses=self.pauses, reloads=self.reloads,
                    retries=self.retries, commands=self.history, last_failure=self.last_failure)
