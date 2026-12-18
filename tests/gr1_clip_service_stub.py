"""Stub clip service for tests/test_gr1_clip_service.py (stdlib only): the service.py protocol without any models.

Behaviour per request task: "SLOW" sleeps 5 s before answering, "STREAM" streams step 0 then waits 5 s, "CRASH" exits the process (rc 3), "FAIL" answers
ok: false (stage "retarget"), anything else answers after two progress lines with a canned result echoing the request.
--warm-s delays the ready state; --child spawns a sleeping child process (to check that stop() kills the tree).
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--source")
ap.add_argument("--library")
ap.add_argument("--session-dir")
ap.add_argument("--gen-python")
ap.add_argument("--retarget-python")
ap.add_argument("--warm-s", type=float, default=0.2)
ap.add_argument("--child", action="store_true")
a, _ = ap.parse_known_args()
if a.session_dir:
    os.makedirs(a.session_dir, exist_ok=True)
    with open(os.path.join(a.session_dir, "spawn_env.json"), "w") as f:
        json.dump(dict(nice=os.nice(0), env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}), f)
out = sys.stdout
lock = threading.Lock()
cancelled = set()
state = {"state": "starting", "workers": {}}


def send(obj):
    with lock:
        out.write(json.dumps(obj) + "\n")
        out.flush()


if a.child:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    os.makedirs(a.session_dir, exist_ok=True)
    open(os.path.join(a.session_dir, "child.pid"), "w").write(str(child.pid))
send({"event": "state", "state": "starting", "workers": {}})


def warm():
    state.update(state="warming", workers={"gen": "starting", "retarget": "starting"})
    send({"event": "state", **state})
    time.sleep(a.warm_s)
    state.update(state="ready", workers={"gen": "ready", "retarget": "ready"})
    send({"event": "state", **state})


def handle(msg):
    rid, task = msg["id"], msg.get("task")
    if task == "CRASH":
        os._exit(3)
    if task == "SLOW":
        time.sleep(5.0)
    send({"id": rid, "progress": {"stage": "gen", "elapsed_s": 0.1}})
    if task == "STREAM":
        partial = {"program": ["a@deadbeef", "b@deadbeef"], "clips": {"a@deadbeef": {"file": "/x.npz"}}}
        send({"id": rid, "progress": {"stage": "clip_ready", "elapsed_s": 0.15, "partial": partial}})
        send({"id": rid, "progress": {"stage": "gen", "elapsed_s": 0.16, "motion": "b"}})
        time.sleep(5.0)
    send({"id": rid, "progress": {"stage": "retarget", "elapsed_s": 0.2}})
    if rid in cancelled:
        return
    if task == "FAIL":
        send({"id": rid, "ok": False, "error": "stub failure", "stage": "retarget", "t_s": 0.3})
        return
    res = {"request_id": rid, "task": task, "hash": "deadbeef", "program": [], "clips": {}, "latency": {"total": 0.3}}
    send({"id": rid, "ok": True, "result": res, "t_s": 0.3})


threading.Thread(target=warm, daemon=True).start()
for raw in sys.stdin:
    msg = json.loads(raw)
    op = msg.get("op")
    if op == "program":
        threading.Thread(target=handle, args=(msg,), daemon=True).start()
    elif op == "cancel":
        cancelled.add(msg.get("target"))
        send({"id": msg["id"], "ok": True, "result": {}})
    elif op == "status":
        send({"id": "status", "ok": True, "result": dict(state, queue=0, running=None)})
    elif op == "warmup":
        send({"id": msg["id"], "ok": True, "result": {}})
    elif op == "shutdown":
        break
