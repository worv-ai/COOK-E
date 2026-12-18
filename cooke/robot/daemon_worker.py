"""A single daemon worker thread for model calls (the model robot's calls run here, off the physics thread)."""

from __future__ import annotations

from concurrent.futures import Future
import queue
import threading


class DaemonWorker:
    """One daemon worker thread with ``submit(fn, *args) -> Future``: a model call still in flight never holds up
    the process at exit (ThreadPoolExecutor joins its threads), and the render context stays on one thread."""

    def __init__(self, name: str = "qwen-human"):
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn, *args, **kwargs) -> Future:
        future = Future()
        self._queue.put((future, fn, args, kwargs))
        return future

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, fn, args, kwargs = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                future.set_exception(exc)

    def shutdown(self, wait: bool = False) -> None:
        self._queue.put(None)
        if wait:
            self._thread.join()
