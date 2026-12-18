from concurrent.futures import Future


class SyncWorker:
    """The robot's calls run in the control loop (free timing; one call at a time)."""

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future
