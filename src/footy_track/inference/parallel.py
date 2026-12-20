"""Where the CPU work of a job's clips (overlay, calibration) runs: in the caller, or one process per clip.

A fresh ``spawn``-ed process per task rather than a pool: the start-up cost (imports) is small next to a clip's
calibration, a cancel can kill the task and its ffmpeg children outright, a crash or out-of-memory kill takes only
that clip with it, and the memory is returned after every clip.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import threading
from collections.abc import Callable

import cv2

logger = logging.getLogger(__name__)

#: exit of a task whose process died without reporting (crash, out-of-memory kill)
DIED = "died"


class Cancelled(Exception):
    """Raised inside the worker when the running job is cancelled."""


# thread pools of OpenBLAS / OpenMP / MKL are sized from these when the libraries load
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def threads_per_worker(workers: int) -> int:
    """This machine's usable CPUs shared between ``workers`` processes."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        cpus = os.cpu_count() or 1
    return max(1, cpus // max(workers, 1))


def _exit_with_parent() -> None:
    mp.parent_process().join()
    if os.getpgrp() == os.getpid():
        os.killpg(0, signal.SIGKILL)  # ffmpeg children too
    os._exit(1)


def _attempt(target: Callable, args: tuple, kwargs: dict) -> tuple[str, object]:
    try:
        return "ok", target(*args, **kwargs)
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - one bad clip must not sink the job
        logger.exception("clip task failed")
        return "error", f"{type(exc).__name__}: {exc}"[:300]


def _child(conn, threads: int, target: Callable, args: tuple) -> None:
    if hasattr(os, "setsid"):
        os.setsid()  # own process group: a cancel kills the whole tree
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    cv2.setNumThreads(threads)
    logging.basicConfig()
    try:
        conn.send(_attempt(target, args, {}))
    finally:
        conn.close()


class ClipTask:
    """One running ``target(*args)`` in its own process."""

    def __init__(self, ctx, threads: int, target: Callable, args: tuple) -> None:
        self._conn, child_conn = ctx.Pipe(duplex=False)
        self._proc = ctx.Process(
            target=_child, args=(child_conn, threads, target, args), daemon=True
        )
        # inherited by the new interpreter, before it imports numpy
        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: str(threads) for k in _THREAD_VARS if saved[k] is None})
        try:
            self._proc.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
        child_conn.close()

    def poll(self) -> tuple[str, object] | None:
        """``None`` while running, else ``("ok", result)``, ``("error", text)`` or ``(DIED, exit code)``."""
        if not self._conn.poll():
            return None
        try:
            message = self._conn.recv()
        except (EOFError, OSError):
            self._finish()
            return DIED, self._proc.exitcode
        self._finish()
        return message

    def _finish(self) -> None:
        self._proc.join(timeout=30)
        if self._proc.is_alive():
            self.kill()
        self._conn.close()

    def kill(self) -> None:
        pid = self._proc.pid
        if self._proc.exitcode is None and pid is not None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (AttributeError, ProcessLookupError, PermissionError):
                self._proc.kill()  # not yet in its own group
        self._proc.join(timeout=10)

    @property
    def waitable(self):
        """For :func:`multiprocessing.connection.wait`: ready when :meth:`poll` has something."""
        return self._conn


class _DoneTask:
    def __init__(self, message: tuple[str, object]) -> None:
        self.message = message

    def poll(self) -> tuple[str, object]:
        return self.message

    def kill(self) -> None:
        pass


class InlineTasks:
    """``workers=1``: run each task at once in the calling thread."""

    def start(self, target: Callable, args: tuple, **local) -> _DoneTask:
        """``local`` are keyword arguments only an in-process task can take (a cancel check)."""
        return _DoneTask(_attempt(target, args, local))

    def wait(self, tasks: list, timeout: float) -> None:
        pass


class ClipProcesses:
    """Starts :class:`ClipTask` processes for ``workers`` concurrent clips."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.threads = threads_per_worker(workers)
        self._ctx = mp.get_context("spawn")  # the parent holds CUDA and threads

    def start(self, target: Callable, args: tuple, **_local) -> ClipTask:
        return ClipTask(self._ctx, self.threads, target, args)

    def wait(self, tasks: list[ClipTask], timeout: float) -> None:
        """Sleep until one of ``tasks`` has something to report, at most ``timeout`` seconds."""
        mp.connection.wait([t.waitable for t in tasks], timeout)
