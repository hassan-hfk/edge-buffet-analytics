"""The speculative embedding slot: what is in flight, and what is known about it.

The kiosk embeds the still segment **before** the gate fires the capture, so the
~750 ms of DINOv3 on CPU are paid while the gate is still counting stability
frames and burning the settle. It works: 219 of the 229 captures of 16/10/2026
reused the speculative embedding and came in at 150-350 ms instead of ~1300 ms.

This module owns the four pieces of state that make that safe, because ticket #26
was a bug of *bookkeeping*, not of embedding: the payload, whether a thread is
embedding right now, which still segment it belongs to, and whether that segment
has since been abandoned. They used to be four attributes of the daemon mutated
from three threads in five places, and `_reset_crop_buffer` -- the cancellation
path -- touched exactly one of them. The consequences were:

* a capture only waited for a speculation belonging to its OWN segment, so an
  orphaned one (one wobble, a hand passing, a tray lifted and replaced) was left
  holding the single OpenVINO `InferRequest` while the capture embedded inline ->
  `RuntimeError: Infer Request is busy`, and the capture was lost with no outbox
  row and nothing to retry;
* a speculation whose weight session had closed still published its result, for a
  segment that no longer existed.

The rule the whole class exists to keep: **the engine is either free or known to
be busy, and whoever is about to use it can always find out which.** The
speculative thread cannot be killed -- it does not need to be, it needs to be
known about.

Nothing here imports OpenCV, OpenVINO or FastAPI on purpose: the race is pure
bookkeeping and has to be testable without a camera, a model and an HTTP server.
"""
from __future__ import annotations

import threading
import time
from typing import Optional


def should_speculate(*, ready: bool, has_embedder: bool,
                     identify_commit: bool, return_mode: bool) -> bool:
    """Whether the settle window is worth spending an embedding on.

    `return_mode` is the one ticket #26 adds: during a "vuelta a cocina" scan the
    capture goes to `_register_return`, which embeds its own single frame and never
    consumes the speculation. Speculating there paid a whole ~750 ms embedding to
    throw it away, and opened a collision window for nothing.
    """
    return bool(ready and has_embedder and identify_commit and not return_mode)


class Speculation:
    """The in-flight speculative embedding, and the capture's view of the engine.

    Thread map, which is the reason every transition is under one lock:

    | thread      | calls                                       |
    |-------------|---------------------------------------------|
    | pipeline    | `idle_for`, `start`, `frames_for`, `cancel` |
    | speculative | `cancelled`, `publish`, `finish`            |
    | capture     | `take`                                      |
    """

    def __init__(self):
        self._lock = threading.Lock()
        # Set = nothing in flight. Cleared by `start` and set again by `finish`,
        # both under `_lock`: a waiter that sees `busy` must be guaranteed to be
        # woken, and setting the event outside the lock allowed a `start` to slip in
        # between and leave the event set while busy -- a spin, not a wait.
        self._done = threading.Event()
        self._done.set()
        self._payload: Optional[dict] = None
        self._busy = False
        self._run_id = -1          # still segment being embedded right now
        self._cancelled_run = -1   # ...and whether it has been abandoned since
        # The frames being embedded, known from `start` and not only when the result
        # is published: a capture that fires mid-embedding freezes this same frame.
        self._frames: Optional[list] = None

    # ── the pipeline thread ──────────────────────────────────────────────────
    def idle_for(self, run_id: int) -> bool:
        """Is there anything to gain by speculating this still segment?

        No if the engine is busy (one embedding at a time, see `Embedder`) or if
        this segment is already embedded and waiting to be taken.
        """
        with self._lock:
            if self._busy:
                return False
            return not self._holds(run_id)

    def start(self, run_id: int, frames: Optional[list] = None) -> bool:
        """Claim the engine for this segment. False when somebody got there first.

        The claim is what makes `take` able to wait: from here until `finish` the
        engine is known to be busy, whatever happens to the segment in between.
        """
        with self._lock:
            if self._busy or self._holds(run_id):
                return False
            self._busy = True
            self._run_id = run_id
            self._cancelled_run = -1
            self._frames = frames
            self._done.clear()
            return True

    def frames_for(self, run_id: int) -> Optional[list]:
        """The frames this segment's speculation works from, if it has one."""
        with self._lock:
            return self._frames if run_id == self._run_id else None

    def cancel(self) -> None:
        """The weight session closed: the tray is gone and so is its segment.

        What is still embedding belongs to a segment that no longer exists, so it
        is marked abandoned -- `publish` drops its result on arrival instead of
        leaving it for the next tray. What is NOT cleared is `busy`: the thread
        keeps running and the next capture has to keep knowing that.
        """
        with self._lock:
            self._payload = None
            self._frames = None
            if self._busy:
                self._cancelled_run = self._run_id

    # ── the speculative thread ───────────────────────────────────────────────
    def cancelled(self, run_id: int) -> bool:
        """Has this segment been abandoned while we were embedding it?"""
        with self._lock:
            return run_id == self._cancelled_run

    def publish(self, payload: dict) -> bool:
        """Leave the result for the capture. False = abandoned, so it is dropped."""
        with self._lock:
            if payload.get("run_id") == self._cancelled_run:
                return False
            self._payload = payload
            return True

    def finish(self) -> None:
        """The thread is done, whatever the outcome: the engine is free again."""
        with self._lock:
            self._busy = False
            self._done.set()

    # ── the capture thread ───────────────────────────────────────────────────
    def take(self, run_id: int, *, wait_s: float, max_age_s: float) -> Optional[dict]:
        """The speculative embedding for this capture, or None to embed inline.

        It waits for **any** speculation in flight, not only one belonging to this
        capture's segment, and that is the fix for #26. Waiting for what has already
        started is never worse than starting a fresh one -- it costs the same and it
        began earlier -- and when the in-flight one turns out to belong to an older
        segment, the wait is what hands the capture an engine that is free instead
        of one that raises `Infer Request is busy`.

        Returning None means "embed inline": either nothing was in flight, or what
        was is of no use to this capture.

        `run_id` is whatever still segment is current when the capture thread reads
        it -- shortly after the gate fired, when that thread gets scheduled, not at
        the instant it fired -- and it is then fixed for the whole wait. The frame is
        already frozen by then, so the only mistake this can make is to judge a
        speculation staler than it really is, and the cost of that is an inline
        embed, which is now safe. It can never hand a capture the embedding of a
        segment the capture did not belong to.
        """
        deadline = time.monotonic() + max(0.0, wait_s)
        spec, in_flight = self._pop(run_id)
        while spec is None and in_flight:
            left = deadline - time.monotonic()
            if left <= 0:
                break               # something is wrong with the engine, not with us
            self._done.wait(left)
            spec, in_flight = self._pop(run_id)
        if spec is None:
            return None
        if time.time() - spec.get("ts", 0.0) > max_age_s:
            return None             # a still segment that lasted far too long
        return spec

    # ── internals ────────────────────────────────────────────────────────────
    def _holds(self, run_id: int) -> bool:
        """Caller holds `_lock`: is the published payload this segment's?"""
        return self._payload is not None and self._payload.get("run_id") == run_id

    def _pop(self, run_id: int):
        """Take the published payload (dropping it if it is another segment's), and
        say whether a speculation is still in flight."""
        with self._lock:
            got, self._payload = self._payload, None
            busy = self._busy
            if got is not None and got.get("run_id") != run_id:
                got = None          # from an earlier segment: the tray moved
        return got, busy
