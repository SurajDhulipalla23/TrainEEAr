"""Run trackers over labelled sessions and collect per-frame records."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .metrics import Record, summarize
from .session import Session
from .track import LEARNED_METHODS, METHODS, build_tracker

GROUPS = ("recorded", "synthetic")


def group_of(session: Session) -> str:
    return "synthetic" if session.meta.get("synthetic") else "recorded"


@dataclass
class Evaluation:
    """Records for every (method, session), with summaries on demand.

    Recorded and synthetic sessions are never pooled: synthetic numbers show
    how a method responds to a condition, not how it performs on the device.
    """

    methods: list[str]
    sessions: list[Session]
    tolerance_px: float = 10.0
    records: dict[str, list[Record]] = field(default_factory=dict)

    def session_names(self, group: str) -> list[str]:
        return [s.name for s in self.sessions if group_of(s) == group]

    def summary(self, method: str, session_names: list[str]) -> dict:
        wanted = set(session_names)
        rows = [r for r in self.records[method] if r.session in wanted]
        return summarize(rows, self.tolerance_px)

    def overall(self, group: str) -> dict[str, dict]:
        names = self.session_names(group)
        return {m: self.summary(m, names) for m in self.methods}

    def per_session(self) -> dict[str, dict[str, dict]]:
        return {
            s.name: {m: self.summary(m, [s.name]) for m in self.methods} for s in self.sessions
        }


def evaluate(
    sessions: list[Session],
    methods: list[str] | None = None,
    tolerance_px: float = 10.0,
    checkpoint_for: Callable[[Session], Path] | None = None,
) -> Evaluation:
    """Run each method over each session, scoring the labelled frames.

    Every tracker sees every frame in order (filters need the full stream);
    only frames with a label produce a record. Latency covers the detector and
    filter, not video decoding, and is measured with the methods running one
    after another on the same frame.

    Learned methods need ``checkpoint_for``, which returns the checkpoint to
    use for a session. For a fair result it must return a model that was not
    trained on that session's recording.
    """
    methods = list(methods or METHODS)
    names = [s.name for s in sessions]
    if len(set(names)) != len(names):
        raise ValueError("session names must be unique")

    result = Evaluation(methods, sessions, tolerance_px, {m: [] for m in methods})
    for sess in sessions:
        trackers = [
            build_tracker(m, checkpoint=checkpoint_for(sess))
            if m in LEARNED_METHODS and checkpoint_for is not None
            else build_tracker(m)
            for m in methods
        ]
        prev_t: float | None = None
        for frame in sess.frames():
            dt = 0.0 if prev_t is None else frame.t - prev_t
            prev_t = frame.t
            label = sess.labels.get(frame.index)
            for tracker in trackers:
                start = time.perf_counter()
                pred = tracker.step(frame.image, dt)
                latency_ms = (time.perf_counter() - start) * 1e3
                if label is not None:
                    result.records[tracker.name].append(
                        Record(sess.name, frame.index, label, pred, latency_ms)
                    )
    return result
