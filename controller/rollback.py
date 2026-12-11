"""Rollback manager. Reverts a failed/rejected action when a safe rollback
exists, via the backend's undo token, and reports the outcome and duration."""
from __future__ import annotations
import time
from typing import Any, Dict
from backends.base import Backend, ExecResult


class RollbackManager:
    def __init__(self, backend: Backend):
        self.b = backend
        self.invocations = 0
        self.successes = 0

    def maybe_rollback(self, undo_token: Dict[str, Any] | None) -> ExecResult:
        if not undo_token:
            return ExecResult(False, "rollback", "no safe rollback available")
        t0 = time.time()
        self.invocations += 1
        res = self.b.rollback(undo_token)
        res.duration_s = time.time() - t0
        self.successes += int(res.ok)
        return res
