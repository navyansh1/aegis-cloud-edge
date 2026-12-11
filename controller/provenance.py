"""Provenance / audit store. Every decision, evidence snapshot, action, policy
check, and outcome is appended as a queryable JSON record. Completeness of these
records is itself an evaluation metric (provenance completeness)."""
from __future__ import annotations
import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List

REQUIRED_FIELDS = ["t", "incident", "chosen", "decision",
                   "risk", "risk_terms", "exec_result", "verdict"]


class Provenance:
    def __init__(self):
        self.records: List[Dict[str, Any]] = []

    def record(self, rec: Dict[str, Any]):
        self.records.append(rec)

    def completeness(self) -> float:
        if not self.records:
            return 1.0
        total = 0
        for r in self.records:
            present = sum(1 for k in REQUIRED_FIELDS if k in r and r[k] is not None)
            total += present / len(REQUIRED_FIELDS)
        return total / len(self.records)

    def dump(self, path: str):
        with open(path, "w") as f:
            for r in self.records:
                f.write(json.dumps(r, default=_ser) + "\n")


def _ser(o):
    if is_dataclass(o):
        return asdict(o)
    return str(o)
