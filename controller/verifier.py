"""Post-action verifier. Compares the target SLO / safety signals before and
after an executed action and returns success | insufficient | failure."""
from __future__ import annotations
from dataclasses import dataclass
from backends.base import Telemetry


@dataclass
class Verdict:
    status: str            # success | insufficient | failure
    improved: bool
    detail: str = ""


class Verifier:
    def __init__(self, slos):
        self.slos = {s["id"]: s for s in slos}

    def verify(self, slo_id: str, before: Telemetry, after: Telemetry,
               target_service: str) -> Verdict:
        slo = self.slos[slo_id]
        sm_b = before.get(slo["service"]); sm_a = after.get(slo["service"])
        if sm_b is None or sm_a is None:
            return Verdict("insufficient", False, "missing telemetry")
        val_b = getattr(sm_b, slo["sli"]); val_a = getattr(sm_a, slo["sli"])
        ok_after = after.slo_state.get(slo_id, False)
        # improvement direction depends on op
        if slo["op"] == "<":
            improved = val_a < val_b * 0.99
        else:
            improved = val_a > val_b * 1.001
        # safety guard: did the action worsen any critical SLO?
        worsened_other = any(
            (not after.slo_state.get(sid, True)) and before.slo_state.get(sid, True)
            for sid in before.slo_state)
        if worsened_other:
            return Verdict("failure", False, "worsened another SLO")
        if ok_after:
            return Verdict("success", True, f"{slo['sli']} {val_b:.1f}->{val_a:.1f}, SLO met")
        if improved:
            return Verdict("insufficient", True, f"improved but SLO still breached")
        return Verdict("failure", False, f"no improvement ({val_b:.1f}->{val_a:.1f})")
