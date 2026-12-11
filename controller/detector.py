"""SLO-risk detector: turns an IncidentContext into prioritized incidents with
severity, affected SLO, and confidence. Confidence is reduced when relevant
telemetry is stale/missing (feeds uncertainty-aware gating)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
from .context import IncidentContext


@dataclass
class Incident:
    service: str
    slo_id: str
    severity: float        # [0,1]
    confidence: float      # [0,1]
    predicted: bool        # True if at-risk (not yet violated)


class Detector:
    def __init__(self, slos):
        self.slos = {s["id"]: s for s in slos}

    def detect(self, ctx: IncidentContext) -> List[Incident]:
        incidents: List[Incident] = []
        tel = ctx.telemetry
        # severity scales with error-budget burn and criticality
        for sid in ctx.violated_slos:
            slo = self.slos[sid]
            sm = tel.get(slo["service"])
            sev = min(1.0, 0.5 + 0.5 * tel.error_budget_burn + (0.2 if sm and not sm.healthy else 0))
            conf = 0.9
            if sm and sm.stale:
                conf = 0.4
            incidents.append(Incident(slo["service"], sid, min(1.0, sev), conf, predicted=False))
        for sid in ctx.at_risk_slos:
            slo = self.slos[sid]
            sm = tel.get(slo["service"])
            sev = 0.35 + 0.3 * (sm.utilization if sm else 0)
            conf = 0.75 if not (sm and sm.stale) else 0.35
            incidents.append(Incident(slo["service"], sid, sev, conf, predicted=True))
        incidents.sort(key=lambda i: i.severity, reverse=True)
        return incidents
