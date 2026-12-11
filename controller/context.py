"""Context builder: joins live telemetry with the service graph, active SLOs,
and recent action outcomes into a structured incident context."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List
from backends.base import Telemetry


@dataclass
class IncidentContext:
    t: float
    violated_slos: List[str]
    at_risk_slos: List[str]                 # predicted imminent breach
    bottlenecks: List[str]                  # services by descending utilization
    affected_critical: List[str]
    stale_services: List[str]               # missing/stale telemetry
    graph: Dict[str, List[str]]
    telemetry: Telemetry
    recent_outcomes: List[Dict[str, Any]] = field(default_factory=list)
    def has_incident(self) -> bool:
        return bool(self.violated_slos or self.at_risk_slos)


class ContextBuilder:
    def __init__(self, graph: Dict[str, List[str]], slos: List[Dict[str, Any]],
                 critical: List[str], risk_util: float = 0.85):
        self.graph = graph
        self.slos = slos
        self.critical = set(critical)
        self.risk_util = risk_util

    def build(self, tel: Telemetry, history: List[Dict[str, Any]]) -> IncidentContext:
        violated = [sid for sid, ok in tel.slo_state.items() if not ok]
        # imminent-risk: any SLO currently ok but its service is highly utilized
        at_risk = []
        for slo in self.slos:
            sm = tel.get(slo["service"])
            if sm and tel.slo_state.get(slo["id"], True) and sm.utilization >= self.risk_util:
                at_risk.append(slo["id"])
        bottlenecks = sorted(
            [n for n in tel.services],
            key=lambda n: tel.services[n].utilization, reverse=True)
        affected = [n for n in bottlenecks
                    if n in self.critical and tel.services[n].utilization >= self.risk_util]
        stale = [n for n, m in tel.services.items() if m.stale]
        return IncidentContext(
            t=tel.t, violated_slos=violated, at_risk_slos=at_risk,
            bottlenecks=bottlenecks[:5], affected_critical=affected,
            stale_services=stale, graph=self.graph, telemetry=tel,
            recent_outcomes=history[-5:])
