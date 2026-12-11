"""Backend interface. The controller is backend-agnostic: it drives either the
discrete-event simulator (backends/sim.py) or a real Kubernetes cluster
(backends/k8s.py) through this same contract."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ServiceMetrics:
    service: str
    tier: str
    replicas: int
    arrival_rps: float
    capacity_rps: float
    utilization: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    success_rate: float
    availability: float
    queue_delay_p95_s: float
    healthy: bool
    stale: bool = False          # telemetry missing/stale for this service
    telemetry_age_s: float = 0.0


@dataclass
class Telemetry:
    t: float
    services: Dict[str, ServiceMetrics]
    slo_state: Dict[str, bool]           # slo_id -> satisfied?
    error_budget_burn: float             # normalized [0,1+] over window
    def get(self, svc: str) -> Optional[ServiceMetrics]:
        return self.services.get(svc)


@dataclass
class ExecResult:
    ok: bool
    action_id: str
    detail: str = ""
    duration_s: float = 0.0
    undo_token: Optional[Dict[str, Any]] = None   # enables rollback


class Backend:
    """Abstract backend."""
    def now(self) -> float: raise NotImplementedError
    def step(self, dt: float) -> None: raise NotImplementedError
    def snapshot(self) -> Telemetry: raise NotImplementedError
    def service_graph(self) -> Dict[str, List[str]]: raise NotImplementedError
    def apply(self, action) -> ExecResult: raise NotImplementedError
    def rollback(self, undo_token: Dict[str, Any]) -> ExecResult: raise NotImplementedError
