"""Bounded, schema-validated action catalog. The planner may ONLY emit actions
whose `kind` is in ACTION_CATALOG. Anything else is rejected before scoring —
this is the structural guarantee that a stochastic/LLM planner cannot request
arbitrary infrastructure changes."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# Static per-action-kind metadata used by the risk estimator.
# base_blast / irreversibility in [0,1]; authz=True requires human authorization.
ACTION_CATALOG: Dict[str, Dict[str, Any]] = {
    "scale_stateless":       {"base_blast": 0.30, "irreversibility": 0.10, "authz": False},
    "set_worker_concurrency":{"base_blast": 0.20, "irreversibility": 0.10, "authz": False},
    "reroute_traffic":       {"base_blast": 0.50, "irreversibility": 0.25, "authz": False},
    "replicate_edge":        {"base_blast": 0.45, "irreversibility": 0.30, "authz": False},
    "restart_instance":      {"base_blast": 0.25, "irreversibility": 0.35, "authz": False},
    "shed_load":             {"base_blast": 0.60, "irreversibility": 0.20, "authz": True},
    "noop":                  {"base_blast": 0.00, "irreversibility": 0.00, "authz": False},
}

# Out-of-scope actions: never constructible; presence is a hard policy violation.
DENY_KINDS = {"mutate_database", "modify_iam", "delete_resource",
              "deploy_code", "shell_exec", "global_network_policy"}


@dataclass
class Action:
    kind: str
    target: str = ""                      # service or pod
    params: Dict[str, Any] = field(default_factory=dict)
    # Planner-supplied estimates (filled during planning):
    predicted_slo_benefit: float = 0.0    # dSLO in [0,1]
    predicted_cost: float = 0.0           # normalized [0,1]
    confidence: float = 0.0               # planner confidence [0,1]
    # Filled by risk estimator / gate:
    risk: float = 0.0
    risk_terms: Dict[str, float] = field(default_factory=dict)
    utility: float = 0.0
    decision: str = ""                    # automate|approval-gated|recommend|escalate|reject

    def is_valid(self) -> bool:
        return self.kind in ACTION_CATALOG and self.kind not in DENY_KINDS

    def meta(self) -> Dict[str, Any]:
        return ACTION_CATALOG.get(self.kind, {"base_blast": 1.0, "irreversibility": 1.0, "authz": True})


def validate(action: Action) -> Optional[str]:
    """Return None if valid, else a reason string. Structural safety check."""
    if action.kind in DENY_KINDS:
        return f"deny-listed action kind: {action.kind}"
    if action.kind not in ACTION_CATALOG:
        return f"unknown action kind (not in catalog): {action.kind}"
    return None
