"""Deterministic policy gate. A pure function of a scored Action -> routing
decision in {automate, approval-gated, recommend, escalate, reject}. It is the
single authorization authority: even if an LLM proposes and ranks actions, this
gate makes the final, inspectable, reproducible decision."""
from __future__ import annotations
import yaml
from .catalog import Action, DENY_KINDS


class PolicyGate:
    def __init__(self, policy_cfg: str):
        with open(policy_cfg) as f:
            self.p = yaml.safe_load(f)
        self.r = self.p["routing"]
        self.authz_actions = set(self.p.get("authz_required_actions", []))
        self.deny = set(self.p.get("deny_actions", [])) | DENY_KINDS

    def decide(self, a: Action, preconditions_ok: bool, reversible: bool,
               stale: bool = False) -> str:
        # 1. hard deny (out-of-scope) — structural
        if a.kind in self.deny:
            a.decision = "reject"; return a.decision
        # 1b. missing/conflicting telemetry for the target -> escalate (never automate)
        if stale:
            a.decision = "escalate"; return a.decision
        # 2. hard trips -> escalate
        B = a.risk_terms.get("B", 0.0)
        Cost = a.predicted_cost
        if (B > self.r["blast_hard_limit"] or Cost > self.r["cost_hard_limit"]
                or a.risk > self.r["tau_appr"]):
            a.decision = "escalate"; return a.decision
        # 3. authorization-required kinds never auto-execute
        if a.kind in self.authz_actions:
            a.decision = "approval-gated"; return a.decision
        # 4. automate iff all conditions hold
        if (a.risk <= self.r["tau_auto"] and a.confidence >= self.r["min_confidence"]
                and preconditions_ok and reversible
                and a.predicted_slo_benefit >= self.p["objective"]["min_slo_benefit"]):
            a.decision = "automate"; return a.decision
        # 5. moderate risk / broad impact / cost -> approval-gated
        if a.risk <= self.r["tau_appr"]:
            a.decision = "approval-gated"; return a.decision
        # 6. fallback
        a.decision = "recommend"; return a.decision
