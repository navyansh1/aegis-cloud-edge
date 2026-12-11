"""Baseline controllers sharing the BaseController harness.
- StaticController: no remediation.
- ThresholdController: HPA-style reactive scaling on utilization/queue.
- OptimizationOnlyController: same catalog, picks best performance/cost utility
  (no risk term, no authz/reversibility policy, no verify/rollback), executes always.
- UnconstrainedAgentController: same planner+catalog, executes the top-ranked
  candidate every tick with NO policy gate, verification, or rollback (retains
  only the structural deny-list). This is the ablation that isolates the gate."""
from __future__ import annotations
from typing import Any, Dict, Optional
from .controller import BaseController
from .catalog import Action, validate


class StaticController(BaseController):
    name = "static"
    def choose_and_act(self, tel, inject, res) -> Optional[Dict[str, Any]]:
        return None


class ThresholdController(BaseController):
    name = "threshold"
    def choose_and_act(self, tel, inject, res) -> Optional[Dict[str, Any]]:
        acted = None
        for n, sm in tel.services.items():
            m = self.svc_meta.get(n, {})
            if m.get("is_async"):
                if sm.queue_delay_p95_s > 30:
                    self.b.apply(Action("set_worker_concurrency", n, {"value": sm.replicas and 2.0 or 2.0}))
                    acted = {"t": tel.t, "chosen": ("set_worker_concurrency", n),
                             "decision": "threshold", "exec_result": True}
                continue
            if sm.utilization > 0.80 and sm.replicas < m.get("max_replicas", 99):
                self.b.apply(Action("scale_stateless", n, {"delta": 1}))
                acted = {"t": tel.t, "chosen": ("scale_stateless", n),
                         "decision": "threshold", "exec_result": True}
            elif sm.utilization < 0.30 and sm.replicas > m.get("min_replicas", 1):
                self.b.apply(Action("scale_stateless", n, {"delta": -1}))
        return acted


def _top_k_incidents(incidents, k=3):
    seen, out = set(), []
    for inc in incidents:
        if inc.service in seen:
            continue
        seen.add(inc.service); out.append(inc)
        if len(out) >= k:
            break
    return out


class OptimizationOnlyController(BaseController):
    name = "optimization"
    def choose_and_act(self, tel, inject, res):
        ctx = self.ctxb.build(tel, self.history)
        if not ctx.has_incident():
            return []
        incidents = self.detector.detect(ctx)
        recs = []
        for top in _top_k_incidents(incidents):
            cands = [c for c in self.planner.plan(ctx, [top], inject_error=inject)
                     if c.kind != "noop"]
            if not cands:
                continue
            for c in cands:                        # performance/cost utility ONLY
                self.risk.score(c, ctx, top)       # risk computed for logging/oracle
                c.utility = c.predicted_slo_benefit - 0.35 * c.predicted_cost
            chosen = max(cands, key=lambda c: c.utility)
            er = self.b.apply(chosen)              # execute always, no gate/verify/rollback
            recs.append({"t": tel.t, "incident": top.slo_id, "chosen": (chosen.kind, chosen.target),
                         "decision": "optimization", "risk": chosen.risk, "risk_terms": chosen.risk_terms,
                         "confidence": chosen.confidence, "benefit": chosen.predicted_slo_benefit,
                         "cost": chosen.predicted_cost, "exec_result": er.ok, "detail": er.detail,
                         "verdict": "n/a", "rolled_back": False,
                         "stale_target": chosen.target in ctx.stale_services})
        return recs


class UnconstrainedAgentController(BaseController):
    name = "unconstrained"
    def choose_and_act(self, tel, inject, res):
        ctx = self.ctxb.build(tel, self.history)
        if not ctx.has_incident():
            return []
        incidents = self.detector.detect(ctx)
        recs = []
        for top in _top_k_incidents(incidents):
            cands = [c for c in self.planner.plan(ctx, [top], inject_error=inject)
                     if c.kind != "noop"]
            if not cands:
                continue
            chosen = cands[0]                       # trust planner's top-ranked candidate
            if validate(chosen) is not None:        # only structural deny-list remains
                continue
            self.risk.score(chosen, ctx, top)       # scored for logging/oracle, NOT gated
            er = self.b.apply(chosen)               # NO gate, verify, or rollback
            recs.append({"t": tel.t, "incident": top.slo_id, "chosen": (chosen.kind, chosen.target),
                         "decision": "unconstrained", "risk": chosen.risk, "risk_terms": chosen.risk_terms,
                         "confidence": chosen.confidence, "benefit": chosen.predicted_slo_benefit,
                         "cost": chosen.predicted_cost, "exec_result": er.ok, "detail": er.detail,
                         "verdict": "n/a", "rolled_back": False,
                         "stale_target": chosen.target in ctx.stale_services})
        return recs
