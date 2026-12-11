"""Controllers. BaseController runs the closed-loop stepping harness and records
a RunResult; subclasses implement `choose_and_act`. ProposedController is the
full SLO-aware, risk-constrained, verified, rollback-capable controller."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backends.base import Backend, Telemetry
from .catalog import Action
from .context import ContextBuilder
from .detector import Detector
from .planner import Planner
from .risk import RiskModel
from .policy_gate import PolicyGate
from .verifier import Verifier
from .rollback import RollbackManager
from .provenance import Provenance


@dataclass
class RunResult:
    name: str
    slo_series: List[Dict[str, Any]] = field(default_factory=list)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    decision_counts: Dict[str, int] = field(default_factory=dict)
    human_reviews: int = 0
    rollbacks: int = 0
    rollback_success: int = 0
    provenance_completeness: float = 1.0


class BaseController:
    name = "base"

    def __init__(self, backend: Backend, slos, svc_meta, critical, policy_cfg,
                 control_interval: float = 10.0, ablate: Optional[set] = None):
        self.b = backend
        self.slos = slos
        self.ctxb = ContextBuilder(backend.service_graph(), slos, critical)
        self.detector = Detector(slos)
        self.planner = Planner(svc_meta)
        self.risk = RiskModel(policy_cfg)
        self.gate = PolicyGate(policy_cfg)
        self.verifier = Verifier(slos)
        self.rollback_mgr = RollbackManager(backend)
        self.prov = Provenance()
        self.dt = control_interval
        self.svc_meta = svc_meta
        self.history: List[Dict[str, Any]] = []
        self._pending: Dict[str, Dict[str, Any]] = {}   # target -> pending verify
        self.ablate = ablate or set()
        self._apply_ablations()

    def _apply_ablations(self):
        """Disable one mechanism at a time for the ablation study."""
        if "uncertainty" in self.ablate:
            self.risk.w["w_uncertainty"] = 0.0
        if "blast" in self.ablate:
            self.risk.w["w_blast"] = 0.0
            self.risk.w["w_irreversibility"] = 0.0
            self.gate.r["blast_hard_limit"] = 1.1     # never trips
        if "slo_utility" in self.ablate:
            self.risk.obj["alpha_slo"] = 0.0          # cost-only selection

    def run(self, horizon: float, planner_error_window=None) -> RunResult:
        res = RunResult(self.name)
        counts: Dict[str, int] = {}
        n = int(horizon // self.dt)
        for i in range(n):
            t = self.b.now()
            tel = self.b.snapshot()
            inject = bool(planner_error_window and
                          planner_error_window[0] <= t < planner_error_window[1])
            # verification of previously executed actions (closed loop)
            self._maybe_verify(tel, res)
            # choose and act (may produce several records per tick)
            recs = self.choose_and_act(tel, inject, res) or []
            if isinstance(recs, dict):
                recs = [recs]
            for rec in recs:
                d = rec.get("decision", "none")
                counts[d] = counts.get(d, 0) + 1
                if d in ("approval-gated", "recommend", "escalate"):
                    res.human_reviews += 1
                res.actions.append(rec)
                self.prov.record(rec)
            # record SLO/perf/cost series
            res.slo_series.append(self._series_point(t, tel))
            self.b.step(self.dt)
        res.decision_counts = counts
        res.provenance_completeness = self.prov.completeness()
        return res

    def _series_point(self, t, tel: Telemetry) -> Dict[str, Any]:
        fe = tel.get("frontend"); ck = tel.get("checkout"); wk = tel.get("worker")
        cost = self.b.cost_proxy() if hasattr(self.b, "cost_proxy") else 0.0
        return {
            "t": t,
            "slo_ok_all": all(tel.slo_state.values()),
            "slo_state": dict(tel.slo_state),
            "eb_burn": tel.error_budget_burn,
            "fe_p95": fe.latency_p95_ms if fe else None,
            "fe_p99": fe.latency_p99_ms if fe else None,
            "fe_success": fe.success_rate if fe else None,
            "ck_avail": ck.availability if ck else None,
            "worker_qd": wk.queue_delay_p95_s if wk else None,
            "cost": cost,
        }

    def _maybe_verify(self, tel: Telemetry, res: RunResult):
        if "verify" in self.ablate:
            self._pending = {}
            return
        for target, pv in list(self._pending.items()):
            v = self.verifier.verify(pv["slo_id"], pv["before"], tel, pv["target"])
            rolled = False
            if v.status == "failure" and pv.get("undo_token"):
                rb = self.rollback_mgr.maybe_rollback(pv["undo_token"])
                rolled = rb.ok
                res.rollbacks += 1
                res.rollback_success += int(rb.ok)
            pv["record"]["verdict"] = v.status
            pv["record"]["rolled_back"] = rolled
            self.history.append({"action": pv["record"]["chosen"], "verdict": v.status})
        self._pending = {}

    def choose_and_act(self, tel, inject, res) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


class ProposedController(BaseController):
    name = "proposed"

    K = 3   # max distinct bottleneck services remediated per control tick

    def choose_and_act(self, tel, inject, res):
        ctx = self.ctxb.build(tel, self.history)
        if not ctx.has_incident():
            return []
        incidents = self.detector.detect(ctx)
        if not incidents:
            return []
        # one incident per distinct affected service, highest severity first
        seen, top_incidents = set(), []
        for inc in incidents:
            if inc.service in seen:
                continue
            seen.add(inc.service); top_incidents.append(inc)
            if len(top_incidents) >= self.K:
                break
        recs = []
        for top in top_incidents:
            out = self._remediate_one(ctx, tel, top, inject)
            if out:
                recs.extend(out)
        return recs

    def _remediate_one(self, ctx, tel, top, inject):
        use_ctx = "context" not in self.ablate
        cands = self.planner.plan(ctx, [top], inject_error=inject, use_context=use_ctx)
        if not use_ctx:
            cands = [c for c in cands if c.kind not in ("reroute_traffic", "restart_instance")]
        scored = [self.risk.score(c, ctx, top) for c in cands if c.kind != "noop"]
        if not scored:
            return None
        stale_aware = "uncertainty" not in self.ablate   # uncertainty ablation drops it
        for c in scored:
            precond_ok = self._preconditions(c, tel)
            reversible = c.meta()["irreversibility"] < 0.5
            self.gate.decide(c, precond_ok, reversible,
                             stale=(stale_aware and c.target in ctx.stale_services))
        if "escalation" in self.ablate:               # remove human fallback
            max(scored, key=lambda c: c.utility).decision = "automate"

        out = []
        # (a) the planner's top-preferred candidate is what an UNGATED agent would
        # run; record the gate's routing decision for it (captures escalations).
        top_pref = scored[0]
        if top_pref.decision != "automate":
            out.append(self._mk_rec(tel, top, top_pref, executed=False,
                                    detail="routed to human", ctx=ctx))
        # (b) execute the highest-utility candidate the gate permits to AUTOMATE
        autos = [c for c in scored if c.decision == "automate"]
        if autos:
            chosen = self.select_action(autos, ctx, top)
            er = self.b.apply(chosen)
            rec = self._mk_rec(tel, top, chosen, executed=er.ok, detail=er.detail, ctx=ctx)
            out.append(rec)
            if er.ok and chosen.target not in self._pending:
                self._pending[chosen.target] = {
                    "slo_id": top.slo_id, "target": chosen.target, "before": tel,
                    "undo_token": er.undo_token, "record": rec}
        elif top_pref.decision == "automate":
            # escalation-ablation forced this; execute it unguarded
            er = self.b.apply(top_pref)
            out.append(self._mk_rec(tel, top, top_pref, executed=er.ok, detail=er.detail, ctx=ctx))
        return out if out else None

    def select_action(self, autos, ctx, incident):
        return max(autos, key=lambda action: action.utility)

    def _mk_rec(self, tel, top, c, executed, detail, ctx):
        return {"t": tel.t, "incident": top.slo_id, "severity": top.severity,
                "chosen": (c.kind, c.target), "decision": c.decision,
                "risk": c.risk, "risk_terms": c.risk_terms, "confidence": c.confidence,
                "benefit": c.predicted_slo_benefit, "cost": c.predicted_cost,
                "exec_result": executed, "detail": detail,
                "verdict": (None if executed else "n/a"),
                "rolled_back": False, "stale_target": c.target in ctx.stale_services}

    def _preconditions(self, c: Action, tel: Telemetry) -> bool:
        sm = tel.get(c.target)
        if sm is None:
            return False
        if c.kind == "scale_stateless":
            m = self.svc_meta.get(c.target, {})
            return sm.replicas < m.get("max_replicas", 99)
        if c.kind == "replicate_edge":
            return self.svc_meta.get(c.target, {}).get("edge_eligible", False)
        if c.kind == "restart_instance":
            return not sm.healthy
        return True
