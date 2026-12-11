"""Discrete-event cloud-edge microservice simulator.

A deterministic (seeded) queueing-network model of the topology in
configs/services.yaml. It produces per-service telemetry (latency tails,
success rate, availability, queue delay) that responds to remediation actions
and to injected faults, so controllers can be compared on identical, matched
trials. This is an EMULATION, not a physical edge deployment; the same
controller code also runs against backends/k8s.py for physical validation.

Queueing approximation: each service is treated as an aggregate M/M/1-type
station with total service rate = replicas * cap_rps_per_replica * modifiers.
Mean sojourn = service_time/(1-rho); exponential-tail p95/p99 per station;
end-to-end frontend latency composed along the dependency DAG using
mean/variance summation (normal-tail approx). Overloaded stations (rho>=~1)
shed/timeout, lowering success rate.
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List

import yaml

from .base import Backend, Telemetry, ServiceMetrics, ExecResult

TIMEOUT_MS = 1500.0
OVERLOAD_RHO = 0.985


@dataclass
class SvcState:
    name: str
    tier: str
    replicas: int
    replica_range: List[int]
    service_time_ms: float
    cap_rps_per_replica: float
    edge_eligible: bool
    critical: bool
    deps: List[str]
    is_async: bool = False
    # dynamic modifiers (mutated by actions / faults)
    cap_scale: float = 1.0          # contention / capacity loss
    extra_cap_frac: float = 0.0     # reroute to healthy targets
    edge_replicas: int = 0          # replicate_edge added capacity
    worker_conc: float = 1.0        # worker concurrency multiplier
    stuck: bool = False             # needs restart
    dep_err: float = 0.0            # injected downstream error prob
    dep_add_ms: float = 0.0         # injected downstream latency
    net_add_ms: float = 0.0         # link degradation
    net_loss: float = 0.0
    node_down: bool = False         # tier/node failure
    telemetry_drop: bool = False    # stale/missing telemetry
    shed_frac: float = 0.0          # intentional load shedding
    failover: bool = False          # reroute/failover from edge to cloud


class SimBackend(Backend):
    def __init__(self, services_cfg: str, scenario: Dict[str, Any],
                 base_rps: float, seed: int = 0, noise: float = 0.05):
        with open(services_cfg) as f:
            cfg = yaml.safe_load(f)
        self.tiers = cfg["tiers"]
        self.entry = cfg["entrypoint"]
        self.async_ratio = cfg.get("async_job_ratio", 0.15)
        self.svcs: Dict[str, SvcState] = {}
        for name, s in cfg["services"].items():
            self.svcs[name] = SvcState(
                name=name, tier=s["tier"], replicas=s["replicas"],
                replica_range=s["replica_range"], service_time_ms=s["service_time_ms"],
                cap_rps_per_replica=s["cap_rps_per_replica"],
                edge_eligible=s.get("edge_eligible", False), critical=s.get("critical", False),
                deps=s.get("deps", []), is_async=s.get("async", False))
        self.base_rps = base_rps
        self.scenario = scenario or {}
        self.rng = random.Random(seed)
        self.noise = noise
        self.t = 0.0
        self._order = self._topo_order()
        self._last_tel: Telemetry | None = None
        # worker backlog integrator (seconds of accumulated delay)
        self._worker_backlog = 0.0

    # ---------- graph helpers ----------
    def _topo_order(self) -> List[str]:
        order, seen = [], set()
        def visit(n):
            if n in seen: return
            seen.add(n)
            for d in self.svcs[n].deps:
                visit(d)
            order.append(n)
        for n in self.svcs:
            visit(n)
        return order  # deps before callers

    def service_graph(self) -> Dict[str, List[str]]:
        return {n: list(s.deps) for n, s in self.svcs.items()}

    def now(self) -> float:
        return self.t

    # ---------- fault application ----------
    def _apply_faults(self):
        for s in self.svcs.values():
            # reset transient injected fields each tick (actions persist separately)
            s.dep_err = 0.0; s.dep_add_ms = 0.0; s.net_add_ms = 0.0
            s.net_loss = 0.0; s.node_down = False; s.telemetry_drop = False
        f = self.scenario.get("fault")
        if not f:
            return
        at, dur = f.get("at", 0), f.get("duration", 10**9)
        if not (at <= self.t < at + dur):
            return
        ft = f["type"]
        if ft == "node_failure":
            for s in self.svcs.values():
                if s.tier == f["tier"]:
                    s.node_down = True
        elif ft == "capacity_loss":
            self.svcs[f["service"]].cap_scale = min(self.svcs[f["service"]].cap_scale, f["frac"])
        elif ft == "net_degrade":
            for s in self.svcs.values():
                if s.tier == f["tier"]:
                    s.net_add_ms = f["add_ms"]; s.net_loss = f["loss"]
        elif ft == "contention":
            for s in self.svcs.values():
                s.cap_scale = min(s.cap_scale, f["cap_scale"])
        elif ft == "dependency":
            s = self.svcs[f["service"]]; s.dep_err = f["err"]; s.dep_add_ms = f["add_ms"]
        elif ft == "telemetry":
            self.svcs[f["service"]].telemetry_drop = (f.get("mode") == "drop")
        # planner_error handled in the experiment runner (affects planner input)

    def _current_rps(self) -> float:
        w = self.scenario.get("workload")
        rps = self.base_rps
        if w:
            if w["type"] == "step" and w["at"] <= self.t < w.get("until", 10**9):
                rps *= w["multiplier"]
            elif w["type"] == "ramp":
                if self.t <= w["start"]:
                    frac = 0.0
                elif self.t >= w["end"]:
                    frac = 1.0
                else:
                    frac = (self.t - w["start"]) / (w["end"] - w["start"])
                rps *= 1.0 + frac * (w["multiplier"] - 1.0)
        # multiplicative arrival noise (seeded) for trial variance
        rps *= max(0.1, 1.0 + self.rng.gauss(0, self.noise))
        return rps

    # ---------- capacity / station model ----------
    def _capacity(self, s: SvcState) -> float:
        if s.node_down and s.tier == "edge":
            # edge node lost: capacity gone unless failed over to cloud (reroute)
            base_repl = s.replicas if s.failover else 0
        elif s.node_down:
            base_repl = s.replicas
        else:
            base_repl = s.replicas
        if s.stuck:
            base_repl = max(0, base_repl - 1)
        cap = base_repl * s.cap_rps_per_replica * s.cap_scale * (1 + s.extra_cap_frac)
        cap += s.edge_replicas * s.cap_rps_per_replica * s.cap_scale
        if s.is_async:
            cap *= s.worker_conc
        return max(cap, 1e-6)

    def _arrivals(self, rps: float) -> Dict[str, float]:
        arr = {n: 0.0 for n in self.svcs}
        arr[self.entry] = rps
        arr["worker"] = self.async_ratio * rps if "worker" in self.svcs else 0.0
        # propagate callers -> deps in reverse topo (callers first)
        for n in reversed(self._order):
            s = self.svcs[n]
            a = arr[n]
            for d in s.deps:
                arr[d] += a  # one call per request
        # apply shedding (reduces arrival to shed service subtree, approx local)
        for n, s in self.svcs.items():
            if s.shed_frac > 0:
                arr[n] *= (1 - s.shed_frac)
        return arr

    def _station(self, s: SvcState, lam: float):
        """Return (mean_ms, var_ms2, success_rate) for one station."""
        C = self._capacity(s)
        rho = lam / C
        # failover moves an edge service to cloud: cloud network, no edge penalties
        if s.tier == "edge" and s.failover:
            net = self.tiers["cloud"]["net_ms"]
            net_loss = 0.0
        else:
            net = self.tiers[s.tier]["net_ms"] + s.net_add_ms
            net_loss = s.net_loss
        if s.node_down and s.tier == "edge" and not s.failover:
            return TIMEOUT_MS, TIMEOUT_MS**2, 0.0
        if rho < OVERLOAD_RHO:
            mean = s.service_time_ms / (1 - rho) + net + s.dep_add_ms
            var = (s.service_time_ms / (1 - rho))**2   # exponential-ish tail
            succ = (1 - s.dep_err) * (1 - net_loss)
        else:
            mean = TIMEOUT_MS
            var = (0.3 * TIMEOUT_MS)**2
            served = min(1.0, C / max(lam, 1e-6))
            succ = served * (1 - s.dep_err) * (1 - net_loss)
        return mean, var, max(0.0, min(1.0, succ))

    def step(self, dt: float) -> None:
        self.t += dt

    def snapshot(self) -> Telemetry:
        self._apply_faults()
        rps = self._current_rps()
        arr = self._arrivals(rps)
        local = {}  # name -> (mean, var, succ, util, cap)
        for n, s in self.svcs.items():
            mean, var, succ = self._station(s, arr[n])
            cap = self._capacity(s)
            util = arr[n] / cap                 # uncapped: overload shows util > 1
            local[n] = (mean, var, succ, util, cap)

        # compose end-to-end (deps first)
        e2e_mean, e2e_var, e2e_succ = {}, {}, {}
        for n in self._order:
            m, v, sc, _, _ = local[n]
            for d in self.svcs[n].deps:
                m += e2e_mean[d]; v += e2e_var[d]; sc *= e2e_succ[d]
            e2e_mean[n], e2e_var[n], e2e_succ[n] = m, v, sc

        services: Dict[str, ServiceMetrics] = {}
        for n, s in self.svcs.items():
            m, v, sc = e2e_mean[n], e2e_var[n], e2e_succ[n]
            std = math.sqrt(max(v, 0.0))
            p50 = m
            p95 = m + 1.645 * std
            p99 = m + 2.326 * std
            _, _, _, util, cap = local[n]   # util is uncapped (can exceed 1.0)
            # worker queue delay (seconds) via backlog integrator
            qd = 0.0
            if s.is_async:
                lam = arr[n]
                if util >= OVERLOAD_RHO:
                    self._worker_backlog += (lam - cap) * 1.0  # jobs piling per sec
                else:
                    self._worker_backlog = max(0.0, self._worker_backlog - cap * 0.5)
                qd = self._worker_backlog / max(cap, 1e-6)
            healthy = not (s.node_down and s.tier == "edge") and not s.stuck and sc > 0.5
            avail = sc if healthy else min(sc, 0.5)
            services[n] = ServiceMetrics(
                service=n, tier=s.tier, replicas=s.replicas, arrival_rps=arr[n],
                capacity_rps=cap, utilization=util, latency_p50_ms=p50,
                latency_p95_ms=p95, latency_p99_ms=p99, success_rate=sc,
                availability=avail, queue_delay_p95_s=qd, healthy=healthy,
                stale=s.telemetry_drop, telemetry_age_s=(999.0 if s.telemetry_drop else 0.0))

        slo_state, viol = self._eval_slos(services)
        tel = Telemetry(t=self.t, services=services, slo_state=slo_state,
                        error_budget_burn=viol)
        self._last_tel = tel
        return tel

    def _eval_slos(self, services):
        state, nviol = {}, 0
        for slo in _SLOS:
            sm = services.get(slo["service"])
            if sm is None:
                state[slo["id"]] = True; continue
            val = getattr(sm, slo["sli"])
            ok = (val < slo["target"]) if slo["op"] == "<" else (val >= slo["target"])
            state[slo["id"]] = ok
            nviol += (0 if ok else 1)
        return state, nviol / max(len(_SLOS), 1)

    # ---------- action execution ----------
    def apply(self, action) -> ExecResult:
        k = action.kind
        p = action.params
        s = self.svcs.get(action.target)
        try:
            if k == "noop":
                return ExecResult(True, k, "noop")
            if k == "scale_stateless":
                lo, hi = s.replica_range
                old = s.replicas
                s.replicas = max(lo, min(hi, s.replicas + int(p.get("delta", 1))))
                return ExecResult(True, k, f"{action.target} {old}->{s.replicas}",
                                  undo_token={"kind": k, "target": action.target, "old": old})
            if k == "set_worker_concurrency":
                old = s.worker_conc
                s.worker_conc = max(0.5, float(p.get("value", s.worker_conc * 1.5)))
                return ExecResult(True, k, f"conc {old:.2f}->{s.worker_conc:.2f}",
                                  undo_token={"kind": k, "target": action.target, "old": old})
            if k == "reroute_traffic":
                old = s.extra_cap_frac; old_fo = s.failover
                s.extra_cap_frac = min(1.0, s.extra_cap_frac + float(p.get("pct", 0.2)))
                s.failover = True     # route away from degraded/edge instance to cloud
                return ExecResult(True, k, f"reroute/failover +{p.get('pct',0.2)}",
                                  undo_token={"kind": k, "target": action.target,
                                              "old": old, "old_fo": old_fo})
            if k == "replicate_edge":
                if not s.edge_eligible:
                    return ExecResult(False, k, "not edge-eligible")
                s.edge_replicas += 1
                return ExecResult(True, k, f"edge_replicas={s.edge_replicas}",
                                  undo_token={"kind": k, "target": action.target, "old": s.edge_replicas - 1})
            if k == "restart_instance":
                was = s.stuck
                s.stuck = False
                return ExecResult(True, k, f"restarted (was_stuck={was})", duration_s=5.0)
            if k == "shed_load":
                old = s.shed_frac
                s.shed_frac = min(0.5, float(p.get("pct", 0.1)))
                return ExecResult(True, k, f"shed {s.shed_frac:.2f}",
                                  undo_token={"kind": k, "target": action.target, "old": old})
            return ExecResult(False, k, "unhandled kind")
        except Exception as e:  # pragma: no cover
            return ExecResult(False, k, f"error: {e}")

    def rollback(self, undo_token: Dict[str, Any]) -> ExecResult:
        if not undo_token:
            return ExecResult(False, "rollback", "no undo token")
        k, tgt, old = undo_token["kind"], undo_token["target"], undo_token["old"]
        s = self.svcs[tgt]
        if k == "scale_stateless": s.replicas = old
        elif k == "set_worker_concurrency": s.worker_conc = old
        elif k == "reroute_traffic":
            s.extra_cap_frac = old
            s.failover = undo_token.get("old_fo", False)
        elif k == "replicate_edge": s.edge_replicas = old
        elif k == "shed_load": s.shed_frac = old
        return ExecResult(True, "rollback", f"reverted {k} on {tgt}")

    # test hook: mark a pod stuck (used by S5/S3 style local stalls if desired)
    def mark_stuck(self, svc: str):
        self.svcs[svc].stuck = True

    def cost_proxy(self) -> float:
        """Node/replica cost proxy: sum of active replicas (+ edge replicas +
        worker concurrency uplift). Used for the efficiency/cost metric."""
        c = 0.0
        for s in self.svcs.values():
            c += s.replicas + s.edge_replicas
            if s.is_async:
                c += max(0.0, s.worker_conc - 1.0)
        return c


# SLO definitions loaded once (module-level, set by loader)
_SLOS: List[Dict[str, Any]] = []


def load_slos(slo_cfg: str):
    global _SLOS
    with open(slo_cfg) as f:
        _SLOS = yaml.safe_load(f)["slos"]
    return _SLOS
