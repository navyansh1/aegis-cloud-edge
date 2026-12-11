"""Risk estimator + utility scoring. Computes R(e,a) and U(a|e) from policy.yaml.
All risk terms are normalized to [0,1] and logged for provenance."""
from __future__ import annotations
from typing import Any, Dict
import yaml
from .catalog import Action
from .context import IncidentContext
from .detector import Incident


class RiskModel:
    def __init__(self, policy_cfg: str):
        with open(policy_cfg) as f:
            self.p = yaml.safe_load(f)
        self.w = self.p["risk_weights"]
        self.obj = self.p["objective"]

    def score(self, a: Action, ctx: IncidentContext, top: Incident) -> Action:
        meta = a.meta()
        tel = ctx.telemetry
        sm = tel.get(a.target)

        S = top.severity if top else 0.3                      # severity / error-budget
        U = 1.0 - a.confidence                                # outcome uncertainty
        if a.target in ctx.stale_services or (sm and sm.stale):
            U = min(1.0, U + 0.4)                             # stale telemetry raises U
        B = meta["base_blast"]
        # critical target inflates blast radius
        if a.target in {"frontend", "checkout", "cart"}:
            B = min(1.0, B + 0.2)
        I = meta["irreversibility"]
        C = 0.6 if meta["authz"] else 0.1                    # authorization sensitivity
        L = min(1.0, 0.3 + 0.7 * (1 - a.confidence) * S)     # expected loss if wrong

        terms = {"S": S, "U": U, "B": B, "I": I, "C": C, "L": L}
        R = (self.w["w_severity"] * S + self.w["w_uncertainty"] * U +
             self.w["w_blast"] * B + self.w["w_irreversibility"] * I +
             self.w["w_authz"] * C + self.w["w_loss"] * L)
        R = max(0.0, min(1.0, R))

        Util = (self.obj["alpha_slo"] * a.predicted_slo_benefit
                - self.obj["beta_cost"] * a.predicted_cost
                - self.obj["gamma_risk"] * R
                - self.obj["delta_delay"] * 0.1)
        a.risk = R
        a.risk_terms = terms
        a.utility = Util
        return a
