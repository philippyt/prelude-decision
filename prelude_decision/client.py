from __future__ import annotations

import json
import urllib.request
from typing import Any


class SystemOneClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8009", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def decide(
        self,
        state: Any,
        questions: dict[str, dict[str, Any]],
        model: str = "prelude-9b-decision",
        return_evidence: bool = False,
        evidence_top_k: int = 3,
        return_calibration: bool = False,
        calibration_mode: str = "dynamic",
    ) -> dict[str, Any]:
        payload = {
            "state": state,
            "model": model,
            "questions": questions,
            "return_evidence": return_evidence,
            "evidence_top_k": evidence_top_k,
            "return_calibration": return_calibration,
            "calibration_mode": calibration_mode,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/systemone",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def select_tool_action(
    options: list[str],
    probs: list[float],
    tool_call_cost_ratio: float = 3.0,
) -> int:
    if not options or len(options) != len(probs):
        raise ValueError("options and probs must have equal non-zero length")
    best_idx = 0
    best_cost = float("inf")
    for i, (opt, p) in enumerate(zip(options, probs)):
        cost = (tool_call_cost_ratio if str(opt).startswith("tool_call:") else 1.0) * (1.0 - float(p))
        if cost < best_cost:
            best_cost = cost
            best_idx = i
    return best_idx


class HybridRouter:
    def __init__(
        self,
        decision_client: SystemOneClient,
        escalate_threshold: float = 0.65,
        local_model: str = "borealis2-26b-a4b",
        cloud_model: str = "frontier-cloud",
    ):
        self.client = decision_client
        self.escalate_threshold = escalate_threshold
        self.local_model = local_model
        self.cloud_model = cloud_model

    def route(self, query: str, context: str | None = None) -> dict[str, Any]:
        state = {"query": query, "context": context} if context else query
        res = self.client.decide(
            state=state,
            questions={
                "escalate": {
                    "type": "noul",
                    "instructions": "Requires frontier cloud reasoning beyond a local Norwegian model?",
                },
                "domain": {
                    "type": "choice",
                    "instructions": "Select the primary workload category.",
                    "criteria": {
                        "general_no": "General Norwegian QA, summary, or customer inquiry",
                        "legal_public": "Norwegian law, regulations, or public administration",
                        "code_math": "Complex software engineering or formal mathematics",
                        "sensitive_pii": "Contains personal or regulated data that must stay local",
                    },
                },
            },
            return_evidence=True,
            return_calibration=True,
        )
        ans = res["answers"]
        p_esc = float(ans["escalate"]["noul"])
        domain = ans["domain"]["choice"]
        use_local = domain == "sensitive_pii" or p_esc < self.escalate_threshold
        return {
            "target": self.local_model if use_local else self.cloud_model,
            "escalate_prob": p_esc,
            "domain": domain,
            "domain_confidence": ans["domain"]["confidence"],
            "evidence_spans": ans["escalate"].get("evidence_spans", []),
            "latency_ms": res["usage"]["latency_ms"],
        }
