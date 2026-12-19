"""Deterministic keyless backend for end-to-end smoke tests & unit tests."""
from __future__ import annotations

import json


class DummyBackend:
    """Emits valid role-appropriate JSON for every ErrorProbe round."""

    prefers_streaming = False

    def __init__(self, **_ignored) -> None:
        self.request_params = {"backend": "dummy"}
        self.calls = 0

    def generate(self, message_lists: list[list[dict]]) -> list[str]:
        out: list[str] = []
        for msgs in message_lists:
            self.calls += 1
            prompt = msgs[-1]["content"] if msgs else ""
            out.append(self._reply(prompt))
        return out

    def _reply(self, prompt: str) -> str:
        if "You map information flow" in prompt:
            return json.dumps({
                "edges": [{"from": 0, "to": 1, "kind": "cites", "why": "uses step 0"}]
            })
        if "You annotate one failed multi-agent run with the MAST failure taxonomy" in prompt:
            return json.dumps({
                "tags": [{
                    "step": 1,
                    "mode": "incorrect_verification",
                    "severity": 0.9,
                    "evidence": "Step 1 accepted an unverified value.",
                }],
                "summary": "Unverified step 1.",
            })
        if "Your job is to propose hypotheses" in prompt:
            return json.dumps({
                "hypotheses": [{
                    "step": 1,
                    "agent": "Orchestrator",
                    "mode": "incorrect_verification",
                    "rationale": "Step 1 failed to verify intermediate output.",
                    "tool": "logic_probe",
                    "check": "Verify step 1 against task constraints.",
                    "related_steps": [0, 1],
                }]
            })
        if "You are the investigator" in prompt or "logic_probe" in prompt and '"preconditions"' in prompt:
            return json.dumps({
                "tool": "logic_probe",
                "preconditions": [{"condition": "Task constraint holds", "source_steps": [0], "holds": True, "evidence": "Stated in step 0"}],
                "postconditions": [{"condition": "Output verified", "used_by_steps": [1], "holds": False, "evidence": "No verification check"}],
                "discrepancy": "Step 1 skipped verification of the result.",
                "supports_hypothesis": True,
                "conclusive": True,
                "confidence": 0.85,
            })
        if "You are the arbiter" in prompt:
            return json.dumps({
                "agent": "Orchestrator",
                "step": 1,
                "mode": "incorrect_verification",
                "confidence": 0.85,
                "reason": "Step 1 failed to verify output before proceeding.",
                "chosen_hypothesis": 0,
                "novel_and_robust": True,
                "signature": {
                    "mast_mode": "incorrect_verification",
                    "tool": "logic_probe",
                    "args": ["verification", "output"],
                    "context": ["Orchestrator", "multi-agent"],
                },
                "guard": "Verify intermediate agent outputs against task constraints before accepting them.",
            })
        return json.dumps({"tags": [], "edges": []})
