"""Verified Episodic Memory (VEM) for ErrorProbe.

Faithful implementation of Section 4.4, Algorithm 1, Equations 2-3, and
Table 3 of "Towards Self-Improving Error Diagnosis in Multi-Agent Systems"
(Li et al., ACL Findings 2026, arXiv:2604.17658), aligned with the vendored
ErrorSignature & RFI-Delta schema in ``vendored/ERRORPROBE/core/``.

Key paper mechanisms preserved:
  - Strict Verification Gate (Eq. 2): commits an entry iff
    ``Verify(E_t) and c_t >= tau and novel_and_robust`` (default ``tau = 0.7``).
  - Structured ErrorSignature ``s_e``: MAST ``err_family``, ``tool``, ``api``,
    ``arg_schema``, and ``context_slots``.
  - Relevance Scoring (Eq. 3): ``S(x, e) = Sim(s_x, s_e) * S_RFI(e)``, where
    ``Sim`` requires exact match on the MAST failure mode tag and computes a
    weighted overlap over signature fields.
  - Cold-start Similarity Threshold (Section 4.4): ``tau_ret = 0.75``; if no
    entry meets ``Sim(s_x, s_e) >= tau_ret``, retrieval returns ``[]`` so the
    Strategist defaults to first-principles reasoning.
  - Top-k retrieval: ``k = 5`` (Table 3).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .structure import Step
from .team import default_tool

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(items: Iterable[str]) -> set[str]:
    toks: set[str] = set()
    for item in items:
        if not item:
            continue
        for tok in _TOKEN_RE.findall(str(item).lower()):
            if len(tok) >= 2:
                toks.add(tok)
    return toks


@dataclass
class QuerySignature:
    """Signature ``s_x`` extracted from Round 1 (MAST tags + trace structure)."""

    candidate_modes: set[str]
    tools: set[str]
    apis: set[str]
    arg_tokens: set[str]
    context_tokens: set[str]


@dataclass
class MemoryEntry:
    """One verified episodic memory entry ``e = <s_e, v_e, sigma_e>``."""

    key: str
    err_family: str
    tool: str
    api: str
    arg_schema: list[str]
    context_slots: list[str]
    guard: str
    reason: str
    impact: float
    frequency: int = 1
    delta: float = 1.0
    created_step: int = 0
    last_step: int = 0
    source_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryEntry":
        return cls(**data)


@dataclass
class VEMConfig:
    """Hyperparameters from ErrorProbe Paper Section 4.4 & Table 3."""

    top_k: int = 5
    tau: float = 0.70              # Verification gate confidence threshold (Table 3)
    tau_ret: float = 0.75          # Strict similarity threshold (Section 4.4)
    alpha: float = 0.60            # Hybrid retrieval weight (Table 3)
    recency_decay: float = 0.98    # Per-stream-step recency decay
    max_entries: int = 200         # Eviction cap (kSE / lowest RFI-Delta)


class VerifiedEpisodicMemory:
    """Mutable verified episodic memory ``M_t`` with VBW gate & RFI-Delta retrieval."""

    def __init__(self, config: VEMConfig | None = None) -> None:
        self.config = config or VEMConfig()
        self.entries: dict[str, MemoryEntry] = {}
        self.stream_step: int = 0

    def __len__(self) -> int:
        return len(self.entries)

    # ── Query signature construction (no extra LLM calls) ────────────────────

    @staticmethod
    def build_query(
        record: dict,
        steps: list[Step],
        tags: list[dict],
        kept_indices: list[int] | None = None,
    ) -> QuerySignature:
        candidate_modes = {
            str(t.get("mode", "")).strip().lower()
            for t in (tags or [])
            if t.get("mode")
        }
        kept_set = set(kept_indices) if kept_indices is not None else {s.index for s in steps}
        active_steps = [s for s in steps if s.index in kept_set] or steps

        tools: set[str] = set()
        for s in active_steps:
            tools.add(default_tool(s).lower())
            tools.add(str(s.action).lower())

        arg_sources = [str(t.get("evidence", "")) for t in (tags or [])]
        arg_sources.append(str(record.get("question", ""))[:400])
        for s in active_steps:
            arg_sources.append(str(s.action))

        ctx_sources = [str(s.agent) for s in steps if s.agent]
        if record.get("system_prompt") and isinstance(record["system_prompt"], dict):
            ctx_sources.extend(str(k) for k in record["system_prompt"].keys())

        return QuerySignature(
            candidate_modes=candidate_modes,
            tools=tools,
            apis={"default"} | tools,
            arg_tokens=_tokenize(arg_sources),
            context_tokens=_tokenize(ctx_sources),
        )

    # ── Structural similarity Sim(s_x, s_e) & Quality Score S_RFI(e) ─────────

    def compute_similarity(self, query: QuerySignature, entry: MemoryEntry) -> float:
        """Weighted match over signature fields (exact match on MAST tag required)."""
        # Paper Sec. 4.4 & vendored epm_manager.py:161: family match is mandatory.
        if entry.err_family.lower() not in query.candidate_modes:
            return 0.0

        e_tool = (entry.tool or "unknown").strip().lower()
        if e_tool in query.tools or any(t in e_tool or e_tool in t for t in query.tools):
            tool_match = 1.0
        elif e_tool in ("unknown", "default", ""):
            tool_match = 0.5
        else:
            tool_match = 0.0

        e_api = (entry.api or "default").strip().lower()
        api_match = 1.0 if e_api in query.apis else 0.0

        e_arg_toks = _tokenize(entry.arg_schema)
        if e_arg_toks and query.arg_tokens:
            arg_sim = len(e_arg_toks & query.arg_tokens) / max(len(e_arg_toks), 1)
        else:
            arg_sim = 0.0

        e_ctx_toks = _tokenize(entry.context_slots)
        if e_ctx_toks and query.context_tokens:
            ctx_sim = len(e_ctx_toks & query.context_tokens) / max(len(e_ctx_toks), 1)
        else:
            ctx_sim = 0.0

        return (
            0.35 * 1.0          # Exact MAST failure-mode match (verified above)
            + 0.25 * tool_match
            + 0.15 * api_match
            + 0.125 * arg_sim
            + 0.125 * ctx_sim
        )

    def compute_rfi(self, entry: MemoryEntry) -> float:
        """Quality-weighted RFI-Delta composite score ``S_RFI(e)``."""
        age = max(0, self.stream_step - entry.last_step)
        recency = self.config.recency_decay ** age
        freq = min(1.0, math.log1p(entry.frequency) / math.log1p(10.0))
        impact = max(0.0, min(1.0, float(entry.impact)))
        delta = max(0.0, min(1.0, float(entry.delta)))
        return 0.30 * recency + 0.25 * freq + 0.35 * impact + 0.10 * delta

    def retrieve(
        self,
        query: QuerySignature,
        k: int | None = None,
    ) -> list[dict]:
        """Retrieve top-k verified patterns satisfying ``Sim(s_x, s_e) >= tau_ret``."""
        if not self.entries or not query.candidate_modes:
            return []
        top_k = k if k is not None else self.config.top_k

        scored: list[tuple[float, float, float, MemoryEntry]] = []
        for entry in self.entries.values():
            sim = self.compute_similarity(query, entry)
            if sim < self.config.tau_ret:
                continue
            rfi = self.compute_rfi(entry)
            # Eq. 3: S(x, e) = Sim(s_x, s_e) * S_RFI(e)
            rel = sim * rfi
            scored.append((rel, sim, rfi, entry))

        if not scored:
            return []

        scored.sort(key=lambda t: (t[0], t[1], t[3].impact), reverse=True)
        results: list[dict] = []
        for rel, sim, rfi, entry in scored[:top_k]:
            entry.frequency += 1
            entry.last_step = self.stream_step
            results.append({
                "mode": entry.err_family,
                "err_family": entry.err_family,
                "guard": entry.guard,
                "tool": entry.tool,
                "score": round(rel, 4),
                "sim": round(sim, 4),
                "rfi": round(rfi, 4),
                "source_id": entry.source_id,
            })
        return results

    # ── Strict Verification Gate & Commit (Eq. 2, Algorithm 1 lines 8-12) ────

    def passes_gate(self, memory_candidate: dict | None) -> bool:
        """Verified-Before-Write gate: ``Verify(E_t) and c_t >= tau and novel_and_robust``."""
        if not memory_candidate:
            return False
        verified = bool(memory_candidate.get("verified"))
        conf = float(memory_candidate.get("confidence") or 0.0)
        novel = bool(memory_candidate.get("novel_and_robust"))
        guard = str(memory_candidate.get("guard") or "").strip()
        return verified and (conf >= self.config.tau) and novel and bool(guard)

    def update(self, memory_candidate: dict | None, *, source_id: str = "", reason: str = "") -> bool:
        """Advance stream step and commit candidate if it passes the VBW gate."""
        self.stream_step += 1
        if not self.passes_gate(memory_candidate):
            return False

        sig = memory_candidate.get("signature") or {}
        err_family = str(sig.get("err_family") or "unknown").strip().lower()
        tool = str(sig.get("tool") or "unknown").strip().lower()
        api = str(sig.get("api") or "default").strip().lower()
        arg_schema = [str(x) for x in (sig.get("arg_schema") or []) if x]
        context_slots = [str(x) for x in (sig.get("context_slots") or []) if x]
        guard = str(memory_candidate.get("guard") or "").strip()
        conf = float(memory_candidate.get("confidence") or 0.0)

        norm_guard = " ".join(guard.lower().split())[:120]
        key = f"{err_family}|{tool}|{api}|{norm_guard}"

        if key in self.entries:
            existing = self.entries[key]
            existing.frequency += 1
            existing.last_step = self.stream_step
            if conf > existing.impact:
                existing.impact = conf
                existing.guard = guard
            return True

        if len(self.entries) >= self.config.max_entries:
            worst_key = min(self.entries.keys(), key=lambda k: self.compute_rfi(self.entries[k]))
            del self.entries[worst_key]

        self.entries[key] = MemoryEntry(
            key=key,
            err_family=err_family,
            tool=tool,
            api=api,
            arg_schema=arg_schema,
            context_slots=context_slots,
            guard=guard,
            reason=str(reason or "")[:300],
            impact=conf,
            frequency=1,
            delta=1.0,
            created_step=self.stream_step,
            last_step=self.stream_step,
            source_id=str(source_id),
        )
        return True

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "stream_step": self.stream_step,
            "count": len(self.entries),
            "entries": [e.to_dict() for e in self.entries.values()],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, config_override: VEMConfig | None = None) -> "VerifiedEpisodicMemory":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = config_override or VEMConfig(**payload.get("config", {}))
        mem = cls(cfg)
        mem.stream_step = int(payload.get("stream_step", 0))
        for item in payload.get("entries", []):
            entry = MemoryEntry.from_dict(item)
            mem.entries[entry.key] = entry
        return mem
