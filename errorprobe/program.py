"""ErrorProbe paper pipeline (Algorithm 1) with Verified Episodic Memory.

Four rounds per trajectory (or Rounds 2-4 only when ``cached_round1`` supplies
already-computed MAST tags, dependency edges, and condensed trace, since Phase 1
is independent of memory ``M_{t-1}``):

  Round 1: MAST anomaly tagger + dependency graph edges (one call per chunk)
           -> deterministic backward BFS + context condensation
  Memory:  Retrieve top-k verified patterns ``P <- Retrieve(M_{t-1}, s_x, k)``
  Round 2: Strategist (proposes hypotheses using condensed trace + tags + ``P``)
  Round 3: Investigator (tool-grounded evidence per hypothesis)
  Round 4: Arbiter (verdict + confidence + ErrorSignature + guard)
  Memory:  Update ``M_t`` iff ``Verify(E) and c >= tau and novel_and_robust``
"""
from __future__ import annotations

from typing import Generator

from .common import strip_think
from .graph import (
    build_dependency_prompt,
    condense,
    effective_receptive_field,
    merge_edges,
    parse_edges,
    sequential_edges,
    structural_edges,
)
from .memory import VerifiedEpisodicMemory
from .prompts import messages
from .structure import agent_list, agent_roles, build_steps, system_description, task_step_index
from .tagger import build_tagger_prompt, chunk_steps, parse_tags
from .team import (
    build_arbiter_prompt,
    build_investigator_prompt,
    build_strategist_prompt,
    memory_candidate,
    parse_evidence,
    parse_hypotheses,
    parse_verdict,
    select_fallback,
)

METHOD_PAPER = "errorprobe_paper"
METHOD_VEM = "errorprobe_vem"

PAPER_DEFAULTS = {
    "max_hypotheses": 3,
    "chunk_chars": 12000,
    "condensed_chars": 20000,
    "include_mast_examples": False,
    "sequential_edges": "fallback",
}
STEP_CHARS = 1200

Program = Generator[list[list[dict]], list[str], dict]


def _null_doc(record: dict, calls: list[dict], raw: str | None, stage: str, **extra) -> dict:
    return {
        "predicted_agent": None,
        "predicted_step": None,
        "raw": raw,
        "calls": calls,
        "error_family": None,
        "error_reason": None,
        "confidence": None,
        "failure_stage": stage,
        **extra,
    }


def errorprobe_vem_program(
    record: dict,
    *,
    include_gt: bool = False,
    max_hypotheses: int = PAPER_DEFAULTS["max_hypotheses"],
    chunk_chars: int = PAPER_DEFAULTS["chunk_chars"],
    condensed_chars: int = PAPER_DEFAULTS["condensed_chars"],
    include_mast_examples: bool = PAPER_DEFAULTS["include_mast_examples"],
    sequential_edges_mode: str = PAPER_DEFAULTS["sequential_edges"],
    memory: VerifiedEpisodicMemory | None = None,
    update_memory: bool = True,
    cached_round1: dict | None = None,
    reuse_when_empty: bool = False,
    memory_tau: float = 0.7,
) -> Program:
    params = {
        "max_hypotheses": max_hypotheses,
        "chunk_chars": chunk_chars,
        "condensed_chars": condensed_chars,
        "include_mast_examples": include_mast_examples,
        "sequential_edges": sequential_edges_mode,
        "memory_enabled": memory is not None,
        "reused_round1": cached_round1 is not None,
    }
    calls: list[dict] = []

    steps = build_steps(record)
    n = len(steps)
    agents = agent_list(steps)
    task_step = task_step_index(steps, record.get("question", ""))

    # ── Round 1: MAST tags + dependency graph (or reuse cached Round 1) ──────
    if cached_round1 is not None:
        tags = list(cached_round1.get("tags") or [])
        edges = list((cached_round1.get("graph") or {}).get("edges") or [])
        if not edges:
            groups = [structural_edges(steps)]
            if sequential_edges_mode == "always":
                groups.append(sequential_edges(n))
            edges = merge_edges(*groups)
        for c in cached_round1.get("calls") or []:
            if c.get("role") in ("tagger", "dependency"):
                calls.append({**c, "cached": True})
    else:
        chunks = chunk_steps(steps, chunk_chars, STEP_CHARS)
        prompts = [
            messages(
                build_tagger_prompt(
                    record,
                    steps,
                    c,
                    include_gt=include_gt,
                    include_examples=include_mast_examples,
                    step_chars=STEP_CHARS,
                )
            )
            for c in chunks
        ]
        prompts += [
            messages(
                build_dependency_prompt(
                    record,
                    steps,
                    c,
                    include_gt=include_gt,
                    step_chars=STEP_CHARS,
                )
            )
            for c in chunks
        ]
        raws = [strip_think(r) for r in (yield prompts)]

        tags = []
        llm_edges: list[dict] = []
        for k, (lo, hi) in enumerate(chunks):
            parsed = parse_tags(raws[k], lo, hi)
            calls.append({
                "role": "tagger",
                "chunk": k,
                "steps": [lo, hi],
                "parsed": parsed is not None,
                "response": raws[k],
            })
            for t in parsed or []:
                tags.append({**t, "chunk": k})
        for k, (lo, hi) in enumerate(chunks):
            raw = raws[len(chunks) + k]
            parsed = parse_edges(raw, lo, hi, n)
            calls.append({
                "role": "dependency",
                "chunk": k,
                "steps": [lo, hi],
                "parsed": parsed is not None,
                "response": raw,
            })
            llm_edges += parsed or []

        groups = [llm_edges, structural_edges(steps)]
        if sequential_edges_mode == "always":
            groups.append(sequential_edges(n))
        edges = merge_edges(*groups)

    # ── Backward tracing & condensation (deterministic) ──────────────────────
    erf, depth, floor_applied = effective_receptive_field(edges, n, task_step=task_step)
    condensed = condense(
        steps,
        erf,
        depth,
        tags,
        task_step=task_step,
        condensed_chars=condensed_chars,
    )
    erf_doc = {
        "steps": condensed["kept"],
        "depth": {str(k): v for k, v in sorted(depth.items())},
        "floor_applied": floor_applied,
        "masked": condensed["masked"],
        "chars": condensed["chars"],
        "step_chars": condensed["step_chars"],
    }

    # ── Algorithm 1 Line 2: Retrieve top-k patterns from Verified Memory ─────
    retrieved_patterns: list[dict] = []
    mem_size_before = len(memory) if memory is not None else 0
    if memory is not None:
        query_sig = memory.build_query(record, steps, tags, kept_indices=condensed["kept"])
        retrieved_patterns = memory.retrieve(query_sig)

    base = {
        "structure": [s.to_doc() for s in steps],
        "tags": tags,
        "graph": {"edges": edges, "n_steps": n},
        "erf": erf_doc,
        "paper_params": params,
        "retrieved_patterns": retrieved_patterns,
        "memory_size_before": mem_size_before,
    }

    # Optional exact-parity acceleration: if no patterns were retrieved, the
    # Strategist/Investigator/Arbiter prompts are byte-identical to the cached
    # memory-off run, so we can reuse its Rounds 2-4 output and still update M_t.
    if reuse_when_empty and cached_round1 is not None and not retrieved_patterns:
        cand = cached_round1.get("memory_candidate")
        committed = False
        if memory is not None and update_memory:
            committed = memory.update(
                cand,
                source_id=record["id"],
                reason=str(cached_round1.get("error_reason") or ""),
            )
        reused_calls = [{**c, "cached": True} for c in (cached_round1.get("calls") or [])]
        return {
            "predicted_agent": cached_round1.get("predicted_agent"),
            "predicted_step": cached_round1.get("predicted_step"),
            "raw": cached_round1.get("raw"),
            "calls": reused_calls,
            "error_family": cached_round1.get("error_family"),
            "error_reason": cached_round1.get("error_reason"),
            "confidence": cached_round1.get("confidence"),
            "hypotheses": cached_round1.get("hypotheses") or [],
            "evidence": cached_round1.get("evidence") or [],
            "verdict": cached_round1.get("verdict"),
            "arbiter_saw_only_inconclusive": cached_round1.get("arbiter_saw_only_inconclusive"),
            "memory_candidate": cand,
            "memory_committed": committed,
            "memory_size_after": len(memory) if memory is not None else 0,
            **base,
            "failure_stage": cached_round1.get("failure_stage"),
        }

    # ── Round 2: Strategist (with retrieved verified patterns) ───────────────
    prompt = build_strategist_prompt(
        record,
        steps,
        condensed["text"],
        tags,
        agents,
        retrieved_patterns=retrieved_patterns,
        include_gt=include_gt,
        max_hypotheses=max_hypotheses,
        system_text=system_description(record),
        roles=agent_roles(record, steps),
    )
    raw_strategist = strip_think((yield [messages(prompt)])[0])
    hypotheses = parse_hypotheses(raw_strategist, steps, agents, max_hypotheses)
    calls.append({
        "role": "strategist",
        "parsed": hypotheses is not None,
        "n_retrieved": len(retrieved_patterns),
        "response": raw_strategist,
    })
    if not hypotheses:
        if memory is not None and update_memory:
            memory.update(None, source_id=record["id"])
        return _null_doc(
            record,
            calls,
            raw_strategist,
            "strategist",
            hypotheses=[],
            evidence=[],
            verdict=None,
            arbiter_saw_only_inconclusive=None,
            memory_candidate=None,
            memory_committed=False,
            memory_size_after=len(memory) if memory is not None else 0,
            **base,
        )

    # ── Round 3: Investigator (one call per hypothesis) ──────────────────────
    inv_prompts = [
        messages(
            build_investigator_prompt(
                record, steps, edges, h, include_gt=include_gt, step_chars=STEP_CHARS
            )
        )
        for h in hypotheses
    ]
    raws = [strip_think(r) for r in (yield inv_prompts)]
    evidence = []
    for j, (h, raw) in enumerate(zip(hypotheses, raws)):
        ev = parse_evidence(raw, h["tool"])
        evidence.append(ev)
        calls.append({
            "role": "investigator",
            "hypothesis": j,
            "tool": h["tool"],
            "parsed": not ev["parse_error"],
            "response": raw,
        })

    # ── Round 4: Arbiter ─────────────────────────────────────────────────────
    arb_prompt, only_inconclusive = build_arbiter_prompt(
        record, steps, agents, hypotheses, evidence, include_gt=include_gt
    )
    raw_arbiter = strip_think((yield [messages(arb_prompt)])[0])
    verdict = parse_verdict(raw_arbiter, steps, agents)
    calls.append({
        "role": "arbiter",
        "parsed": verdict is not None,
        "response": raw_arbiter,
    })

    failure_stage = None
    if verdict is None:
        j = select_fallback(hypotheses, evidence)
        h = hypotheses[j]
        verdict = {
            "agent": h["agent"],
            "agent_fixed": h["agent_fixed"],
            "step": h["step"],
            "mode": h["mode"],
            "confidence": evidence[j]["confidence"],
            "reason": h["rationale"],
            "chosen_hypothesis": j,
            "novel_and_robust": False,
            "signature": {
                "tool": "unknown",
                "api": "default",
                "arg_schema": [],
                "context_slots": [],
                "err_family": h["mode"],
            },
            "guard": "",
            "fallback": True,
        }
        failure_stage = "arbiter"

    chosen = verdict["chosen_hypothesis"]
    chosen_evidence = evidence[chosen] if 0 <= chosen < len(evidence) else None
    cand = memory_candidate(verdict, chosen_evidence, tau=memory_tau)

    # ── Algorithm 1 Lines 8-12: Verified-Before-Write update ─────────────────
    committed = False
    if memory is not None and update_memory:
        committed = memory.update(cand, source_id=record["id"], reason=verdict.get("reason", ""))

    return {
        "predicted_agent": verdict["agent"],
        "predicted_step": verdict["step"],
        "raw": raw_arbiter,
        "calls": calls,
        "error_family": verdict["mode"],
        "error_reason": verdict["reason"],
        "confidence": verdict["confidence"],
        "hypotheses": hypotheses,
        "evidence": evidence,
        "verdict": verdict,
        "arbiter_saw_only_inconclusive": only_inconclusive,
        "memory_candidate": cand,
        "memory_committed": committed,
        "memory_size_after": len(memory) if memory is not None else 0,
        **base,
        "failure_stage": failure_stage,
    }
