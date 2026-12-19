"""Unit & end-to-end keyless smoke test for ErrorProbe + Verified Episodic Memory."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from errorprobe.backends.dummy import DummyBackend
from errorprobe.common import load_records
from errorprobe.memory import VEMConfig, VerifiedEpisodicMemory
from errorprobe.program import errorprobe_vem_program
from errorprobe.runner import run_sequential


def test_vem_gate_and_retrieval():
    mem = VerifiedEpisodicMemory(VEMConfig(top_k=5, tau=0.70, tau_ret=0.75))

    # Gate rejects unverified or low-confidence candidates
    bad_low_conf = {
        "verified": True,
        "confidence": 0.50,
        "novel_and_robust": True,
        "signature": {"err_family": "incorrect_verification", "tool": "logic_probe", "api": "default", "arg_schema": ["output"], "context_slots": ["Orchestrator"]},
        "guard": "Always verify output.",
    }
    assert not mem.update(bad_low_conf, source_id="0")
    assert len(mem) == 0

    bad_unverified = {**bad_low_conf, "verified": False, "confidence": 0.90}
    assert not mem.update(bad_unverified, source_id="1")
    assert len(mem) == 0

    # Gate accepts verified, high-confidence, novel_and_robust candidate
    good = {**bad_low_conf, "confidence": 0.85}
    assert mem.update(good, source_id="2")
    assert len(mem) == 1

    # Retrieval requires exact MAST tag match and Sim >= tau_ret (0.75)
    from errorprobe.memory import QuerySignature
    q_miss = QuerySignature(
        candidate_modes={"step_repetition"},
        tools={"logic_probe"},
        apis={"default"},
        arg_tokens={"output"},
        context_tokens={"orchestrator"},
    )
    assert mem.retrieve(q_miss) == []

    q_hit = QuerySignature(
        candidate_modes={"incorrect_verification"},
        tools={"logic_probe"},
        apis={"default"},
        arg_tokens={"output"},
        context_tokens={"orchestrator"},
    )
    hits = mem.retrieve(q_hit)
    assert len(hits) == 1
    assert hits[0]["mode"] == "incorrect_verification"
    assert hits[0]["sim"] >= 0.75

    # Round-trip save/load
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mem.json"
        mem.save(p)
        mem2 = VerifiedEpisodicMemory.load(p)
        assert len(mem2) == 1
        assert mem2.stream_step == mem.stream_step


def test_e2e_stream_with_dummy_backend():
    repo = Path(__file__).resolve().parents[1]
    records = load_records(repo / "data" / "ww" / "algorithm-generated")[:3]
    assert len(records) == 3

    mem = VerifiedEpisodicMemory(VEMConfig(top_k=5, tau=0.70, tau_ret=0.75))
    backend = DummyBackend()
    results = []

    def on_done(rec, pred):
        results.append((rec["id"], pred))

    run_sequential(
        records,
        lambda r: errorprobe_vem_program(r, include_gt=False, max_hypotheses=1, memory=mem, update_memory=True),
        backend,
        on_done,
        progress=False,
    )

    assert len(results) == 3
    # Trajectory 0 starts cold (empty memory) and commits 1 verified entry
    assert results[0][1]["memory_size_before"] == 0
    assert results[0][1]["memory_committed"] is True
    assert results[0][1]["memory_size_after"] == 1
    # Trajectory 1 sees memory_size_before == 1 and retrieves the verified pattern
    assert results[1][1]["memory_size_before"] == 1
    assert len(results[1][1]["retrieved_patterns"]) == 1
    assert results[1][1]["predicted_step"] == 1


if __name__ == "__main__":
    test_vem_gate_and_retrieval()
    test_e2e_stream_with_dummy_backend()
    print("ALL VEM TESTS PASSED!")
