"""Standalone ErrorProbe + Verified Episodic Memory reproduction.

Implements the paper pipeline of "Towards Self-Improving Error Diagnosis in
Multi-Agent Systems" (Li et al., ACL Findings 2026, arXiv:2604.17658):
  1. MAST-guided structural decomposition & step-level anomaly tagging
  2. Symptom-driven backward dependency tracing & context condensation
  3. Multi-agent diagnosis team (Strategist, Investigator, Arbiter)
  4. Verified Episodic Memory (VEM) with strict verification gate & RFI-Delta retrieval
"""
from __future__ import annotations

__version__ = "1.0.0"
