"""Evaluation harness for the Research AI Agent.

Metrics:
  faithfulness_score  : fraction of non-trivial agent tokens grounded in source text
  structure_score     : fraction of required output sections present and non-empty
  latency_chars       : chars processed (proxy for throughput)
  latency_ms          : wall-clock milliseconds

Baselines:
  "first_n"           : naive first-N-sentences baseline
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import List, Dict, Any

import pandas as pd

from agent import ResearchNote, run_agent
from config import (
    MAX_BULLETS,
    STRUCTURE_PASS_THRESH,
    FAITHFULNESS_PASS_THRESH,
)

# ── Stop-words (simple English list) ─────────────────────────────────────────
_STOP = frozenset(
    "a an the and or but of in on at to for with by from is are was were be been "
    "being have has had do does did will would could should may might shall not no "
    "it its this that these those i we you he she they them us our your his her their "
    "which who what how when where why as if then than so very also just only but".split()
)

_REQUIRED_SECTIONS = ["summary_bullets", "risks", "pm_questions", "comps_checklist"]
_MIN_ITEMS = {"summary_bullets": 1, "risks": 1, "pm_questions": 1, "comps_checklist": 1}


# ── Token helpers ─────────────────────────────────────────────────────────────

def _tokenize(text: str) -> set:
    """Lowercase alpha-numeric tokens, filtered by stop-words, min length 3."""
    return {
        t for t in re.findall(r"[a-z0-9][a-z0-9]+", text.lower())
        if t not in _STOP and len(t) >= 3
    }


def _number_tokens(text: str) -> set:
    """Extract numeric patterns (dollar amounts, percentages, integers)."""
    return set(re.findall(r"\d[\d,\.]*%?", text))


# ── Faithfulness ─────────────────────────────────────────────────────────────

def faithfulness_score(note: ResearchNote, source_text: str) -> float:
    """
    Fraction of content tokens in agent output that also appear in source text.

    Measures: for each bullet in summary_bullets, what fraction of its
    meaningful tokens can be found (or approximated) in the source?

    Score = (intersection tokens) / (total unique agent tokens)
    Returns 0.0 if no agent tokens.
    """
    source_tokens = _tokenize(source_text)
    source_numbers = _number_tokens(source_text)

    # Collect all text from the structured output
    agent_texts = (
        note.summary_bullets
        + note.risks
    )
    agent_text_combined = " ".join(agent_texts)
    agent_tokens = _tokenize(agent_text_combined)
    agent_numbers = _number_tokens(agent_text_combined)

    if not agent_tokens and not agent_numbers:
        return 0.0

    # Word-token overlap
    matched_words = agent_tokens & source_tokens

    # Number overlap: count matched numeric patterns separately
    matched_nums = sum(
        1 for num in agent_numbers
        if num in source_numbers or any(num in s for s in source_numbers)
    )

    # Combined denominator prevents score > 1
    total = len(agent_tokens) + len(agent_numbers)
    matched_total = len(matched_words) + matched_nums

    return round(min(1.0, matched_total / max(1, total)), 4)


# ── Structure completeness ────────────────────────────────────────────────────

def structure_score(note: ResearchNote) -> float:
    """
    Score 0–1 based on:
      0.4 → all 4 sections present and non-empty
      0.6 → section item counts meet minimum thresholds
    """
    section_scores = []
    for section in _REQUIRED_SECTIONS:
        items = getattr(note, section, [])
        present = len(items) >= _MIN_ITEMS.get(section, 1)
        section_scores.append(1.0 if present else 0.0)

    presence = sum(section_scores) / len(_REQUIRED_SECTIONS)

    # bonus: check that summary_bullets has at least 2 items
    depth_bonus = 0.0
    if len(note.summary_bullets) >= 2:
        depth_bonus += 0.15
    if len(note.risks) >= 2:
        depth_bonus += 0.15
    if len(note.pm_questions) >= 3:
        depth_bonus += 0.10
    if len(note.comps_checklist) >= 4:
        depth_bonus += 0.10

    return round(min(1.0, presence * 0.5 + depth_bonus), 4)


# ── Baseline: first-N sentences ───────────────────────────────────────────────

def _first_n_sentences(text: str, n: int = 3) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:n])


@dataclass
class FilingResult:
    filing_id: str
    ticker: str
    split: str
    faithfulness: float
    structure: float
    latency_chars: int
    latency_ms: float
    baseline_faithfulness: float
    baseline_structure: float
    faithfulness_lift: float
    structure_lift: float
    faith_pass: bool
    struct_pass: bool


def evaluate_filing(row: pd.Series) -> FilingResult:
    """Run agent + baseline on one filing row; return FilingResult."""
    text = row["text"]
    ticker = row.get("ticker", "?")
    sector = row.get("sector", "Unknown")
    event = row.get("event", "earnings")
    period = row.get("period", "")
    filing_id = row.get("id", ticker)
    split = row.get("split", "IS")

    # Agent
    note = run_agent(text, ticker=ticker, sector=sector,
                     event=event, period=period, filing_id=filing_id)
    faith = faithfulness_score(note, text)
    struct = structure_score(note)

    # Naive baseline: first 3 sentences as "summary" only
    t0 = time.perf_counter()
    baseline_text = _first_n_sentences(text, n=3)
    baseline_ms = (time.perf_counter() - t0) * 1000
    baseline_note = ResearchNote(
        metadata=note.metadata,
        summary_bullets=[baseline_text],
        risks=[],
        pm_questions=[],
        comps_checklist=[],
        latency_chars=len(baseline_text),
        latency_ms=round(baseline_ms, 3),
    )
    b_faith = faithfulness_score(baseline_note, text)
    b_struct = structure_score(baseline_note)

    return FilingResult(
        filing_id=filing_id,
        ticker=ticker,
        split=split,
        faithfulness=faith,
        structure=struct,
        latency_chars=note.latency_chars,
        latency_ms=note.latency_ms,
        baseline_faithfulness=b_faith,
        baseline_structure=b_struct,
        faithfulness_lift=round(faith - b_faith, 4),
        structure_lift=round(struct - b_struct, 4),
        faith_pass=faith >= FAITHFULNESS_PASS_THRESH,
        struct_pass=struct >= STRUCTURE_PASS_THRESH,
    )


def run_eval(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run evaluation on all filings; return summary dict with IS/OOS breakdown.
    """
    results = [evaluate_filing(row) for _, row in df.iterrows()]

    all_df = pd.DataFrame([r.__dict__ for r in results])
    is_df  = all_df[all_df["split"] == "IS"]
    oos_df = all_df[all_df["split"] == "OOS"]

    def _agg(sub: pd.DataFrame, label: str) -> Dict:
        if sub.empty:
            return {}
        return {
            f"{label}_n": len(sub),
            f"{label}_mean_faithfulness": round(sub["faithfulness"].mean(), 4),
            f"{label}_mean_structure":    round(sub["structure"].mean(), 4),
            f"{label}_mean_latency_ms":   round(sub["latency_ms"].mean(), 3),
            f"{label}_mean_latency_chars":int(sub["latency_chars"].mean()),
            f"{label}_faith_lift":        round(sub["faithfulness_lift"].mean(), 4),
            f"{label}_struct_lift":       round(sub["structure_lift"].mean(), 4),
            f"{label}_faith_pass_rate":   round(sub["faith_pass"].mean(), 4),
            f"{label}_struct_pass_rate":  round(sub["struct_pass"].mean(), 4),
        }

    summary = {
        **_agg(all_df, "all"),
        **_agg(is_df, "IS"),
        **_agg(oos_df, "OOS"),
        "detail": all_df.to_dict(orient="records"),
    }
    return summary
