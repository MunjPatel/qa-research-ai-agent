"""Tests for the evaluation harness (eval.py)."""
from __future__ import annotations

import pandas as pd
import pytest

from eval import (
    faithfulness_score,
    structure_score,
    run_eval,
    evaluate_filing,
    _first_n_sentences,
    _tokenize,
)
from agent import ResearchNote, run_agent


class TestTokenize:
    def test_removes_stopwords(self):
        tokens = _tokenize("the company and a is")
        assert len(tokens) == 0 or all(t not in {"the", "and", "a", "is"} for t in tokens)

    def test_extracts_meaningful_tokens(self):
        tokens = _tokenize("Revenue grew 15 percent driven by iPhone sales")
        assert "revenue" in tokens
        assert "iphone" in tokens
        assert "sales" in tokens

    def test_minimum_length(self):
        tokens = _tokenize("at to on")
        assert all(len(t) >= 3 for t in tokens)


class TestFaithfulness:
    def test_perfect_overlap(self):
        """Note generated from same text should have high faithfulness."""
        text = (
            "Revenue was $50 billion, up 10%. Operating margin expanded to 25%. "
            "EPS was $3.50. Free cash flow was $15 billion."
        )
        note = run_agent(text, sector="Technology", ticker="X")
        score = faithfulness_score(note, text)
        assert score >= 0.3, f"Expected faithfulness ≥ 0.3, got {score}"

    def test_no_overlap_low_score(self):
        """Note with invented content should score lower than perfect."""
        text = "Sales were $10B. Margins improved."
        note = ResearchNote(
            metadata={"ticker": "X"},
            summary_bullets=["Quantum revenue: $999B", "Moonshot EBITDA: 99%"],
            risks=["Alien invasion risk"],
            pm_questions=[],
            comps_checklist=[],
        )
        invented_note = ResearchNote(
            metadata={"ticker": "X"},
            summary_bullets=["Revenue: $10B", "Margins improved"],
            risks=[],
            pm_questions=[],
            comps_checklist=[],
        )
        low = faithfulness_score(note, text)
        high = faithfulness_score(invented_note, text)
        assert high >= low, "Grounded note should score >= or > invented note"

    def test_range(self, aapl_note, aapl_text):
        score = faithfulness_score(aapl_note, aapl_text)
        assert 0.0 <= score <= 1.0

    def test_jpm_faithfulness_range(self, jpm_note, jpm_text):
        score = faithfulness_score(jpm_note, jpm_text)
        assert 0.0 <= score <= 1.0


class TestStructureScore:
    def test_full_note_scores_well(self, aapl_note):
        score = structure_score(aapl_note)
        assert score >= 0.5, f"Full note structure score should be ≥ 0.5, got {score}"

    def test_empty_note_scores_zero(self):
        empty = ResearchNote(
            metadata={},
            summary_bullets=[],
            risks=[],
            pm_questions=[],
            comps_checklist=[],
        )
        assert structure_score(empty) == 0.0

    def test_partial_note_between(self):
        partial = ResearchNote(
            metadata={},
            summary_bullets=["Revenue: $1B"],
            risks=["Market risk"],
            pm_questions=[],
            comps_checklist=[],
        )
        s = structure_score(partial)
        assert 0.0 < s < 1.0

    def test_range(self, jpm_note):
        score = structure_score(jpm_note)
        assert 0.0 <= score <= 1.0


class TestFirstNSentences:
    def test_returns_n_sentences(self):
        text = "First. Second. Third. Fourth. Fifth."
        result = _first_n_sentences(text, n=3)
        assert result.count(".") == 3

    def test_fewer_sentences_than_n(self):
        text = "Only one sentence."
        result = _first_n_sentences(text, n=5)
        assert "Only one sentence" in result

    def test_empty_string(self):
        assert _first_n_sentences("", n=3) == ""


class TestEvaluateFiling:
    def test_returns_filing_result(self, sample_filings):
        row = sample_filings.iloc[0]
        result = evaluate_filing(row)
        assert hasattr(result, "faithfulness")
        assert hasattr(result, "structure")
        assert hasattr(result, "faithfulness_lift")
        assert hasattr(result, "structure_lift")

    def test_faithfulness_in_range(self, sample_filings):
        for _, row in sample_filings.iterrows():
            result = evaluate_filing(row)
            assert 0.0 <= result.faithfulness <= 1.0, (
                f"Faithfulness out of range for {row['ticker']}: {result.faithfulness}"
            )

    def test_structure_in_range(self, sample_filings):
        for _, row in sample_filings.iterrows():
            result = evaluate_filing(row)
            assert 0.0 <= result.structure <= 1.0, (
                f"Structure out of range for {row['ticker']}: {result.structure}"
            )

    def test_latency_chars_positive(self, sample_filings):
        row = sample_filings.iloc[0]
        result = evaluate_filing(row)
        assert result.latency_chars > 0


class TestRunEval:
    def test_summary_keys_present(self, sample_filings):
        summary = run_eval(sample_filings)
        assert "all_mean_faithfulness" in summary
        assert "all_mean_structure" in summary
        assert "all_n" in summary

    def test_detail_records(self, sample_filings):
        summary = run_eval(sample_filings)
        assert "detail" in summary
        assert len(summary["detail"]) == len(sample_filings)

    def test_is_oos_split(self, sample_filings):
        summary = run_eval(sample_filings)
        # At least IS or OOS should be present
        has_is  = "IS_n" in summary and summary["IS_n"] > 0
        has_oos = "OOS_n" in summary and summary["OOS_n"] > 0
        assert has_is or has_oos, "Expected at least one of IS_n / OOS_n > 0"

    def test_agent_beats_baseline_on_structure(self, sample_filings):
        summary = run_eval(sample_filings)
        # Agent should always beat the first-3-sentences baseline on structure
        # (baseline has 0 risks, 0 questions, 0 comps)
        assert summary["all_mean_structure"] > summary.get("all_baseline_structure", 0), (
            "Agent structure score should exceed baseline (which has empty sections)"
        )
