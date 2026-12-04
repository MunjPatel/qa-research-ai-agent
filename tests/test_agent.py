"""Tests for the deterministic agent (agent.py)."""
from __future__ import annotations

import pytest
from agent import run_agent, ResearchNote, _extract_metrics, _extract_risks


class TestExtractMetrics:
    def test_extracts_revenue_figure(self, aapl_text):
        bullets = _extract_metrics(aapl_text)
        assert any("94" in b or "Revenue" in b for b in bullets), (
            "Should extract AAPL $94.9B revenue figure"
        )

    def test_extracts_growth_rate(self, aapl_text):
        bullets = _extract_metrics(aapl_text)
        assert any("%" in b for b in bullets), "Should extract at least one growth rate"

    def test_max_bullets_respected(self, aapl_text):
        from config import MAX_BULLETS
        bullets = _extract_metrics(aapl_text)
        assert len(bullets) <= MAX_BULLETS

    def test_no_empty_bullets(self, aapl_text):
        bullets = _extract_metrics(aapl_text)
        assert all(b.strip() for b in bullets), "No empty bullet strings"


class TestExtractRisks:
    def test_fx_risk_identified(self, aapl_text):
        risks = _extract_risks(aapl_text)
        assert any("FX" in r or "currency" in r.lower() or "foreign" in r.lower()
                   for r in risks), "Should identify FX risk in AAPL text"

    def test_china_risk_identified(self, aapl_text):
        risks = _extract_risks(aapl_text)
        assert any("China" in r or "Taiwan" in r for r in risks), (
            "Should identify China/Taiwan risk"
        )

    def test_credit_risk_in_jpm(self, jpm_text):
        risks = _extract_risks(jpm_text)
        assert any("credit" in r.lower() or "charge" in r.lower() for r in risks), (
            "Should identify credit risk in JPM text"
        )

    def test_max_risks_respected(self, aapl_text):
        from config import MAX_RISKS
        risks = _extract_risks(aapl_text)
        assert len(risks) <= MAX_RISKS


class TestRunAgent:
    def test_returns_research_note(self, aapl_note):
        assert isinstance(aapl_note, ResearchNote)

    def test_all_sections_populated(self, aapl_note):
        assert len(aapl_note.summary_bullets) >= 1, "summary_bullets should be non-empty"
        assert len(aapl_note.risks) >= 1, "risks should be non-empty"
        assert len(aapl_note.pm_questions) >= 1, "pm_questions should be non-empty"
        assert len(aapl_note.comps_checklist) >= 1, "comps_checklist should be non-empty"

    def test_metadata_fields(self, aapl_note):
        assert aapl_note.metadata["ticker"] == "AAPL"
        assert aapl_note.metadata["sector"] == "Technology"

    def test_latency_recorded(self, aapl_note):
        assert aapl_note.latency_chars > 0
        assert aapl_note.latency_ms >= 0.0

    def test_as_markdown_contains_ticker(self, aapl_note):
        md = aapl_note.as_markdown()
        assert "AAPL" in md

    def test_as_markdown_has_all_sections(self, aapl_note):
        md = aapl_note.as_markdown()
        assert "## Summary Bullets" in md
        assert "## Risk Factors" in md
        assert "## Questions for PM" in md
        assert "## Comps Checklist" in md

    def test_tech_sector_questions(self, aapl_note):
        # Technology-specific PM questions should mention cloud or margin
        joined = " ".join(aapl_note.pm_questions).lower()
        assert any(w in joined for w in ["cloud", "margin", "ai", "capex"]), (
            "Tech sector PM questions should reference relevant topics"
        )

    def test_financials_comps_checklist(self, jpm_note):
        joined = " ".join(jpm_note.comps_checklist).lower()
        assert any(w in joined for w in ["nii", "cet1", "charge", "book"]), (
            "Financials comps checklist should include sector-specific items"
        )

    def test_to_dict_round_trip(self, aapl_note):
        d = aapl_note.to_dict()
        assert isinstance(d, dict)
        assert "summary_bullets" in d
        assert "comps_checklist" in d
        assert isinstance(d["summary_bullets"], list)

    def test_unknown_sector_fallback(self):
        note = run_agent("Revenue was $1 billion.", sector="Widgets", ticker="WGT")
        assert len(note.pm_questions) >= 1
        assert len(note.comps_checklist) >= 1
