"""Pytest fixtures for Research AI Agent tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest
import pandas as pd

from agent import run_agent, ResearchNote
from data import load_filings, _SAMPLE_FILINGS


@pytest.fixture(scope="session")
def sample_filings() -> pd.DataFrame:
    """Load all embedded sample filings (no QR2 dependency)."""
    return load_filings(use_qr2=False)


@pytest.fixture(scope="session")
def aapl_text() -> str:
    """Return the AAPL sample filing text."""
    return next(f["text"] for f in _SAMPLE_FILINGS if f["ticker"] == "AAPL")


@pytest.fixture(scope="session")
def jpm_text() -> str:
    return next(f["text"] for f in _SAMPLE_FILINGS if f["ticker"] == "JPM")


@pytest.fixture(scope="session")
def aapl_note(aapl_text) -> ResearchNote:
    return run_agent(aapl_text, ticker="AAPL", sector="Technology",
                     event="earnings", period="Q4 2024", filing_id="aapl_q4")


@pytest.fixture(scope="session")
def jpm_note(jpm_text) -> ResearchNote:
    return run_agent(jpm_text, ticker="JPM", sector="Financials",
                     event="earnings", period="Q4 2024", filing_id="jpm_q4")
