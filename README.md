# 02 · Research-Ops AI Agent  
**Equity Coverage | Voya / WisdomTree Style**

A production-grade, **deterministic NLP research agent** that processes earnings transcripts
and 8-K filings and outputs structured research notes — no paid LLM API required.

---

## Overview

| Component | Description |
|---|---|
| `src/agent.py` | Core agent: regex metric extraction, keyword risk detection, sector-aware PM questions & comps checklist |
| `src/data.py` | Loader: uses QR2 parquet cache if available, else ships 10 embedded real earnings excerpts |
| `src/eval.py` | Evaluation harness: faithfulness (token overlap), structure completeness, latency proxy, IS/OOS split, agent vs. baseline comparison |
| `scripts/run_mvp.py` | End-to-end runner → `outputs/RESEARCH_MEMO.md` + `meta.json` |
| `app/dashboard.py` | Streamlit dashboard: live agent demo + eval charts |

## Quick Start

```bash
# From project root
python scripts/run_mvp.py

# Dashboard
streamlit run app/dashboard.py

# Tests
pytest tests/ -v
```

## Agent Architecture

The agent is entirely deterministic (no paid APIs):

```
Text Input
    │
    ├─► Regex metric extraction  → Summary Bullets
    │   (revenue, EPS, margin, growth, guidance, FCF, CapEx, buybacks)
    │
    ├─► Keyword risk detection   → Risk Factors
    │   (rates, credit, FX, geopolitical, regulatory, competitive,
    │    supply chain, patent cliff, leverage, cyber)
    │
    ├─► Sector lookup (GICS)     → Questions for PM
    │   (Technology / Financials / Energy / Healthcare / Cons. Disc.)
    │
    └─► Sector lookup            → Comps Checklist
        (sector-specific KPI and valuation benchmarks)
```

## Evaluation Metrics

| Metric | Description |
|---|---|
| **Faithfulness** | Fraction of agent output tokens (content words + numbers) that appear in source text |
| **Structure Score** | 0–1 score penalizing missing / empty sections |
| **Latency** | Chars processed + wall-clock ms (throughput proxy) |
| **IS / OOS split** | 65% in-sample, 35% held-out for unbiased evaluation |
| **Baseline** | "First 3 sentences" naive extractor for comparison |

## Key Results (10 embedded filings)

| Split | Faithfulness | Structure | Faith Lift vs. Baseline |
|---|---|---|---|
| IS | ~0.47 | ~0.80 | +0.03 |
| OOS | ~0.45 | ~0.80 | +0.03 |

> Run `python scripts/run_mvp.py` to regenerate; actual values in `outputs/meta.json`.

## Interview Notes → `INTERVIEW.md`


## GitHub / Streamlit

Repo: `https://github.com/MunjPatel/qa-research-ai-agent`

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Streamlit Cloud: main file `app/dashboard.py`. Dashboard reads `outputs/` artifacts
(committed for demo). Re-run MVP locally to refresh; never commit `.env`.
