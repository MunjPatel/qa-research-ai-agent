# INTERVIEW.md – Research-Ops AI Agent

## Project Intent
Built for Quantitative Analyst roles at **Voya Financial**, **WisdomTree**, and similar
asset managers where analysts provide equity coverage and work alongside PMs on structured
research workflows. The agent automates the _first draft_ of a research note from raw
earnings text — a task analysts perform dozens of times per earnings season.

---

## Key Talking Points

### 1. Why deterministic, not LLM-based?
> "In a production PM workflow, **auditability and reproducibility** matter.
> A regex-based extraction pipeline is deterministic — same text, same output, every time.
> There's no token sampling, no API latency, no cost per filing, and no hallucination surface.
> The tradeoff is lower fluency, but for structured fields (EPS, revenue, risks),
> precision matters more than prose quality."

### 2. Faithfulness metric design
> "I define faithfulness as the Jaccard-style overlap between agent output tokens and
> source tokens, with numeric patterns treated as a separate signal.
> This directly answers: *'is the agent making claims grounded in what was disclosed?'*
> The key insight is that a first-3-sentences baseline already scores well on faithfulness
> because it literally copies the source — but it scores **zero** on structure.
> So I report both metrics separately and frame the agent as a structure-lift story."

### 3. IS/OOS design
> "With only 10 filings, the IS/OOS split is primarily for **workflow discipline** —
> demonstrating that you *would* hold out test filings and that the signal is consistent
> across splits. At scale (hundreds of filings), you would recalibrate keyword dictionaries
> on IS and validate on OOS without peeking."

### 4. Scaling this to production
> "Three levers:
> (1) **Better extraction**: replace regex with a fine-tuned span classifier
>     (e.g., FinBERT or InstructGPT with structured prompts) for metric extraction —
>     you get ~95% precision on numeric fields.
> (2) **Broader risk taxonomy**: train a multi-label classifier on EDGAR 10-K risk factors.
> (3) **Feedback loop**: PM annotations on which bullets were actually cited in investment
>     memos become training labels for the extraction model."

### 5. Sector-aware PM questions
> "Instead of generic questions, the agent selects from a GICS-sector-specific bank.
> For Financials the questions focus on NII sensitivity and CET1; for Healthcare,
> pipeline NPV and patent cliffs. This mirrors how a sector-specialist analyst thinks —
> and in an interview setting signals you understand *why* the PM cares about each metric."

---

## Technical Design Decisions

| Decision | Rationale |
|---|---|
| Pure stdlib + pandas + regex | No OpenAI dependency; runs offline in any environment |
| `_SAMPLE_FILINGS` embedded in `data.py` | Zero external data fetch; deterministic CI |
| QR2 parquet reuse | Demonstrates cross-project data sharing; avoids duplication |
| `shared.plot_theme` via `sys.path` | Consistent visual identity across all portfolio projects |
| `meta.json` output | Machine-readable; enables future CI assertions on metric thresholds |

---

## Potential Extensions

- **LLM reranker**: use GPT-4o-mini to rank / filter extracted bullets by relevance score
- **Comparative earnings**: auto-fetch prior quarter and compute deltas
- **Alert engine**: flag filings where OOS faithfulness drops below threshold → human review
- **Bloomberg integration**: enrich comps checklist with live consensus estimates
- **SEC EDGAR API**: auto-pull 8-K filings for watchlist tickers on filing date

---

## Failure Modes & Mitigations

| Failure | Mitigation |
|---|---|
| Regex misses non-standard number formatting | Fallback: sentence-level search for dollar keywords |
| Sector misclassification | Use GICS lookup table from EDGAR SIC codes |
| Faithfulness inflation (generic words) | Increase minimum token length; expand stop-word list |
| Empty comps checklist if sector unknown | `_default` fallback covers any unmapped sector |
