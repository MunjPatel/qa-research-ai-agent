# Research-Ops AI Agent + Eval Harness

Deterministic research agent that turns earnings transcripts / 8-Ks into structured notes (metrics, risk flags, PM questions, comps checklist) with an auditable eval harness — no paid API required for the core path.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Live demo

[https://munj-research-ai-agent.streamlit.app/](https://munj-research-ai-agent.streamlit.app/)
Committed artifacts under `outputs/` power the demo dashboard.
