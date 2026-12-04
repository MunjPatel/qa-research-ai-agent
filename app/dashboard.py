"""Streamlit dashboard – Research-Ops AI Agent.

Run:
    streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR  = Path(__file__).resolve().parent
ROOT     = APP_DIR.parent
PROJECTS = ROOT.parents[1]            # …/portfolio/projects

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PROJECTS))     # so `import shared` works

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shared.plot_theme import apply_plotly_theme, COLORS   # type: ignore
from data import load_filings
from agent import run_agent
from eval import faithfulness_score, structure_score, _first_n_sentences

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research AI Agent",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: {COLORS['bg']}; color: {COLORS['text']}; }}
    .metric-label {{ color: {COLORS['muted']}; font-size: 0.85rem; }}
    .stSidebar {{ background-color: {COLORS['panel']}; }}
    h1,h2,h3 {{ color: {COLORS['accent']}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def get_filings() -> pd.DataFrame:
    return load_filings(use_qr2=True)


@st.cache_data
def get_meta() -> dict:
    meta_path = ROOT / "outputs" / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {}


df = get_filings()
meta = get_meta()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Controls")

split_filter = st.sidebar.radio("Filing Split", ["All", "IS", "OOS"], index=0)
if split_filter != "All":
    df_view = df[df["split"] == split_filter].reset_index(drop=True)
else:
    df_view = df.copy()

ticker_options = ["(all)"] + sorted(df_view["ticker"].unique().tolist())
selected_ticker = st.sidebar.selectbox("Filter by Ticker", ticker_options)
if selected_ticker != "(all)":
    df_view = df_view[df_view["ticker"] == selected_ticker]

# ── Main layout ───────────────────────────────────────────────────────────────
st.title("📋 Research-Ops AI Agent Dashboard")
st.caption("Deterministic NLP agent for equity earnings & 8-K coverage (Voya / WisdomTree style)")

# ── KPI row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)

oos_faith = meta.get("OOS_mean_faithfulness", meta.get("all_mean_faithfulness", 0))
oos_struct = meta.get("OOS_mean_structure", meta.get("all_mean_structure", 0))
n_filings = meta.get("n_filings", len(df))
n_oos = meta.get("n_oos", 0)

c1.metric("Filings", n_filings)
c2.metric("OOS Faithfulness", f"{oos_faith:.3f}")
c3.metric("OOS Structure", f"{oos_struct:.3f}")
c4.metric("OOS n", n_oos)
c5.metric("IS n", meta.get("n_is", 0))

st.divider()

# ── Filing selector + live agent run ─────────────────────────────────────────
st.subheader("🔍 Live Agent Demo")

row_idx = st.selectbox(
    "Select a filing to analyze",
    options=df_view.index.tolist(),
    format_func=lambda i: f"{df_view.loc[i,'ticker']} – {df_view.loc[i,'period']} ({df_view.loc[i,'split']})",
)

if row_idx is not None and len(df_view) > 0:
    row = df_view.loc[row_idx]

    col_text, col_note = st.columns([1, 1])

    with col_text:
        st.markdown("**Source Text**")
        st.text_area(
            "", row["text"], height=350, label_visibility="collapsed", key="src_text"
        )

    with col_note:
        with st.spinner("Running agent..."):
            note = run_agent(
                text=row["text"],
                ticker=row["ticker"],
                sector=row["sector"],
                event=row["event"],
                period=row["period"],
                filing_id=row["id"],
            )
        faith = faithfulness_score(note, row["text"])
        struct = structure_score(note)

        st.markdown(f"**Faithfulness:** `{faith:.3f}` &nbsp; **Structure:** `{struct:.3f}` &nbsp; "
                    f"**Latency:** `{note.latency_ms:.2f}ms`")
        st.markdown(note.as_markdown(), unsafe_allow_html=False)

# ── Evaluation charts ─────────────────────────────────────────────────────────
st.divider()
st.subheader("📊 Evaluation Results")

eval_path = ROOT / "outputs" / "eval_results.json"
if eval_path.exists():
    eval_df = pd.read_json(eval_path)

    tab1, tab2, tab3 = st.tabs(["Faithfulness", "Structure", "Agent vs Baseline"])

    with tab1:
        fig = go.Figure()
        for split, color in [("IS", COLORS["accent"]), ("OOS", COLORS["warn"])]:
            sub = eval_df[eval_df["split"] == split]
            fig.add_trace(go.Box(
                y=sub["faithfulness"], name=split, marker_color=color,
                boxmean=True,
            ))
        fig.update_layout(title="Faithfulness by Split", yaxis_title="Faithfulness Score")
        apply_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig2 = go.Figure()
        for split, color in [("IS", COLORS["accent"]), ("OOS", COLORS["warn"])]:
            sub = eval_df[eval_df["split"] == split]
            fig2.add_trace(go.Box(
                y=sub["structure"], name=split, marker_color=color,
                boxmean=True,
            ))
        fig2.update_layout(title="Structure Score by Split", yaxis_title="Structure Score")
        apply_plotly_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            name="Agent Faithfulness",
            x=eval_df["ticker"],
            y=eval_df["faithfulness"],
            marker_color=COLORS["accent"],
        ))
        fig3.add_trace(go.Bar(
            name="Baseline Faithfulness",
            x=eval_df["ticker"],
            y=eval_df["baseline_faithfulness"],
            marker_color=COLORS["muted"],
        ))
        fig3.update_layout(
            title="Agent vs Baseline – Faithfulness per Ticker",
            barmode="group",
            xaxis_title="Ticker",
            yaxis_title="Faithfulness",
        )
        apply_plotly_theme(fig3)
        st.plotly_chart(fig3, use_container_width=True)

    st.dataframe(
        eval_df[["ticker", "split", "faithfulness", "structure",
                 "baseline_faithfulness", "faithfulness_lift",
                 "structure_lift", "latency_ms"]]
        .style.background_gradient(subset=["faithfulness", "structure"], cmap="Greens"),
        use_container_width=True,
    )
else:
    st.info("Run `python scripts/run_mvp.py` first to generate evaluation results.")
