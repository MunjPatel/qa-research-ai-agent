"""Central configuration – paths, constants, seed."""
from __future__ import annotations

from pathlib import Path

# ── Repo roots ────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).resolve().parents[1]          # project root
SRC    = ROOT / "src"
DATA   = ROOT / "data"
CACHE  = DATA / "cache"
OUTPUTS = ROOT / "outputs"

# ── QR2 cache (earnings NLP project) ─────────────────────────────────────────
QR2_PARQUET = Path(
    r"C:\Users\Munj Patel\Desktop\NYU\2027_Roles\portfolio\projects"
    r"\quantitative-researcher\12_qr_earnings_nlp\data\cache\earnings_events.parquet"
)

# ── Eval split ────────────────────────────────────────────────────────────────
SEED          = 42
IS_FRAC       = 0.65   # in-sample fraction
MIN_IS        = 5      # hard floor

# ── Agent tunables ────────────────────────────────────────────────────────────
MAX_BULLETS        = 6    # max summary bullets per filing
MAX_RISKS          = 4
MAX_PM_QUESTIONS   = 4
MIN_FAITHFULNESS   = 0.25  # alert threshold (not a filter)

# ── Thresholds used in eval ───────────────────────────────────────────────────
STRUCTURE_PASS_THRESH  = 0.70
FAITHFULNESS_PASS_THRESH = 0.30

OUTPUTS.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
