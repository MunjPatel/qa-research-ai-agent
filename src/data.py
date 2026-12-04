"""Data loader: QR2 parquet (if available) or embedded sample filings.

Each record:
  id       : str  – unique filing id
  ticker   : str
  sector   : str
  event    : str  – "earnings" | "8-K"
  period   : str  – e.g. "Q4 2024"
  text     : str  – excerpt text
  split    : str  – "IS" | "OOS"
"""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import List, Dict

import pandas as pd

from config import QR2_PARQUET, SEED, IS_FRAC, MIN_IS

# ── Embedded sample filings ───────────────────────────────────────────────────
# 10 realistic earnings / 8-K excerpts (no external API needed)

_SAMPLE_FILINGS: List[Dict] = [
    {
        "ticker": "AAPL",
        "sector": "Technology",
        "event": "earnings",
        "period": "Q4 2024",
        "text": (
            "Apple Inc. reported net sales of $94.9 billion for the fiscal fourth quarter of 2024, "
            "an increase of 6% year-over-year. iPhone revenue was $46.2 billion, up 6% driven by "
            "strong iPhone 16 demand in emerging markets. Services revenue reached a record $24.2 billion, "
            "growing 12% year-over-year, with over 1 billion paid subscriptions. Mac and iPad revenue "
            "declined 3% and 8% respectively due to product cycle timing. Gross margin expanded to 46.2%, "
            "above management guidance of 45.5–46.0%. Operating cash flow was $26.8 billion. The company "
            "returned $29 billion to shareholders via buybacks and dividends. Management guided Q1 FY2025 "
            "revenue in the range of $89–93 billion, implying 4–8% growth. Risks cited include foreign "
            "exchange headwinds (~200 bps impact), China regulatory scrutiny, and supply chain "
            "concentration in Taiwan for advanced semiconductors. The board approved a $110 billion "
            "share repurchase program, the largest in company history."
        ),
    },
    {
        "ticker": "MSFT",
        "sector": "Technology",
        "event": "earnings",
        "period": "Q2 FY2025",
        "text": (
            "Microsoft Corporation reported revenue of $69.6 billion for the second quarter of fiscal 2025, "
            "representing 12% year-over-year growth. Azure and other cloud services grew 31%, accelerating "
            "from 29% in the prior quarter, with AI services contributing approximately 13 percentage points "
            "of that growth. Copilot daily active users surpassed 300 million across Microsoft 365 suite. "
            "Operating income was $31.7 billion with operating margins of 45.6%. LinkedIn revenue grew 9%. "
            "More Personal Computing segment fell 2% due to declining Windows OEM revenue. Capital "
            "expenditures were $22.6 billion, primarily for AI data center build-out. Management guided "
            "Q3 FY2025 Azure growth of 34–35%, reflecting sustained AI infrastructure demand. Key risks "
            "include antitrust investigation in the EU related to Teams bundling, OpenAI partnership "
            "concentration risk, and potential data sovereignty requirements in key European markets. "
            "Remaining performance obligations (RPO) grew 23% to $298 billion, the highest on record."
        ),
    },
    {
        "ticker": "JPM",
        "sector": "Financials",
        "event": "earnings",
        "period": "Q4 2024",
        "text": (
            "JPMorgan Chase reported net income of $14.0 billion for the fourth quarter of 2024, with "
            "earnings per share of $4.81, beating consensus estimates of $4.11. Net interest income (NII) "
            "was $23.5 billion, down 3% sequentially as deposit repricing lagged rate normalization. "
            "Investment banking fees surged 46% year-over-year to $2.6 billion, led by equity issuance "
            "and M&A advisory. Net charge-off rate was 2.07% for Consumer & Community Banking, slightly "
            "elevated versus prior quarters. CET1 capital ratio stood at 15.7%, well above the regulatory "
            "minimum of 11.9%. Management guided FY2025 NII of approximately $94 billion, below consensus "
            "of $96 billion. Credit card delinquency rates rose to 3.1%, signaling potential consumer "
            "stress. The provision for credit losses increased $1.6 billion sequentially, partly reflecting "
            "commercial real estate (CRE) exposure. Deposits grew 2% to $2.4 trillion. CEO Jamie Dimon "
            "cautioned about geopolitical risks and elevated asset valuations in a letter accompanying "
            "the results."
        ),
    },
    {
        "ticker": "XOM",
        "sector": "Energy",
        "event": "earnings",
        "period": "Q3 2024",
        "text": (
            "ExxonMobil reported earnings of $8.6 billion for the third quarter of 2024, down 15% from "
            "the year-ago period, reflecting lower Brent crude realizations averaging $80.3/bbl vs. "
            "$86.1/bbl. Production increased 24% year-over-year to 4.6 million oil-equivalent barrels "
            "per day, primarily driven by the Pioneer Natural Resources acquisition. Upstream earnings "
            "were $6.4 billion; Chemical segment earnings were $298 million, below expectations due to "
            "weak polyethylene margins. Structural cost savings exceeded $3 billion since 2019. Free cash "
            "flow was $11.3 billion; the company repurchased $4.4 billion in shares. Capital expenditures "
            "of $6.0 billion were in line with guidance. Management reaffirmed FY2024 capex of $23–25 "
            "billion and reiterated 2030 earnings potential of $20 billion at $65/bbl Brent. Risks: "
            "OPEC+ production policy uncertainty, potential U.S. tariffs on Canadian crude imports, "
            "carbon transition risk on long-duration assets, and integration risks from Pioneer."
        ),
    },
    {
        "ticker": "PFE",
        "sector": "Healthcare",
        "event": "earnings",
        "period": "Q4 2024",
        "text": (
            "Pfizer Inc. reported Q4 2024 revenues of $17.8 billion, down 4% operationally, as COVID-19 "
            "product revenues (Paxlovid + Comirnaty) fell to $1.1 billion from $3.0 billion a year earlier. "
            "Oncology revenues grew 24% driven by Padcev ($1.1B), Lorbrena, and Talzenna. The recently "
            "acquired Seagen oncology portfolio contributed $845 million. Non-COVID revenue grew 12% "
            "operationally. Adjusted EPS was $0.63 versus consensus of $0.49. Full-year 2025 guidance "
            "was raised: revenues of $61–64 billion and adjusted EPS of $2.80–3.00. Management outlined "
            "a $4 billion cost restructuring to be substantially complete by end of 2025. The pipeline "
            "includes 24 assets in Phase 3 or under regulatory review, led by danuglipron (once-daily GLP-1 "
            "oral pill) and marstacimab (hemophilia). Key risks: Eliquis patent cliff in 2026–2028 "
            "representing ~$8B at risk, danuglipron competitive pressure from Eli Lilly's orforglipron, "
            "CMS IRA drug price negotiations, and ongoing DOJ investigation related to Paxlovid promotion."
        ),
    },
    {
        "ticker": "TSLA",
        "sector": "Consumer Discretionary",
        "event": "earnings",
        "period": "Q3 2024",
        "text": (
            "Tesla reported Q3 2024 revenue of $25.2 billion, up 8% year-over-year. Automotive revenue "
            "grew 2% to $20.0 billion despite vehicle deliveries reaching a record 462,890 units, as "
            "average selling price (ASP) declined 8% to $43,200 reflecting incentive-driven demand. "
            "Energy Generation and Storage revenue surged 52% to $2.4 billion, led by Megapack deployments. "
            "Automotive gross margin was 17.1%, a 180 bps sequential improvement driven by cost reductions "
            "and reduced incentives. Adjusted EBITDA margin was 14.6%. Full Self-Driving (FSD) take rates "
            "rose to 15% of deliveries in North America. Management guided Cybertruck production ramp to "
            "50,000 vehicles per quarter by mid-2025. Robotaxi commercial launch is expected in Austin in "
            "early Q2 2025. Key risks: BYD price competition in China (Tesla's #2 market), potential "
            "loss of EV tax credits under new U.S. administration, gross margin pressure from Cybertruck "
            "ramp costs, and regulatory approval timeline for autonomous driving."
        ),
    },
    {
        "ticker": "AMZN",
        "sector": "Technology",
        "event": "earnings",
        "period": "Q3 2024",
        "text": (
            "Amazon reported Q3 2024 net sales of $158.9 billion, a 11% increase year-over-year. AWS "
            "revenue grew 19% to $27.5 billion, with operating income of $10.4 billion and 38% operating "
            "margins. North America retail operating income was $5.7 billion (4.1% margin), reflecting "
            "efficiency gains from regionalized fulfillment. International segment turned operating-profit "
            "positive at $1.3 billion. Advertising revenue grew 19% to $14.3 billion. Free cash flow over "
            "trailing twelve months was $47.7 billion. Management guided Q4 2024 net sales of $181.5–188.5 "
            "billion and operating income of $16.0–20.0 billion, implying potential all-time record margins. "
            "Capital expenditures were $22.6 billion in the quarter, dominated by AWS AI infrastructure. "
            "AWS backlog grew 29% to $157 billion. Key risks: regulatory antitrust risk (FTC lawsuit "
            "regarding Amazon marketplace practices), potential recession impact on advertising spend, "
            "and intensifying competition from Microsoft/Google in cloud AI workloads."
        ),
    },
    {
        "ticker": "GS",
        "sector": "Financials",
        "event": "earnings",
        "period": "Q4 2024",
        "text": (
            "The Goldman Sachs Group reported Q4 2024 net revenues of $13.9 billion and EPS of $11.95, "
            "both well above consensus. Global Banking & Markets revenues of $8.5 billion included "
            "Investment Banking fees of $2.1 billion (+24% YoY) driven by IPO and leveraged finance "
            "activity. FICC revenues were $2.7 billion, down 10% on weaker commodities and macro "
            "volatility. Asset & Wealth Management (AWM) revenues were $4.7 billion with management "
            "and other fees of $2.6 billion. The alternative assets platform reached $345 billion AUM. "
            "Return on equity (ROE) was 14.5%, approaching the firm's 15–17% medium-term target. "
            "Book value per share grew to $336. The firm exited remaining Marcus consumer business assets, "
            "recording a $415 million loss on sale. Management reiterated $100 billion AWM fundraising "
            "target by 2026. Key risks: deal pipeline dependency on M&A regulatory environment, potential "
            "Basel III endgame capital requirements could raise CET1 buffer by 50–100 bps, and equity "
            "revenues are highly correlated with market volatility."
        ),
    },
    {
        "ticker": "V",
        "sector": "Financials",
        "event": "earnings",
        "period": "Q4 FY2024",
        "text": (
            "Visa Inc. reported fiscal Q4 2024 net revenues of $9.5 billion, up 10% year-over-year on a "
            "nominal basis. Payment volumes grew 8% to $3.8 trillion; cross-border volumes (excluding "
            "intra-Europe) grew 13%, sustaining post-pandemic travel recovery. Processed transactions "
            "reached 61.0 billion, up 10%. Client incentives as a percentage of gross revenues rose to "
            "27.1%, slightly above guidance. Operating margin was 65.6%. EPS grew 16% to $2.71 aided by "
            "share repurchases. Management guided FY2025 low-double-digit revenue growth and high-teens "
            "EPS growth. The U.S. DOJ filed an antitrust lawsuit in September 2024 alleging Visa "
            "monopolized the debit network market; management believes its competitive position is strong "
            "and intends to contest vigorously. Tokenized credentials grew to 11 billion, reducing "
            "fraud rates. Key risks: regulatory mandated interchange reduction, merchant surcharging "
            "trends, buy-now-pay-later (BNPL) substitution for credit, and DOJ litigation outcome."
        ),
    },
    {
        "ticker": "BAC",
        "sector": "Financials",
        "event": "8-K",
        "period": "Q3 2024",
        "text": (
            "Bank of America Corporation filed an 8-K reporting Q3 2024 net income of $6.9 billion, or "
            "EPS of $0.81. Net interest income (NII) was $14.0 billion, down 3% year-over-year, as the "
            "bank's liability-sensitive balance sheet faced headwinds from higher deposit costs. Consumer "
            "Banking average deposits grew 2% to $978 billion. Non-interest income rose 12% driven by "
            "investment banking fees (+18%) and sales & trading revenues (+12%). Net charge-off ratio "
            "was 0.57%, up 11 bps from prior quarter, with consumer credit cards the primary driver. "
            "CET1 ratio was 11.8%, up 20 bps sequentially from internal capital generation. The bank "
            "disclosed $43 billion in held-to-maturity (HTM) unrealized losses, down from peak of $131B, "
            "as rates declined. Management guided FY2025 NII improvement of $1.5–2.0 billion above FY2024 "
            "baseline as fixed-rate assets reprice higher. Key risks: continued commercial real estate "
            "stress (office CRE exposure ~$6.5B), potential credit normalization in auto and card "
            "portfolios, and Basel III endgame implementation timeline uncertainty."
        ),
    },
]


def _assign_splits(filings: List[Dict], seed: int = SEED) -> List[Dict]:
    """Assign IS/OOS splits deterministically."""
    rng = random.Random(seed)
    n = len(filings)
    n_is = max(MIN_IS, round(n * IS_FRAC))
    indices = list(range(n))
    rng.shuffle(indices)
    is_set = set(indices[:n_is])
    for i, f in enumerate(filings):
        f["split"] = "IS" if i in is_set else "OOS"
        f["id"] = hashlib.md5(f["text"][:80].encode()).hexdigest()[:8]
    return filings


_FINANCIAL_RE = re.compile(
    # Must have actual numeric dollar amounts OR numeric percentages — not just keywords
    r"\$[\d,\.]+\s*(?:billion|million|B|M|bn|mn)\b"
    r"|\d+\.?\d*\s*(?:billion|million|B|M|bn|mn)\s+(?:in|of|from)"
    r"|\d+\.?\d+%"
    r"|grew\s+\d+%|up\s+\d+%|down\s+\d+%|increased\s+\d+%|decreased\s+\d+%",
    re.IGNORECASE,
)
_MIN_FINANCIAL_HITS = 4   # require at least 4 actual numeric financial signals
_MIN_QUALITY_ROWS   = 5   # require at least this many quality rows from QR2


def _is_financial_text(text: str) -> bool:
    """Return True if text has enough financial content to be useful."""
    return len(_FINANCIAL_RE.findall(text)) >= _MIN_FINANCIAL_HITS


def load_filings(use_qr2: bool = True) -> pd.DataFrame:
    """Return DataFrame of filings with id/ticker/sector/event/period/text/split.

    Tries QR2 parquet first; falls back to embedded samples when the parquet
    texts lack financial substance (e.g., 8-K cover-sheet boilerplate).
    """
    qr2_rows: List[Dict] = []

    if use_qr2 and QR2_PARQUET.exists():
        try:
            raw = pd.read_parquet(QR2_PARQUET)
            text_col = next(
                (c for c in raw.columns if "text" in c.lower() or "excerpt" in c.lower()),
                None,
            )
            if text_col:
                # Filter to rows with genuine financial content
                quality = raw.dropna(subset=[text_col]).copy()
                quality = quality[quality[text_col].apply(
                    lambda t: _is_financial_text(str(t))
                )]

                if len(quality) >= _MIN_QUALITY_ROWS:
                    sample = quality.sample(min(10, len(quality)), random_state=SEED)
                    for _, row in sample.iterrows():
                        qr2_rows.append(
                            {
                                "ticker": str(row.get("ticker", row.get("symbol", "UNK"))),
                                "sector": str(row.get("sector", row.get("gics_sector", "Unknown"))),
                                "event":  str(row.get("event_type", "8-K")),
                                "period": str(row.get("period", row.get("fiscal_quarter", ""))),
                                "text":   str(row[text_col])[:2500],
                            }
                        )
        except Exception:
            pass  # fall back to embedded

    if len(qr2_rows) >= _MIN_QUALITY_ROWS:
        filings = qr2_rows
    else:
        # QR2 texts are boilerplate or unavailable → use embedded samples
        filings = [dict(f) for f in _SAMPLE_FILINGS]

    filings = _assign_splits(filings)
    return pd.DataFrame(filings)
