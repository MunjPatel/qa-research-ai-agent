"""Deterministic Research AI Agent (zero external API calls).

Given earnings / 8-K text, produces a structured ResearchNote:
  - summary_bullets  : List[str]  key metrics & highlights
  - risks            : List[str]  risk factors
  - pm_questions     : List[str]  questions for portfolio manager
  - comps_checklist  : List[str]  comparable company / KPI checklist items
  - metadata         : Dict       ticker, sector, event, period
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import List, Dict

from config import MAX_BULLETS, MAX_RISKS, MAX_PM_QUESTIONS

# ── Keyword dictionaries ──────────────────────────────────────────────────────

_METRIC_PATTERNS = [
    # ── Earnings / P&L ──────────────────────────────────────────────────────
    # revenue / sales
    (r"(?:net\s+)?(?:sales|revenues?)\s+(?:of|were|was|reached|grew[^,]*to)\s+\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Revenue: ${}"),
    (r"(?:revenue|sales)\s+(?:grew|increased|rose|jumped)\s+([\d\.]+%)",
     "Revenue growth: {}"),
    # net income / earnings
    (r"(?:net\s+income|net\s+earnings)\s+(?:of|was|were)\s+\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Net income: ${}"),
    # EPS
    (r"(?:earnings|EPS|diluted\s+EPS)\s+(?:per\s+share\s+)?(?:of|was|were)\s+\$?([\d,\.]+)",
     "EPS: ${}"),
    # operating income
    (r"(?:operating\s+income|operating\s+profit)\s+(?:of|was|were)\s+\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Operating income: ${}"),
    # operating / gross / EBITDA margin
    (r"(?:operating|gross|EBITDA)\s+margin[s]?\s+(?:was|were|of|expanded\s+to|at|improved\s+to)\s+([\d\.]+%)",
     "Margin: {}"),
    # growth rates
    (r"(?:grew|increased|rose|surged|jumped)\s+([\d\.]+%)\s*(?:year-over-year|YoY|y\/y|versus\s+prior)?",
     "Growth: {}"),
    # guidance
    (r"(?:guided?|guidance|outlook|expects?)\s+(?:revenue|sales|EPS|earnings)[^\.]*\$?([\d,\.]+(?:\s*[–\-]\s*[\d,\.]+)?\s*(?:billion|million|B|M)?)",
     "Guidance: {}"),
    # ── Cash / Capital ───────────────────────────────────────────────────────
    (r"(?:free\s+cash\s+flow|operating\s+cash\s+flow)\s+(?:of|was|were|generated)\s*\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "FCF: ${}"),
    (r"(?:capital\s+expenditures?|capex)\s+(?:of|were|was)\s+\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "CapEx: ${}"),
    (r"(?:repurchased?|buyback|returned)\s+\$?([\d,\.]+\s*(?:billion|million|B|M))\s*(?:in\s+shares|of\s+(?:common\s+)?stock)?",
     "Capital return: ${}"),
    # ── 8-K specific: charges / settlements / write-downs ───────────────────
    (r"(?:settlement|resolve[sd]?|resolving)[^\.]{0,60}\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Settlement/resolution: ${}"),
    (r"(?:charge|impairment|write-?(?:down|off)|restructuring\s+charge)[^\.]{0,40}\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Charge/impairment: ${}"),
    (r"(?:incremental|additional|recorded)[^\.]{0,40}charge[^\.]{0,40}\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Recorded charge: ${}"),
    # ── Debt / notes / issuance ──────────────────────────────────────────────
    (r"(?:aggregate\s+principal\s+amount|principal\s+amount)\s+of\s+\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "Debt issuance: ${}"),
    (r"(?:notes?|bonds?|debentures?)\s+(?:due|maturing)[^\.]{0,40}(\d+\.?\d*%)",
     "Debt coupon: {}"),
    # ── M&A / acquisition ────────────────────────────────────────────────────
    (r"(?:acqui(?:re|red|sition)|merge[rd]|purchase\s+price)[^\.]{0,50}\$?([\d,\.]+\s*(?:billion|million|B|M))",
     "M&A deal: ${}"),
]

_RISK_KEYWORDS: List[tuple] = [
    # macro / rates
    (r"(?:interest\s+rate|rate\s+(?:risk|sensitivity)|rate\s+environment)", "Interest rate sensitivity"),
    (r"(?:inflation|CPI|stagflation)", "Inflation headwind"),
    (r"(?:recession|macro\s+(?:risk|headwind)|economic\s+slowdown)", "Macro / recession risk"),
    # credit
    (r"(?:credit\s+(?:loss|charge.?off|delinquency)|provision\s+for\s+(?:credit|loan))",
     "Credit deterioration risk"),
    (r"(?:non-performing|NPL|NPE|loan\s+loss)", "Non-performing asset risk"),
    # fx / geopolitical
    (r"(?:foreign\s+exchange|FX|currency\s+(?:headwind|risk))", "FX / currency headwind"),
    (r"(?:geopolit|tariff|trade\s+war|sanction|embargo)", "Geopolitical / trade risk"),
    (r"(?:China|Taiwan|Hong\s+Kong)[^\.]*(?:risk|scrutin|regul|tension)", "China / Taiwan risk"),
    # regulatory / legal
    (r"(?:antitrust|DOJ|FTC|EU\s+investigat|regulatory\s+risk|lawsuit|litigation)",
     "Regulatory / legal risk"),
    (r"(?:Basel\s+III|capital\s+requirement|CET1\s+buffer)", "Capital adequacy / Basel III"),
    # competitive
    (r"(?:competition|competitive\s+(?:pressure|landscape)|market\s+share\s+(?:loss|erosion))",
     "Competitive pressure"),
    (r"(?:price\s+war|pricing\s+pressure|ASP\s+decline|margin\s+compress)", "Pricing / margin compression"),
    # supply chain
    (r"(?:supply\s+chain|semiconductor|chip\s+(?:shortage|supply)|concentration\s+risk)",
     "Supply chain / concentration risk"),
    # patent / pipeline
    (r"(?:patent\s+cliff|generic|biosimilar|exclusivity)", "Patent cliff / generic competition"),
    # debt / leverage
    (r"(?:debt\s+(?:level|burden|maturit)|leverage|interest\s+coverage|refinanc)",
     "Leverage / refinancing risk"),
    # cyber
    (r"(?:cyber|data\s+breach|ransomware|hack)", "Cybersecurity / data risk"),
    # legal / settlement
    (r"(?:settlement|litigation\s+reserve|talc|asbestos|class\s+action)", "Legal / liability risk"),
    # restructuring
    (r"(?:restructuring|reorganiz|workforce\s+reduction|headcount\s+reduction)", "Restructuring / org risk"),
    # dilution / debt
    (r"(?:aggregate\s+principal|notes?\s+due|senior\s+notes?|bond\s+issuance)", "Debt issuance / refinancing"),
]

_PM_QUESTION_TEMPLATES: Dict[str, List[str]] = {
    "Technology": [
        "What is the trajectory of cloud/AI revenue contribution over the next 4 quarters?",
        "How durable is the margin expansion – is it mix-shift or structural cost savings?",
        "What is the AI CapEx payback period implied by management's long-term targets?",
        "How exposed is the company to export controls on advanced semiconductors?",
    ],
    "Financials": [
        "What is management's NII sensitivity to 25 bps rate cuts in FY2025?",
        "How has the credit card/consumer delinquency trend evolved vs. prior cycles?",
        "What is the CRE office exposure as a % of CET1 capital?",
        "What is the realistic ROE path to medium-term targets given capital requirements?",
    ],
    "Energy": [
        "What is the break-even oil price for sustaining free cash flow at current capex?",
        "How does management define the allocation framework between buybacks and greenfield?",
        "What is the remaining integration cost and timeline for recent acquisitions?",
        "How does the company plan to manage long-duration asset carbon transition risk?",
    ],
    "Healthcare": [
        "What percentage of FY2026 revenue is at risk from patent expirations?",
        "What is the probability-weighted pipeline NPV for Phase 3 assets?",
        "How does IRA drug price negotiation impact the multi-year earnings trajectory?",
        "What is the competitive differentiation versus next-in-class entrants?",
    ],
    "Consumer Discretionary": [
        "What is the gross margin trajectory as new platform ramps and incentives normalize?",
        "How does management assess competitive response from established incumbents?",
        "What is the customer acquisition cost and cohort retention trend?",
        "What volume growth is needed to offset ASP compression in the base case?",
    ],
    "_default": [
        "What is management's outlook for organic revenue growth vs. M&A contribution?",
        "How does the current multiple compare to historical ranges on a forward EV/EBITDA basis?",
        "What is the downside scenario if macro conditions worsen by 150 bps?",
        "What ESG or regulatory change could materially alter the investment thesis?",
    ],
}

_COMPS_BY_SECTOR: Dict[str, List[str]] = {
    "Technology": [
        "☐ Cloud revenue growth rate vs. Azure / AWS / GCP",
        "☐ Operating margin trend vs. FANMAG peers",
        "☐ R&D as % of revenue vs. sector median",
        "☐ P/E (NTM) vs. 5-yr historical average",
        "☐ Rule of 40 score (revenue growth + FCF margin)",
        "☐ AI-related CapEx as % of total CapEx",
    ],
    "Financials": [
        "☐ NII yield vs. peer deposit beta",
        "☐ CET1 ratio vs. regulatory minimum + stress buffer",
        "☐ Net charge-off rate vs. cycle average",
        "☐ Price-to-tangible book value vs. peers",
        "☐ Fee income as % of total revenue (revenue diversification)",
        "☐ Efficiency ratio trend (lower is better)",
    ],
    "Energy": [
        "☐ Cash cost of production ($/boe) vs. integrated majors",
        "☐ Reserve replacement ratio (RRR)",
        "☐ Break-even Brent ($/bbl) for flat FCF",
        "☐ Dividend coverage ratio at spot vs. stress ($60/bbl)",
        "☐ Emissions intensity (CO2e/boe) vs. sector median",
        "☐ Net debt / EBITDA at current strip",
    ],
    "Healthcare": [
        "☐ Pipeline POS-adjusted NPV per share",
        "☐ Revenue at risk from patent expirations (3-yr window)",
        "☐ Oncology / specialty % of total revenue vs. peers",
        "☐ EV/EBITDA vs. large-cap pharma peer group",
        "☐ R&D productivity (approved NMEs per $1B R&D spend)",
        "☐ Gross margin by segment vs. biosimilar entrants",
    ],
    "Consumer Discretionary": [
        "☐ Unit economics: contribution margin per vehicle/unit",
        "☐ Brand NPS vs. key competitors",
        "☐ CapEx intensity (CapEx / Revenue) vs. peers",
        "☐ EV/EBITDA at consensus vs. growth-adjusted PEG",
        "☐ Addressable market penetration rate vs. bull case",
        "☐ Customer retention / repeat purchase rate",
    ],
    "_default": [
        "☐ Revenue growth (YoY) vs. sector median",
        "☐ EBITDA margin vs. 3-yr trailing average",
        "☐ FCF yield vs. cost of equity",
        "☐ Net debt / EBITDA vs. target leverage",
        "☐ P/E (NTM) vs. index and peer median",
        "☐ Return on invested capital (ROIC) vs. WACC",
    ],
}


# ── Core extraction helpers ───────────────────────────────────────────────────

def _extract_metrics(text: str) -> List[str]:
    """Extract key metric statements via regex; return deduped bullet list."""
    bullets: List[str] = []
    seen: set = set()
    for pattern, template in _METRIC_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            val = m.group(1).strip().rstrip(".")
            bullet = template.format(val)
            key = val.lower()
            if key not in seen and len(bullets) < MAX_BULLETS:
                bullets.append(bullet)
                seen.add(key)
    return bullets[:MAX_BULLETS]


def _extract_risks(text: str) -> List[str]:
    """Identify risk factors via keyword matching; dedupe."""
    risks: List[str] = []
    seen: set = set()
    for pattern, label in _RISK_KEYWORDS:
        if re.search(pattern, text, re.IGNORECASE) and label not in seen:
            risks.append(label)
            seen.add(label)
        if len(risks) >= MAX_RISKS:
            break
    return risks


def _get_pm_questions(sector: str) -> List[str]:
    questions = _PM_QUESTION_TEMPLATES.get(sector, _PM_QUESTION_TEMPLATES["_default"])
    return questions[:MAX_PM_QUESTIONS]


def _get_comps_checklist(sector: str) -> List[str]:
    return _COMPS_BY_SECTOR.get(sector, _COMPS_BY_SECTOR["_default"])


# ── Main agent interface ──────────────────────────────────────────────────────

@dataclass
class ResearchNote:
    metadata: Dict
    summary_bullets: List[str]
    risks: List[str]
    pm_questions: List[str]
    comps_checklist: List[str]
    latency_chars: int = 0
    latency_ms: float = 0.0

    def as_markdown(self) -> str:
        md = []
        m = self.metadata
        md.append(f"# Research Note – {m.get('ticker','?')} ({m.get('period','')})")
        md.append(f"**Sector:** {m.get('sector','?')}  |  **Event:** {m.get('event','?')}\n")

        md.append("## Summary Bullets")
        if self.summary_bullets:
            md.extend(f"- {b}" for b in self.summary_bullets)
        else:
            md.append("- *No structured metrics extracted.*")

        md.append("\n## Risk Factors")
        if self.risks:
            md.extend(f"- {r}" for r in self.risks)
        else:
            md.append("- *No risks identified.*")

        md.append("\n## Questions for PM")
        for i, q in enumerate(self.pm_questions, 1):
            md.append(f"{i}. {q}")

        md.append("\n## Comps Checklist")
        md.extend(self.comps_checklist)

        md.append(
            f"\n---\n*Agent stats: {self.latency_chars:,} chars processed "
            f"in {self.latency_ms:.1f} ms*"
        )
        return "\n".join(md)

    def to_dict(self) -> Dict:
        return {
            "metadata": self.metadata,
            "summary_bullets": self.summary_bullets,
            "risks": self.risks,
            "pm_questions": self.pm_questions,
            "comps_checklist": self.comps_checklist,
            "latency_chars": self.latency_chars,
            "latency_ms": self.latency_ms,
        }


def run_agent(
    text: str,
    ticker: str = "?",
    sector: str = "Unknown",
    event: str = "earnings",
    period: str = "",
    filing_id: str = "",
) -> ResearchNote:
    """Run the deterministic research agent on a single text excerpt."""
    t0 = time.perf_counter()
    n_chars = len(text)

    summary_bullets = _extract_metrics(text)
    risks = _extract_risks(text)
    pm_questions = _get_pm_questions(sector)
    comps_checklist = _get_comps_checklist(sector)

    latency_ms = (time.perf_counter() - t0) * 1000

    return ResearchNote(
        metadata={
            "id": filing_id,
            "ticker": ticker,
            "sector": sector,
            "event": event,
            "period": period,
        },
        summary_bullets=summary_bullets,
        risks=risks,
        pm_questions=pm_questions,
        comps_checklist=comps_checklist,
        latency_chars=n_chars,
        latency_ms=round(latency_ms, 3),
    )
