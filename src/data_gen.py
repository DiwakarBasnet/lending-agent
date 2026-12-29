"""Synthetic data. Causes are set first, then figures, then documents."""
import random
from .config import COMPANIES, RULES, MAX_SECTOR_SHARE_PCT

QUARTERS = ["2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]


def financial_rows(seed=42):
    """Rows: company, quarter, revenue, operating income, interest, debt, equity, unit."""
    rng = random.Random(seed)
    rows = []
    for cid in COMPANIES:
        revenue = rng.randint(200, 600)
        debt = rng.randint(80, 220)
        for q in QUARTERS:
            revenue = round(revenue * rng.uniform(0.98, 1.05))
            op = round(revenue * 0.16)
            row = [cid, q, revenue, op, round(op / 4), debt, 100, "USD_m"]
            # Planted cases with fixed values
            if (cid, q) == ("C1", "2026Q2"):
                row[2:6] = [390, 62, 15, 260]
            if (cid, q) == ("C1", "2026Q3"):      # margin drop; fails v2, passes v1
                row[2:6] = [400, 45, 15, 270]
            if (cid, q) == ("C3", "2026Q3"):
                row[5] = 180
            rows.append(row)
    rows = [r for r in rows if not (r[0] == "C2" and r[1] == "2026Q2")]       # missing quarter
    for r in rows:                                                            # mixed units
        if r[0] == "C3":
            r[2:7] = [v * 1000 for v in r[2:7]]
            r[7] = "USD_k"
    rows.append(list(rows[0]))                                                # duplicate
    return [(r[0], r[1], *[float(v) for v in r[2:7]], r[7]) for r in rows]


def exposure_rows():
    """Loan exposures in USD millions. Energy is deliberately above the sector cap."""
    active = {"C1": [20, 15], "C2": [18, 10], "C3": [15, 12], "C4": [14, 12],
              "C5": [16, 9], "C6": [60, 45, 20], "C7": [11, 8], "C8": [13, 10]}
    rows = [(c, float(a), "USD", "active") for c, amounts in active.items() for a in amounts]
    rows += [("C1", 30.0, "USD", "closed"), ("C6", 25.0, "USD", "closed")]
    return rows


def documents():
    """Return {file name without .md: markdown}. Name format is COMPANY_type."""
    latest = {r[0]: r for r in financial_rows() if r[1] == "2026Q3"}
    docs = {}
    for cid, (name, sector) in COMPANIES.items():
        r = latest[cid]
        scale = 1000 if r[7] == "USD_k" else 1
        revenue, margin = r[2] / scale, 100 * r[3] / r[2]
        if cid == "C1":
            cause = ("Operating margin fell mainly because raw material costs rose sharply, "
                     "led by wheat and packaging.")
            risk = "Further raw material inflation and higher debt taken on for a new plant."
        else:
            cause = "Operating margin was stable and costs were in line with plan."
            risk = f"Slower demand in the {sector.lower()} sector."
        docs[f"{cid}_commentary"] = (
            f"# {name} 2026Q3 earnings commentary\n"
            f"\n## Results\n{name} reported revenue of {revenue:.0f} million USD with an "
            f"operating margin of {margin:.1f} percent.\n"
            f"\n## Drivers\n{cause}\n\n## Risks\n{risk}\n")

    docs["C1_pressrelease"] = ("# Apex Foods press release\n\n## Headline\nApex Foods announces "
                               "2026Q3 revenue of 420 million USD and continued growth.\n")
    docs["C2_news"] = ("# Borealis Steel news\n\n## Filing delay\nBorealis Steel did not publish "
                       "2026Q2 results because of a system migration.\n")
    docs["C6_news"] = ("# Falcon Energy news\n\n## Expansion\nFalcon Energy plans a new "
                       "solar project funded partly by bank loans.\n")
    docs["C3_news"] = ("# Cedar Logistics news\n\n## Contract\nCedar Logistics signed a "
                       "multi-year delivery contract.\n")
    for v, status in (("v1", "superseded"), ("v2", "current")):
        rule = RULES[v]
        docs[f"ALL_policy-{v}"] = (
            f"# Lending policy {v} ({status})\n\n## Effective date\nApplies from "
            f"{rule['effective_from']}.\n\n## Leverage limit\nMaximum debt-to-equity ratio is "
            f"{rule['max_debt_to_equity']}.\n\n## Coverage limit\nMinimum interest coverage is "
            f"{rule['min_interest_coverage']}.\n")
    docs["ALL_policy-concentration"] = (
        "# Concentration rule\n\n## Sector cap\nNo single sector may exceed "
        f"{MAX_SECTOR_SHARE_PCT:.0f} percent of total active loan exposure.\n")
    return docs


def chunk(docs):
    """One chunk per '##' section, with the document title kept for context."""
    out = []
    for doc_id, text in docs.items():
        company, doc_type = doc_id.split("_", 1)
        title, *sections = text.split("\n## ")
        for i, part in enumerate(sections):
            section, body = part.split("\n", 1)
            out.append((f"{doc_id}-{i}", doc_id, company, doc_type, section,
                        f"{title.lstrip('# ').strip()}. {section}: {body.strip()}"))
    return out
