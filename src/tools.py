"""Tools that agents execute."""
import math
from functools import lru_cache
from langchain_core.tools import tool
from . import config


def _rows(table):
    try:
        from databricks.sdk.runtime import spark   # notebooks only
        return [r.asDict() for r in spark.table(f"{config.SCHEMA}.{table}").collect()]
    except Exception:                              # no usable Spark session (Model Serving)
        return _rows_via_warehouse(table)


def _rows_via_warehouse(table):
    """Model Serving has no Spark session: query through a SQL warehouse instead."""
    from databricks.sdk import WorkspaceClient
    res = WorkspaceClient().statement_execution.execute_statement(
        f"SELECT * FROM {config.SCHEMA}.{table}", warehouse_id=config.WAREHOUSE_ID,
        wait_timeout=f"{config.TOOL_TIMEOUT_SECONDS}s")
    if res.status.error:
        raise RuntimeError(f"warehouse query failed: {res.status.error}")
    cols = [(c.name, c.type_name) for c in res.manifest.schema.columns]

    def cast(value, type_name):
        if value is None:
            return None
        t = str(getattr(type_name, "value", type_name) or "").lower()
        if t.startswith(("int", "bigint", "smallint", "tinyint")):
            return int(value)
        if t.startswith(("double", "float", "decimal")):
            return float(value)
        return value

    return [{name: cast(v, t) for (name, t), v in zip(cols, row)}
            for row in res.result.data_array]


@tool
def query_financials(company_id: str, quarters: list[str]) -> dict:
    """Get figures in USD millions for one company (C1-C8). Quarters look like 2026Q3."""
    rows = [r for r in _rows("financials")
            if r["company_id"] == company_id and r["quarter"] in quarters]
    found = {r["quarter"] for r in rows}
    return {"rows": sorted(rows, key=lambda r: r["quarter"]),
            "missing_quarters": [q for q in quarters if q not in found]}


@tool
def calculate_ratio(name: str, numerator: float, denominator: float) -> dict:
    """name: operating_margin_pct (operating_income/revenue), debt_to_equity
    (total_debt/equity) or interest_coverage (operating_income/interest_expense)."""
    if name not in ("operating_margin_pct", "debt_to_equity", "interest_coverage"):
        return {"error": f"unknown ratio {name}"}
    if not denominator:
        return {"error": "denominator is missing or zero"}
    scale = 100 if name == "operating_margin_pct" else 1
    return {"name": name, "value": round(scale * numerator / denominator, 2)}


@lru_cache(maxsize=1)
def _memory_index():
    from databricks_langchain import DatabricksEmbeddings
    model = DatabricksEmbeddings(endpoint=config.EMBEDDING_ENDPOINT)
    rows = _rows("doc_chunks")
    return model, rows, model.embed_documents([r["text"] for r in rows])


def _search(query, companies, k=5):
    cols = ["doc_id", "section", "text"]
    if config.USE_VECTOR_SEARCH:
        from databricks.vector_search.client import VectorSearchClient
        index = VectorSearchClient(disable_notice=True).get_index(config.VS_ENDPOINT, config.VS_INDEX)
        res = index.similarity_search(query_text=query, columns=cols, num_results=k,
                                      filters={"company_id": companies})
        return [dict(zip(cols, row)) for row in res["result"].get("data_array", [])]
    model, rows, vectors = _memory_index()
    q = model.embed_query(query)

    def cosine(v):
        return sum(a * b for a, b in zip(q, v)) / (math.hypot(*q) * math.hypot(*v))

    ranked = sorted(((cosine(v), r) for r, v in zip(rows, vectors) if r["company_id"] in companies),
                    key=lambda x: x[0], reverse=True)
    return [{c: r[c] for c in cols} for _, r in ranked[:k]]


@tool
def search_documents(query: str, company_id: str) -> list:
    """Search commentary, news, press releases and policies. Use company_id C1-C8,
    or ALL for policies only."""
    return _search(query, sorted({company_id, "ALL"}))


@tool
def check_policy(company_id: str, debt_to_equity: float, interest_coverage: float) -> dict:
    """Check ratios and sector concentration against the policy in force today."""
    version = max((v for v, r in config.RULES.items()
                   if r["effective_from"] <= config.ASSESSMENT_DATE),
                  key=lambda v: config.RULES[v]["effective_from"])
    rule = config.RULES[version]
    active = [r for r in _rows("loan_exposures") if r["status"] == "active"]
    sector = config.COMPANIES[company_id][1]
    total = sum(r["amount"] for r in active)
    share = round(100 * sum(r["amount"] for r in active
                            if config.COMPANIES[r["company_id"]][1] == sector) / total, 1)
    checks = {
        "debt_to_equity": {"value": debt_to_equity, "limit": rule["max_debt_to_equity"],
                           "pass": debt_to_equity <= rule["max_debt_to_equity"]},
        "interest_coverage": {"value": interest_coverage, "limit": rule["min_interest_coverage"],
                              "pass": interest_coverage >= rule["min_interest_coverage"]},
        "sector_share_pct": {"value": share, "limit": config.MAX_SECTOR_SHARE_PCT,
                             "pass": share <= config.MAX_SECTOR_SHARE_PCT},
    }
    return {"company_id": company_id, "policy": version, "checks": checks,
            "compliant": all(c["pass"] for c in checks.values())}
