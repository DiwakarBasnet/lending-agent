"""Settings shared by every module."""
SCHEMA = "workspace.lending_agent"
WAREHOUSE_ID = "0b72cf0bde33cba9"      # Serverless Starter Warehouse, used on Model Serving
VOLUME_PATH = "/Volumes/workspace/lending_agent/docs"
LLM_ENDPOINT = "databricks-gpt-oss-20b"   # confirm in Serving
EMBEDDING_ENDPOINT = "databricks-gte-large-en"            # confirm in Serving
VS_ENDPOINT = "lending_ep"
VS_INDEX = f"{SCHEMA}.doc_index"
USE_VECTOR_SEARCH = True      # False = compare embeddings in memory (fallback)

ASSESSMENT_DATE = "2026-12-29"
LATEST_QUARTER = "2026Q3"
MAX_DELEGATIONS = 8
TOOL_TIMEOUT_SECONDS = 30

RULES = {
    "v1": {"max_debt_to_equity": 3.0, "min_interest_coverage": 1.5, "effective_from": "2024-01-01"},
    "v2": {"max_debt_to_equity": 2.5, "min_interest_coverage": 2.0, "effective_from": "2026-01-01"},
}
MAX_SECTOR_SHARE_PCT = 30.0

COMPANIES = {
    "C1": ("Apex Foods", "Food"), "C2": ("Borealis Steel", "Metals"),
    "C3": ("Cedar Logistics", "Transport"), "C4": ("Delta Pharma", "Health"),
    "C5": ("Everest Retail", "Retail"), "C6": ("Falcon Energy", "Energy"),
    "C7": ("Glacier Textiles", "Textiles"), "C8": ("Harbor Tech", "Technology"),
}
