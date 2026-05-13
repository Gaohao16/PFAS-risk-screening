from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BASE_DIR / "00_project"
SOURCES_DIR = BASE_DIR / "01_sources"
RAW_OFFICIAL_DIR = SOURCES_DIR / "raw_official"
RAW_LIT_DIR = SOURCES_DIR / "raw_literature"
DATA_INV_DIR = BASE_DIR / "02_data_inventory"
RAW_TABLES_DIR = DATA_INV_DIR / "raw_tables"
PROCESSED_DIR = DATA_INV_DIR / "processed"
ANALYSIS_PLAN_DIR = BASE_DIR / "03_analysis_plan"
MODELING_DIR = BASE_DIR / "03_modeling"
MODEL_DATA_DIR = MODELING_DIR / "data"
MODEL_RESULTS_DIR = MODELING_DIR / "results"
MANUSCRIPT_DIR = BASE_DIR / "04_manuscript"
SCRIPTS_DIR = BASE_DIR / "05_scripts"
LOGS_DIR = BASE_DIR / "07_logs"


def ensure_project_dirs() -> None:
    for path in [
        PROJECT_DIR,
        SOURCES_DIR,
        RAW_OFFICIAL_DIR,
        RAW_LIT_DIR,
        DATA_INV_DIR,
        RAW_TABLES_DIR,
        PROCESSED_DIR,
        ANALYSIS_PLAN_DIR,
        MODELING_DIR,
        MODEL_DATA_DIR,
        MODEL_RESULTS_DIR,
        MANUSCRIPT_DIR,
        SCRIPTS_DIR,
        LOGS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


ensure_project_dirs()
