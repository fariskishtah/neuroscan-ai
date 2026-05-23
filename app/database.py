from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker


BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "neuroscan.db"
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


CASE_ANALYSIS_COLUMN_SQL = {
    "scan_type": "VARCHAR(120)",
    "symptoms": "TEXT",
    "clinical_history": "TEXT",
    "doctor_review_status": "VARCHAR(80) DEFAULT 'Pending Review'",
    "doctor_final_assessment": "TEXT",
    "follow_up_recommendation": "TEXT",
}


def ensure_case_analysis_columns() -> None:
    """Add new case workflow columns to older development SQLite databases."""
    inspector = inspect(engine)
    if "case_analyses" not in inspector.get_table_names():
        return

    existing_columns = {column["name"] for column in inspector.get_columns("case_analyses")}
    missing_columns = [
        (name, column_sql)
        for name, column_sql in CASE_ANALYSIS_COLUMN_SQL.items()
        if name not in existing_columns
    ]
    if not missing_columns:
        return

    with engine.begin() as connection:
        for name, column_sql in missing_columns:
            connection.execute(text(f"ALTER TABLE case_analyses ADD COLUMN {name} {column_sql}"))
        connection.execute(
            text(
                "UPDATE case_analyses "
                "SET doctor_review_status = 'Pending Review' "
                "WHERE doctor_review_status IS NULL OR doctor_review_status = ''"
            )
        )


def get_db():
    """FastAPI dependency that yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
