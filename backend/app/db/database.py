from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

DATABASE_URL = "sqlite:///./database.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


class Base(DeclarativeBase):
    pass


def ensure_audit_columns() -> None:
    """Add result columns to existing SQLite audit tables."""
    with engine.begin() as connection:
        rows = connection.exec_driver_sql("PRAGMA table_info(audit_sessions)").fetchall()
        if not rows:
            return
        columns = {row[1] for row in rows}
        if "result_json" not in columns:
            connection.exec_driver_sql(
                "ALTER TABLE audit_sessions ADD COLUMN result_json TEXT"
            )
        if "error_message" not in columns:
            connection.exec_driver_sql(
                "ALTER TABLE audit_sessions ADD COLUMN error_message VARCHAR(500)"
            )


def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()