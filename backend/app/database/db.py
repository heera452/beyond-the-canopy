"""Database engine and session configuration using SQLAlchemy ORM."""
from __future__ import annotations

import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_DB_PATH = BASE_DIR / "backend" / "ecosage.db"
DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def get_db():
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ensure_sqlite_migrations() -> None:
    """Apply safe, idempotent schema additions for existing SQLite databases."""
    if not DATABASE_URL.startswith("sqlite"):
        return
    import hashlib
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    if "observations" not in inspector.get_table_names():
        return
    columns = {col["name"] for col in inspector.get_columns("observations")}
    if "file_hash" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE observations ADD COLUMN file_hash VARCHAR(64)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_observations_file_hash ON observations (file_hash)"))

    # Backfill SHA-256 for any existing non-sample records whose file is still on disk (non-destructive)
    with SessionLocal() as db:
        from backend.app.models.models import Observation
        rows = (
            db.query(Observation)
            .filter(Observation.file_hash.is_(None), Observation.is_sample_data == False)  # noqa: E712
            .all()
        )
        updated = False
        for obs in rows:
            fp = obs.file_path
            if not fp or fp.startswith("sample://"):
                continue
            p = Path(fp)
            if p.is_file():
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                obs.file_hash = h.hexdigest()
                updated = True
        if updated:
            db.commit()


def init_db():
    """Create database tables if they do not yet exist."""
    from backend.app.models import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    _ensure_sqlite_migrations()

