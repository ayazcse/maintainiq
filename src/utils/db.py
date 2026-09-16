"""
Database connection helper.

The pipeline is written against SQLAlchemy Core/pandas so it works
identically against SQLite (default, zero-setup) and PostgreSQL
(set DB_ENGINE=postgres in .env). No SQL in this project uses
engine-specific syntax outside of database/schema/postgres_schema.sql,
which is Postgres-only DDL (SERIAL, etc.) provided for production use.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from config.settings import DB  # noqa: E402
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        connect_args = {"check_same_thread": False} if DB.engine == "sqlite" else {}
        _engine = create_engine(DB.sqlalchemy_url, connect_args=connect_args, future=True)
    return _engine


def reset_engine() -> None:
    """Used by tests to force a fresh engine against a temp DB."""
    global _engine
    _engine = None
