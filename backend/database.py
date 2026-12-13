
import os
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "AI_SCHOLAR_DATABASE_URL",
    "sqlite:///./backend/data/ai_scholar.db",
)

if DATABASE_URL.startswith("sqlite:///"):
    Path(DATABASE_URL.removeprefix("sqlite:///")).parent.mkdir(
        parents=True, exist_ok=True
    )

engine = create_engine(
    DATABASE_URL,
    connect_args=(
        {"check_same_thread": False}
        if DATABASE_URL.startswith("sqlite")
        else {}
    ),
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Add new columns to existing SQLite databases
NEW_COLUMNS = {
    "conversations": {
        "summary_message_count": "INTEGER NOT NULL DEFAULT 0",
        "user_id": "VARCHAR REFERENCES users(id) ON DELETE CASCADE",
    },
    "messages": {
        "sources": "TEXT",
        "route_outcome": "VARCHAR",
    },
}


def create_tables():
    from backend import models

    Base.metadata.create_all(bind=engine)

    if not DATABASE_URL.startswith("sqlite"):
        return

    with engine.connect() as connection:
        for table, columns in NEW_COLUMNS.items():
            existing = {
                column[1]
                for column in connection.execute(
                    text(f"PRAGMA table_info({table})")
                ).fetchall()
            }
            for name, definition in columns.items():
                if name not in existing:
                    connection.execute(
                        text(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
                    )
        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_conversations_user_id "
                "ON conversations (user_id)"
            )
        )
        connection.commit()
