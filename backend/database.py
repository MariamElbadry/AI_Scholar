
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./backend/data/ai_scholar.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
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


def create_tables():
    from backend import models

    Base.metadata.create_all(bind=engine)

    # Add new columns to existing SQLite databases
    with engine.connect() as connection:
        columns = connection.execute(
            text("PRAGMA table_info(conversations)")
        ).fetchall()

        column_names = [column[1] for column in columns]

        if "summary_message_count" not in column_names:
            connection.execute(
                text("""
                    ALTER TABLE conversations
                    ADD COLUMN summary_message_count INTEGER
                    NOT NULL DEFAULT 0
                """)
            )
            connection.commit()
