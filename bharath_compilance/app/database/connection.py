from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session

import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL is missing from the project .env file."
    )

if not DATABASE_URL.startswith("postgresql+psycopg://"):
    raise ValueError(
        "DATABASE_URL must use the postgresql+psycopg:// driver."
    )

class Base(DeclarativeBase):
    pass



engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    echo=False,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


def test_connection():

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT version()")
            )

            print("PostgreSQL connection successful.")

            print(result.scalar())

            return True

    except Exception as error:

        print("PostgreSQL connection failed.")

        print(f"Error: {error}")

        return False

def init_db():

    # Import models so SQLAlchemy registers their tables.
    from app.database import models

    try:

        with engine.begin() as connection:

            connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS vector")
            )

        Base.metadata.create_all(bind=engine)

        print("pgvector extension initialized.")
        print("Database tables created successfully.")

    except Exception as error:

        print(f"Database initialization failed: {error}")

        raise

def check_database_health():

    try:

        with engine.connect() as connection:

            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "PostgreSQL",
            "vector_extension": "configured",
        }

    except Exception as error:

        return {
            "status": "unhealthy",
            "error": str(error),
        }


def close_database():

    engine.dispose()

    print("Database connections closed.")