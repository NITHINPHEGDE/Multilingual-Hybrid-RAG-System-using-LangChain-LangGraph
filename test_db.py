from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

try:
    engine = create_engine(DATABASE_URL)

    with engine.connect() as connection:

        result = connection.execute(text("SELECT version()"))

        print("Connection successful!")
        print("PostgreSQL Version:", result.fetchone()[0])

        # Check pgvector
        result = connection.execute(
            text("""
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector'
            """)
        )

        print("pgvector Version:", result.fetchone())

except Exception as e:
    print("Connection failed!")
    print(e)