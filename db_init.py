"""Create the SymptomAI PostgreSQL tables.

Run after PostgreSQL is running and the target database exists:
    python db_init.py

Safe to run repeatedly; it also upgrades tables created by older versions
of the project without deleting data.
"""
from dotenv import load_dotenv

load_dotenv()

from database import connection_settings, init_db  # noqa: E402


if __name__ == "__main__":
    init_db()
    print(f"SymptomAI database tables are ready in '{connection_settings()['dbname']}'.")
