import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "memory.db"

with sqlite3.connect(DB_PATH) as conn:

    records = conn.execute("""
        SELECT * FROM memory
    """).fetchall()

    print("STORED AI AGENT MEMORY")
    print("=" * 60)

    for record in records:

        print("ID:", record[0])
        print("Key:", record[1])
        print("Value:", record[2])
        print("Created:", record[3])
        print("-" * 60)

    print("Total memories:", len(records))