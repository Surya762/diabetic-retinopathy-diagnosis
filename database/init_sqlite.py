"""
database/init_sqlite.py
One-click SQLite setup — no PostgreSQL or MySQL needed.
Run: python database/init_sqlite.py
Creates dr_diagnosis.db in the project root.
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "dr_diagnosis.db")
SCHEMA  = os.path.join(os.path.dirname(__file__), "schema_sqlite.sql")

def init():
    conn = sqlite3.connect(DB_PATH)
    with open(SCHEMA, "r") as f:
        conn.executescript(f.read())
    conn.commit()

    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM patients")
    count = cur.fetchone()[0]
    conn.close()

    print(f"SQLite database created: {os.path.abspath(DB_PATH)}")
    print(f"Patients seeded: {count}")
    print("Ready! Set DB_TYPE=sqlite in your .env to use this database.")

if __name__ == "__main__":
    init()
