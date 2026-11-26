"""SQLite lookup for the flag descriptions maintained in data/flag_info.json."""
import json
import sqlite3
from contextlib import closing
from hashlib import sha256


def load_catalog(database, source):
    database.parent.mkdir(parents=True, exist_ok=True)
    seed = source.read_bytes() if source.is_file() else None
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS flags (
                country TEXT PRIMARY KEY, name_vi TEXT NOT NULL,
                meaning TEXT NOT NULL, source TEXT NOT NULL
            )
        """)
        connection.execute("CREATE TABLE IF NOT EXISTS catalog_version (digest TEXT PRIMARY KEY)")
        if seed is not None:
            digest = sha256(seed).hexdigest()
            current = connection.execute("SELECT 1 FROM catalog_version WHERE digest = ?", (digest,))
            if current.fetchone() is None:
                records = json.loads(seed.decode("utf-8-sig"))
                connection.execute("DELETE FROM flags")
                connection.executemany(
                    "INSERT INTO flags (country, name_vi, meaning, source) VALUES (?, ?, ?, ?)",
                    ((key, item.get("name_vi", key), item.get("meaning", ""), item.get("source", ""))
                     for key, item in records.items()),
                )
                connection.execute("DELETE FROM catalog_version")
                connection.execute("INSERT INTO catalog_version VALUES (?)", (digest,))
        rows = connection.execute("SELECT country, name_vi, meaning, source FROM flags")
        return {row["country"]: dict(row) for row in rows}
