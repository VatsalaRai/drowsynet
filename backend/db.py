"""Session storage. Postgres when DATABASE_URL is set (persistent, use this in production), else SQLite (local/dev; ephemeral on free Spaces)."""
import os, json, sqlite3, threading
from pathlib import Path

URL = os.getenv("DATABASE_URL", "")
PG = URL.startswith("postgres")
SQLITE_PATH = os.getenv("SQLITE_PATH", str(Path(__file__).parent / "data" / "sessions.db"))
_lock = threading.Lock()
COLS = "id,client_id,started_ms,secs,avg_score,max_score,drowsy_pct,avg_perclos,yawns,mode,series,created_at"
DDL = """CREATE TABLE IF NOT EXISTS sessions(
 id TEXT PRIMARY KEY, client_id TEXT, started_ms BIGINT, secs INTEGER, avg_score REAL, max_score REAL,
 drowsy_pct REAL, avg_perclos REAL, yawns INTEGER, mode TEXT, series TEXT, created_at TEXT)"""


def _run(sql, params=(), fetch=False):
    if PG:
        import psycopg
        from psycopg.rows import dict_row
        with psycopg.connect(URL, row_factory=dict_row, connect_timeout=10) as c:
            cur = c.execute(sql.replace("?", "%s"), params)
            return cur.fetchall() if fetch else None
    Path(SQLITE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        c = sqlite3.connect(SQLITE_PATH); c.row_factory = sqlite3.Row
        try:
            cur = c.execute(sql, params); c.commit()
            return [dict(r) for r in cur.fetchall()] if fetch else None
        finally:
            c.close()


def init():
    _run(DDL)


def insert(rec: dict):
    _run(f"INSERT INTO sessions({COLS}) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT (id) DO NOTHING",
         (rec["id"], rec["client_id"], rec["started_ms"], rec["secs"], rec["avg_score"], rec["max_score"], rec["drowsy_pct"],
          rec["avg_perclos"], rec["yawns"], rec["mode"], json.dumps(rec["series"]), rec["created_at"]))


def list_all(limit=1000):
    return _run(f"SELECT {COLS} FROM sessions ORDER BY started_ms DESC LIMIT ?", (int(limit),), fetch=True)


def delete(sid):
    _run("DELETE FROM sessions WHERE id = ?", (sid,))


def delete_all():
    _run("DELETE FROM sessions")
