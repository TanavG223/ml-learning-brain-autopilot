"""The second brain: a persistent, versioned knowledge graph (an Obsidian-style vault).

Everything the driving brain learns, gets wrong, crashes into, or thinks about ends up here as a *note*
(node) linked to other notes. Notes are never silently overwritten: each change writes a revision, and
when new evidence contradicts an old belief the old note is kept, marked ``superseded``, and linked to
the note that replaced it — so the history of what the brain used to believe (and why it changed its
mind) stays visible.

Storage is SQLite (WAL) so the live server, the torture workers and the CLI can all write to it.
``python -m brain2.export`` writes the same graph as a folder of Markdown files with [[wiki-links]],
which opens directly in Obsidian.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "brain2" / "vault" / "brain2.sqlite"

# note kinds (the graph colours them)
KINDS = ("crash", "family", "cause", "lesson", "belief", "concept", "thought", "model", "exam", "run",
         "category", "agent_kind", "real_crash", "variant", "hub")

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL, body TEXT DEFAULT '',
  data TEXT DEFAULT '{}', confidence REAL, status TEXT DEFAULT 'active',
  created REAL, updated REAL, hits INTEGER DEFAULT 1);
CREATE INDEX IF NOT EXISTS nodes_kind ON nodes(kind);
CREATE INDEX IF NOT EXISTS nodes_updated ON nodes(updated);
CREATE TABLE IF NOT EXISTS edges(
  src TEXT NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL, weight REAL DEFAULT 1.0, created REAL,
  PRIMARY KEY(src, dst, rel));
CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);
CREATE TABLE IF NOT EXISTS revisions(
  rid INTEGER PRIMARY KEY AUTOINCREMENT, node_id TEXT NOT NULL, ts REAL, title TEXT, body TEXT,
  data TEXT, confidence REAL, status TEXT, reason TEXT);
CREATE INDEX IF NOT EXISTS revisions_node ON revisions(node_id);
CREATE TABLE IF NOT EXISTS counts(
  key TEXT PRIMARY KEY, yes REAL DEFAULT 0, no REAL DEFAULT 0, extra TEXT DEFAULT '{}', updated REAL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def db_path() -> Path:
    return Path(os.environ.get("FSD_BRAIN2_DB", str(DEFAULT_DB)))


def writes_enabled() -> bool:
    return os.environ.get("FSD_BRAIN2_WRITE", "1") != "0"


class Store:
    """Thread-safe (one connection per thread) handle on the vault."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self.conn() as c:
            c.executescript(SCHEMA)

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.c = c
        return c

    # ------------------------------------------------------------------ notes
    def get(self, nid: str) -> dict | None:
        r = self.conn().execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone()
        return _row(r) if r else None

    def upsert(self, nid: str, kind: str, title: str, body: str = "", data: dict | None = None,
               confidence: float | None = None, status: str | None = None, reason: str = "",
               merge_data: bool = True, bump: bool = False) -> dict:
        """Create or update a note. A change to its title/body/confidence/status writes a revision."""
        now = time.time()
        c = self.conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            r = c.execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone()
            if r is None:
                st = status or "active"
                c.execute("INSERT INTO nodes(id,kind,title,body,data,confidence,status,created,updated,hits)"
                          " VALUES(?,?,?,?,?,?,?,?,?,1)",
                          (nid, kind, title, body, json.dumps(data or {}, default=str), confidence, st, now, now))
                c.execute("INSERT INTO revisions(node_id,ts,title,body,data,confidence,status,reason)"
                          " VALUES(?,?,?,?,?,?,?,?)", (nid, now, title, body, json.dumps(data or {}, default=str),
                                                       confidence, st, reason or "created"))
            else:
                old = _row(r)
                d = dict(old["data"]) if merge_data else {}
                d.update(data or {})
                st = status or old["status"]
                conf = old["confidence"] if confidence is None else confidence
                body = body if body else old["body"]
                changed = (title != old["title"] or body != old["body"] or st != old["status"]
                           or (conf is not None and old["confidence"] is not None
                               and abs(conf - old["confidence"]) > 0.02)
                           or (conf is None) != (old["confidence"] is None))
                c.execute("UPDATE nodes SET kind=?,title=?,body=?,data=?,confidence=?,status=?,updated=?,"
                          "hits=hits+? WHERE id=?",
                          (kind, title, body, json.dumps(d, default=str), conf, st, now, 1 if bump else 0, nid))
                if changed:
                    c.execute("INSERT INTO revisions(node_id,ts,title,body,data,confidence,status,reason)"
                              " VALUES(?,?,?,?,?,?,?,?)",
                              (nid, now, title, body, json.dumps(d, default=str), conf, st, reason or "updated"))
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise
        return self.get(nid)

    def link(self, src: str, dst: str, rel: str = "related", weight: float = 1.0):
        if src == dst:
            return
        self.conn().execute(
            "INSERT INTO edges(src,dst,rel,weight,created) VALUES(?,?,?,?,?) "
            "ON CONFLICT(src,dst,rel) DO UPDATE SET weight=excluded.weight",
            (src, dst, rel, weight, time.time()))

    def supersede(self, old_id: str, new_id: str, reason: str):
        """`new_id` replaces `old_id`: the old note stays (history), marked superseded."""
        old = self.get(old_id)
        if old is None:
            return
        self.upsert(old_id, old["kind"], old["title"], old["body"],
                    {"superseded_by": new_id, "superseded_reason": reason}, status="superseded",
                    reason=f"superseded: {reason}")
        self.link(new_id, old_id, "supersedes")

    def delete(self, nid: str):
        c = self.conn()
        c.execute("DELETE FROM nodes WHERE id=?", (nid,))
        c.execute("DELETE FROM edges WHERE src=? OR dst=?", (nid, nid))
        c.execute("DELETE FROM revisions WHERE node_id=?", (nid,))

    def prune(self, kind: str, keep: int):
        """Keep only the newest `keep` notes of a kind (thought journals grow without bound)."""
        ids = [r[0] for r in self.conn().execute(
            "SELECT id FROM nodes WHERE kind=? ORDER BY updated DESC LIMIT -1 OFFSET ?", (kind, keep))]
        for nid in ids:
            self.delete(nid)
        return len(ids)

    # ------------------------------------------------------------------ evidence counters
    def count(self, key: str, yes: float = 0.0, no: float = 0.0, extra: dict | None = None):
        c = self.conn()
        c.execute("INSERT INTO counts(key,yes,no,extra,updated) VALUES(?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                  "yes=yes+excluded.yes, no=no+excluded.no, updated=excluded.updated",
                  (key, yes, no, json.dumps(extra or {}), time.time()))
        if extra:
            r = c.execute("SELECT extra FROM counts WHERE key=?", (key,)).fetchone()
            ex = json.loads(r[0] or "{}")
            for k, v in extra.items():
                if isinstance(v, list):
                    ex[k] = (ex.get(k, []) + v)[-400:]
                elif isinstance(v, (int, float)):
                    ex[k] = ex.get(k, 0) + v
                else:
                    ex[k] = v
            c.execute("UPDATE counts SET extra=? WHERE key=?", (json.dumps(ex), key))

    def counts(self) -> dict:
        return {r["key"]: {"yes": r["yes"], "no": r["no"], "extra": json.loads(r["extra"] or "{}")}
                for r in self.conn().execute("SELECT * FROM counts")}

    def meta(self, key: str, value=None):
        c = self.conn()
        if value is None:
            r = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return json.loads(r[0]) if r else None
        c.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                  (key, json.dumps(value, default=str)))

    # ------------------------------------------------------------------ reads for the UI
    def graph(self, kinds: list[str] | None = None, limit: int = 2500) -> dict:
        c = self.conn()
        q = "SELECT id,kind,title,confidence,status,updated,hits,data FROM nodes"
        args: list = []
        if kinds:
            q += f" WHERE kind IN ({','.join('?' * len(kinds))})"
            args += kinds
        q += " ORDER BY updated DESC LIMIT ?"
        args.append(limit)
        nodes = []
        for r in c.execute(q, args):
            d = json.loads(r["data"] or "{}")
            nodes.append({"id": r["id"], "kind": r["kind"], "title": r["title"], "confidence": r["confidence"],
                          "status": r["status"], "updated": r["updated"], "hits": r["hits"],
                          "tag": d.get("tag")})
        ids = {n["id"] for n in nodes}
        edges = [{"src": r["src"], "dst": r["dst"], "rel": r["rel"], "w": r["weight"]}
                 for r in c.execute("SELECT src,dst,rel,weight FROM edges") if r["src"] in ids and r["dst"] in ids]
        stats = {r[0]: r[1] for r in c.execute("SELECT kind, COUNT(*) FROM nodes GROUP BY kind")}
        rev = c.execute("SELECT COUNT(*) FROM revisions").fetchone()[0]
        sup = c.execute("SELECT COUNT(*) FROM nodes WHERE status='superseded'").fetchone()[0]
        last = c.execute("SELECT MAX(updated) FROM nodes").fetchone()[0]
        return {"nodes": nodes, "edges": edges, "stats": {"by_kind": stats, "revisions": rev,
                                                         "superseded": sup, "updated": last}}

    def note(self, nid: str) -> dict | None:
        n = self.get(nid)
        if n is None:
            return None
        c = self.conn()
        n["revisions"] = [dict(r) | {"data": json.loads(r["data"] or "{}")} for r in c.execute(
            "SELECT ts,title,body,data,confidence,status,reason FROM revisions WHERE node_id=? ORDER BY rid DESC LIMIT 40",
            (nid,))]
        links = []
        for r in c.execute("SELECT e.src,e.dst,e.rel,n.title,n.kind,n.status FROM edges e JOIN nodes n ON "
                           "n.id = CASE WHEN e.src=? THEN e.dst ELSE e.src END WHERE e.src=? OR e.dst=?",
                           (nid, nid, nid)):
            other = r["dst"] if r["src"] == nid else r["src"]
            links.append({"id": other, "rel": r["rel"], "dir": "out" if r["src"] == nid else "in",
                          "title": r["title"], "kind": r["kind"], "status": r["status"]})
        n["links"] = links
        return n

    def recent(self, n: int = 30) -> list[dict]:
        rows = self.conn().execute(
            "SELECT r.node_id, r.ts, r.reason, r.title, n.kind FROM revisions r JOIN nodes n ON n.id=r.node_id "
            "ORDER BY r.rid DESC LIMIT ?", (n,))
        return [dict(r) for r in rows]


def _row(r) -> dict:
    d = dict(r)
    d["data"] = json.loads(d.get("data") or "{}")
    return d


_STORE: Store | None = None
_STORE_LOCK = threading.Lock()


def store() -> Store:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None or _STORE.path != db_path():
            _STORE = Store()
        return _STORE
