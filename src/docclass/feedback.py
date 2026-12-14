"""Lưu nhãn do người xử lý sửa (human-in-the-loop) kèm trạng thái kiểm duyệt & cách ly nhiễu.

- Văn bản được che PII (email, số điện thoại, URL, số thẻ) trước khi ghi xuống đĩa.
- Hỗ trợ kiểm duyệt (`verified`) và cách ly mẫu mâu thuẫn / trùng tập test (`quarantined`) để chống Data Poisoning.
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from docclass import config
from docclass.text import mask_pii

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT,
    text TEXT NOT NULL,
    predicted_label TEXT,
    correct_label TEXT NOT NULL,
    confidence REAL,
    model_version TEXT,
    used_in_training INTEGER NOT NULL DEFAULT 0,
    verified INTEGER NOT NULL DEFAULT 1,
    quarantined INTEGER NOT NULL DEFAULT 0,
    reviewer_id TEXT,
    note TEXT
)
"""

_EXTRA_COLUMNS = {
    "verified": "INTEGER NOT NULL DEFAULT 1",
    "quarantined": "INTEGER NOT NULL DEFAULT 0",
    "reviewer_id": "TEXT",
    "note": "TEXT",
}


class FeedbackStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.FEEDBACK_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._conn()) as c, c:
            c.execute(SCHEMA)
            existing = {row[1] for row in c.execute("PRAGMA table_info(feedback)").fetchall()}
            for col, spec in _EXTRA_COLUMNS.items():
                if col not in existing:
                    c.execute(f"ALTER TABLE feedback ADD COLUMN {col} {spec}")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, text: str, correct_label: str, predicted_label: str | None = None,
            confidence: float | None = None, request_id: str | None = None,
            model_version: str | None = None, verified: bool = True,
            reviewer_id: str | None = None) -> int:
        if correct_label not in config.LABELS:
            raise ValueError(f"correct_label phải thuộc {config.LABELS}")
        with self._lock, closing(self._conn()) as c, c:
            cur = c.execute(
                "INSERT INTO feedback (created_at, request_id, text, predicted_label, correct_label, confidence,"
                " model_version, verified, reviewer_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), request_id, mask_pii(text), predicted_label,
                 correct_label, confidence, model_version, int(bool(verified)), reviewer_id))
            return int(cur.lastrowid)

    def to_frame(self, only_unused: bool = False, only_verified: bool = False,
                 exclude_quarantined: bool = True) -> pd.DataFrame:
        clauses = []
        if only_unused:
            clauses.append("used_in_training = 0")
        if only_verified:
            clauses.append("verified = 1")
        if exclude_quarantined:
            clauses.append("quarantined = 0")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with closing(self._conn()) as c:
            return pd.read_sql_query("SELECT * FROM feedback" + where, c)

    def mark_used(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock, closing(self._conn()) as c, c:
            c.executemany("UPDATE feedback SET used_in_training = 1 WHERE id = ?", [(int(i),) for i in ids])

    def verify(self, ids: list[int], reviewer_id: str = "human-reviewer") -> int:
        if not ids:
            return 0
        with self._lock, closing(self._conn()) as c, c:
            cur = c.executemany(
                "UPDATE feedback SET verified = 1, quarantined = 0, reviewer_id = ? WHERE id = ?",
                [(reviewer_id, int(i)) for i in ids],
            )
            return int(cur.rowcount or len(ids))

    def quarantine(self, ids: list[int], note: str = "quarantined") -> None:
        if not ids:
            return
        with self._lock, closing(self._conn()) as c, c:
            c.executemany("UPDATE feedback SET quarantined = 1, note = ? WHERE id = ?",
                          [(note, int(i)) for i in ids])

    def stats(self) -> dict:
        df = self.to_frame(exclude_quarantined=False)
        if df.empty:
            return {"total": 0, "unused": 0, "unverified": 0, "quarantined": 0,
                    "correction_rate": 0.0, "by_label": {}}
        clean = df[df["quarantined"] == 0]
        corrected = clean["predicted_label"].notna() & (clean["predicted_label"] != clean["correct_label"])
        ready_unused = (clean["used_in_training"] == 0) & (clean["verified"] == 1)
        return {
            "total": int(len(df)),
            "unused": int(ready_unused.sum()),
            "unverified": int(((clean["used_in_training"] == 0) & (clean["verified"] == 0)).sum()),
            "quarantined": int((df["quarantined"] == 1).sum()),
            "correction_rate": float(corrected.mean()) if len(clean) else 0.0,
            "by_label": clean["correct_label"].value_counts().to_dict(),
        }
