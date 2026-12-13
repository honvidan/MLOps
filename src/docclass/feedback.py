"""Lưu nhãn do người dùng sửa (human-in-the-loop) để retrain định kỳ.

Văn bản được che PII (email, số điện thoại, URL, số thẻ) trước khi ghi xuống đĩa.
"""
from __future__ import annotations

import sqlite3
import threading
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
    used_in_training INTEGER NOT NULL DEFAULT 0
)
"""


class FeedbackStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.FEEDBACK_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, text: str, correct_label: str, predicted_label: str | None = None,
            confidence: float | None = None, request_id: str | None = None,
            model_version: str | None = None) -> int:
        if correct_label not in config.LABELS:
            raise ValueError(f"correct_label phải thuộc {config.LABELS}")
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO feedback (created_at, request_id, text, predicted_label, correct_label, confidence,"
                " model_version) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), request_id, mask_pii(text), predicted_label,
                 correct_label, confidence, model_version))
            return int(cur.lastrowid)

    def to_frame(self, only_unused: bool = False) -> pd.DataFrame:
        q = "SELECT * FROM feedback" + (" WHERE used_in_training = 0" if only_unused else "")
        with self._conn() as c:
            return pd.read_sql_query(q, c)

    def mark_used(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock, self._conn() as c:
            c.executemany("UPDATE feedback SET used_in_training = 1 WHERE id = ?", [(int(i),) for i in ids])

    def stats(self) -> dict:
        df = self.to_frame()
        if df.empty:
            return {"total": 0, "unused": 0, "correction_rate": 0.0, "by_label": {}}
        corrected = df["predicted_label"].notna() & (df["predicted_label"] != df["correct_label"])
        return {
            "total": int(len(df)),
            "unused": int((df["used_in_training"] == 0).sum()),
            "correction_rate": float(corrected.mean()),
            "by_label": df["correct_label"].value_counts().to_dict(),
        }
