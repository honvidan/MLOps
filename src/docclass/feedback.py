"""Lưu nhãn do người xử lý sửa (human-in-the-loop) kèm trạng thái kiểm duyệt & cách ly nhiễu.

- Văn bản được che PII (email, số điện thoại, URL, số thẻ) trước khi ghi xuống đĩa.
- Hỗ trợ kiểm duyệt (`verified`) và cách ly mẫu mâu thuẫn / trùng tập test (`quarantined`) để chống Data Poisoning.
- Chủ đề con (`sub_label`, tuỳ chọn): sau khi chọn 1 trong 4 nhãn, người sửa có thể chọn hoặc tạo thêm một chủ đề
  nhỏ hơn (ví dụ Sports → Football). Chủ đề con **chỉ được lưu lại** để dùng về sau; model vẫn học 4 nhãn. Muốn
  tự động phân loại chủ đề con thì phải gom đủ nhãn rồi train một model mới.
"""
from __future__ import annotations

import re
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
    note TEXT,
    sub_label TEXT,
    evaluated INTEGER NOT NULL DEFAULT 0
)
"""

SUBTOPIC_SCHEMA = """
CREATE TABLE IF NOT EXISTS subtopics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_label TEXT NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (parent_label, name)
)
"""

# Cột thêm sau phiên bản đầu: DB cũ được ALTER TABLE khi mở (migration tự động, dữ liệu cũ giữ nguyên, cột mới NULL)
_EXTRA_COLUMNS = {
    "verified": "INTEGER NOT NULL DEFAULT 1",
    "quarantined": "INTEGER NOT NULL DEFAULT 0",
    "reviewer_id": "TEXT",
    "note": "TEXT",
    "sub_label": "TEXT",
    "evaluated": "INTEGER NOT NULL DEFAULT 0",
}
MAX_SUBTOPIC_CHARS = 60


def normalize_subtopic(name: str | None) -> str | None:
    """Bỏ khoảng trắng thừa; chuỗi rỗng thành None. Giới hạn độ dài để danh sách thả xuống gọn."""
    if name is None:
        return None
    name = re.sub(r"\s+", " ", str(name)).strip()
    if not name:
        return None
    if len(name) > MAX_SUBTOPIC_CHARS:
        raise ValueError(f"Tên chủ đề con tối đa {MAX_SUBTOPIC_CHARS} ký tự")
    return name


class FeedbackStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.FEEDBACK_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._conn()) as c, c:
            c.execute(SCHEMA)
            c.execute(SUBTOPIC_SCHEMA)
            existing = {row[1] for row in c.execute("PRAGMA table_info(feedback)").fetchall()}
            for col, spec in _EXTRA_COLUMNS.items():
                if col not in existing:
                    c.execute(f"ALTER TABLE feedback ADD COLUMN {col} {spec}")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, text: str, correct_label: str, predicted_label: str | None = None,
            confidence: float | None = None, request_id: str | None = None,
            model_version: str | None = None, verified: bool = True,
            reviewer_id: str | None = None, sub_label: str | None = None) -> int:
        if correct_label not in config.LABELS:
            raise ValueError(f"correct_label phải thuộc {config.LABELS}")
        sub_label = normalize_subtopic(sub_label)
        with self._lock, closing(self._conn()) as c, c:
            if sub_label:
                sub_label = self._ensure_subtopic(c, correct_label, sub_label)
            cur = c.execute(
                "INSERT INTO feedback (created_at, request_id, text, predicted_label, correct_label, confidence,"
                " model_version, verified, reviewer_id, sub_label) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), request_id, mask_pii(text), predicted_label,
                 correct_label, confidence, model_version, int(bool(verified)), reviewer_id, sub_label))
            return int(cur.lastrowid)

    # ---------------------------------------------------------------- chủ đề con
    @staticmethod
    def _ensure_subtopic(c: sqlite3.Connection, parent_label: str, name: str) -> str:
        """Trả về tên đã có (so không phân biệt hoa thường, kể cả chữ có dấu) hoặc thêm mới. Gọi trong transaction."""
        key = name.casefold()
        for (existing,) in c.execute("SELECT name FROM subtopics WHERE parent_label = ?", (parent_label,)):
            if str(existing).casefold() == key:
                return str(existing)
        c.execute("INSERT INTO subtopics (parent_label, name, created_at) VALUES (?, ?, ?)",
                  (parent_label, name, datetime.now(timezone.utc).isoformat()))
        return name

    def add_subtopic(self, parent_label: str, name: str) -> tuple[str, bool]:
        """Nút "+" trên giao diện: tạo chủ đề con mới dưới một trong 4 nhãn. Trả về (tên, có tạo mới không)."""
        if parent_label not in config.LABELS:
            raise ValueError(f"parent_label phải thuộc {config.LABELS}")
        clean = normalize_subtopic(name)
        if not clean:
            raise ValueError("Tên chủ đề con không được rỗng")
        with self._lock, closing(self._conn()) as c, c:
            before = c.execute("SELECT COUNT(*) FROM subtopics").fetchone()[0]
            stored = self._ensure_subtopic(c, parent_label, clean)
            created = c.execute("SELECT COUNT(*) FROM subtopics").fetchone()[0] > before
        return stored, bool(created)

    def list_subtopics(self, parent_label: str | None = None) -> dict[str, list[str]]:
        """{nhãn: [chủ đề con, ...]} sắp theo bảng chữ cái, mọi nhãn đều có khoá (kể cả danh sách rỗng)."""
        labels = [parent_label] if parent_label else list(config.LABELS)
        out: dict[str, list[str]] = {lab: [] for lab in labels}
        with closing(self._conn()) as c:
            rows = c.execute("SELECT parent_label, name FROM subtopics").fetchall()
        for parent, name in sorted(rows, key=lambda r: str(r[1]).casefold()):
            if parent in out:
                out[parent].append(name)
        return out

    def get(self, feedback_id: int) -> dict:
        with closing(self._conn()) as c:
            c.row_factory = sqlite3.Row
            row = c.execute("SELECT * FROM feedback WHERE id = ?", (int(feedback_id),)).fetchone()
        return dict(row) if row else {}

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

    def mark_evaluated(self, ids: list[int]) -> None:
        """Đã qua một vòng retrain (dù promote hay bị từ chối): không tự kích hoạt vòng mới, vẫn được học tiếp."""
        if not ids:
            return
        with self._lock, closing(self._conn()) as c, c:
            c.executemany("UPDATE feedback SET evaluated = 1 WHERE id = ?", [(int(i),) for i in ids])

    def pending(self, limit: int = 200) -> tuple[int, list[dict]]:
        """(tổng số feedback chờ duyệt, `limit` bài mới nhất)."""
        where = "FROM feedback WHERE verified = 0 AND quarantined = 0 AND used_in_training = 0"
        with closing(self._conn()) as c:
            c.row_factory = sqlite3.Row
            total = c.execute(f"SELECT COUNT(*) {where}").fetchone()[0]
            rows = c.execute(f"SELECT * {where} ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return total, [dict(r) for r in rows]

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
            return {"total": 0, "unused": 0, "new": 0, "unverified": 0, "quarantined": 0,
                    "correction_rate": 0.0, "by_label": {}, "by_sub_label": {}}
        clean = df[df["quarantined"] == 0]
        corrected = clean["predicted_label"].notna() & (clean["predicted_label"] != clean["correct_label"])
        ready_unused = (clean["used_in_training"] == 0) & (clean["verified"] == 1)
        return {
            "total": int(len(df)),
            "unused": int(ready_unused.sum()),
            "new": int((ready_unused & (clean["evaluated"] == 0)).sum()),
            "unverified": int(((clean["used_in_training"] == 0) & (clean["verified"] == 0)).sum()),
            "quarantined": int((df["quarantined"] == 1).sum()),
            "correction_rate": float(corrected.mean()) if len(clean) else 0.0,
            "by_label": clean["correct_label"].value_counts().to_dict(),
            "by_sub_label": {lab: grp["sub_label"].value_counts().to_dict()
                             for lab, grp in clean[clean["sub_label"].notna()].groupby("correct_label")},
        }
