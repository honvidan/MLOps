"""Unit test: kho feedback (che PII, thống kê, đánh dấu đã dùng)."""
import pytest

from docclass.feedback import FeedbackStore


def test_add_masks_pii_and_stats(tmp_path):
    s = FeedbackStore(tmp_path / "fb.db")
    s.add("Contact alice@corp.com about the merger", "Business", predicted_label="World", confidence=0.6)
    s.add("Team wins", "Sports", predicted_label="Sports")
    df = s.to_frame()
    assert "alice@corp.com" not in df["text"].iloc[0] and "<EMAIL>" in df["text"].iloc[0]
    st = s.stats()
    assert st["total"] == 2 and st["unused"] == 2 and st["correction_rate"] == 0.5


def test_mark_used(tmp_path):
    s = FeedbackStore(tmp_path / "fb.db")
    ids = [s.add(f"text {i}", "World") for i in range(3)]
    s.mark_used(ids[:2])
    assert len(s.to_frame(only_unused=True)) == 1


def test_invalid_label(tmp_path):
    with pytest.raises(ValueError):
        FeedbackStore(tmp_path / "fb.db").add("x", "Politics")


def test_verification_and_quarantine_gates(tmp_path):
    s = FeedbackStore(tmp_path / "fb.db")
    id1 = s.add("Unverified crowd submission", "World", verified=False)
    id2 = s.add("Verified reviewer submission", "Sports", verified=True)
    assert s.stats()["unused"] == 1 and s.stats()["unverified"] == 1
    s.verify([id1], reviewer_id="lead-editor")
    assert s.stats()["unused"] == 2 and s.stats()["unverified"] == 0
    s.quarantine([id2], note="conflict")
    assert s.stats()["unused"] == 1 and s.stats()["quarantined"] == 1
    assert len(s.to_frame(only_unused=True, only_verified=True)) == 1


# ---------------------------------------------------------------- chủ đề con
def test_sub_label_is_stored_and_registered(tmp_path):
    s = FeedbackStore(tmp_path / "fb.db")
    fid = s.add("Messi scores again", "Sports", sub_label="  Football  ")
    s.add("Nadal wins in Paris", "Sports", sub_label=None)
    assert s.get(fid)["sub_label"] == "Football"
    assert s.list_subtopics("Sports") == {"Sports": ["Football"]}
    assert s.stats()["by_sub_label"] == {"Sports": {"Football": 1}}
    # model vẫn chỉ thấy 4 nhãn chính
    assert set(s.to_frame()["correct_label"]) == {"Sports"}


def test_add_subtopic_dedupes_case_insensitively(tmp_path):
    s = FeedbackStore(tmp_path / "fb.db")
    assert s.add_subtopic("Sports", "Bóng đá") == ("Bóng đá", True)
    assert s.add_subtopic("Sports", "BÓNG ĐÁ") == ("Bóng đá", False)
    assert s.add_subtopic("World", "Bóng đá") == ("Bóng đá", True)  # cùng tên nhưng khác nhãn chính
    fid = s.add("Derby tonight", "Sports", sub_label="bóng đá")
    assert s.get(fid)["sub_label"] == "Bóng đá"
    listed = s.list_subtopics()
    assert set(listed) == {"World", "Sports", "Business", "Sci/Tech"} and listed["Sports"] == ["Bóng đá"]


@pytest.mark.parametrize("parent,name", [("Politics", "Elections"), ("Sports", "   "), ("Sports", "x" * 61)])
def test_add_subtopic_rejects_bad_input(tmp_path, parent, name):
    with pytest.raises(ValueError):
        FeedbackStore(tmp_path / "fb.db").add_subtopic(parent, name)


def test_migrates_old_db_without_sub_label(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:  # bảng feedback của phiên bản đầu (chưa có cột kiểm duyệt, chủ đề con)
        c.execute("CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,"
                  " request_id TEXT, text TEXT NOT NULL, predicted_label TEXT, correct_label TEXT NOT NULL,"
                  " confidence REAL, model_version TEXT, used_in_training INTEGER NOT NULL DEFAULT 0)")
        c.execute("INSERT INTO feedback (created_at, text, correct_label) VALUES ('2026-01-01', 'old row', 'World')")
    s = FeedbackStore(db)
    df = s.to_frame()
    assert {"sub_label", "verified", "quarantined"} <= set(df.columns)
    assert len(df) == 1 and df["sub_label"].isna().all()
    s.add("new row", "World", sub_label="Middle East")
    assert s.list_subtopics("World") == {"World": ["Middle East"]}
