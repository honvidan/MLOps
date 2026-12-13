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
