"""Data quality: dữ liệu AG News đã làm sạch phải qua schema pandera; schema phải bắt được dữ liệu lỗi."""
import json

import pandas as pd

from docclass import config
from docclass.data import clean_split, prepare
from docclass.validation import build_schema, check_leakage, validate


def test_processed_splits_pass_validation(dataset):
    for df in dataset:
        rep = validate(df, min_rows=min(100, len(df)))
        assert rep.success, rep.failures


def test_sizes_match_prepare_stats(dataset):
    train, val, test = dataset
    stats = json.loads((config.REPORTS_DIR / "prepare_stats.json").read_text())
    assert len(train) == stats["rows_train"] and len(val) == stats["rows_val"] and len(test) == stats["rows_test"]
    assert len(train) + len(val) <= 120_000 and len(test) <= 7_600


def test_balanced_classes(dataset):
    train, _, test = dataset
    for df in (train, test):
        share = df["label"].value_counts(normalize=True)
        assert set(share.index) == set(config.LABELS)
        assert share.max() - share.min() < 0.02


def test_no_leakage_between_splits(dataset):
    train, val, test = dataset
    for other in (val, test):
        ok, overlap = check_leakage(train, other, max_ratio=0.0)
        assert ok, overlap


def test_text_cleaned(dataset):
    text = dataset[0]["text"]
    assert not text.str.contains(r"#\d+;|&lt;|&quot;|\\\\", regex=True).any()
    assert 100 < text.str.len().median() < 500


def _good(n=200):
    return pd.DataFrame({"text": [f"news article number {i} about markets" for i in range(n)],
                         "label": (config.LABELS * (n // 4))})


def test_validation_detects_bad_data():
    assert validate(_good()).success
    bad = _good()
    bad.loc[0, "text"] = ""
    bad.loc[1, "label"] = "Politics"
    bad.loc[2:60, "text"] = "duplicate text about markets"
    rep = validate(bad)
    assert {"text_length_bounds", "labels_in_set", "duplicate_ratio", "no_label_conflict"} <= set(rep.failures)


def test_validation_detects_imbalance_and_missing_class():
    df = _good()
    df["label"] = ["World"] * 160 + ["Sports"] * 40
    rep = validate(df)
    assert {"class_balance", "all_classes_present"} <= set(rep.failures)


def test_validation_missing_columns():
    rep = validate(pd.DataFrame({"body": ["x"]}))
    assert rep.failures == ["schema"]


def test_schema_is_pandera():
    schema = build_schema()
    assert set(schema.columns) >= {"text", "label"}


def test_clean_split_removes_duplicates_conflicts_and_leakage():
    raw = pd.DataFrame({"class_index": [1, 1, 2, 3, 3, 4],
                        "title": ["A", "A", "Same", "Same", "Leak", "Ok"],
                        "description": ["world news here", "world news here", "text body", "text body",
                                        "this one is also in test", "fine article"]})
    test = pd.DataFrame({"class_index": [3], "title": ["Leak"], "description": ["this one is also in test"]})
    tr, te, stats = clean_split(prepare(raw), prepare(test), min_chars=5)
    assert stats["train_removed_duplicates"] == 1
    assert stats["train_removed_label_conflict"] == 2
    assert stats["train_removed_leakage"] == 1
    assert len(tr) == 2 and len(te) == 1


def test_clean_split_preserves_benchmark_test_set():
    raw = pd.DataFrame({"class_index": [1, 2], "title": ["T1", "DupTest"],
                        "description": ["valid train story here", "identical benchmark test row"]})
    test = pd.DataFrame({"class_index": [2, 2], "title": ["DupTest", "DupTest"],
                         "description": ["identical benchmark test row", "identical benchmark test row"]})
    tr, te, stats = clean_split(prepare(raw), prepare(test), min_chars=5, preserve_test=True)
    assert len(te) == 2 and stats["test_removed_duplicates"] == 0
    assert stats["test_internal_duplicates"] == 1
    assert stats["train_removed_leakage"] == 1 and len(tr) == 1
