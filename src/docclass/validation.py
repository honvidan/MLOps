"""Kiểm tra chất lượng dữ liệu bằng pandera (stage `validate` của DVC, chạy trước khi train và trong CI).

- Schema từng dòng: kiểu cột, nhãn thuộc 4 lớp AG News, độ dài văn bản, không rỗng.
- Check mức bảng: số dòng tối thiểu, đủ 4 lớp, cân bằng lớp, tỉ lệ trùng lặp, mâu thuẫn nhãn.
- Check giữa các tập: không có bài test/val trùng train (leakage).
Kết quả: reports/data_quality.md (đọc) + reports/data_quality.json (DVC metrics). Exit 1 nếu có check FAIL.

    python -m docclass.validation
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from docclass import config
from docclass.params import load_params


def build_schema(min_rows: int = 100, max_dup_ratio: float = 0.02, max_imbalance: float = 3.0,
                 min_chars: int = 10, max_chars: int = 1000) -> pa.DataFrameSchema:
    def _balance(df: pd.DataFrame) -> bool:
        counts = df["label"].value_counts()
        return bool(counts.max() / max(counts.min(), 1) <= max_imbalance)

    def _no_label_conflict(df: pd.DataFrame) -> bool:
        return bool((df.groupby("text")["label"].nunique() <= 1).all())

    return pa.DataFrameSchema(
        columns={
            "text": pa.Column(str, nullable=False, checks=[
                pa.Check.str_length(min_chars, max_chars, error="text_length_bounds"),
                pa.Check(lambda s: s.str.strip().str.len() > 0, error="no_blank_text"),
            ]),
            "label": pa.Column(str, nullable=False, checks=pa.Check.isin(config.LABELS, error="labels_in_set")),
            "title": pa.Column(str, nullable=True, required=False),
            "description": pa.Column(str, nullable=True, required=False),
            "source": pa.Column(str, nullable=True, required=False),
            "n_chars": pa.Column(int, checks=pa.Check.ge(0), required=False, coerce=True),
        },
        checks=[
            pa.Check(lambda df: len(df) >= min_rows, error="min_rows"),
            pa.Check(lambda df: set(df["label"]) == set(config.LABELS), error="all_classes_present"),
            pa.Check(_balance, error="class_balance"),
            pa.Check(lambda df: df["text"].duplicated().mean() <= max_dup_ratio, error="duplicate_ratio"),
            pa.Check(_no_label_conflict, error="no_label_conflict"),
        ],
        strict=False,
        name="ag_news_processed",
    )


CHECK_NAMES = ["schema", "labels_in_set", "text_length_bounds", "no_blank_text", "min_rows",
               "all_classes_present", "class_balance", "duplicate_ratio", "no_label_conflict"]


@dataclass
class ValidationReport:
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, object] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return all(self.checks.values())

    @property
    def failures(self) -> list[str]:
        return [k for k, ok in self.checks.items() if not ok]

    def to_markdown(self) -> str:
        lines = ["| Check | Kết quả | Chi tiết |", "|---|---|---|"]
        for k, ok in self.checks.items():
            lines.append(f"| {k} | {'PASS' if ok else 'FAIL'} | {self.details.get(k, '')} |")
        return "\n".join(lines)


def validate(df: pd.DataFrame, **kw) -> ValidationReport:
    """Chạy schema pandera (lazy: gom mọi lỗi) và trả về báo cáo từng check."""
    p = {**load_params("validate"), **kw}
    p.pop("max_leakage", None)
    schema = build_schema(**{k: p[k] for k in ("min_rows", "max_dup_ratio", "max_imbalance", "min_chars",
                                                 "max_chars") if k in p})
    r = ValidationReport(checks={k: True for k in CHECK_NAMES})
    missing = {"text", "label"} - set(df.columns)
    if missing:
        r.checks = {"schema": False}
        r.details["schema"] = f"thiếu cột {sorted(missing)}"
        return r
    try:
        schema.validate(df, lazy=True)
    except SchemaErrors as exc:
        fc = exc.failure_cases
        for _, row in fc.iterrows():
            name = str(row.get("check"))
            key = next((c for c in CHECK_NAMES if c in name), "schema")
            r.checks[key] = False
            r.details.setdefault(key, [])
            if isinstance(r.details[key], list) and len(r.details[key]) < 3:
                r.details[key].append(str(row.get("failure_case"))[:60])
    counts = df["label"].value_counts()
    lengths = df["text"].astype(str).str.len()
    words = df["text"].astype(str).str.split().str.len()
    r.details.setdefault("min_rows", len(df))
    r.details.setdefault("class_balance", f"max/min = {counts.max() / max(counts.min(), 1):.2f}")
    r.details.setdefault("duplicate_ratio", f"{df['text'].duplicated().mean():.4f}")
    r.details.setdefault(
        "text_length_bounds",
        f"chars(p50={int(lengths.median())}, p99={int(lengths.quantile(0.99))}, max={int(lengths.max())}); "
        f"words(p50={int(words.median())}, p99={int(words.quantile(0.99))}, max={int(words.max())})",
    )
    r.details.setdefault("all_classes_present", sorted(df["label"].astype(str).unique()))
    return r


def check_leakage(train: pd.DataFrame, other: pd.DataFrame, max_ratio: float = 0.01) -> tuple[bool, float]:
    """Tỉ lệ văn bản của `other` trùng nguyên văn (không phân biệt hoa thường) với train."""
    tr = set(train["text"].str.lower())
    overlap = float(other["text"].str.lower().isin(tr).mean()) if len(other) else 0.0
    return bool(overlap <= max_ratio), overlap


def run() -> bool:
    from docclass.data import SPLITS, load_processed

    p = load_params("validate")
    frames = {s: load_processed(s) for s in SPLITS}
    lines = ["# Data quality report (AG News, pandera)", ""]
    metrics: dict = {}
    ok = True
    for name, df in frames.items():
        rep = validate(df, min_rows=min(p.get("min_rows", 100), len(df)) if name != "train" else p.get("min_rows", 100))
        ok &= rep.success
        metrics[name] = {"rows": len(df), "passed": rep.success, "failures": rep.failures,
                         "label_dist": df["label"].value_counts(normalize=True).round(4).to_dict()}
        lines += [f"## {name} ({len(df)} dòng)", "", rep.to_markdown(), ""]
    for other in ("val", "test"):
        leak_ok, overlap = check_leakage(frames["train"], frames[other], p.get("max_leakage", 0.0))
        ok &= leak_ok
        metrics[f"leakage_train_{other}"] = overlap
        lines += [f"Trùng lặp train/{other}: {overlap:.4%} ({'PASS' if leak_ok else 'FAIL'})", ""]
    prep = config.REPORTS_DIR / "prepare_stats.json"
    if prep.exists():
        lines += ["## Làm sạch ở bước prepare", "", "| Bước | Số dòng |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in json.loads(prep.read_text()).items()] + [""]
    lines += ["## Phân bố nguồn tin (train)", "", frames["train"]["source"].value_counts().to_markdown(), ""]
    metrics["passed"] = bool(ok)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "data_quality.md").write_text("\n".join(lines))
    (config.REPORTS_DIR / "data_quality.json").write_text(json.dumps(metrics, indent=2))
    print("\n".join(lines))
    return bool(ok)


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
