"""DataOps cho AG News: tải dữ liệu gốc, làm sạch, loại trùng/rò rỉ, chia train/val/test.

Hai stage đầu của pipeline DVC (xem dvc.yaml):
    python -m docclass.data download   ->  data/raw/ag_news/{train,test}.csv
    python -m docclass.data prepare    ->  data/processed/{train,val,test}.csv + reports/prepare_stats.json
"""
from __future__ import annotations

import argparse
import json
import logging
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from docclass import config
from docclass.params import load_params
from docclass.text import detect_source, normalize_text

log = logging.getLogger(__name__)
AG_DIR = config.RAW_DIR / "ag_news"
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- download
def download_data(force: bool = False, target_dir: Path | None = None) -> Path:
    """Tải train.csv / test.csv của AG News (khoảng 31 MB) nếu chưa có."""
    target_dir = Path(target_dir or AG_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    for split, url in config.AG_NEWS_URLS.items():
        path = target_dir / f"{split}.csv"
        if path.exists() and not force:
            continue
        log.info("Downloading %s -> %s", url, path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return target_dir


def load_raw(split: str = "train", data_dir: Path | None = None) -> pd.DataFrame:
    """Đọc csv gốc (không header: class_index, title, description)."""
    path = Path(data_dir or AG_DIR) / f"{split}.csv"
    return pd.read_csv(path, header=None, names=["class_index", "title", "description"],
                       dtype={"title": str, "description": str}, keep_default_na=False)


# ---------------------------------------------------------------- prepare
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch + ghép title/description thành `text`, map nhãn số -> tên, gắn nguồn tin."""
    out = pd.DataFrame()
    out["title"] = df["title"].astype(str).map(normalize_text)
    out["description"] = df["description"].astype(str).map(normalize_text)
    out["text"] = (out["title"] + ". " + out["description"]).str.strip(" .")
    out["label"] = df["class_index"].astype(int).map(lambda i: config.LABELS[i - 1])
    out["source"] = out["description"].map(detect_source)
    out["n_chars"] = out["text"].str.len()
    return out


def _dedup_key(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def clean_split(train: pd.DataFrame, test: pd.DataFrame, min_chars: int = 10,
                max_chars: int = 1000, preserve_test: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Làm sạch tập train (độ dài, trùng lặp, mâu thuẫn nhãn, rò rỉ từ test).

    Mặc định `preserve_test=True`: giữ nguyên 100% tập `test` chuẩn (7.600 bài của AG News)
    để đảm bảo tính toàn vẹn khi so sánh benchmark; mọi mẫu trùng giữa train và test chỉ bị
    loại khỏi `train`.
    """
    stats: dict = {"raw_train": len(train), "raw_test": len(test), "preserve_test": bool(preserve_test)}

    def basic(df: pd.DataFrame, name: str) -> pd.DataFrame:
        n0 = len(df)
        df = df[(df["n_chars"] >= min_chars) & (df["n_chars"] <= max_chars)]
        stats[f"{name}_removed_length"] = n0 - len(df)
        df = df.assign(_key=_dedup_key(df["text"]))
        conflicts = df.groupby("_key")["label"].nunique()
        bad = set(conflicts[conflicts > 1].index)
        stats[f"{name}_removed_label_conflict"] = int(df["_key"].isin(bad).sum())
        df = df[~df["_key"].isin(bad)]
        n1 = len(df)
        df = df.drop_duplicates("_key")
        stats[f"{name}_removed_duplicates"] = n1 - len(df)
        return df

    train = basic(train, "train")
    if preserve_test:
        test_keys = _dedup_key(test["text"])
        stats["test_removed_length"] = 0
        stats["test_removed_label_conflict"] = 0
        stats["test_removed_duplicates"] = 0
        stats["test_internal_duplicates"] = int(test_keys.duplicated().sum())
        test_key_set = set(test_keys)
    else:
        test = basic(test, "test")
        test_key_set = set(test["_key"])
        test = test.drop(columns="_key")

    leak = train["_key"].isin(test_key_set)
    stats["train_removed_leakage"] = int(leak.sum())
    train = train[~leak]
    stats["clean_train"], stats["clean_test"] = len(train), len(test)
    return train.drop(columns="_key"), test.reset_index(drop=True), stats


def split_dataset(train: pd.DataFrame, test: pd.DataFrame, val_size: float = 0.1, sample_train: int | None = None,
                  sample_test: int | None = None, seed: int = config.RANDOM_STATE):
    if sample_train:
        train = stratified_sample(train, sample_train, seed)
    if sample_test:
        test = stratified_sample(test, sample_test, seed)
    train, val = train_test_split(train, test_size=val_size, stratify=train["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def _length_profile(texts: pd.Series) -> dict:
    """Thống kê phân phối độ dài ký tự và ước lượng WordPiece token (~1.3 * số từ) để đối chiếu max_length."""
    chars = texts.astype(str).str.len()
    words = texts.astype(str).str.split().str.len()
    est_tokens = (words * 1.3).round()
    if chars.empty:
        return {}
    return {
        "chars_p50": int(chars.quantile(0.50)),
        "chars_p95": int(chars.quantile(0.95)),
        "chars_p99": int(chars.quantile(0.99)),
        "chars_max": int(chars.max()),
        "est_tokens_p50": int(est_tokens.quantile(0.50)),
        "est_tokens_p95": int(est_tokens.quantile(0.95)),
        "est_tokens_p99": int(est_tokens.quantile(0.99)),
        "est_tokens_max": int(est_tokens.max()),
        "pct_over_128_est_tokens": round(float((est_tokens > 128).mean()), 6),
        "pct_over_256_est_tokens": round(float((est_tokens > 256).mean()), 6),
    }


def run_prepare(out_dir: Path | None = None) -> dict:
    p = load_params("data")
    v = load_params("validate")
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    train_raw, test_raw = prepare(load_raw("train")), prepare(load_raw("test"))
    train, test, stats = clean_split(
        train_raw, test_raw,
        min_chars=v.get("min_chars", 10),
        max_chars=v.get("max_chars", 1000),
        preserve_test=bool(p.get("preserve_test", True)),
    )
    train, val, test = split_dataset(train, test, p.get("val_size", 0.1), p.get("sample_train"),
                                     p.get("sample_test"), p.get("seed", config.RANDOM_STATE))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in zip(SPLITS, (train, val, test)):
        df.to_csv(out_dir / f"{name}.csv", index=False)
        stats[f"rows_{name}"] = len(df)
    stats.update(_length_profile(train["text"]))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "prepare_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------- loading
def load_processed(split: str, data_dir: Path | None = None) -> pd.DataFrame:
    path = Path(data_dir or config.PROCESSED_DIR) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} chưa có. Chạy `dvc repro prepare` (hoặc `make data`) trước.")
    return pd.read_csv(path, keep_default_na=False)


def load_dataset(sample: int | None = None, data_dir: Path | None = None) -> tuple[pd.DataFrame, ...]:
    """(train, val, test) đã làm sạch. Tự chạy prepare nếu chưa có. `sample` lấy tập con train (phân tầng)."""
    if not (Path(data_dir or config.PROCESSED_DIR) / "test.csv").exists():
        download_data()
        run_prepare(data_dir)
    train, val, test = (load_processed(s, data_dir) for s in SPLITS)
    if sample:
        train = stratified_sample(train, sample)
        val = stratified_sample(val, max(sample // 9, 200))
        test = stratified_sample(test, max(sample // 6, 400))
    return train, val, test


def stratified_sample(df: pd.DataFrame, n: int | None, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    if not n or n >= len(df):
        return df.reset_index(drop=True)
    frac = n / len(df)
    return (df.groupby("label", group_keys=False)
              .sample(frac=frac, random_state=seed)
              .reset_index(drop=True))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "prepare"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.step == "download":
        print(download_data(force=a.force))
    else:
        print(json.dumps(run_prepare(), indent=2))


if __name__ == "__main__":
    main()
