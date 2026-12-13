"""Đọc params.yaml (nguồn siêu tham số duy nhất, DVC theo dõi thay đổi của file này)."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import yaml

from docclass import config


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    p = Path(path)
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_params(section: str | None = None, path: Path | None = None) -> dict:
    """Trả về bản sao params (toàn bộ hoặc 1 mục). Thiếu file thì trả {} và code dùng giá trị mặc định."""
    data = copy.deepcopy(_load(str(path or config.PARAMS_FILE)))
    return data.get(section, {}) if section else data
