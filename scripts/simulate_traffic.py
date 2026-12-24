"""Gửi traffic vào API để demo monitoring (dùng tập `val.csv` để không bao giờ làm lộ tập `test.csv` vào feedback).

  python scripts/simulate_traffic.py --n 300                 # văn bản bình thường
  python scripts/simulate_traffic.py --n 300 --mode ood      # văn bản ngoài miền -> tăng tỉ lệ unknown
  python scripts/simulate_traffic.py --n 400 --mode drift    # lệch phân phối: chỉ 1 chủ đề, văn bản dài
  python scripts/simulate_traffic.py --n 100 --feedback 0.3  # gửi kèm feedback sửa nhãn cho 30% request đoán sai
Có ADMIN_TOKEN trong môi trường thì feedback được duyệt luôn (đóng vai người duyệt); không có thì nằm chờ duyệt.
"""
import argparse
import os
import random
import time

import httpx
import pandas as pd

from docclass import config
from docclass.ood import load_ood_samples


def make_texts(mode: str, n: int) -> list[tuple[str, str | None]]:
    if mode == "ood":
        ood = load_ood_samples()
        return [(random.choice(ood), None) for _ in range(n)]
    # Ưu tiên tập val.csv thay vì test.csv để mô phỏng luồng traffic/feedback không chạm vào tập test chuẩn
    src_path = config.PROCESSED_DIR / "val.csv"
    if not src_path.exists():
        src_path = config.PROCESSED_DIR / "test.csv"
    pool = pd.read_csv(src_path, keep_default_na=False)
    if mode == "drift":
        # Chỉ toàn bài Sci/Tech, ghép 3 bài thành 1 email dài, thêm chữ ký email -> lệch độ dài, nhãn, từ vựng
        tech = pool[pool["label"] == "Sci/Tech"]
        out = []
        for _ in range(n):
            rows = tech.sample(3)
            body = " ".join(rows["text"]) + " -- Sent from my phone. Please consider the environment before printing."
            out.append((body, "Sci/Tech"))
        return out
    rows = pool.sample(n, replace=n > len(pool))
    return list(zip(rows["text"], rows["label"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--mode", choices=["normal", "ood", "drift"], default="normal")
    p.add_argument("--feedback", type=float, default=0.0, help="tỉ lệ request gửi feedback nhãn đúng")
    p.add_argument("--sleep", type=float, default=0.02)
    a = p.parse_args()
    admin = {"X-Admin-Token": os.environ["ADMIN_TOKEN"]} if os.getenv("ADMIN_TOKEN") else {}
    stats = {"ok": 0, "unknown": 0, "wrong": 0, "feedback": 0}
    with httpx.Client(base_url=a.url, timeout=30) as c:
        for text, label in make_texts(a.mode, a.n):
            r = c.post("/predict", json={"text": text})
            r.raise_for_status()
            pred = r.json()
            stats["ok"] += 1
            stats["unknown"] += pred["label"] == "unknown"
            if label and pred["label"] != label:
                stats["wrong"] += 1
                if random.random() < a.feedback:
                    c.post("/feedback", headers=admin,
                           json={"request_id": pred["request_id"], "correct_label": label, "text": text,
                                 "verified": bool(admin)}).raise_for_status()
                    stats["feedback"] += 1
            time.sleep(a.sleep)
    print(stats)


if __name__ == "__main__":
    main()
