"""Retrain tự động: định kỳ hỏi API về drift và feedback, gọi retrain khi đủ điều kiện.

Chạy trong docker compose (service `scheduler`) hoặc tay:
    python -m docclass.scheduler --api-url http://localhost:8000            # lặp mãi, mỗi check_interval_s
    python -m docclass.scheduler --api-url http://localhost:8000 --once     # kiểm tra 1 lần (cron / CI)

Luật (mục `retrain` của params.yaml):
- feedback chưa dùng >= min_feedback                              -> trigger "feedback"
- drift (1 chỉ số vượt drift_thresholds) và feedback >= min_feedback_on_drift -> trigger "drift"
- drift nhưng chưa có nhãn: chỉ ghi cảnh báo (retrain không nhãn mới không sửa được model).
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import httpx

from docclass.params import load_params

log = logging.getLogger("docclass.scheduler")


def drifted_metrics(drift: dict, thresholds: dict) -> dict:
    return {k: v for k, v in drift.items() if k in thresholds and v is not None and v > thresholds[k]}


def check(api_url: str, p: dict | None = None, transport: httpx.BaseTransport | None = None) -> dict:
    """Quyết định có retrain không, trả về {"action": ..., "trigger": ..., ...}."""
    p = p or load_params("retrain")
    with httpx.Client(base_url=api_url, timeout=30, transport=transport) as c:
        drift = c.get("/drift").raise_for_status().json()
        fb = c.get("/feedback/stats").raise_for_status().json()
    # Chỉ đếm feedback chưa qua vòng retrain nào, để lần bị từ chối không lặp lại mãi trên cùng dữ liệu
    unused = int(fb.get("new", fb.get("unused", 0)))
    over = drifted_metrics(drift.get("metrics") or {}, p.get("drift_thresholds", {}))
    if unused >= p.get("min_feedback", 50):
        return {"action": "retrain", "trigger": "feedback", "unused_feedback": unused, "drift": over}
    if over and unused >= p.get("min_feedback_on_drift", 10):
        return {"action": "retrain", "trigger": "drift", "unused_feedback": unused, "drift": over}
    if over:
        return {"action": "alert", "trigger": "drift", "unused_feedback": unused, "drift": over,
                "note": "Có drift nhưng chưa đủ nhãn mới: cần người xử lý gửi /feedback"}
    return {"action": "none", "unused_feedback": unused, "drift": over}


def tick(api_url: str) -> dict:
    from docclass.retrain import run

    d = check(api_url)
    log.info("check: %s", d)
    if d["action"] == "retrain":
        res = run(trigger=d["trigger"], drift=d["drift"], reload_url=f"{api_url}/admin/reload")
        log.info("retrain: %s", json.dumps({k: res.get(k) for k in ("status", "trigger", "new_version")}))
        d["result"] = res
    return d


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-url", default="http://localhost:8000")
    ap.add_argument("--interval", type=int, default=None, help="giây giữa 2 lần kiểm tra")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    interval = a.interval or load_params("retrain").get("check_interval_s", 600)
    while True:
        try:
            d = tick(a.api_url)
            if a.once:
                print(json.dumps(d, indent=2, default=str))
                return
        except Exception as exc:  # API chưa lên, mạng lỗi... thử lại lần sau
            log.warning("scheduler check failed: %s", exc)
            if a.once:
                raise
        time.sleep(interval)


if __name__ == "__main__":
    main()
