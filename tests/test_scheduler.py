"""Luật kích hoạt retrain tự động (drift / feedback) với API giả lập."""
import httpx

from docclass.scheduler import check, drifted_metrics

P = {"min_feedback": 50, "min_feedback_on_drift": 10, "drift_thresholds": {"vocab_js": 0.15, "length_psi": 0.25}}


def _api(drift: dict, unused: int) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/drift":
            return httpx.Response(200, json={"window_size": 500, "metrics": drift})
        return httpx.Response(200, json={"total": unused, "unused": unused})
    return httpx.MockTransport(handler)


def test_drifted_metrics():
    assert drifted_metrics({"vocab_js": 0.2, "length_psi": 0.1, "oov_rate": 9}, P["drift_thresholds"]) == \
        {"vocab_js": 0.2}


def test_no_action():
    assert check("http://api", P, _api({"vocab_js": 0.05}, 3))["action"] == "none"


def test_feedback_trigger():
    d = check("http://api", P, _api({"vocab_js": 0.05}, 60))
    assert d["action"] == "retrain" and d["trigger"] == "feedback"


def test_already_evaluated_feedback_does_not_retrigger():
    def handler(req: httpx.Request) -> httpx.Response:
        body = {"metrics": {"vocab_js": 0.05}} if req.url.path == "/drift" else {"unused": 60, "new": 0}
        return httpx.Response(200, json=body)
    assert check("http://api", P, httpx.MockTransport(handler))["action"] == "none"


def test_drift_trigger_needs_some_labels():
    d = check("http://api", P, _api({"vocab_js": 0.4}, 12))
    assert d["action"] == "retrain" and d["trigger"] == "drift" and "vocab_js" in d["drift"]
    assert check("http://api", P, _api({"vocab_js": 0.4}, 2))["action"] == "alert"
