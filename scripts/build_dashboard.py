"""Sinh file Grafana dashboard JSON (chạy lại khi muốn sửa panel)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
_id = 0


def panel(title, exprs, x, y, w=12, h=8, kind="timeseries", unit=None, thresholds=None, legend=None,
          desc=""):
    global _id
    _id += 1
    p = {"id": _id, "type": kind, "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "targets": [{"refId": chr(65 + i), "datasource": DS, "expr": e,
                      "legendFormat": (legend[i] if legend else "")} for i, e in enumerate(exprs)],
         "fieldConfig": {"defaults": {}, "overrides": []}, "options": {}}
    if unit:
        p["fieldConfig"]["defaults"]["unit"] = unit
    if thresholds:
        p["fieldConfig"]["defaults"]["thresholds"] = {"mode": "absolute", "steps": thresholds}
        if kind == "timeseries":
            p["fieldConfig"]["defaults"]["custom"] = {"thresholdsStyle": {"mode": "line+area"}}
    return p


GREEN, ORANGE, RED, NONE = "green", "orange", "red", "transparent"
LAT = "docclass_api_request_latency_seconds_bucket"
OOD_RATE = ('sum(rate(docclass_predictions_total{label="unknown"}[5m]))'
            " / clamp_min(sum(rate(docclass_predictions_total[5m])), 1e-9)")
panels = [
    panel("Request rate (req/s)", ["sum(rate(docclass_api_requests_total[1m]))"], 0, 0, 6, 4, "stat", "reqps"),
    panel("p95 latency /predict", [
        f'histogram_quantile(0.95, sum by (le) (rate({LAT}{{endpoint="/predict"}}[1m])))'],
        6, 0, 6, 4, "stat", "s",
        [{"color": GREEN, "value": None}, {"color": ORANGE, "value": 0.15}, {"color": RED, "value": 0.25}]),
    panel("Tỉ lệ unknown / OOD (5m)", [OOD_RATE], 12, 0, 6, 4, "stat", "percentunit",
          [{"color": GREEN, "value": None}, {"color": ORANGE, "value": 0.1}, {"color": RED, "value": 0.2}]),
    panel("Drift từ vựng (JS)", ['docclass_text_drift{metric="vocab_js"}'], 18, 0, 6, 4, "stat", None,
          [{"color": GREEN, "value": None}, {"color": ORANGE, "value": 0.08}, {"color": RED, "value": 0.15}],
          desc="Jensen-Shannon divergence phân phối từ so với dữ liệu train"),
    panel("Request rate theo endpoint & status",
          ["sum by (endpoint, status) (rate(docclass_api_requests_total[1m]))"], 0, 4, 12, 8,
          unit="reqps", legend=["{{endpoint}} {{status}}"]),
    panel("Latency theo endpoint (p50 / p95 / p99)", [
        f"histogram_quantile(0.50, sum by (le, endpoint) (rate({LAT}{{endpoint=~\"/predict.*|/explain\"}}[1m])))",
        f"histogram_quantile(0.95, sum by (le, endpoint) (rate({LAT}{{endpoint=~\"/predict.*|/explain\"}}[1m])))",
        f"histogram_quantile(0.99, sum by (le, endpoint) (rate({LAT}{{endpoint=~\"/predict.*|/explain\"}}[1m])))"],
        12, 4, 12, 8, unit="s", legend=["p50 {{endpoint}}", "p95 {{endpoint}}", "p99 {{endpoint}}"],
        thresholds=[{"color": NONE, "value": None}, {"color": RED, "value": 0.25}]),
    panel("Phân phối nhãn dự đoán (pred/s)", ["sum by (label) (rate(docclass_predictions_total[1m]))"],
          0, 12, 12, 9, unit="reqps", legend=["{{label}}"]),
    panel("Tỉ lệ OOD theo thời gian & lý do", [OOD_RATE, "sum by (reason) (rate(docclass_ood_total[1m]))"],
          12, 12, 12, 9, legend=["tỉ lệ unknown (5m)", "{{reason}} /s"],
          thresholds=[{"color": NONE, "value": None}, {"color": RED, "value": 0.2}]),
    panel("Text drift theo chỉ số", ["docclass_text_drift"], 0, 21, 12, 9, legend=["{{metric}}"],
          thresholds=[{"color": NONE, "value": None}, {"color": ORANGE, "value": 0.15},
                      {"color": RED, "value": 0.25}],
          desc="vocab_js > 0.15, length/label/confidence PSI > 0.25 sẽ cảnh báo"),
    panel("Phân phối độ tự tin (5m)",
          ["sum by (le) (increase(docclass_prediction_confidence_bucket[5m]))"], 12, 21, 12, 9,
          "bargauge", legend=["≤ {{le}}"]),
    panel("Feedback sửa nhãn (1h)", ['sum by (kind) (increase(docclass_feedback_total[1h]))'], 0, 30, 12, 8,
          legend=["{{kind}}"]),
    panel("Tỉ lệ lỗi 5xx", [
        'sum(rate(docclass_api_requests_total{status=~"5.."}[1m]))'
        " / clamp_min(sum(rate(docclass_api_requests_total[1m])), 1e-9) or vector(0)"],
        12, 30, 12, 8, unit="percentunit", legend=["5xx ratio"],
        thresholds=[{"color": NONE, "value": None}, {"color": RED, "value": 0.05}]),
]
conf = panels[9]
conf["targets"][0]["format"] = "heatmap"
conf["options"] = {"orientation": "vertical", "displayMode": "basic"}
conf["fieldConfig"]["defaults"].update({"color": {"mode": "fixed", "fixedColor": "blue"}, "decimals": 0})
panels[11]["fieldConfig"]["defaults"].update({"min": 0, "max": 0.1})
# Tỉ lệ (0-1) và số văn bản/giây khác đơn vị: để /s ở trục phải, kẻo bị so nhầm với ngưỡng 20%
panels[7]["fieldConfig"]["defaults"].update({"unit": "percentunit", "min": 0})
panels[7]["fieldConfig"]["overrides"] = [{
    "matcher": {"id": "byRegexp", "options": "/ \\/s$/"},
    "properties": [{"id": "unit", "value": "reqps"}, {"id": "custom.axisPlacement", "value": "right"},
                   {"id": "custom.thresholdsStyle", "value": {"mode": "off"}}]}]

INF = "docclass_model_inference_seconds_bucket"
panels += [
    panel("Độ trễ model (chỉ inference) p50 / p95 theo model", [
        f'histogram_quantile(0.50, sum by (le, model_name) (rate({INF}{{batch="1"}}[1m])))',
        f'histogram_quantile(0.95, sum by (le, model_name) (rate({INF}{{batch="1"}}[1m])))'],
        0, 38, 12, 8, unit="s", legend=["p50 {{model_name}}", "p95 {{model_name}}"],
        desc="Thời gian model.predict_proba cho 1 văn bản, không gồm HTTP/JSON. So với latency request để "
             "biết chậm do model hay do service."),
    panel("Model đang phục vụ", ["max by (model_name, version) (docclass_model_info)"], 12, 38, 4, 4, "stat",
          legend=["{{model_name}} v{{version}}"]),
    panel("Drift detected", ["docclass_drift_detected"], 16, 38, 4, 4, "stat", None,
          [{"color": GREEN, "value": None}, {"color": RED, "value": 1}],
          desc="1 = có chỉ số drift vượt ngưỡng trong params.yaml (retrain.drift_thresholds)"),
    panel("Số lần nạp model mới", ["sum(docclass_model_reloads_total)"], 20, 38, 4, 4, "stat"),
    panel("Overhead service (request p95 - inference p95)", [
        f'histogram_quantile(0.95, sum by (le) (rate({LAT}{{endpoint="/predict"}}[1m])))'
        f' - histogram_quantile(0.95, sum by (le) (rate({INF}{{batch="1"}}[1m])))'],
        12, 42, 12, 4, unit="s", legend=["overhead p95"]),
]

# Chỉ có 1 series thì stat mặc định hiện giá trị (luôn là 1), phải ép hiện tên model
next(p for p in panels if p["title"] == "Model đang phục vụ")["options"] = {"textMode": "name", "graphMode": "none"}

dashboard = {
    "uid": "agnews-overview", "title": "AG News Classifier - Model & API Monitoring",
    "tags": ["agnews", "mlops"], "timezone": "browser", "schemaVersion": 39,
    "refresh": "5s", "time": {"from": "now-15m", "to": "now"}, "panels": panels,
}
out = Path(__file__).resolve().parents[1] / "monitoring/grafana/dashboards/agnews-overview.json"
out.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False))
print(out)
