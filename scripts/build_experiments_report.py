"""Dựng và chạy notebook trình bày thí nghiệm: `notebooks/experiments_report.ipynb`.

    pip install nbformat nbclient ipykernel     # chỉ cần khi dựng lại notebook
    python -m docclass.experiments              # (tuỳ chọn) chạy lại 9 cấu hình + learning curve
    python -m docclass.figures                  # vẽ biểu đồ + reports/figures_summary.json (cần models/)
    python scripts/build_experiments_report.py  # dựng notebook, chạy toàn bộ cell, lưu kèm output

Notebook chỉ đọc số liệu có sẵn trong `reports/` và ảnh trong `reports/figures/`, không train hay dự đoán lại.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "experiments_report.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

CELLS = [
    md("""# Báo cáo thí nghiệm: phân loại tin AG News

Notebook này trình bày lại các thí nghiệm của dự án theo thứ tự: dữ liệu, chọn cấu hình baseline, learning curve,
so sánh ba mô hình, lỗi nhầm lẫn, độ tin cậy, tỉ lệ tự động, phát hiện văn bản ngoài miền và công bằng.

- **Không train hay dự đoán lại.** Mọi số liệu đọc từ `reports/*.json`, mọi biểu đồ lấy từ `reports/figures/`.
- **Nguồn số liệu:** `python -m docclass.experiments` (9 cấu hình + learning curve baseline), lần train DistilBERT
  (20/12/2026) và RoBERTa (22/12/2026) đầy đủ trên Colab T4, `select` đo lại latency trên CPU, `python -m
  docclass.figures`
  (dự đoán lại tập test để vẽ).
- **Giao thức:** chọn mọi thứ trên **validation** (11.960 bài); tập **test** chuẩn 7.600 bài chỉ để báo cáo.
- Dựng lại notebook: `python scripts/build_experiments_report.py`. Tài liệu chữ đầy đủ: `docs/EXPERIMENTS.md`."""),
    code("""import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / "reports").exists() else Path.cwd().parent
REPORTS, FIG = ROOT / "reports", ROOT / "reports" / "figures"


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def show(png, width=760):
    display(Image(filename=str(FIG / png), width=width))


pd.set_option("display.precision", 4)
NAMES = {"baseline": "TF-IDF + LogReg", "distilbert": "DistilBERT", "roberta": "RoBERTa"}"""),
    md("""## 1. Dữ liệu

AG News gồm 4 lớp cân bằng: World, Sports, Business, Sci/Tech. Chỉ làm sạch phía train (bỏ bài mâu thuẫn
nhãn, bài trùng, bài trùng với test); tập test chuẩn giữ nguyên 7.600 bài. Validation tách 10% từ train,
phân tầng, seed 42."""),
    code("""ps, dq = load("prepare_stats.json"), load("data_quality.json")
pd.DataFrame({
    "Hạng mục": ["Train gốc", "Bỏ: mâu thuẫn nhãn", "Bỏ: trùng lặp", "Bỏ: trùng với test (leakage)",
                 "Train sau chia", "Validation", "Test chuẩn", "Độ dài trung vị (ký tự)", "Kiểm tra chất lượng"],
    "Giá trị": [ps["raw_train"], ps["train_removed_label_conflict"], ps["train_removed_duplicates"],
                ps["train_removed_leakage"], ps["rows_train"], ps["rows_val"], ps["rows_test"], ps["chars_p50"],
                "PASS" if dq["passed"] else "FAIL"],
}).set_index("Hạng mục")"""),
    md("""## 2. Chọn cấu hình baseline (9 run)

Thay đổi từng yếu tố quanh cấu hình gốc (1–2-gram, 300k đặc trưng, C = 8): độ dài n-gram, số đặc trưng và hệ số
điều chuẩn C. Đây không phải lưới đầy đủ: 500k đặc trưng chỉ chạy cùng 1–3-gram nên hai yếu tố đó không tách được.
Bảng sắp theo F1 trên validation; **ECE cũng lấy trên validation** để không chọn theo test."""),
    code("""exp = pd.DataFrame(load("experiments.json"))
cfg = exp[exp.group == "config"].set_index("name")
cols = ["val_macro_f1", "val_ece", "test_macro_f1", "test_ece", "n_features", "train_time_s"]
cfg[cols].sort_values("val_macro_f1", ascending=False).style.format(
    {"n_features": "{:,.0f}", "train_time_s": "{:.0f}"}, precision=4).highlight_max(
    subset=["val_macro_f1"], color="#cce3fd").highlight_min(subset=["val_ece"], color="#cce3fd")"""),
    code("""show("experiments_config.png")
best, cur = cfg.val_macro_f1.idxmax(), "1-2gram 300k C=8"
display(Markdown(
    f"- Cao nhất theo val: **{best}** ({cfg.loc[best, 'val_macro_f1']:.4f}); đang dùng **{cur}** "
    f"({cfg.loc[cur, 'val_macro_f1']:.4f}), "
    f"chênh {cfg.loc[best, 'val_macro_f1'] - cfg.loc[cur, 'val_macro_f1']:.4f}.\\n"
    f"- ECE trên val: {best} = {cfg.loc[best, 'val_ece']:.3f}, {cur} = {cfg.loc[cur, 'val_ece']:.3f} "
    f"(thấp hơn {cfg.loc[best, 'val_ece'] / cfg.loc[cur, 'val_ece']:.1f} lần)."))"""),
    md("""**Đọc kết quả.** Thêm bigram có ích nhất; lên 1–3-gram gần như không thêm gì mà train lâu gần gấp đôi.
C = 1 điều chuẩn quá mạnh nên xác suất bị nén (ECE cao). Cấu hình C = 4 cao nhất theo val nhưng chỉ hơn C = 8
khoảng 0,0006 điểm, nhỏ hơn dao động giữa các cấu hình lân cận, trong khi C = 8 có xác suất đáng tin hơn gần 3 lần.
Hệ thống dùng độ tin cậy để quyết định tin nào tự định tuyến, nên giữ **C = 8**."""),
    md("""## 3. Learning curve: dữ liệu và loại mô hình

Baseline train trên 2.000 đến 107.640 bài (cùng cấu hình C = 8). RoBERTa (champion) có một điểm: Colab T4,
đủ dữ liệu, 2 epoch. DistilBERT có hai điểm: CPU 8.000 bài 1 epoch (GitHub Actions) và Colab T4 đủ dữ liệu 2 epoch.
Các điểm này khác số epoch và phần cứng nên không nối thành đường. Nhóm chưa train RoBERTa trên tập nhỏ."""),
    code("""lc = exp[exp.group == "learning_curve"].sort_values("train_rows")[["train_rows", "test_macro_f1"]]
lc = lc.rename(columns={"test_macro_f1": "TF-IDF + LogReg"}).set_index("train_rows")
for r in load("reported_runs.json")["runs"]:
    model = r["key"].split("_")[0]
    if model != "baseline":
        lc.loc[r["train_rows"], NAMES[model]] = r["test_macro_f1"]
show("learning_curve.png")
lc.sort_index().style.format("{:.3f}", na_rep="–")"""),
    md("""**Đọc kết quả.** Khi đủ 107.640 bài, RoBERTa cao nhất (0,949), rồi đến DistilBERT (0,943) và baseline (0,919).
Baseline tăng đều nhưng chậm dần. DistilBERT chỉ với 8.000 bài đã ngang baseline dùng
50.000 bài: lợi thế của transfer learning rõ nhất khi có ít dữ liệu có nhãn, đúng tình huống feedback mới về ít."""),
    md("""## 4. So sánh ba mô hình trên cùng dữ liệu

Cả ba train trên cùng 107.640 bài, chấm trên cùng validation và test. Latency là **p95 một văn bản trên CPU**
(Apple M3 Pro, đo lại khi chọn champion), vì API phục vụ bằng CPU."""),
    code("""ch = load("champion.json")
keys = ["val_macro_f1", "test_accuracy", "test_macro_f1", "test_ece", "ood_auroc", "ood_fpr95",
        "latency_p95_ms", "model_size_mb"]
cmp_df = pd.DataFrame({NAMES[m]: {k: ch[f"{m}_{k}"] for k in keys} for m in NAMES})
f1 = cmp_df.loc["test_macro_f1"]
display(Markdown(f"Champion hiện tại: **{NAMES[ch['champion']]}**. "
                 f"Test macro-F1 của RoBERTa hơn DistilBERT {(f1['RoBERTa'] - f1['DistilBERT']) * 100:.1f} điểm, "
                 f"hơn baseline {(f1['RoBERTa'] - f1['TF-IDF + LogReg']) * 100:.1f} điểm."))
show("model_comparison.png", 820)
cmp_df.style.format(precision=4)"""),
    md("""**Đọc kết quả.** RoBERTa có F1 cao nhất, phát hiện văn bản ngoài miền tốt nhất và p95 39 ms vẫn dưới ngân sách
300 ms, nên là **champion**; DistilBERT đứng nhì nên là **challenger**. Hai mô hình có ECE gần bằng nhau
(0,007). Đổi lại,
RoBERTa chậm hơn DistilBERT khoảng 2 lần trên CPU và nặng gần gấp đôi."""),
    md("""## 5. Mô hình nhầm ở đâu

Ma trận nhầm lẫn trên tập test, % theo hàng (mỗi hàng là một nhãn thật)."""),
    code("""fs = load("figures_summary.json")
for m in NAMES:
    c = fs["confusion"].get(m)
    if c:
        display(Markdown(f"**{NAMES[m]}**"))
        display(pd.DataFrame(c["row_pct"], index=c["labels"], columns=c["labels"]).style.format("{:.1%}")
                .background_gradient(cmap="Blues", vmin=0, vmax=1))"""),
    code("""for m in NAMES:
    show(f"confusion_matrix_{m}.png", 420)"""),
    md("""**Đọc kết quả.** Ở cả ba mô hình, Business và Sci/Tech nhầm sang nhau nhiều nhất: tin về công ty công nghệ
(IPO, kết quả kinh doanh) nằm giữa hai chủ đề. Sports gần như không nhầm vì từ vựng rất riêng. So với DistilBERT,
RoBERTa đoán đúng nhiều hơn ở World, Business và Sci/Tech, còn Sports thì ngang nhau."""),
    md("""## 6. Độ tin cậy (calibration)

Đường càng gần đường chéo thì "mô hình nói 80% thì đúng khoảng 80%". ECE là sai lệch trung bình có trọng số."""),
    code("""show("reliability.png", 520)"""),
    md("""**Đọc kết quả.** Cả ba đều được hiệu chỉnh khá tốt. Baseline hơi thiếu tự tin ở vùng 0,5–0,8.
DistilBERT và RoBERTa có ECE thấp hơn (0,007 so với 0,014). DistilBERT hơi quá tự tin ở vùng 0,5–0,7, RoBERTa ở vùng
dưới 0,5 và quanh 0,85; các vùng này ít bài nên ảnh hưởng nhỏ lên ECE tổng."""),
    md("""## 7. Tỉ lệ tự động và độ chính xác (coverage)

Câu hỏi vận hành: muốn tự định tuyến bao nhiêu phần trăm tin, và chấp nhận độ chính xác bao nhiêu? Phần còn lại
chuyển người duyệt. Ngưỡng `unknown` đang dùng được chọn trên validation để giữ 95% tin. Đường cong xếp tin
theo độ tự tin. RoBERTa từ chối tin
theo khoảng cách Mahalanobis chứ không theo độ tự tin, nên không có chấm ngưỡng trên đường; hai dòng đầu của bảng lấy số
đo lúc chọn champion."""),
    code("""cov = pd.DataFrame({NAMES[m]: {
    "Tự động ở ngưỡng đang dùng": ch[f"{m}_test_coverage"],
    "Độ chính xác ở ngưỡng đó": ch[f"{m}_test_selective_accuracy"],
    **{f"Tự động tối đa để đúng ≥ {float(k):.0%}": x for k, x in v["max_coverage_for_accuracy"].items()},
} for m, v in fs["coverage"].items()})
show("coverage.png", 560)
cov.style.format("{:.1%}")"""),
    md("""**Đọc kết quả.** Ở ngưỡng đang dùng, cả ba tự định tuyến khoảng 95% tin: RoBERTa đúng 95,9%, DistilBERT 96,2%,
baseline 94,0%. Đây là điểm RoBERTa thua nhẹ DistilBERT, vì Mahalanobis loại tin lạ chứ không loại tin mà mô
hình phân vân
giữa hai chủ đề. Nếu xếp theo độ tự tin, RoBERTa lại tốt nhất: để đúng ít nhất 97%, RoBERTa tự động được khoảng 93% tin,
DistilBERT 92%, baseline 79%."""),
    md("""## 8. Phát hiện văn bản ngoài miền (OOD)

Đo trên bộ độc lập `src/docclass/resources/ood_samples.txt` (8 nhóm, 58 câu), so với 1.000 bài test trong miền.
Bộ này không bao giờ dùng để train hay chọn ngưỡng. Trái: ROC, chấm tròn là điểm giữ 95% tin trong miền.
Phải: tỉ lệ bị gắn `unknown` theo từng nhóm ở đúng ngưỡng API đang dùng."""),
    code("""show("ood.png", 900)
ood_tbl = pd.DataFrame({NAMES[m]: {g: x["flagged_unknown"] for g, x in v["groups"].items()}
                        for m, v in fs["ood"].items()})
ood_tbl.insert(0, "n", [fs["ood"]["baseline"]["groups"][g]["n"] for g in ood_tbl.index])
ood_tbl.loc["Tổng (ở ngưỡng phục vụ)"] = [fs["ood"]["baseline"]["n_ood"]] + [
    fs["ood"][m]["flagged_unknown_at_serving_threshold"] for m in fs["ood"]]
ood_tbl.style.format({c: "{:.0%}" for c in ood_tbl.columns if c != "n"})"""),
    md("""**Đọc kết quả.** RoBERTa bắt tốt nhất: 50/58 câu (86%), so với 66% của baseline và 53% của DistilBERT, nhờ đo
khoảng cách Mahalanobis tới 4 chủ đề thay vì dựa vào độ tự tin. RoBERTa bắt hết 5 trong 8 nhóm. Điểm yếu còn lại là mã
nguồn/log (2/6 câu, kém baseline 3/6) và văn phòng/IT (5/8 câu). Mỗi nhóm chỉ 5–11 câu nên tỉ lệ theo nhóm dao
động lớn; xem như dấu hiệu, không phải số đo chính xác."""),
    md("""## 9. Công bằng theo chủ đề và nguồn tin (champion RoBERTa, test)

Số của baseline để so sánh: `reports/fairness_baseline.md`."""),
    code("""fair = load("fairness.json")
display(Markdown(f"Model: **{NAMES[fair['model']]}**. "
                 f"Accuracy tổng: **{fair['overall_accuracy']:.4f}**, chênh recall lớn nhất giữa các lớp: "
                 f"**{fair['topic_recall_gap']:.4f}**. Nguồn bị cảnh báo (lệch > 5 điểm): "
                 f"{fair['flagged_sources'] or 'không có'}."))
display(pd.DataFrame(fair["by_topic"]).T[["precision", "recall", "f1", "unknown_rate", "support"]]
        .style.format({"support": "{:,.0f}", "unknown_rate": "{:.1%}"}, precision=4))
pd.DataFrame(fair["by_source"]).T[["n", "accuracy", "macro_f1", "unknown_rate", "gap_vs_overall"]].style.format(
    {"n": "{:,.0f}", "unknown_rate": "{:.1%}", "gap_vs_overall": "{:+.3f}"}, precision=4)"""),
    code("""pd.DataFrame({"Thay đổi": ["Từ chỉ giới tính", "Tên vùng miền"],
              "Số bài": [fair["counterfactual_gender"]["n"], fair["counterfactual_region"]["n"]],
              "Tỉ lệ đổi nhãn": [fair["counterfactual_gender"]["flip_rate"],
                                 fair["counterfactual_region"]["flip_rate"]]}).style.format(
    {"Tỉ lệ đổi nhãn": "{:.1%}"}).hide(axis="index")"""),
    md("""## 10. Kết luận và giới hạn

- **RoBERTa là champion:** F1 cao nhất (0,949), phát hiện văn bản ngoài miền tốt nhất (AUROC 0,975) và p95 39 ms vẫn
  dưới ngân sách 300 ms trên CPU. DistilBERT là challenger.
- **Đổi lại:** RoBERTa chậm hơn DistilBERT khoảng 2 lần, và trên phần tin tự định tuyến thì đúng ít hơn một chút
  (95,9% so với 96,2%).
- **Điểm yếu còn lại:** mã nguồn và log, chỉ bắt 2/6 câu. Luật chọn champion chỉ xét F1 và độ trễ; khả năng phát hiện
  ngoài miền được chặn riêng ở bộ test trước triển khai (phải bắt ít nhất 50%).
- **Baseline C = 8** được chọn vì xác suất đáng tin hơn, đổi lấy một mức F1 không đáng kể.
- **Giới hạn:** mỗi cấu hình chạy một seed (chênh dưới khoảng 0,002 điểm F1 nên xem là bằng nhau); DistilBERT và RoBERTa
  chưa dò siêu tham số; bộ OOD nhỏ (58 câu). Kiểm định McNemar giữa RoBERTa và DistilBERT (p = 0,005) làm trong
  notebook so
  sánh 8 mô hình, với một lần train lại DistilBERT (F1 0,944).
- Danh sách đầy đủ và việc còn lại: `docs/EXPERIMENTS.md`, mục 10."""),
]


def build(execute: bool = True) -> Path:
    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    if execute:
        NotebookClient(nb, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-execute", action="store_true", help="Chỉ dựng cell, không chạy")
    print(build(execute=not ap.parse_args().no_execute))
