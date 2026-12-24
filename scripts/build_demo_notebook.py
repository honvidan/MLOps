"""Dựng notebook demo chạy trên Colab: `notebooks/demo_pipeline_colab.ipynb`.

    python scripts/build_demo_notebook.py              # chỉ dựng cell (để mở trên Colab)
    python scripts/build_demo_notebook.py --execute    # dựng và chạy thử trên máy (cần nbformat, nbclient, ipykernel)

Notebook gọi đúng code trong `src/docclass/` (không viết lại logic): xử lý dữ liệu, đặc trưng, train,
thực nghiệm, dự đoán. Phần train chạy trực tiếp ở quy mô nhỏ; số liệu đầy đủ đọc từ `reports/` và
model đã train (lấy `agnews_results.zip` từ Google Drive khi chạy trên Colab).
"""
# ruff: noqa: E501  (nội dung ô notebook, giữ nguyên dòng để dễ đọc trên Colab)
from __future__ import annotations

import argparse
import os
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "demo_pipeline_colab.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

CELLS = [
    md("""# Demo hệ thống phân loại tin AG News

Notebook này đi qua toàn bộ luồng xử lý của hệ thống, **gọi đúng code trong repo** (`src/docclass/`), không viết lại:

1. Dữ liệu thô → 2. Làm sạch và kiểm tra → 3. Trích xuất đặc trưng (TF-IDF, DistilBERT) → 4. Train →
5. So sánh không gian đặc trưng → 6. Thực nghiệm → 7. Dự đoán và giới hạn của mô hình.

**Cách chạy trên Colab:** Runtime → Change runtime type → **T4 GPU**, rồi Runtime → Run all (khoảng 10 phút).
Để có model DistilBERT đầy đủ, đặt `agnews_results.zip` (kết quả notebook `train_distilbert_colab.ipynb`) ở
`My Drive/agnews-mlops/results/`. Không có file này thì notebook vẫn chạy, chỉ bỏ qua các phần cần model đầy đủ.

> Champion đang phục vụ là **RoBERTa**. Notebook dùng DistilBERT (challenger) để minh hoạ vì nhẹ hơn, train thử nhanh.
>
> Phần train trong notebook là **bản thu nhỏ** để xem từng bước. Số liệu báo cáo lấy từ lần train đầy đủ
> (107.640 bài, Colab T4, 20/12/2026)."""),
    md("## 0. Chuẩn bị"),
    code("""import os, sys, subprocess, tempfile, time, inspect
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/honvidan/MLOps.git"

if IN_COLAB:
    ROOT = Path("/content/MLOps")
    if not ROOT.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(ROOT)], check=True)
    # Colab đã có torch bản CUDA, chỉ cài phần còn lại
    reqs = [ln.strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()
            if ln.strip() and not ln.strip().startswith(("#", "torch"))]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *reqs], check=True)
else:
    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "params.yaml").exists())

os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
DEMO_TMP = Path(tempfile.mkdtemp(prefix="agnews-demo-"))
os.environ.update(MLFLOW_DISABLE_AGENT_HINT="1", TOKENIZERS_PARALLELISM="false",
                  MLFLOW_TRACKING_URI=f"sqlite:///{DEMO_TMP / 'mlflow.db'}")  # MLflow tạm, không đụng mlflow.db của repo
print("Thư mục repo:", ROOT, "| Colab:", IN_COLAB)"""),
    code("""# Model đã train đầy đủ: lấy từ Google Drive khi chạy trên Colab
MODELS = ROOT / "models"
DRIVE_ZIP = Path("/content/drive/MyDrive/agnews-mlops/results/agnews_results.zip")
if IN_COLAB and not (MODELS / "distilbert" / "model.safetensors").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    if DRIVE_ZIP.exists():
        subprocess.run(["unzip", "-qo", str(DRIVE_ZIP), "models/*", "-d", str(ROOT)], check=True)
    else:
        print(f"Không thấy {DRIVE_ZIP}: các phần cần DistilBERT đầy đủ sẽ được bỏ qua.")

HAS_FULL = (MODELS / "distilbert" / "model.safetensors").exists()
import torch
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Có DistilBERT đầy đủ:", HAS_FULL, "| Thiết bị:", DEVICE)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown, HTML, Image
from docclass import config
from docclass.data import stratified_sample
pd.set_option("display.max_colwidth", 120)"""),

    md("""## 1. Dữ liệu thô

AG News gốc: file CSV không có header, mỗi dòng gồm `class_index` (1–4), `title`, `description`.
Dữ liệu còn nhiều ký tự lỗi do cào web năm 2004–2005."""),
    code("""from docclass.data import download_data, load_raw
download_data()
raw_train, raw_test = load_raw("train"), load_raw("test")
print(f"Train gốc: {len(raw_train):,} bài | Test gốc: {len(raw_test):,} bài")
display(raw_train["class_index"].map(lambda i: config.LABELS[i - 1]).value_counts().rename("số bài").to_frame())
dirty = raw_train[raw_train["description"].str.contains(r"#39;|quot;|&lt;|\\\\", regex=True)]
print(f"Bài có ký tự lỗi (#39;, quot;, thẻ HTML, dấu \\\\): {len(dirty):,}")
display(dirty.head(3))"""),

    md("""## 2. Làm sạch và kiểm tra dữ liệu

Hàm làm sạch thật của hệ thống (`src/docclass/text.py`):"""),
    code("""from docclass.text import normalize_text, mask_pii, clean_text
print(inspect.getsource(normalize_text))
print(inspect.getsource(mask_pii))"""),
    code("""row = dirty.iloc[0]
print("TRƯỚC:", row["title"] + ". " + row["description"])
print("SAU  :", normalize_text(row["title"]) + ". " + normalize_text(row["description"]))
print()
print("Che thông tin cá nhân:", mask_pii("Contact john.doe@example.com or call +1 415 555 0199, see https://example.com"))"""),
    md("""Bước `prepare` của pipeline (đúng lệnh `dvc repro prepare` chạy): ghép tiêu đề và mô tả, bỏ bài lỗi độ dài,
bài mâu thuẫn nhãn, bài trùng, và bài trùng với tập test (chống rò rỉ). Tập test chuẩn 7.600 bài giữ nguyên."""),
    code("""from docclass.data import run_prepare, load_dataset
stats = run_prepare()
keys = ["raw_train", "train_removed_label_conflict", "train_removed_duplicates", "train_removed_leakage",
        "rows_train", "rows_val", "rows_test", "chars_p50", "est_tokens_p95"]
display(pd.Series({k: stats[k] for k in keys}, name="giá trị").to_frame())
train, val, test = load_dataset()"""),
    md("""Kiểm tra chất lượng bằng **pandera** (bước `validate`): sai kiểu, nhãn lạ, độ dài bất thường, mất cân bằng,
trùng lặp. Có một check FAIL là pipeline dừng, không train trên dữ liệu lỗi."""),
    code("""from docclass.validation import validate
report = validate(train)
print("Dữ liệu thật:", "PASS" if report.success else "FAIL")
display(pd.Series(report.checks, name="đạt").to_frame())

bad = train.head(500).copy()
bad.loc[0, "label"] = "Weather"      # nhãn không tồn tại
bad.loc[1, "text"] = "ok"            # quá ngắn
bad = pd.concat([bad, bad.head(50)])  # trùng lặp 10%
bad_report = validate(bad)
print("Dữ liệu cố tình làm hỏng:", "PASS" if bad_report.success else "FAIL", "→ các check hỏng:", bad_report.failures)"""),

    md("""## 3. Trích xuất đặc trưng

### 3a. TF-IDF (baseline)
Mỗi văn bản thành một vector thưa: mỗi chiều là một từ hoặc cặp từ, giá trị là độ quan trọng (TF-IDF)."""),
    code("""from docclass.models import build_vectorizer
vec = build_vectorizer()                       # cùng tham số với baseline: 1–2 gram, min_df 2, sublinear tf
vec.fit(stratified_sample(train, 20_000)["text"])
doc = "Apple shares rose after the company reported record iPhone sales in the holiday quarter."
x = vec.transform([doc])
feats = vec.get_feature_names_out()
nz = pd.Series(x.data, index=feats[x.indices]).sort_values(ascending=False)
print(f"Từ điển: {len(feats):,} đặc trưng | Câu này có {x.nnz} đặc trưng khác 0:")
display(nz.head(12).rename("tf-idf").to_frame())"""),
    md("""### 3b. DistilBERT
Văn bản được tách thành token WordPiece; văn bản dài hơn 256 token được **cắt giữ 75% đầu + 25% cuối**.
Mô hình biến cả câu thành một vector `[CLS]` 768 chiều, mỗi từ được hiểu theo ngữ cảnh xung quanh."""),
    code("""from transformers import AutoTokenizer
from docclass.transformer import _encode_batch, TransformerClassifier
CKPT = os.getenv("DEMO_CHECKPOINT", "distilbert-base-uncased")
tok = AutoTokenizer.from_pretrained(MODELS / "distilbert" if HAS_FULL else CKPT)
print("Token:", tok.tokenize(doc))

long_doc = doc + " " + " ".join(["The market reacted to many other unrelated details."] * 60) + " Analysts expect more growth."
enc = _encode_batch(tok, [long_doc], max_length=256)
ids = enc["input_ids"][0]
print(f"\\nVăn bản dài {len(tok.tokenize(long_doc))} token → còn {len(ids)} token sau khi cắt đầu + cuối")
print("Đầu:", tok.decode(ids[:20]))
print("Cuối:", tok.decode(ids[-12:]))"""),

    md("""## 4. Train

### 4a. Baseline TF-IDF + Logistic Regression trên **đủ 107.640 bài**
Cùng tham số trong `params.yaml` (mục `baseline`). Mất khoảng 1–2 phút. Trên Colab (Linux) macro-F1 ra khoảng 0,919
như báo cáo; trên Mac có thể lệch khoảng 0,002 do thư viện tính toán ma trận khác (Accelerate thay vì OpenBLAS)."""),
    code("""from docclass.models import build_baseline
from docclass.params import load_params
from docclass.evaluate import classification_metrics
from docclass.ood import choose_threshold
t0 = time.time()
baseline = build_baseline(**load_params("baseline")).fit(train["text"], train["label"])
print(f"Train xong trong {time.time() - t0:.0f} s")
p_val_b = baseline.predict_proba(val["text"])
p_test_b = baseline.predict_proba(test["text"])
m_b = classification_metrics(test["label"], p_test_b, baseline.classes_)
print(f"Test (7.600 bài): accuracy {m_b['accuracy']:.4f} · macro-F1 {m_b['macro_f1']:.4f} · ECE {m_b['ece']:.4f}")
coef = pd.DataFrame(baseline.named_steps["clf"].coef_, index=baseline.classes_,
                    columns=baseline.named_steps["tfidf"].get_feature_names_out())
display(pd.DataFrame({c: coef.loc[c].nlargest(8).index for c in baseline.classes_}).rename_axis("từ mạnh nhất"))"""),
    md("""### 4b. DistilBERT fine-tune **thu nhỏ** (2.000 bài, 1 epoch)
Gọi đúng hàm `fine_tune` của hệ thống, chỉ thu nhỏ dữ liệu để xem quá trình học (loss giảm dần).
Bản đầy đủ (107.640 bài, 2 epoch) mất khoảng 11 phút trên T4 và đã được train sẵn."""),
    code("""from docclass.transformer import fine_tune
mini = stratified_sample(train, 2_000)
t0 = time.time()
clf_mini = fine_tune(mini["text"].tolist(), mini["label"].tolist(), config.LABELS, checkpoint=CKPT,
                     epochs=1, batch_size=16, lr=5e-5, max_length=128, log_every=25)
print(f"Fine-tune xong trong {time.time() - t0:.0f} s trên {clf_mini.device}")"""),
    code("""eval_set = stratified_sample(test, 1_000)
models_eval = {"TF-IDF + LogReg (107.640 bài)": baseline, "DistilBERT thu nhỏ (2.000 bài)": clf_mini}
full = TransformerClassifier.load(MODELS / "distilbert") if HAS_FULL else None
if full is not None:
    models_eval["DistilBERT đầy đủ (107.640 bài, đã train sẵn)"] = full
tbl = {name: classification_metrics(eval_set["label"], np.asarray(m.predict_proba(eval_set["text"].tolist())), m.classes_)
       for name, m in models_eval.items()}
display(pd.DataFrame(tbl).T[["accuracy", "macro_f1", "ece"]].style.format("{:.3f}").set_caption("Trên cùng 1.000 bài test"))"""),

    md("""## 5. So sánh không gian đặc trưng

Cùng 1.500 bài test, chiếu xuống 2 chiều bằng t-SNE. Toạ độ trên trục **không có ý nghĩa** (chỉ là phép chiếu);
điều cần xem là các chủ đề tách nhau rõ hay chồng lên nhau. Điểm silhouette (−1 đến 1, càng cao càng tách rõ)
đo trên không gian gốc, không phải trên hình 2D.

> Lưu ý khi so sánh: TF-IDF chỉ đếm từ, không học từ nhãn; vector `[CLS]` của DistilBERT đã được fine-tune bằng
> chính 4 nhãn này. Khoảng cách giữa hai hình vì vậy đến phần lớn từ việc train, không chỉ do kiến trúc."""),
    code("""from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

pts = stratified_sample(test, 1_500)
spaces = {"TF-IDF (SVD 50 chiều)": TruncatedSVD(50, random_state=42).fit_transform(
    baseline.named_steps["tfidf"].transform(pts["text"]))}

enc_model = full if full is not None else clf_mini
cls_vecs = []
with torch.inference_mode():
    for i in range(0, len(pts), 64):
        b = _encode_batch(enc_model.tokenizer, pts["text"].iloc[i:i + 64].tolist(), enc_model.max_length)
        b = {k: v.to(enc_model.device) for k, v in b.items()}
        cls_vecs.append(enc_model.model.distilbert(**b).last_hidden_state[:, 0].float().cpu().numpy())
spaces[f"DistilBERT [CLS] 768 chiều ({'đầy đủ' if full is not None else 'thu nhỏ'})"] = np.vstack(cls_vecs)

colors = dict(zip(config.LABELS, ["#2370cd", "#1d9e75", "#ef9f27", "#d4537e"]))
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (name, X) in zip(axes, spaces.items()):
    sil = silhouette_score(X, pts["label"], metric="cosine")
    xy = TSNE(2, random_state=42, init="pca", perplexity=30).fit_transform(X)
    for lab in config.LABELS:
        m = (pts["label"] == lab).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.7, label=lab, color=colors[lab])
    ax.set_title(f"{name}\\nsilhouette = {sil:.3f}")
    ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(markerscale=3)
plt.tight_layout(); plt.show()"""),

    md("""## 6. Thực nghiệm

### 6a. Chạy thử 3 cấu hình baseline (trên 20.000 bài cho nhanh)
Hàm `run_one` là đúng hàm chạy 9 cấu hình trong báo cáo. Mọi cấu hình được **chọn theo tập val**, không nhìn test."""),
    code("""import mlflow
from docclass import experiments
mlflow.set_experiment("demo-notebook")
small = stratified_sample(train, 20_000)
val_s, test_s = stratified_sample(val, 3_000), stratified_sample(test, 3_000)
picks = ["1gram C=8", "1-2gram 300k C=8", "1-2gram 300k C=1"]
res = [experiments.run_one(n, p, small, val_s, test_s, "demo") for n, p in experiments.CONFIGS if n in picks]
display(pd.DataFrame(res).set_index("name")[["val_macro_f1", "val_ece", "test_macro_f1", "train_time_s"]]
        .style.format("{:.4f}").format("{:.1f}", subset=["train_time_s"]))"""),
    md("### 6b. Kết quả đầy đủ (đã chạy trên 107.640 bài, đọc từ `reports/`)"),
    code("""import json
exp = pd.DataFrame(json.loads((ROOT / "reports/experiments.json").read_text()))
display(exp[exp.group == "config"].set_index("name")[["val_macro_f1", "val_ece", "test_macro_f1", "train_time_s"]]
        .sort_values("val_macro_f1", ascending=False).style.format("{:.4f}").format("{:.0f}", subset=["train_time_s"]))
ch = json.loads((ROOT / "reports/champion.json").read_text())
keys = ["val_macro_f1", "test_macro_f1", "test_ece", "ood_auroc", "latency_p95_ms"]
display(pd.DataFrame({m: {k: ch[f"{m}_{k}"] for k in keys} for m in ("baseline", "distilbert", "roberta")})
        .style.format("{:.4f}").set_caption(f"Champion: {ch['champion']} (latency đo trên CPU)"))
for png in ["experiments_config", "learning_curve", "model_comparison", "confusion_matrix_roberta",
            "reliability", "coverage", "ood"]:
    display(Markdown(f"**{png}**")); display(Image(filename=str(ROOT / f"reports/figures/{png}.png"), width=760))"""),

    md("""## 7. Dự đoán và giới hạn

Dùng đúng lớp `Predictor` mà API đang dùng: dự đoán, rồi kiểm tra văn bản rỗng, tỉ lệ từ lạ (chỉ TF-IDF),
độ tự tin dưới ngưỡng → `unknown` để người duyệt."""),
    code("""from docclass.predictor import Predictor
if HAS_FULL:
    pred = Predictor.load(MODELS, name="distilbert")
else:   # không có model đầy đủ: dùng baseline vừa train, ngưỡng chọn trên val để giữ 95% tin
    pred = Predictor(baseline, {"model_name": "baseline (vừa train)", "ood_threshold": choose_threshold(p_val_b.max(1))})
print("Model:", pred.name, "| ngưỡng unknown:", round(pred.ood.threshold, 3))

samples = ["Manchester United came from behind to beat Chelsea 2-1 in the Premier League on Sunday.",
           "Oil prices climbed to a record high as investors worried about supply.",
           "NASA launched a new telescope to study distant galaxies.",
           "Preheat the oven to 180 degrees, whisk two eggs with sugar and fold in the flour gently.",
           "asdkj qwpeoi zmxncb vbnmlk poiuyt"]
show = lambda rs: pd.DataFrame([{"văn bản": t[:70], "nhãn": r["label"], "tự tin": round(r["confidence"], 3),
                                 "lý do unknown": r["ood_reason"]} for t, r in rs])
display(show(zip(samples, pred.predict(samples))))"""),
    md("""**Giới hạn đã biết:** chèn từ khoá chủ đề vào một văn bản ngoài miền là đủ lừa mô hình, vì mô hình chỉ học
"chọn 1 trong 4 chủ đề", chưa từng học "đây không phải tin tức"."""),
    code("""recipe = samples[3]
attacks = [recipe, recipe + " tech", recipe + " tech tech tech", recipe + " yes tech tech tech tech tech tech",
           recipe + " sport sport sport sport sport sport"]
display(show(zip(attacks, pred.predict(attacks))).assign(**{"văn bản": ["gốc", "+ tech", "+ tech ×3", "+ yes tech ×6", "+ sport ×6"]}))"""),
    md("Giải thích một dự đoán: từ màu xanh kéo về nhãn được chọn, màu đỏ kéo ra xa (LIME cho DistilBERT, trọng số trực tiếp cho TF-IDF)."),
    code("""ex = pred.explain("Apple shares rose after the company reported record iPhone sales.", num_samples=300)
print(f"{ex['label']} ({ex['probability']:.3f}) · phương pháp: {ex['method']}")
display(HTML(ex["html"]))
display(pd.DataFrame(ex["top_words"]).set_index("word"))"""),

    md("""## Tóm tắt

| Bước | Hàm trong repo | Kết quả chính |
|---|---|---|
| Làm sạch | `normalize_text`, `mask_pii`, `run_prepare` | 120.000 → 107.640 train · 11.960 val · 7.600 test |
| Kiểm tra | `validate` (pandera) | Dữ liệu thật PASS, dữ liệu hỏng bị chặn |
| Đặc trưng | `build_vectorizer`, tokenizer + `[CLS]` | DistilBERT tách chủ đề rõ hơn TF-IDF (silhouette ở mục 5) |
| Train | `build_baseline`, `fine_tune` | Baseline 0,919 · DistilBERT đầy đủ 0,943 · RoBERTa (champion) 0,949 macro-F1 |
| Thực nghiệm | `experiments.run_one` | Chọn theo val; giữ C = 8 vì xác suất đáng tin hơn |
| Dự đoán | `Predictor` | Có `unknown`, nhưng còn bị lừa bằng từ khoá |

Hệ thống chạy thật (API, MLflow, Prometheus, Grafana): tạo `ADMIN_TOKEN` trong `.env` rồi `docker compose up -d --build`, xem `README.md`."""),
]


def build(execute: bool = False, timeout: int = 1800) -> Path:
    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                        "language_info": {"name": "python"}, "accelerator": "GPU",
                        "colab": {"provenance": [], "gpuType": "T4"}})
    if execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=timeout, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", help="Chạy thử toàn bộ trên máy (ghi output vào file)")
    a = ap.parse_args()
    os.environ.setdefault("DEMO_CHECKPOINT", "distilbert-base-uncased")
    print(build(execute=a.execute))
