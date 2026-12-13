"""Model chính: DistilBERT fine-tune cho 4 lớp AG News (cần torch + transformers).

- `TransformerClassifier`: bọc model HuggingFace với giao diện giống sklearn (`classes_`, `predict_proba`).
- `fine_tune`: vòng lặp train tối giản (AdamW + warmup tuyến tính, fp16 trên GPU), chạy được trên CPU
  với tập con nhỏ, dùng lại để retrain từ champion hiện tại.
- `DistilBertPyfunc`: wrapper MLflow pyfunc để đăng ký DistilBERT vào Model Registry.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd

from docclass import config
from docclass.text import mask_pii

log = logging.getLogger(__name__)
DEFAULT_CHECKPOINT = "distilbert-base-uncased"


def resolve_device(device: str = "auto") -> str:
    import torch

    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TransformerClassifier:
    """Model HuggingFace + tokenizer, giao diện `classes_`, `predict_proba`, `predict` như sklearn."""

    def __init__(self, model, tokenizer, classes: list[str], max_length: int = 128, device: str | None = None):
        self.model, self.tokenizer = model, tokenizer
        self.classes_ = np.array(classes)
        self.max_length = max_length
        self.device = resolve_device(device or "auto")
        self.model.to(self.device).eval()

    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        import torch

        texts = [mask_pii(str(t)) for t in texts]
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], truncation=True, padding=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes_)))

    def predict(self, texts) -> np.ndarray:
        return self.classes_[self.predict_proba(texts).argmax(1)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "labels.json").write_text(json.dumps({"classes": self.classes_.tolist(),
                                                      "max_length": self.max_length}))

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> TransformerClassifier:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        info = json.loads((Path(path) / "labels.json").read_text())
        return cls(AutoModelForSequenceClassification.from_pretrained(path),
                   AutoTokenizer.from_pretrained(path), info["classes"], info.get("max_length", 128), device)


def fine_tune(train_texts, train_labels, classes, checkpoint: str = DEFAULT_CHECKPOINT, epochs: int = 1,
              batch_size: int = 16, lr: float = 5e-5, max_length: int = 128, weight_decay: float = 0.01,
              warmup_ratio: float = 0.1, device: str = "auto", fp16: bool = True,
              seed: int = config.RANDOM_STATE, log_every: int = 50, **_) -> TransformerClassifier:
    """Fine-tune từ `checkpoint` (tên trên HuggingFace Hub hoặc thư mục local, vd. champion hiện tại)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    classes = list(classes)
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={c: i for i, c in enumerate(classes)}, ignore_mismatched_sizes=True)
    clf = TransformerClassifier(model, tok, classes, max_length, device)
    use_amp = fp16 and clf.device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    y = torch.tensor([classes.index(lbl) for lbl in train_labels])
    texts = [mask_pii(str(t)) for t in train_texts]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * ((len(texts) + batch_size - 1) // batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * steps), steps)
    rng = np.random.default_rng(seed)
    model.train()
    log.info("Fine-tune %s trên %d bài, %d epoch, device=%s, fp16=%s", checkpoint, len(texts), epochs,
             clf.device, use_amp)
    for ep in range(epochs):
        order = rng.permutation(len(texts))
        for b, i in enumerate(range(0, len(texts), batch_size)):
            idx = order[i:i + batch_size]
            enc = tok([texts[j] for j in idx], truncation=True, padding=True, max_length=max_length,
                      return_tensors="pt").to(clf.device)
            labels = y[idx].to(clf.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**enc, labels=labels).loss
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            opt.zero_grad()
            if log_every and b % log_every == 0:
                print(f"epoch {ep + 1}/{epochs} step {b}/{steps // epochs} loss {loss.item():.4f}", flush=True)
    model.eval()
    return clf


class DistilBertPyfunc(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc: input DataFrame cột `text` (hoặc list[str]) -> DataFrame xác suất theo lớp."""

    def load_context(self, context):
        self.clf = TransformerClassifier.load(Path(context.artifacts["model_dir"]))

    def predict(self, context, model_input, params=None):
        texts = model_input["text"].tolist() if isinstance(model_input, pd.DataFrame) else list(model_input)
        return pd.DataFrame(self.clf.predict_proba(texts), columns=self.clf.classes_)


def log_pyfunc_model(model_dir: Path):
    return mlflow.pyfunc.log_model(
        name="model", python_model=DistilBertPyfunc(), artifacts={"model_dir": str(model_dir)},
        code_paths=[str(Path(__file__).resolve().parent)],
        input_example=pd.DataFrame({"text": ["Stocks rallied after the central bank cut rates."]}),
        pip_requirements=["torch", "transformers", "pandas", "numpy", "scikit-learn"])
