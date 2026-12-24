"""Model chính: DistilBERT fine-tune cho 4 lớp AG News (cần torch + transformers).

- `TransformerClassifier`: bọc model HuggingFace với giao diện giống sklearn (`classes_`, `predict_proba`),
  tích hợp cắt văn bản thông minh **Head + Tail Truncation** (giữ 75% đầu + 25% cuối cho văn bản dài) và
  hiệu chỉnh xác suất hậu kiểm **Temperature Scaling** (`calibrate`) để khử overconfidence.
- `fine_tune`: vòng lặp train (AdamW + warmup tuyến tính, fp16 trên GPU, lưu best checkpoint theo `val_loss`).
- `DistilBertPyfunc`: wrapper MLflow pyfunc để đăng ký DistilBERT vào Model Registry.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd

from docclass import config
from docclass.evaluate import expected_calibration_error, fit_temperature, softmax_with_temperature
from docclass.ood import MahalanobisScorer
from docclass.text import mask_pii

log = logging.getLogger(__name__)
OOD_FILE = "ood_scorer.npz"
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


def _encode_batch(tokenizer, texts: list[str], max_length: int,
                  strategy: str = "head_tail", head_ratio: float = 0.75):
    """Tokenize theo lô với dynamic padding. Nếu `strategy == 'head_tail'` và văn bản vượt `max_length`,
    giữ phần mở đầu (tiêu đề + lead, 75%) và phần kết luận (25%) thay vì cắt cụt phần cuối."""
    if strategy != "head_tail" or max_length < 16:
        return tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    raw = tokenizer(texts, truncation=False, add_special_tokens=True)
    budget = max_length - 2  # trừ [CLS] và [SEP]
    need_ht = any(len(ids) > max_length for ids in raw["input_ids"])
    if not need_ht:
        return tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    import torch

    head_n = max(1, int(round(budget * head_ratio)))
    tail_n = max(1, budget - head_n)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    trimmed = []
    for ids in raw["input_ids"]:
        if len(ids) <= max_length:
            trimmed.append(ids)
        else:
            cls_id, sep_id = ids[0], ids[-1]
            body = ids[1:-1]
            trimmed.append([cls_id] + body[:head_n] + body[-tail_n:] + [sep_id])
    seq_len = max(len(x) for x in trimmed)
    input_ids = torch.full((len(trimmed), seq_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(trimmed), seq_len), dtype=torch.long)
    for row, ids in enumerate(trimmed):
        input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, :len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _is_shouting(text: str) -> bool:
    """Văn bản viết gần như toàn chữ in hoa (từ 10 chữ cái trở lên, trên 80% là hoa)."""
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 10 and sum(c.isupper() for c in letters) > 0.8 * len(letters)


class TransformerClassifier:
    """Model HuggingFace + tokenizer, giao diện `classes_`, `predict_proba`, `predict` như sklearn."""

    def __init__(self, model, tokenizer, classes: list[str], max_length: int = 256,
                 device: str | None = None, temperature: float = 1.0,
                 truncation_strategy: str = "head_tail", ood_scorer: MahalanobisScorer | None = None):
        self.model, self.tokenizer = model, tokenizer
        self.ood_scorer = ood_scorer
        self.classes_ = np.array(classes)
        self.max_length = int(max_length)
        self.temperature = max(float(temperature), 1e-3)
        self.truncation_strategy = truncation_strategy
        # Tokenizer phân biệt hoa/thường (vd. RoBERTa) tách chữ in hoa thành các mảnh lạ nên đoán sai bài viết toàn hoa
        self.cased = tokenizer.tokenize("NEWS") != tokenizer.tokenize("news")
        self.device = resolve_device(device or "auto")
        self.model.to(self.device).eval()

    def predict_logits(self, texts, batch_size: int = 64) -> np.ndarray:
        return self._forward(texts, batch_size)[0]

    def _forward(self, texts, batch_size: int = 64, vectors: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Logit và (nếu `vectors`) vector của token đầu ở lớp cuối, trong cùng một lần chạy model."""
        import torch

        texts = [mask_pii(str(t)) for t in texts]
        if self.cased:
            texts = [t.lower() if _is_shouting(t) else t for t in texts]
        if not texts:
            dim = self.model.config.hidden_size
            return (np.zeros((0, len(self.classes_)), dtype=np.float32),
                    np.zeros((0, dim), dtype=np.float32) if vectors else None)
        out, vecs = [], []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = _encode_batch(self.tokenizer, texts[i:i + batch_size], self.max_length,
                                    self.truncation_strategy)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                res = self.model(**enc, output_hidden_states=vectors)
                out.append(res.logits.float().cpu().numpy())
                if vectors:
                    vecs.append(res.hidden_states[-1][:, 0].float().cpu().numpy())
        return np.concatenate(out), np.concatenate(vecs) if vectors else None

    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        logits = self.predict_logits(texts, batch_size=batch_size)
        if len(logits) == 0:
            return np.zeros((0, len(self.classes_)))
        return softmax_with_temperature(logits, self.temperature)

    def predict_proba_and_score(self, texts, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """Xác suất và điểm trong miền của `ood_scorer` từ một lần chạy model."""
        logits, vecs = self._forward(texts, batch_size, vectors=True)
        if len(logits) == 0:
            return np.zeros((0, len(self.classes_))), np.zeros(0)
        return softmax_with_temperature(logits, self.temperature), self.ood_scorer.score(vecs)

    def fit_ood(self, train_texts: list[str], train_labels: list[str], val_texts: list[str],
                coverage: float = config.OOD_TARGET_COVERAGE, sample: int = 4000,
                seed: int = config.RANDOM_STATE, batch_size: int = 64) -> None:
        """Học `ood_scorer` từ mẫu bài train và đặt thang điểm trên validation. Không dùng văn bản ngoài miền."""
        rng = np.random.default_rng(seed)

        def pick(n: int) -> np.ndarray:
            return np.sort(rng.choice(n, sample, replace=False)) if n > sample else np.arange(n)
        tr = pick(len(train_texts))
        va = pick(len(val_texts))
        _, v_train = self._forward([train_texts[i] for i in tr], batch_size, vectors=True)
        _, v_val = self._forward([val_texts[i] for i in va], batch_size, vectors=True)
        self.ood_scorer = MahalanobisScorer.fit(v_train, [train_labels[i] for i in tr], v_val, coverage)

    def calibrate(self, val_texts: list[str], val_labels: list[str], batch_size: int = 64) -> dict:
        """Hiệu chỉnh nhiệt độ `self.temperature` trên tập validation để giảm ECE / overconfidence."""
        logits = self.predict_logits(val_texts, batch_size=batch_size)
        p_before = softmax_with_temperature(logits, 1.0)
        ece_before = expected_calibration_error(val_labels, p_before, self.classes_)
        self.temperature = fit_temperature(logits, val_labels, self.classes_)
        p_after = softmax_with_temperature(logits, self.temperature)
        ece_after = expected_calibration_error(val_labels, p_after, self.classes_)
        log.info("Temperature scaling: T=%.4f (val_ece %.4f -> %.4f)", self.temperature, ece_before, ece_after)
        return {
            "temperature": float(self.temperature),
            "val_ece_before_cal": float(ece_before),
            "val_ece_after_cal": float(ece_after),
        }

    def predict(self, texts) -> np.ndarray:
        return self.classes_[self.predict_proba(texts).argmax(1)]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "labels.json").write_text(json.dumps({
            "classes": self.classes_.tolist(),
            "max_length": self.max_length,
            "temperature": round(float(self.temperature), 4),
            "truncation_strategy": self.truncation_strategy,
        }))
        if self.ood_scorer is not None:
            self.ood_scorer.save(path / OOD_FILE)
        else:
            (path / OOD_FILE).unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> TransformerClassifier:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        info = json.loads((Path(path) / "labels.json").read_text())
        scorer = Path(path) / OOD_FILE
        return cls(
            AutoModelForSequenceClassification.from_pretrained(path),
            AutoTokenizer.from_pretrained(path),
            info["classes"],
            info.get("max_length", 256),
            device,
            temperature=float(info.get("temperature", 1.0)),
            truncation_strategy=str(info.get("truncation_strategy", "head_tail")),
            ood_scorer=MahalanobisScorer.load(scorer) if scorer.exists() else None,
        )


def _eval_loss(clf: TransformerClassifier, texts: list[str], y_idx, batch_size: int = 64) -> float:
    import torch

    clf.model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = _encode_batch(clf.tokenizer, texts[i:i + batch_size], clf.max_length, clf.truncation_strategy)
            enc = {k: v.to(clf.device) for k, v in enc.items()}
            labels = y_idx[i:i + batch_size].to(clf.device)
            loss = clf.model(**enc, labels=labels).loss
            total += float(loss.item()) * len(labels)
            count += len(labels)
    clf.model.train()
    return total / max(count, 1)


def fine_tune(train_texts, train_labels, classes, checkpoint: str = DEFAULT_CHECKPOINT, epochs: int = 1,
              batch_size: int = 16, lr: float = 5e-5, max_length: int = 256, weight_decay: float = 0.01,
              warmup_ratio: float = 0.1, device: str = "auto", fp16: bool = True,
              truncation_strategy: str = "head_tail", val_texts=None, val_labels=None,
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
    clf = TransformerClassifier(model, tok, classes, max_length, device,
                                truncation_strategy=truncation_strategy)
    use_amp = fp16 and clf.device == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    y = torch.tensor([classes.index(lbl) for lbl in train_labels])
    texts = [mask_pii(str(t)) for t in train_texts]
    v_texts = [mask_pii(str(t)) for t in val_texts] if val_texts is not None else None
    v_y = torch.tensor([classes.index(lbl) for lbl in val_labels]) if val_labels is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * ((len(texts) + batch_size - 1) // batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * steps), steps)
    rng = np.random.default_rng(seed)
    best_state, best_val_loss = None, float("inf")
    model.train()
    log.info("Fine-tune %s trên %d bài, %d epoch, device=%s, fp16=%s, max_length=%d (%s)",
             checkpoint, len(texts), epochs, clf.device, use_amp, max_length, truncation_strategy)
    for ep in range(epochs):
        order = rng.permutation(len(texts))
        for b, i in enumerate(range(0, len(texts), batch_size)):
            idx = order[i:i + batch_size]
            enc = _encode_batch(tok, [texts[j] for j in idx], max_length, truncation_strategy)
            enc = {k: v.to(clf.device) for k, v in enc.items()}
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
        if epochs > 1 and v_texts is not None and v_y is not None and len(v_texts) > 0:
            v_loss = _eval_loss(clf, v_texts, v_y, batch_size=max(batch_size, 32))
            log.info("epoch %d/%d val_loss=%.4f", ep + 1, epochs, v_loss)
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in copy.deepcopy(model.state_dict()).items()}
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(clf.device)
    model.eval()
    return clf


class DistilBertPyfunc(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc: input DataFrame cột `text` (hoặc list[str]) -> DataFrame xác suất theo lớp."""

    def __getstate__(self) -> dict:
        """Không pickle model đã nạp: trọng số đã có trong artifact, còn tensor cuda/mps không mở được trên CPU."""
        return {k: v for k, v in self.__dict__.items() if k != "clf"}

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
