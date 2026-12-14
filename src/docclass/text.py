"""Tiền xử lý văn bản và che thông tin cá nhân (PII) trước khi lưu/log."""
from __future__ import annotations

import html
import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_HTML_TAG = re.compile(r"<(?!(?:EMAIL|URL|PHONE|NUMBER)>)[^>]+>", re.I)
_AG_ENTITY = re.compile(r"#\d+;")  # AG News mã hoá ký tự kiểu " #36;" ($)
_AG_ENTITY_SP = re.compile(r"( ?)#(\d+);")
_BARE_ENTITY = re.compile(r"(?<![&\w])(quot|amp|lt|gt);")  # "&" bị mất: "quot;" thay vì "&quot;"
_BARE_MAP = {"quot": '"', "amp": "&", "lt": "<", "gt": ">"}
_WS = re.compile(r"\s+")
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def mask_pii(text: str) -> str:
    """Thay email, URL, số điện thoại, số thẻ bằng token cố định.

    Dùng trước khi lưu feedback hay ghi log để không giữ dữ liệu cá nhân của người gửi.
    """
    text = _EMAIL.sub("<EMAIL>", text)
    text = _URL.sub("<URL>", text)
    text = _CARD.sub("<NUMBER>", text)
    text = _PHONE.sub("<PHONE>", text)
    return text


def _decode_entity(m: re.Match) -> str:
    code = int(m.group(2))
    if code == 39:  # " #39;s" -> "'s"
        return "'"
    return m.group(1) + (chr(code) if 32 <= code < 0x110000 else " ")


def normalize_text(text: str) -> str:
    """Làm sạch nhẹ, giữ chữ hoa và che PII ngay từ bước prepare của DataOps.

    AG News mã hoá ký tự kiểu "#39;" (') và "#36;" ($), có thẻ HTML và dấu "\\" thay xuống dòng.
    Đồng bộ `mask_pii` tại đây để cả Baseline lẫn DistilBERT đều nhận dữ liệu đã che PII.
    """
    text = _BARE_ENTITY.sub(lambda m: _BARE_MAP[m.group(1)], str(text))
    text = html.unescape(text)
    text = _AG_ENTITY_SP.sub(_decode_entity, text)
    text = text.replace("\\", " ")
    text = _HTML_TAG.sub(" ", text)
    text = mask_pii(text)
    return _WS.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Chuẩn hoá: bỏ HTML, mã ký tự AG News, che PII (lũy đẳng), lowercase, gộp khoảng trắng."""
    text = _BARE_ENTITY.sub(lambda m: _BARE_MAP[m.group(1)], str(text))
    text = html.unescape(text)
    text = text.replace("\\", " ")
    text = _AG_ENTITY.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    text = mask_pii(text)
    return _WS.sub(" ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


_SOURCES = [
    ("Reuters", re.compile(r"\breuters\b", re.I)),
    ("AP", re.compile(r"\(AP\)|\bAP\s+-|Associated Press", re.I)),
    ("AFP", re.compile(r"\bAFP\b", re.I)),
    ("Yahoo/Other wire", re.compile(r"\b(SPACE\.com|Ziff Davis|washingtonpost\.com|USATODAY\.com|"
                                     r"Forbes\.com|PC World|NewsFactor|TechWeb|CNET|Sporting News)\b", re.I)),
]


def detect_source(text: str) -> str:
    """Đoán hãng tin từ phần đầu bài (AG News hay có dạng 'Reuters - ...', '(AP) ...').

    Dùng cho phân tích bias theo nguồn tin; không dùng làm feature của model.
    """
    head = str(text)[:160]
    for name, pat in _SOURCES:
        if pat.search(head):
            return name
    return "Unattributed"
