"""Unit test: tiền xử lý văn bản, che PII, nhận diện nguồn tin."""
from docclass.text import clean_text, detect_source, mask_pii, normalize_text, tokenize


def test_mask_pii_email_phone_url_card():
    t = "Mail john.doe@acme.com or call +1 (555) 123-4567, see https://acme.com/x, card 4111 1111 1111 1111"
    m = mask_pii(t)
    assert "john.doe" not in m and "<EMAIL>" in m
    assert "555" not in m and "<PHONE>" in m
    assert "acme.com/x" not in m and "<URL>" in m
    assert "4111" not in m and "<NUMBER>" in m


def test_mask_pii_keeps_normal_numbers():
    assert mask_pii("Shares rose 5% to $120 in 2004") == "Shares rose 5% to $120 in 2004"


def test_clean_text_normalizes():
    raw = "Wall St.\\Bears &amp; <b>Bulls</b>  #36;10 million  "
    out = clean_text(raw)
    assert out == "wall st. bears & bulls 10 million"


def test_tokenize():
    assert tokenize("Apple's iPhone 4 sales!") == ["apple's", "iphone", "4", "sales"]


def test_detect_source():
    assert detect_source("Reuters - Oil prices rose") == "Reuters"
    assert detect_source("WASHINGTON (AP) -- The president said") == "AP"
    assert detect_source("AFP - Talks resumed") == "AFP"
    assert detect_source("A quiet day in the markets") == "Unattributed"


def test_pii_masked_symmetrically_and_idempotently():
    raw = "<b>Breaking:</b> Contact bob@news.org or +1 555-234-5678 at https://news.org/story"
    norm = normalize_text(raw)
    assert "bob@news.org" not in norm and "<EMAIL>" in norm and "<PHONE>" in norm and "<URL>" in norm
    assert "<b>" not in norm
    # Lũy đẳng: gọi clean_text trên văn bản đã che PII giữ nguyên token <email>, <phone>, <url>
    assert clean_text(norm) == clean_text(raw)
    assert "<email>" in clean_text(norm)
