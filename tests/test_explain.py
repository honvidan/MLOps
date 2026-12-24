"""Unit test: LIME tự cài đặt, giải thích tuyến tính và HTML tô màu."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from docclass.explain import TextExplainer, highlight_html, lime_explain, linear_explain
from docclass.models import build_vectorizer

X = ["goal match team win", "team goal striker", "stocks market oil", "market shares profit"] * 5
Y = ["Sports", "Sports", "Business", "Business"] * 5


def _model():
    return Pipeline([("tfidf", build_vectorizer(min_df=1)), ("clf", LogisticRegression(C=10))]).fit(X, Y)


def test_lime_finds_decisive_word():
    m = _model()
    idx = list(m.classes_).index("Sports")
    w = lime_explain(m.predict_proba, "the team scored a goal near the market", idx, num_samples=300)
    assert w["goal"] > 0 and w["team"] > 0
    assert w["market"] < 0


def test_linear_explain_matches_sign():
    m = _model()
    idx = list(m.classes_).index("Business")
    w = linear_explain(m, "oil stocks and a goal", idx)
    assert w["oil"] > 0 and w["goal"] < 0


def test_explainer_output_and_methods():
    m = _model()
    ex = TextExplainer(m, m.classes_)
    out = ex.explain("team goal", method="auto", top_k=2)
    assert out["method"] == "linear" and out["label"] == "Sports" and len(out["top_words"]) == 2
    out = ex.explain("team goal", method="lime", label="Business", num_samples=100)
    assert out["method"] == "lime" and out["label"] == "Business"


def test_highlight_html_escapes():
    h = highlight_html("<script>goal</script> & team", {"goal": 1.0, "team": -0.5})
    assert "<script>" not in h and "&lt;script&gt;" in h
    assert "rgba(34,139,34" in h and "rgba(220,20,60" in h
    assert "<mark" in highlight_html("Café", {"cafe": 1.0})  # TF-IDF bỏ dấu, văn bản gốc thì không


def test_lime_empty_text():
    assert lime_explain(lambda t: [[1.0]] * len(t), "!!!", 0) == {}
