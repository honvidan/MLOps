"""Unit test: phát hiện ngoài miền."""
import numpy as np

from docclass.ood import (
    MahalanobisScorer,
    OODDetector,
    choose_threshold,
    in_domain_score,
    load_ood_samples,
    oov_ratio,
)


def test_choose_threshold_keeps_coverage():
    conf = np.linspace(0.3, 1.0, 1000)
    thr = choose_threshold(conf, coverage=0.9)
    assert abs((conf >= thr).mean() - 0.9) < 0.01


def test_detector_reasons():
    det = OODDetector(threshold=0.6, max_oov_ratio=0.5, vocabulary={"oil", "price", "team"})
    proba = np.array([[0.9, 0.1], [0.55, 0.45], [0.9, 0.1], [0.9, 0.1]])
    res = det.decide(["oil price", "oil team", "zzz qqq", "  "], proba)
    assert res[0][:2] == (False, None)
    assert res[1][:2] == (True, "low_confidence")
    assert res[2][:2] == (True, "high_oov_ratio")
    assert res[3][:2] == (True, "empty_text")


def test_oov_ratio():
    r = oov_ratio(["oil price xyz", ""], {"oil", "price"})
    np.testing.assert_allclose(r, [1 / 3, 1.0])
    assert oov_ratio(["anything"], None).tolist() == [0.0]


def test_ood_samples_loaded():
    s = load_ood_samples()
    assert len(s) >= 50 and not any(x.startswith("#") for x in s)


def test_in_domain_score_penalizes_oov_and_empty():
    proba = np.array([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1]])
    scores = in_domain_score(["oil price", "zzz qqq rrr", " "], proba, vocabulary={"oil", "price"}, max_oov_ratio=0.5)
    assert scores[0] == 0.9
    assert scores[1] == 0.0
    assert scores[2] == 0.0


def _clusters(rng, n=400, dim=8):
    centers = np.eye(4, dim) * 10
    y = rng.integers(0, 4, n)
    return centers[y] + rng.normal(size=(n, dim)), np.array(["World", "Sports", "Business", "Sci/Tech"])[y]


def test_mahalanobis_keeps_coverage_and_flags_far_vectors(tmp_path):
    rng = np.random.default_rng(0)
    x, y = _clusters(rng)
    val, _ = _clusters(rng, 1000)
    scorer = MahalanobisScorer.fit(x, y, val, coverage=0.95)
    s_val = scorer.score(val)
    assert abs((s_val >= 0.5).mean() - 0.95) < 0.01          # thang điểm đặt để ngưỡng luôn quanh 0,5
    assert abs(choose_threshold(s_val, 0.95) - 0.5) < 0.01
    assert (scorer.score(rng.normal(size=(50, 8)) - 10) < 0.5).all()

    scorer.save(tmp_path / "s.npz")
    np.testing.assert_allclose(MahalanobisScorer.load(tmp_path / "s.npz").score(val), s_val)


def test_decide_uses_separate_score_over_confidence():
    det = OODDetector(threshold=0.5)
    proba = np.array([[0.99, 0.01], [0.55, 0.45]])
    res = det.decide(["xin chao cac ban", "oil price rises"], proba, np.array([0.1, 0.9]))
    assert res[0][:2] == (True, "far_from_topics")            # model rất tự tin nhưng bài ở xa mọi chủ đề
    assert res[1][:2] == (False, None)


class _ConfidentModel:
    """Giống Transformer: không có vectorizer nên không có từ điển riêng, và rất tự tin với mọi đầu vào."""
    classes_ = np.array(["Business", "Sci/Tech"])

    def predict_proba(self, texts):
        return np.tile([0.01, 0.99], (len(texts), 1))


def test_model_without_vocabulary_still_rejects_gibberish():
    from docclass.predictor import Predictor
    pred = Predictor(_ConfidentModel(), {"ood_threshold": 0.5})
    gibberish, news, rare_name = pred.predict([
        "asdkj qwpeoi zmxncb vbnmlk poiuyt",
        "Oil prices rose to a record high on Tuesday",
        "Zxqwv shares rose after the company reported record sales"])  # một tên lạ không đủ để bị loại
    assert (gibberish["label"], gibberish["ood_reason"]) == ("unknown", "high_oov_ratio")
    assert news["label"] == rare_name["label"] == "Sci/Tech"
    assert news["oov_ratio"] == 0.0 < rare_name["oov_ratio"]
