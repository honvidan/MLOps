"""Unit test: phát hiện ngoài miền."""
import numpy as np

from docclass.ood import OODDetector, choose_threshold, in_domain_score, load_ood_samples, oov_ratio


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
