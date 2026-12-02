import numpy as np
import pytest

import chartaudit as ca


@pytest.fixture
def quartet():
    return ca.load_anscombe()


def test_quartet_has_identical_summaries(quartet):
    rs = [ca.check_data(x, y).metrics for x, y in quartet.values()]
    for key, tol in [("mean_x", 1e-9), ("mean_y", 0.01), ("pearson_r", 0.003), ("slope", 0.01)]:
        values = [m[key] for m in rs]
        assert max(values) - min(values) <= tol, key


def test_dataset_I_is_clean(quartet):
    assert ca.check_data(*quartet["I"]).warnings == []


def test_dataset_II_is_curved(quartet):
    r = ca.check_data(*quartet["II"])
    assert r.has_issue("nonlinear")
    assert r.metrics["r2_quadratic"] > 0.99


def test_dataset_III_has_influential_outlier(quartet):
    r = ca.check_data(*quartet["III"])
    assert r.has_issue("influential_outlier")
    assert "12.74" in r.warnings[0].message


def test_dataset_IV_is_one_point(quartet):
    r = ca.check_data(*quartet["IV"])
    assert r.has_issue("high_leverage")
    assert "x=19" in str(r)


@pytest.mark.parametrize("seed", range(50))
def test_no_false_alarms_on_clean_linear_data(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=80)
    y = 0.6 * x + rng.normal(size=80)
    assert ca.check_data(x, y).warnings == []


def test_missing_and_small_inputs():
    r = ca.check_data([1, 2, np.nan, 4, 5, 6], [2, 4, 6, np.nan, 10, 12])
    assert r.has_issue("missing_values") and r.metrics["n"] == 4
    assert ca.check_data([1, 2], [3, 4]).has_issue("too_few_points")
    assert ca.check_data([1, 1, 1, 1], [1, 2, 3, 4]).has_issue("constant_x")
    with pytest.raises(ValueError):
        ca.check_data([1, 2, 3], [1, 2])


def test_spearman_handles_ties():
    from chartaudit._data import _ranks

    assert list(_ranks(np.array([10, 20, 20, 30]))) == [0, 1.5, 1.5, 3]


def test_loo_pearson_matches_brute_force():
    from chartaudit._data import _loo_pearson, _pearson

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=15), rng.normal(size=15)
    brute = [_pearson(np.delete(x, i), np.delete(y, i)) for i in range(15)]
    assert np.allclose(_loo_pearson(x, y), brute)


def test_report_output(quartet):
    r = ca.check_data(*quartet["II"], label="II")
    assert "DataReport  II" in str(r)
    assert "<table>" in r._repr_html_()
    d = r.to_dict()
    assert d["ok"] and d["issues"][0]["code"] == "nonlinear"
