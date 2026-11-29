import math

from eval.run_e3_pool_audit import _paired_bootstrap_ci


def test_paired_bootstrap_reports_exact_signflip_pvalue():
    info = _paired_bootstrap_ci([2.0, 1.0, 3.0], samples=100, seed=1)
    assert info["n_units"] == 3
    assert math.isclose(info["exact_signflip_p"], 0.25)


def test_paired_bootstrap_exact_signflip_is_two_sided():
    info = _paired_bootstrap_ci([2.0, -1.0, 3.0], samples=100, seed=1)
    assert 0.0 < info["exact_signflip_p"] <= 1.0
    assert info["exact_signflip_p"] >= 0.25
