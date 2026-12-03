# -*- coding: utf-8 -*-
import numpy as np
import pytest

from shot_metrics.agreement import bland_altman, icc_2_1


def test_bland_altman_identity_and_constant_offset():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert bland_altman(a, a) == dict(n=4, bias=0.0, sd=0.0, lower=0.0, upper=0.0)
    assert bland_altman(a, a + 1.0) == dict(n=4, bias=-1.0, sd=0.0, lower=-1.0, upper=-1.0)
    with pytest.raises(ValueError):
        bland_altman(a, a[:3])


def test_icc_penalises_offset_and_noise():
    rng = np.random.default_rng(1)
    a = rng.normal(50, 10, 40)
    assert icc_2_1(np.stack([a, a], axis=1)) == pytest.approx(1.0)
    assert icc_2_1(np.stack([a, a + 5.0], axis=1)) < 0.99          # 绝对一致：系统偏差要扣分
    clean = icc_2_1(np.stack([a, a + rng.normal(0, 1, 40)], axis=1))
    noisy = icc_2_1(np.stack([a, a + rng.normal(0, 5, 40)], axis=1))
    assert 0.9 < clean < 1.0
    assert noisy < clean
    assert np.isnan(icc_2_1(np.full((5, 2), 3.0)))                  # 完全无变异


def test_icc_matches_two_way_anova_decomposition():
    """独立裁判：statsmodels 双因素方差分析的均方代回 ICC(2,1) 公式，应与本实现一致。"""
    pytest.importorskip("statsmodels")
    pytest.importorskip("pandas")
    import pandas as pd
    import statsmodels.api as sm
    rng = np.random.default_rng(2)
    subjects = rng.normal(60, 8, (12, 1))                          # 个体间 SD 8
    M = subjects + rng.normal(0, 2, 3) + rng.normal(0, 1, (12, 3))  # + 测量者偏移 SD 2 + 残差 SD 1
    df = pd.DataFrame(M, columns=["r0", "r1", "r2"]).assign(subject=range(12))
    df = df.melt(id_vars="subject", var_name="rater", value_name="y")
    aov = sm.stats.anova_lm(sm.OLS.from_formula("y ~ C(subject) + C(rater)", df).fit(), typ=2)
    ms = aov["sum_sq"] / aov["df"]                                   # 本机版本的表里没有 mean_sq 列
    ms_r, ms_c, ms_e = (ms[s] for s in ("C(subject)", "C(rater)", "Residual"))
    n, k = M.shape
    expected = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
    assert icc_2_1(M) == pytest.approx(expected, rel=1e-9)
    assert 0.85 < icc_2_1(M) < 1.0
