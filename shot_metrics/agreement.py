# -*- coding: utf-8 -*-
"""一致性与信度统计（指标验收的尺子）。

- bland_altman：偏差 + 95% 一致限（Bland & Altman 1986, Lancet, doi:10.1016/S0140-6736(86)90837-8）。
  报告"新测法 vs 金标准"时必须给出一致限，不能只给相关系数。
- icc_2_1：双向随机、绝对一致、单测量 ICC(2,1)（Koo & Li 2016, J Chiropr Med, doi:10.1016/j.jcm.2016.02.012）。
"""
import numpy as np


def bland_altman(a, b):
    """逐样本配对差值 d = a − b 的 bias / SD / 95% 一致限（bias ± 1.96·SD）。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("需要两个等长一维序列（n ≥ 2）")
    d = a - b
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return dict(n=len(d), bias=bias, sd=sd, lower=bias - 1.96 * sd, upper=bias + 1.96 * sd)


def icc_2_1(ratings):
    """ratings: (n 受试者, k ≥ 2 次测量)。返回 ICC(2,1)；完全无变异时返回 NaN。"""
    M = np.asarray(ratings, float)
    n, k = M.shape
    if n < 2 or k < 2:
        raise ValueError("至少 2 个受试者 × 2 次测量")
    grand = M.mean()
    ms_r = k * np.sum((M.mean(axis=1) - grand) ** 2) / (n - 1)
    ms_c = n * np.sum((M.mean(axis=0) - grand) ** 2) / (k - 1)
    sst = np.sum((M - grand) ** 2)
    ms_e = (sst - ms_r * (n - 1) - ms_c * (k - 1)) / ((n - 1) * (k - 1))
    if ms_e < 0:
        ms_e = 0.0 if ms_e > -1e-9 * max(sst, 1.0) else ms_e   # 只容忍浮点误差级别的负值
    if ms_e < 0:
        raise ValueError("残差均方为负（%.3g），输入不是平衡设计？" % ms_e)
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / denom) if denom > 0 else float("nan")
