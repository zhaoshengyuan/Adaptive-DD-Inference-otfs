#!/usr/bin/env python3
"""Tests for baseline channel estimation models."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'baseline', 'baselines'))


def test_raviteja_zeroes_noise_only_bins():
    """高 SNR 下纯噪声 bin 应被置零"""
    from baseline_models import Raviteja2019Estimator
    import torch
    import numpy as np

    est = Raviteja2019Estimator()
    H_ls = torch.zeros(1, 2, 2, 4, 4, dtype=torch.cfloat)
    H_ls[0, 0, 0, 1, 1] = 5.0  # 一个强路径
    # SNR=20dB → noise_std≈0.1
    H_est = est.estimate(H_ls, snr_db=20.0)
    # 噪声 bin 应被置零
    assert H_est[0, 0, 0, 0, 0].abs().item() == 0.0
    # 强路径 bin 应保留
    assert H_est[0, 0, 0, 1, 1].abs().item() > 0.0


def test_raviteja_preserves_strong_paths():
    """强路径即使在低 SNR 也应保留"""
    from baseline_models import Raviteja2019Estimator
    import torch

    est = Raviteja2019Estimator()
    H_ls = torch.zeros(1, 1, 1, 8, 16, dtype=torch.cfloat)
    H_ls[0, 0, 0, 2, 3] = 3.0 + 0j
    # SNR=0dB → noise_std=1.0, threshold=3.0 → 信号刚好高于阈值
    H_est = est.estimate(H_ls, snr_db=0.0)
    assert H_est[0, 0, 0, 2, 3].abs().item() > 0.1


def test_raviteja_output_shape():
    """输出形状应与输入一致"""
    from baseline_models import Raviteja2019Estimator
    import torch

    est = Raviteja2019Estimator()
    H_ls = torch.randn(3, 4, 4, 64, 128, dtype=torch.cfloat)
    H_est = est.estimate(H_ls, snr_db=10.0)
    assert H_est.shape == H_ls.shape
