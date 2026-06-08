#!/usr/bin/env python3
"""Unit tests for adaptive inference. RED phase — all tests should fail."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'baseline', 'diffusion_model'))


class TestAdaptiveConfig:
    def test_config_defaults(self):
        from adaptive_config import AdaptiveInferenceConfig
        cfg = AdaptiveInferenceConfig()
        assert cfg.tile_doppler == 4
        assert cfg.tau_scale == 0.24
        assert cfg.warmup_steps == 2
        assert cfg.use_change_score is True
        assert len(cfg.tau_sweep_values) == 7

    def test_config_override(self):
        from adaptive_config import AdaptiveInferenceConfig
        cfg = AdaptiveInferenceConfig(tau_scale=0.30, force_refresh_every=3)
        assert cfg.tau_scale == 0.30
        assert cfg.force_refresh_every == 3


class TestTileMean:
    def test_basic_2x2_tiles(self):
        from adaptive_inference import tile_mean
        import torch
        grid = torch.tensor([
            [1., 1., 2., 2.],
            [1., 1., 2., 2.],
            [3., 3., 4., 4.],
            [3., 3., 4., 4.],
        ]).unsqueeze(0)  # [1, 4, 4]
        result = tile_mean(grid, tile_d=2, tile_l=2)
        expected = torch.tensor([[
            [1., 2.],
            [3., 4.],
        ]])
        assert torch.allclose(result, expected), f"{result} vs {expected}"

    def test_shape_contract(self):
        from adaptive_inference import tile_mean
        import torch
        B, D, L = 2, 64, 128
        grid = torch.randn(B, D, L)
        result = tile_mean(grid, tile_d=4, tile_l=4)
        assert result.shape == (B, 16, 32)


class TestExpandTileMask:
    def test_roundtrip(self):
        from adaptive_inference import tile_mean, expand_tile_mask
        import torch
        B, nTd, nTl = 2, 16, 32
        tD, tL = 4, 4
        mask_tile = torch.rand(B, nTd, nTl) > 0.5
        expanded = expand_tile_mask(mask_tile, tD, tL)
        assert expanded.shape == (B, nTd * tD, nTl * tL)
        recovered = tile_mean(expanded.float(), tD, tL)
        assert torch.allclose(recovered, mask_tile.float())

    def test_single_tile_active(self):
        from adaptive_inference import expand_tile_mask
        import torch
        mask = torch.tensor([[
            [1., 0.],
            [0., 0.],
        ]])
        expanded = expand_tile_mask(mask, 2, 3)
        assert expanded[0, 0:2, 0:3].sum() == 6.0
        assert expanded[0, 2:4, 0:3].sum() == 0.0


class TestScoreComputation:
    def test_amplitude_score_basic(self):
        from adaptive_inference import compute_amplitude_score
        import torch
        H = torch.ones(1, 2, 1, 4, 8, dtype=torch.cfloat)
        H[0, 0, 0, 0:2, 0:4] = 10.0
        score = compute_amplitude_score(H, tile_d=2, tile_l=4)
        assert score.shape == (1, 2, 2)
        assert score[0, 0, 0] > score[0, 1, 1]

    def test_change_score_basic(self):
        from adaptive_inference import compute_change_score
        import torch
        R_c = torch.ones(1, 2, 1, 4, 4, dtype=torch.cfloat)
        R_p = torch.zeros(1, 2, 1, 4, 4, dtype=torch.cfloat)
        R_c[0, :, :, 0:2, 0:2] = 3.0
        score = compute_change_score(R_c, R_p, tile_d=2, tile_l=2)
        assert score.shape == (1, 2, 2)
        assert score[0, 0, 0] > score[0, 1, 1]


class TestThresholds:
    def test_increase_with_step(self):
        from adaptive_inference import compute_adaptive_thresholds
        t1, c1 = compute_adaptive_thresholds(0.3, 2, 0.24, 5)
        t2, c2 = compute_adaptive_thresholds(0.3, 4, 0.24, 5)
        assert t2 > t1
        assert c2 > c1

    def test_threshold_scales_with_noise(self):
        """τ_amp ∝ noise_std. Low SNR → higher absolute threshold
        because the noise floor is higher. But the RELATIVE threshold
        (τ_amp / noise_std) is ~constant, so empty tiles with
        a_q ≈ 0.8·noise_std can be frozen when τ_scale·snr_aggr·step_aggr > 0.8."""
        from adaptive_inference import compute_adaptive_thresholds
        t_low, _ = compute_adaptive_thresholds(0.5, 3, 0.24, 5)
        t_high, _ = compute_adaptive_thresholds(0.1, 3, 0.24, 5)
        # Absolute threshold proportional to noise_std
        assert t_low > t_high  # 0.5 > 0.1 → higher noise → higher threshold
        # But normalized by noise, they're similar
        ratio_low = t_low / 0.5
        ratio_high = t_high / 0.1
        assert abs(ratio_low - ratio_high) < 0.01


class TestMask:
    def test_both_scores(self):
        from adaptive_inference import build_active_mask
        import torch
        amp = torch.tensor([[[0.05, 0.30]]])
        chg = torch.tensor([[[0.01, 0.02]]])
        mask = build_active_mask(amp, chg, tau_amp=0.10, tau_chg=0.05)
        assert mask[0, 0, 0].item() == 0  # frozen
        assert mask[0, 0, 1].item() == 1  # active

    def test_high_change_keeps_active(self):
        from adaptive_inference import build_active_mask
        import torch
        amp = torch.tensor([[[0.01]]])
        chg = torch.tensor([[[0.50]]])
        mask = build_active_mask(amp, chg, tau_amp=0.10, tau_chg=0.05)
        assert mask.item() == 1

    def test_amplitude_only(self):
        from adaptive_inference import build_active_mask
        import torch
        amp = torch.tensor([[[0.01, 0.30]]])
        mask = build_active_mask(amp, None, tau_amp=0.10, tau_chg=0.05)
        assert mask[0, 0, 0].item() == 0
        assert mask[0, 0, 1].item() == 1

    def test_masked_update(self):
        from adaptive_inference import apply_masked_update
        import torch
        prop = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 2, 2)
        curr = torch.tensor([0.1, 0.2, 0.3, 0.4]).reshape(1, 2, 2)
        active = torch.tensor([[True, False], [False, True]]).unsqueeze(0)
        result = apply_masked_update(prop, curr, active)
        assert result[0, 0, 0] == 1.0
        assert result[0, 0, 1] == 0.2
        assert result[0, 1, 0] == 0.3
        assert result[0, 1, 1] == 4.0
