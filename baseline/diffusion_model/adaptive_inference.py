#!/usr/bin/env python3
"""
Adaptive DD Inference for OTFS Conditional Diffusion Channel Estimation.

Implements DD-domain sparsity-aware adaptive tile-freezing during DDIM sampling.
Reference: Algorithm 1, "Adaptive-Inference Conditional Diffusion Model
for Efficient OTFS Channel Estimation" (v0.1).
"""

from __future__ import annotations

import torch
import numpy as np
import math
import time
from typing import Optional, Tuple, Dict, List

from model import OTFSDiffusionModel
from adaptive_config import AdaptiveInferenceConfig
from diffusers import DDIMScheduler


# ══════════════════════════════════════════════════════════════════
# Pure Functions: Tile Operations
# ══════════════════════════════════════════════════════════════════

def tile_mean(grid: torch.Tensor, tile_d: int, tile_l: int) -> torch.Tensor:
    """Average a [B, D, L] grid over DD tiles.

    Args:
        grid: [B, n_doppler, n_delay] real-valued grid
        tile_d: doppler bins per tile (must divide n_doppler)
        tile_l: delay bins per tile (must divide n_delay)

    Returns:
        tile_grid: [B, n_doppler//tile_d, n_delay//tile_l]
    """
    B, nD, nL = grid.shape
    assert nD % tile_d == 0
    assert nL % tile_l == 0
    reshaped = grid.reshape(B, nD // tile_d, tile_d, nL // tile_l, tile_l)
    return reshaped.mean(dim=(2, 4))


def expand_tile_mask(mask: torch.Tensor, tile_d: int, tile_l: int) -> torch.Tensor:
    """Broadcast tile-level mask to grid-level.

    Args:
        mask: [B, n_doppler//tile_d, n_delay//tile_l] bool or float
        tile_d, tile_l: tile dimensions

    Returns:
        grid_mask: [B, n_doppler, n_delay] — each tile value repeated
    """
    expanded = torch.repeat_interleave(mask, tile_d, dim=1)
    expanded = torch.repeat_interleave(expanded, tile_l, dim=2)
    return expanded


# ══════════════════════════════════════════════════════════════════
# Pure Functions: Score Computation
# ══════════════════════════════════════════════════════════════════

def compute_amplitude_score(
    H_complex: torch.Tensor, tile_d: int, tile_l: int
) -> torch.Tensor:
    """Compute per-tile amplitude score a_q(s) (Equation 7).

    Args:
        H_complex: channel estimate [B, n_rx, n_tx, n_dop, n_del] (complex)
        tile_d, tile_l: tile dimensions

    Returns:
        amp_score: [B, n_dop//tile_d, n_del//tile_l]
    """
    magnitude = torch.mean(torch.abs(H_complex), dim=(1, 2))
    return tile_mean(magnitude, tile_d, tile_l)


def compute_change_score(
    R_curr: torch.Tensor, R_prev: torch.Tensor, tile_d: int, tile_l: int
) -> torch.Tensor:
    """Compute per-tile residual-change score d_q(s) (Equation 8).

    Args:
        R_curr: current residual [B, n_rx, n_tx, n_dop, n_del] (complex)
        R_prev: previous residual, same shape (complex)
        tile_d, tile_l: tile dimensions

    Returns:
        chg_score: [B, n_dop//tile_d, n_del//tile_l]
    """
    diff = torch.mean(torch.abs(R_curr - R_prev), dim=(1, 2))
    return tile_mean(diff, tile_d, tile_l)


# ══════════════════════════════════════════════════════════════════
# Pure Functions: Adaptive Thresholds
# ══════════════════════════════════════════════════════════════════

def compute_adaptive_thresholds(
    noise_std: float,
    step_idx: int,
    tau_scale: float,
    total_steps: int,
    snr_aggr_min: float = 0.75,
    snr_aggr_max: float = 1.35,
    step_aggr_base: float = 0.70,
    step_aggr_slope: float = 0.18,
    change_thresh_base: float = 0.10,
) -> Tuple[float, float]:
    """Compute SNR- and step-adaptive thresholds (Equations 11-12).

    Args:
        noise_std: LS noise std (physical domain)
        step_idx: current DDIM step (0-based)
        tau_scale: the ONE free hyperparameter
        total_steps: total DDIM steps S

    Returns:
        (tau_amp, tau_chg): amplitude and change thresholds
    """
    snr_aggr = 1.0 / max(noise_std, 1e-6)
    snr_aggr = float(np.clip(snr_aggr, snr_aggr_min, snr_aggr_max))

    step_aggr = step_aggr_base + step_aggr_slope * step_idx

    tau_amp = tau_scale * noise_std * snr_aggr * step_aggr
    tau_chg = change_thresh_base * noise_std * (1.0 + 0.20 * step_idx)

    return tau_amp, tau_chg


# ══════════════════════════════════════════════════════════════════
# Pure Functions: Mask Construction & Update
# ══════════════════════════════════════════════════════════════════

def build_active_mask(
    amplitude_score: torch.Tensor,
    change_score: Optional[torch.Tensor],
    tau_amp: float,
    tau_chg: float,
) -> torch.Tensor:
    """Build active-tile mask (Equation 10).

    A tile is FROZEN only when BOTH amplitude < tau_amp AND change < tau_chg.

    Args:
        amplitude_score: a_q(s) [B, n_tiles_d, n_tiles_l]
        change_score: d_q(s) or None (amplitude-only ablation)
        tau_amp: amplitude threshold
        tau_chg: change threshold

    Returns:
        active_mask: bool [B, n_tiles_d, n_tiles_l], True=active
    """
    active = amplitude_score >= tau_amp
    if change_score is not None:
        active = active | (change_score >= tau_chg)
    return active


def apply_masked_update(
    proposal: torch.Tensor,
    current: torch.Tensor,
    active_grid: torch.Tensor,
) -> torch.Tensor:
    """Masked residual update (Equation 16).

    Args:
        proposal: R̃^(s+1) from DDIM step
        current: R^(s) before step
        active_grid: bool mask broadcastable to proposal shape

    Returns:
        R^(s+1) = active⊙proposal + (1-active)⊙current
    """
    return torch.where(active_grid, proposal, current)


# ══════════════════════════════════════════════════════════════════
# OTFSAdaptiveChannelEstimator
# ══════════════════════════════════════════════════════════════════

class OTFSAdaptiveChannelEstimator:
    """Adaptive DD inference wrapper around a trained OTFS diffusion UNet.

    The trained checkpoint is NEVER modified — this is a pure inference-time
    wrapper that adds DD-domain tile-freezing during DDIM sampling.
    Full-grid UNet forward + output masking (Algorithm 1 in the paper).
    Real latency reduction requires tile-wise sparse forward (v0.2).
    """

    def __init__(self, configs: Dict, model_path: str,
                 adaptive_cfg: Optional[AdaptiveInferenceConfig] = None):
        cfg_inf = configs['inference']
        cfg_model = configs['model']
        cfg_otfs = configs['otfs']
        cfg_diff = configs['diffusion']
        cfg_train = configs['training']

        self.cfg = cfg_inf
        self.model_cfg = cfg_model
        self.otfs_cfg = cfg_otfs
        self.diff_cfg = cfg_diff
        self.train_cfg = cfg_train
        self.adaptive_cfg = adaptive_cfg or configs.get(
            'adaptive', AdaptiveInferenceConfig())

        # Device
        if cfg_train.device == 'cuda' and torch.cuda.is_available():
            torch.cuda.set_device(cfg_train.gpu_id)
            self.device = torch.device(f'cuda:{cfg_train.gpu_id}')
        else:
            self.device = torch.device('cpu')
        print(f"[Adaptive] Device: {self.device}")

        # Load UNet checkpoint
        print(f"[Adaptive] Loading: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)

        model_config = checkpoint.get('model_config', {})
        use_complex = model_config.get('use_complex_unet', True)
        use_cond = model_config.get('use_conditioning', True)
        diff_config = checkpoint.get('diffusion_config', {})
        pred_type = diff_config.get(
            'prediction_type', cfg_diff.prediction_type)

        self.model = OTFSDiffusionModel(
            in_channels=cfg_model.in_channels,
            model_channels=cfg_model.model_channels,
            channel_mult=cfg_model.channel_mult,
            num_res_blocks=cfg_model.num_res_blocks,
            attention_resolutions=cfg_model.attention_resolutions,
            dropout=0.0,
            time_embed_dim=cfg_model.time_embed_dim,
            num_classes=cfg_model.num_classes,
            use_class_condition=cfg_model.use_class_condition,
            use_explicit_snr=cfg_model.use_explicit_snr,
            use_sinusoidal_snr_embed=cfg_model.use_sinusoidal_snr_embed,
            use_complex_unet=use_complex,
            use_conditioning=use_cond,
        ).to(self.device)

        # Handle torch.compile() prefix
        state_dict = checkpoint['model_state_dict']
        new_sd = {}
        for k, v in state_dict.items():
            new_sd[k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k] = v
        self.model.load_state_dict(new_sd)
        self.model.eval()

        # Normalization stats
        self.residual_mean = checkpoint.get('residual_mean', 0.0)
        self.residual_std = checkpoint.get('residual_std', 1.0)

        # DDIM Scheduler
        self.scheduler = DDIMScheduler(
            num_train_timesteps=cfg_diff.num_train_timesteps,
            beta_start=cfg_diff.beta_start,
            beta_end=cfg_diff.beta_end,
            beta_schedule=cfg_diff.beta_schedule,
            prediction_type=pred_type,
            clip_sample=False,
        )

        print(f"[Adaptive] tau={self.adaptive_cfg.tau_scale:.2f}, "
              f"warmup={self.adaptive_cfg.warmup_steps}, "
              f"tile={self.adaptive_cfg.tile_doppler}×"
              f"{self.adaptive_cfg.tile_delay}")

    # ── Conversions ──

    def _complex_to_real_imag(self, H_c: torch.Tensor) -> torch.Tensor:
        return torch.cat([H_c.real.float(), H_c.imag.float()], dim=1)

    def _real_imag_to_complex(self, H_ri: torch.Tensor) -> torch.Tensor:
        n_rx = H_ri.shape[1] // 2
        return torch.complex(H_ri[:, :n_rx, :, :, :],
                             H_ri[:, n_rx:, :, :, :])

    # ═══════════════════════════════════════════════════
    # Main Entry Point
    # ═══════════════════════════════════════════════════

    def estimate(
        self,
        Y: Optional[torch.Tensor] = None,
        X_pilot: Optional[torch.Tensor] = None,
        speed_kmh: Optional[float] = None,
        snr_db: float = 10.0,
        H_ls_precomputed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """Run adaptive DD inference (Algorithm 1).

        Args:
            Y: received DD signal (unused if H_ls_precomputed given)
            X_pilot: pilot symbols (unused if H_ls_precomputed given)
            speed_kmh: UE speed for UNet conditioning
            snr_db: SNR in dB
            H_ls_precomputed: [B, n_rx, n_tx, n_dop, n_del] complex LS estimate

        Returns:
            H_est: [B, n_rx, n_tx, n_dop, n_del] complex
            info: dict with active_ratio, active_history, last_active_tile_mask, per_frame_ms
        """
        self.model.eval()
        acfg = self.adaptive_cfg

        with torch.no_grad():
            # 1. Scheduler setup
            self.scheduler.set_timesteps(self.cfg.num_inference_steps)

            # 2. Physical noise std (σ for LS at this SNR)
            noise_std = float(math.sqrt(1.0 / (10.0 ** (snr_db / 10.0))))

            # 3. LS initialization
            if H_ls_precomputed is not None:
                H_ls_complex = H_ls_precomputed
            else:
                raise ValueError("H_ls_precomputed required; Y/X_pilot path not yet implemented")

            H_ls_complex = torch.clamp(H_ls_complex.real, -100, 100) + \
                           1j * torch.clamp(H_ls_complex.imag, -100, 100)

            # 4. Convert to real-imag for UNet
            H_ls = self._complex_to_real_imag(H_ls_complex)

            # 5. Initialize residuals
            residual_t = torch.randn_like(H_ls)
            residual_prev = residual_t.clone()

            B = H_ls.shape[0]
            n_dop = self.otfs_cfg.n_doppler   # 64
            n_del = self.otfs_cfg.n_delay      # 128
            n_td = n_dop // acfg.tile_doppler   # 16
            n_tl = n_del // acfg.tile_delay     # 32

            active_history: List[float] = []
            last_active_tile_mask = None
            start_time = time.perf_counter()

            # ══════════════════════════════════════════════
            # DDIM Sampling Loop with Adaptive Tile Freezing
            # ══════════════════════════════════════════════
            for step_idx, t in enumerate(self.scheduler.timesteps):
                t_tensor = torch.full((B,), t, device=self.device, dtype=torch.long)

                # 6a. Full-grid UNet forward
                model_input = H_ls / self.residual_std + residual_t
                batch_size = model_input.shape[0]
                spd = torch.full((batch_size,), speed_kmh or 10.0,
                                 device=self.device, dtype=torch.float32)
                sdb = torch.full((batch_size,), snr_db,
                                 device=self.device, dtype=torch.float32)
                model_output = self.model(
                    model_input, t_tensor, speed_kmh=spd, snr_db=sdb)

                # 6b. DDIM step → candidate residual
                residual_candidate = self.scheduler.step(
                    model_output, t, residual_t).prev_sample
                residual_candidate = torch.clamp(residual_candidate, -100, 100)

                # 7. Adaptive mask decision
                is_warmup = step_idx < acfg.warmup_steps
                is_refresh = (acfg.force_refresh_every > 0 and
                              step_idx % acfg.force_refresh_every == 0)

                if is_warmup or is_refresh:
                    active_tile = torch.ones(
                        B, n_td, n_tl, dtype=torch.bool, device=self.device)
                else:
                    # Denormalize to complex domain for score computation
                    residual_curr_denorm = residual_t * self.residual_std + self.residual_mean
                    residual_prev_denorm = residual_prev * self.residual_std + self.residual_mean

                    R_curr_c = self._real_imag_to_complex(
                        residual_curr_denorm.reshape(
                            B, 2 * self.otfs_cfg.n_rx,
                            self.otfs_cfg.n_tx, n_dop, n_del))
                    R_prev_c = self._real_imag_to_complex(
                        residual_prev_denorm.reshape(
                            B, 2 * self.otfs_cfg.n_rx,
                            self.otfs_cfg.n_tx, n_dop, n_del))

                    # Current channel estimate
                    H_curr = H_ls_complex + R_curr_c

                    # Scores
                    amp_score = compute_amplitude_score(
                        H_curr, acfg.tile_doppler, acfg.tile_delay)
                    chg_score = None
                    if acfg.use_change_score:
                        chg_score = compute_change_score(
                            R_curr_c, R_prev_c,
                            acfg.tile_doppler, acfg.tile_delay)

                    # Thresholds
                    tau_amp, tau_chg = compute_adaptive_thresholds(
                        noise_std=noise_std, step_idx=step_idx,
                        tau_scale=acfg.tau_scale,
                        total_steps=self.cfg.num_inference_steps,
                        snr_aggr_min=acfg.snr_aggr_min,
                        snr_aggr_max=acfg.snr_aggr_max,
                        step_aggr_base=acfg.step_aggr_base,
                        step_aggr_slope=acfg.step_aggr_slope,
                        change_thresh_base=acfg.change_thresh_base)

                    # Active mask
                    active_tile = build_active_mask(
                        amp_score, chg_score, tau_amp, tau_chg)

                # 8. Expand mask to grid + antenna dimensions
                active_grid = expand_tile_mask(
                    active_tile.float(), acfg.tile_doppler, acfg.tile_delay)
                active_bc = active_grid.unsqueeze(1).unsqueeze(2).expand(
                    B, 2 * self.otfs_cfg.n_rx, self.otfs_cfg.n_tx, n_dop, n_del)

                # 9. Masked update
                residual_t = apply_masked_update(
                    residual_candidate, residual_t, active_bc)

                # 10. Bookkeeping
                residual_prev = residual_t.clone()
                active_history.append(float(active_grid.float().mean().item()))
                last_active_tile_mask = active_tile.detach().cpu()

            # ══════════════════════════════════════════════
            # Post-processing
            # ══════════════════════════════════════════════
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0 / max(B, 1)

            residual_final = residual_t * self.residual_std + self.residual_mean
            residual_final = torch.clamp(residual_final, -100, 100)

            H_est = torch.clamp(H_ls + residual_final, -100, 100)
            H_est_c = self._real_imag_to_complex(H_est)

            info = {
                'active_ratio': float(np.mean(active_history)),
                'active_history': active_history,
                'last_active_tile_mask': last_active_tile_mask,
                'per_frame_ms': elapsed_ms,
                'H_ls_complex': H_ls_complex.cpu(),
            }
            return H_est_c, info
