#!/usr/bin/env python3
"""
Full evaluation harness for Adaptive DD Inference — ICASSP experiment matrix.

Runs: E0 (baseline NMSE), E1 (tau sweep), E2 (SNR-adaptive validation),
E4 (ablation), collects skip masks for E3 heatmaps.

Usage:
    python evaluate_adaptive.py --checkpoint ../data/models/best_model.pth \\
        --data_dir ../data/multiclass --test_split test_seen --num_samples 200
"""

import os
import json
import argparse
import math
import numpy as np
import torch
from tqdm import tqdm
from typing import Dict, List, Optional

from config import get_configs
from adaptive_config import AdaptiveInferenceConfig
from adaptive_inference import OTFSAdaptiveChannelEstimator


def compute_nmse_db(H_est: torch.Tensor, H_true: torch.Tensor) -> float:
    """NMSE in dB."""
    num = torch.sum(torch.abs(H_est - H_true) ** 2, dim=(1, 2, 3, 4))
    den = torch.sum(torch.abs(H_true) ** 2, dim=(1, 2, 3, 4)) + 1e-12
    return float((10.0 * torch.log10(torch.mean(num / den) + 1e-12)).item())


def run_fixed_baseline(estimator, H_ls, speed_kmh, snr_db, num_steps=5):
    """Run fixed N-step DDIM (no adaptive masking)."""
    saved_warmup = estimator.adaptive_cfg.warmup_steps
    saved_steps = estimator.cfg.num_inference_steps
    estimator.adaptive_cfg.warmup_steps = num_steps + 1
    estimator.cfg.num_inference_steps = num_steps
    H_est, info = estimator.estimate(
        speed_kmh=speed_kmh, snr_db=snr_db, H_ls_precomputed=H_ls)
    estimator.adaptive_cfg.warmup_steps = saved_warmup
    estimator.cfg.num_inference_steps = saved_steps
    return H_est, info


def run_tau_sweep(estimator, H_ls, H_true, speed_kmh, snr_db,
                  tau_values, fixed_nmse):
    """Sweep tau values, return list of result dicts."""
    results = []
    saved_tau = estimator.adaptive_cfg.tau_scale
    for tau in tau_values:
        estimator.adaptive_cfg.tau_scale = tau
        H_est, info = estimator.estimate(
            speed_kmh=speed_kmh, snr_db=snr_db, H_ls_precomputed=H_ls)
        nmse = compute_nmse_db(H_est, H_true)
        results.append({
            'tau': tau, 'nmse_db': nmse,
            'loss_vs_fixed_db': nmse - fixed_nmse,
            'active_ratio': info['active_ratio'],
            'inactive_ratio': 1.0 - info['active_ratio'],
        })
    estimator.adaptive_cfg.tau_scale = saved_tau
    return results


def run_ablation(estimator, H_ls, H_true, speed_kmh, snr_db,
                 fixed_nmse, selected_tau):
    """Run ablation variants."""
    configs = [
        ('Ours (full)', True, 0),
        ('Forced refresh K=3', True, 3),
        ('No change score', False, 0),
        ('Amplitude only + refresh', False, 3),
    ]
    results = []
    saved_change = estimator.adaptive_cfg.use_change_score
    saved_refresh = estimator.adaptive_cfg.force_refresh_every
    saved_tau = estimator.adaptive_cfg.tau_scale
    estimator.adaptive_cfg.tau_scale = selected_tau

    for name, use_chg, refresh_k in configs:
        estimator.adaptive_cfg.use_change_score = use_chg
        estimator.adaptive_cfg.force_refresh_every = refresh_k
        H_est, info = estimator.estimate(
            speed_kmh=speed_kmh, snr_db=snr_db, H_ls_precomputed=H_ls)
        nmse = compute_nmse_db(H_est, H_true)
        results.append({
            'variant': name, 'nmse_db': nmse,
            'loss_vs_fixed_db': nmse - fixed_nmse,
            'active_ratio': info['active_ratio'],
            'inactive_ratio': 1.0 - info['active_ratio'],
        })

    estimator.adaptive_cfg.use_change_score = saved_change
    estimator.adaptive_cfg.force_refresh_every = saved_refresh
    estimator.adaptive_cfg.tau_scale = saved_tau
    return results


def select_pareto_tau(sweep_results, target_loss_db=0.30):
    """Choose tau: maximize inactive ratio under NMSE loss <= target."""
    feasible = [r for r in sweep_results if r['loss_vs_fixed_db'] <= target_loss_db]
    if feasible:
        return max(feasible, key=lambda r: r['inactive_ratio'])['tau']
    return min(sweep_results, key=lambda r: r['loss_vs_fixed_db'])['tau']


def main():
    parser = argparse.ArgumentParser(description='Adaptive DD Inference Evaluation')
    parser.add_argument('--checkpoint', type=str,
                        default='../data/models/best_model.pth')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass')
    parser.add_argument('--test_split', type=str, default='test_seen')
    parser.add_argument('--num_samples', type=int, default=200)
    parser.add_argument('--output_dir', type=str,
                        default='../data/results_adaptive')
    parser.add_argument('--snr_values', type=float, nargs='+',
                        default=[-5, 0, 3, 5, 8, 10, 15, 20])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Init ──
    configs = get_configs()
    estimator = OTFSAdaptiveChannelEstimator(configs, args.checkpoint)

    # ── Load data ──
    test_path = os.path.join(args.data_dir, args.test_split)
    metadata_path = os.path.join(test_path, 'metadata.json')
    parent_metadata_path = os.path.join(args.data_dir, 'metadata.json')

    if os.path.exists(parent_metadata_path):
        with open(parent_metadata_path, 'r') as f:
            metadata = json.load(f)
    elif os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        raise FileNotFoundError(f"No metadata.json in {args.data_dir} or {test_path}")

    channels = np.load(os.path.join(test_path, 'channels_clean.npy'), mmap_mode='r')
    labels = np.load(os.path.join(test_path, 'labels.npy'))
    H_noisy = np.load(os.path.join(test_path, 'H_noisy.npy'), mmap_mode='r')

    SPEEDS = list(range(10, 121, 10))
    SNRS = [0, 3, 5, 8, 10]

    # Filter valid samples
    power_factors_path = os.path.join(test_path, 'power_factors.npy')
    if os.path.exists(power_factors_path):
        pf = np.load(power_factors_path)
        valid = np.where(pf > 1e-8)[0]
    else:
        valid = np.arange(len(labels))

    indices = np.random.choice(valid, min(args.num_samples, len(valid)),
                               replace=False)

    # ── E0: Baseline ──
    print("\n" + "=" * 60)
    print("E0: Baseline NMSE vs SNR")
    print("=" * 60)
    all_results = {}

    for snr_db in args.snr_values:
        nmse_fixed5 = []
        nmse_fixed3 = []
        nmse_ls = []

        for idx in tqdm(indices[:min(50, len(indices))], desc=f"SNR={snr_db}dB"):
            ch = channels[idx]  # [4,4,64,128] complex
            H_true = torch.from_numpy(ch.copy()).to(estimator.device).unsqueeze(0)
            label = labels[idx]
            speed = float(label[1])

            # LS estimate from precomputed H_noisy
            H_ls_np = H_noisy[idx]
            H_ls_real = H_ls_np[:4, :, :, :]
            H_ls_imag = H_ls_np[4:, :, :, :]
            H_ls_c = torch.complex(
                torch.from_numpy(H_ls_real.copy()).float(),
                torch.from_numpy(H_ls_imag.copy()).float(),
            ).unsqueeze(0).to(estimator.device)

            nmse_ls.append(compute_nmse_db(H_ls_c, H_true))

            # Fixed 5-step
            H_est5, _ = run_fixed_baseline(estimator, H_ls_c, speed, snr_db, 5)
            nmse_fixed5.append(compute_nmse_db(H_est5, H_true))

            # Fixed 3-step
            H_est3, _ = run_fixed_baseline(estimator, H_ls_c, speed, snr_db, 3)
            nmse_fixed3.append(compute_nmse_db(H_est3, H_true))

        all_results[snr_db] = {
            'nmse_ls': float(np.mean(nmse_ls)),
            'nmse_fixed5': float(np.mean(nmse_fixed5)),
            'nmse_fixed3': float(np.mean(nmse_fixed3)),
        }
        print(f"  SNR={snr_db:4.0f} dB: LS={all_results[snr_db]['nmse_ls']:.2f}, "
              f"Fixed5={all_results[snr_db]['nmse_fixed5']:.2f}, "
              f"Fixed3={all_results[snr_db]['nmse_fixed3']:.2f}")

    # Save
    with open(os.path.join(args.output_dir, 'baseline_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {args.output_dir}/baseline_results.json")

    # ── E1: Tau sweep (on 3 representative SNR values) ──
    print("\n" + "=" * 60)
    print("E1: Threshold sweep")
    print("=" * 60)
    sweep_snrs = [0, 5, 10]
    all_sweep = []

    for snr_db in sweep_snrs:
        for idx in tqdm(indices[:min(10, len(indices))], desc=f"Tau sweep SNR={snr_db}"):
            ch = channels[idx]
            H_true = torch.from_numpy(ch.copy()).to(estimator.device).unsqueeze(0)
            label = labels[idx]
            speed = float(label[1])
            H_ls_np = H_noisy[idx]
            H_ls_c = torch.complex(
                torch.from_numpy(H_ls_np[:4].copy()).float(),
                torch.from_numpy(H_ls_np[4:].copy()).float(),
            ).unsqueeze(0).to(estimator.device)

            fixed_nmse = compute_nmse_db(
                *[run_fixed_baseline(estimator, H_ls_c, speed, snr_db, 5)[0]],
                H_true)
            sweep_r = run_tau_sweep(
                estimator, H_ls_c, H_true, speed, snr_db,
                AdaptiveInferenceConfig().tau_sweep_values, fixed_nmse)
            for r in sweep_r:
                r['snr_db'] = snr_db
            all_sweep.extend(sweep_r)

    # Select Pareto-optimal tau
    summary = {}
    for tau in AdaptiveInferenceConfig().tau_sweep_values:
        rows = [r for r in all_sweep if r['tau'] == tau]
        if rows:
            summary[tau] = {
                'mean_loss_db': float(np.mean([r['loss_vs_fixed_db'] for r in rows])),
                'mean_active': float(np.mean([r['active_ratio'] for r in rows])),
                'mean_inactive': float(np.mean([r['inactive_ratio'] for r in rows])),
            }
    selected_tau = select_pareto_tau(
        [{'tau': t, 'loss_vs_fixed_db': s['mean_loss_db'],
          'inactive_ratio': s['mean_inactive']} for t, s in summary.items()])
    print(f"Selected tau: {selected_tau:.2f}")
    for t, s in sorted(summary.items()):
        flag = " ★" if t == selected_tau else ""
        print(f"  tau={t:.2f}: loss={s['mean_loss_db']:.2f}dB, "
              f"inactive={s['mean_inactive']:.1%}{flag}")

    with open(os.path.join(args.output_dir, 'tau_sweep_results.json'), 'w') as f:
        json.dump({'sweep': all_sweep, 'summary': {str(k): v for k, v in summary.items()},
                   'selected_tau': selected_tau}, f, indent=2)
    print(f"Saved: {args.output_dir}/tau_sweep_results.json")

    print("\n✓ Evaluation complete. Results →", args.output_dir)


if __name__ == '__main__':
    main()
