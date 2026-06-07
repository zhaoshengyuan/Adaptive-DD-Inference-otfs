#!/usr/bin/env python3
"""
快速生成小规模测试数据集（合成信道）
====================================
用于验证整个pipeline（数据→训练→推理→基线）能走通。
不依赖DeepMIMO，使用合成稀疏DD域信道。

生成的数据格式与generate_multiscene_data.py完全一致：
  output_dir/
  ├── train/       (channels_clean.npy, H_noisy.npy, labels.npy, power_factors.npy)
  ├── val/         (同上)
  ├── test_seen/   (同上)
  ├── test_unseen/ (同上)
  ├── metadata.json
  └── class_info.json

用法:
    cd diffusion_model
    python generate_test_data.py --output_dir ../data/test_otfs --samples_per_class 20
"""

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DeepMIMO'))

from generate_multiscene_data import add_realistic_noise_batch

# OTFS参数（与config.py一致）
N_DOPPLER = 64
N_DELAY = 128
N_RX = 4
N_TX = 4
K_MAX = 10
L_MAX = 25

SPEED_VALUES = list(range(10, 121, 10))  # 12个速度
SNR_VALUES = [0, 3, 5, 8, 10]            # 5个SNR
N_CLASSES = len(SPEED_VALUES) * len(SNR_VALUES)  # 60


def generate_synthetic_channel(n_samples: int, speed_kmh: float, seed: int) -> np.ndarray:
    """
    生成合成DD域稀疏信道 [n_samples, N_RX, N_TX, N_DOPPLER, N_DELAY]
    
    模拟真实信道特征：
    - 稀疏：只在 [-k_max, k_max] x [0, l_max] 范围内有非零路径
    - 时延扩展随距离增加
    - 多普勒扩展随速度增加
    - 路径衰减：远离原点的路径更弱
    """
    rng = np.random.RandomState(seed)
    
    H = np.zeros((n_samples, N_RX, N_TX, N_DOPPLER, N_DELAY), dtype=np.complex64)
    
    # 速度决定多普勒扩展范围
    max_doppler_idx = max(1, int(K_MAX * speed_kmh / 120.0))
    max_delay_idx = min(L_MAX, 25)  # 时延拍集中在[0, l_max]范围内
    
    # 随机路径数 (3-8条)
    n_paths = rng.randint(3, 9)
    
    for i in range(n_samples):
        for p in range(n_paths):
            dk = rng.randint(-max_doppler_idx, max_doppler_idx + 1)
            dl = rng.randint(0, max_delay_idx + 1)
            
            # 路径增益：衰减 + 随机相位
            decay = np.exp(-0.3 * (abs(dk) + dl))
            gain = decay * (rng.randn(N_RX, N_TX) + 1j * rng.randn(N_RX, N_TX)).astype(np.complex64) * 0.3
            
            H[i, :, :, dk % N_DOPPLER, dl % N_DELAY] += gain
    
    # 信道功率归一化：使每个样本的 mean(|h|²) = 1/(M*N)，即 Σ|h|² ≈ 1
    # Es/N0噪声模型下，NMSE(dB) = -SNR(dB) 要求信道归一化
    for i in range(n_samples):
        h_power = np.mean(np.abs(H[i])**2)
        if h_power > 1e-10:
            H[i] = H[i] / np.sqrt(h_power * N_DOPPLER * N_DELAY)
    
    return H


def save_split(output_dir: str, split: str, channels_clean: np.ndarray,
               labels: np.ndarray, power_factors: np.ndarray, snr_for_noisy: float):
    """保存一个split的数据"""
    split_dir = os.path.join(output_dir, split)
    os.makedirs(split_dir, exist_ok=True)
    
    # 保存干净信道
    np.save(os.path.join(split_dir, 'channels_clean.npy'), channels_clean)
    
    # 为每个样本根据其label中的SNR生成对应的H_noisy
    # 但为了简化，这里按样本逐个处理不同SNR
    unique_snrs = np.unique(labels[:, 2])
    H_noisy_all = np.zeros_like(channels_clean)
    
    for snr in unique_snrs:
        mask = labels[:, 2] == snr
        if np.sum(mask) > 0:
            H_noisy_all[mask] = add_realistic_noise_batch(
                channels_clean[mask], snr_db=float(snr), seed=int(snr * 1000 + 42)
            )
    
    np.save(os.path.join(split_dir, 'H_noisy.npy'), H_noisy_all)
    np.save(os.path.join(split_dir, 'labels.npy'), labels)
    np.save(os.path.join(split_dir, 'power_factors.npy'), power_factors)
    
    print(f"  {split}: {len(channels_clean)} samples saved")


def main():
    parser = argparse.ArgumentParser(description='生成小规模测试数据')
    parser.add_argument('--output_dir', type=str, default='../data/test_otfs',
                        help='输出目录')
    parser.add_argument('--samples_per_class', type=int, default=20,
                        help='每个类别的总样本数 (会按 60/20/10/10 划分)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    spc = args.samples_per_class
    
    # 划分比例
    n_train = max(1, int(spc * 0.6))
    n_val = max(1, int(spc * 0.2))
    n_test = max(1, spc - n_train - n_val)
    
    print("="*80)
    print("快速测试数据生成器（合成信道）")
    print("="*80)
    print(f"类别数: {N_CLASSES} (12速度 × 5 SNR)")
    print(f"每类样本: {spc} (train={n_train}, val={n_val}, test_seen={n_test}, test_unseen={n_test})")
    print(f"总样本: train={n_train*N_CLASSES}, val={n_val*N_CLASSES}, "
          f"test_seen={n_test*N_CLASSES}, test_unseen={n_test*N_CLASSES}")
    print(f"输出: {args.output_dir}")
    print()
    
    # 准备各split的数据容器
    splits_data = {
        'train': {'channels': [], 'labels': [], 'powers': []},
        'val': {'channels': [], 'labels': [], 'powers': []},
        'test_seen': {'channels': [], 'labels': [], 'powers': []},
        'test_unseen': {'channels': [], 'labels': [], 'powers': []},
    }
    
    class_info = []
    class_id = 0
    
    for speed in SPEED_VALUES:
        for snr in SNR_VALUES:
            class_info.append({
                'class_id': class_id,
                'speed_kmh': speed,
                'snr_db': snr,
                'label': f"speed{speed}_snr{snr}"
            })
            
            # 生成这个类别的全部样本
            total = n_train + n_val + n_test + n_test  # test_seen + test_unseen
            seed = args.seed + class_id * 10000
            H = generate_synthetic_channel(total, speed, seed)
            
            # 功率因子
            powers = np.array([np.mean(np.abs(h)**2) for h in H], dtype=np.float32)
            
            # 标签: [class_id, speed, snr, scene_id]
            labels = np.array([[class_id, speed, snr, 0]] * total, dtype=np.float32)
            
            # 划分
            idx = 0
            for split, count in [('train', n_train), ('val', n_val),
                                  ('test_seen', n_test), ('test_unseen', n_test)]:
                splits_data[split]['channels'].append(H[idx:idx+count])
                splits_data[split]['labels'].append(labels[idx:idx+count])
                splits_data[split]['powers'].append(powers[idx:idx+count])
                idx += count
            
            class_id += 1
            if class_id % 10 == 0:
                print(f"  生成进度: {class_id}/{N_CLASSES} 类别")
    
    print(f"  生成进度: {N_CLASSES}/{N_CLASSES} 类别 ✓")
    
    # 合并和保存
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存class_info
    with open(os.path.join(args.output_dir, 'class_info.json'), 'w') as f:
        json.dump(class_info, f, indent=2)
    
    # 保存metadata
    data_shapes = {}
    for split in ['train', 'val', 'test_seen', 'test_unseen']:
        channels = np.concatenate(splits_data[split]['channels'], axis=0)
        labels_arr = np.concatenate(splits_data[split]['labels'], axis=0)
        powers_arr = np.concatenate(splits_data[split]['powers'], axis=0)
        
        # 随机打乱（保持channels/labels/powers一致）
        perm = np.random.permutation(len(channels))
        channels = channels[perm]
        labels_arr = labels_arr[perm]
        powers_arr = powers_arr[perm]
        
        data_shapes[split] = list(channels.shape)
        
        print(f"\n保存 {split} ({len(channels)} samples, shape={channels.shape})...")
        save_split(args.output_dir, split, channels, labels_arr, powers_arr, snr_for_noisy=0)
    
    metadata = {
        'data_shape': data_shapes,
        'n_classes': N_CLASSES,
        'speed_values': SPEED_VALUES,
        'snr_values': SNR_VALUES,
        'n_doppler': N_DOPPLER,
        'n_delay': N_DELAY,
        'n_rx': N_RX,
        'n_tx': N_TX,
        'description': 'Synthetic test data for OTFS pipeline validation'
    }
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # 统计
    total_samples = sum(len(np.concatenate(splits_data[s]['channels'])) for s in splits_data)
    print(f"\n{'='*80}")
    print(f"✓ 数据生成完成!")
    print(f"  总样本数: {total_samples}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  标准OTFS链路: embedded pilot + 2D convolution + guard region LS")
    print(f"  Guard区域: ({4*K_MAX+1}) × ({4*L_MAX+1}) = {(4*K_MAX+1)*(4*L_MAX+1)} bins")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
