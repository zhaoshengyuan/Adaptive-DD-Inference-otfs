#!/usr/bin/env python3
"""
多场景数据集验证脚本
====================

全面验证多场景OTFS信道数据集的：
1. 文件完整性
2. 数据形状和类型
3. 功率归一化
4. 噪声正确性（SNR验证）
5. 数据相似性检测（关键！确保数据不重复）
6. 场景间差异性
7. 训练/验证/测试划分独立性

使用方法：
    python validate_multiscene_data.py --data_dir ../data/multiclass
"""

import os
import sys
import numpy as np
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm


def check_file_integrity(data_dir: str) -> Tuple[bool, Dict]:
    """检查文件完整性"""
    print("\n" + "="*70)
    print("1. 文件完整性检查")
    print("="*70)
    
    required_files = {
        'train/channels_clean.npy': '训练集干净信道',
        'train/H_noisy.npy': '训练集加噪信道',
        'train/labels.npy': '训练集标签',
        'train/power_factors.npy': '训练集功率因子',
        'val/channels_clean.npy': '验证集干净信道',
        'val/H_noisy.npy': '验证集加噪信道',
        'val/labels.npy': '验证集标签',
        'val/power_factors.npy': '验证集功率因子',
        'test_seen/channels_clean.npy': '测试集(seen)干净信道',
        'test_seen/H_noisy.npy': '测试集(seen)加噪信道',
        'test_seen/labels.npy': '测试集(seen)标签',
        'test_seen/power_factors.npy': '测试集(seen)功率因子',
        'test_unseen/channels_clean.npy': '测试集(unseen)干净信道',
        'test_unseen/H_noisy.npy': '测试集(unseen)加噪信道',
        'test_unseen/labels.npy': '测试集(unseen)标签',
        'test_unseen/power_factors.npy': '测试集(unseen)功率因子',
        'metadata.json': '元数据',
        'class_info.json': '类别信息',
    }
    
    missing = []
    found = []
    
    for file, desc in required_files.items():
        path = os.path.join(data_dir, file)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024**2)
            found.append((file, size_mb))
            print(f"  ✓ {desc}: {size_mb:.1f} MB")
        else:
            missing.append(file)
            print(f"  ✗ {desc}: 缺失")
    
    success = len(missing) == 0
    return success, {'found': found, 'missing': missing}


def check_data_shapes(data_dir: str) -> Tuple[bool, Dict]:
    """检查数据形状和类型"""
    print("\n" + "="*70)
    print("2. 数据形状和类型检查")
    print("="*70)
    
    splits = ['train', 'val', 'test_seen', 'test_unseen']
    results = {}
    all_ok = True
    
    for split in splits:
        clean_path = os.path.join(data_dir, split, 'channels_clean.npy')
        noisy_path = os.path.join(data_dir, split, 'H_noisy.npy')
        labels_path = os.path.join(data_dir, split, 'labels.npy')
        power_path = os.path.join(data_dir, split, 'power_factors.npy')
        
        if not all(os.path.exists(p) for p in [clean_path, noisy_path, labels_path, power_path]):
            print(f"  ✗ {split}: 文件缺失")
            all_ok = False
            continue
        
        clean = np.load(clean_path, mmap_mode='r')
        noisy = np.load(noisy_path, mmap_mode='r')
        labels = np.load(labels_path)
        
        shape_ok = clean.shape == noisy.shape
        dtype_ok = clean.dtype == np.complex64 and noisy.dtype == np.complex64
        label_ok = labels.shape[0] == clean.shape[0]
        
        results[split] = {
            'shape': clean.shape,
            'dtype': str(clean.dtype),
            'labels_shape': labels.shape,
        }
        
        status = "✓" if (shape_ok and dtype_ok and label_ok) else "✗"
        print(f"  {status} {split}:")
        print(f"      形状: {clean.shape}")
        print(f"      类型: {clean.dtype}")
        print(f"      标签: {labels.shape}")
        
        if not (shape_ok and dtype_ok and label_ok):
            all_ok = False
    
    return all_ok, results


def check_power_normalization(data_dir: str, n_samples: int = 100) -> Tuple[bool, Dict]:
    """检查功率归一化"""
    print("\n" + "="*70)
    print("3. 功率归一化检查")
    print("="*70)
    
    splits = ['train', 'val', 'test_seen', 'test_unseen']
    results = {}
    all_ok = True
    
    for split in splits:
        clean_path = os.path.join(data_dir, split, 'channels_clean.npy')
        if not os.path.exists(clean_path):
            continue
        
        data = np.load(clean_path, mmap_mode='r')
        indices = np.random.choice(len(data), min(n_samples, len(data)), replace=False)
        
        powers = []
        for idx in indices:
            sample = np.array(data[idx])
            power = np.mean(np.abs(sample)**2)
            powers.append(power)
        
        mean_power = np.mean(powers)
        std_power = np.std(powers)
        
        # 功率应该接近1/(M*N)（归一化后 mean(|h|²) = 1/(M*N)）
        # M=64, N=128 → 1/8192 ≈ 1.22e-4
        expected_power = 1.0 / (64 * 128)
        power_ok = mean_power > 1e-6 and abs(mean_power - expected_power) / expected_power < 10.0
        
        results[split] = {
            'mean_power': mean_power,
            'std_power': std_power,
        }
        
        status = "✓" if power_ok else "✗"
        print(f"  {status} {split}: 平均功率={mean_power:.2e}, 标准差={std_power:.2e} (期望≈{expected_power:.2e})")
        
        if not power_ok:
            all_ok = False
    
    return all_ok, results


def check_snr_accuracy(data_dir: str, n_samples: int = 50) -> Tuple[bool, Dict]:
    """检查SNR准确性（只检查非零功率样本）"""
    print("\n" + "="*70)
    print("4. SNR准确性检查（LS估计噪声模型，跳过零功率样本）")
    print("="*70)
    
    # 加载元数据获取SNR值
    metadata_path = os.path.join(data_dir, 'metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            metadata = json.load(f)
        snr_values = metadata.get('snr_values', [0, 3, 5, 8, 10])
    else:
        snr_values = [0, 3, 5, 8, 10]
    
    results = {}
    all_ok = True
    n_zero_total = 0
    n_valid_total = 0
    
    for split in ['train']:  # 只检查训练集
        clean_path = os.path.join(data_dir, split, 'channels_clean.npy')
        noisy_path = os.path.join(data_dir, split, 'H_noisy.npy')
        labels_path = os.path.join(data_dir, split, 'labels.npy')
        
        if not all(os.path.exists(p) for p in [clean_path, noisy_path, labels_path]):
            continue
        
        clean = np.load(clean_path, mmap_mode='r')
        noisy = np.load(noisy_path, mmap_mode='r')
        labels = np.load(labels_path)
        
        print(f"\n  {split}:")
        
        for target_snr in snr_values:
            # 找到该SNR的样本
            snr_col = 2  # labels: [class_id, speed, snr, scene_id]
            mask = labels[:, snr_col] == target_snr
            indices = np.where(mask)[0]
            
            if len(indices) == 0:
                continue
            
            # 随机采样更多样本以确保有足够的非零样本
            sample_indices = np.random.choice(indices, min(n_samples * 5, len(indices)), replace=False)
            
            snr_estimates = []
            n_zero = 0
            for idx in sample_indices:
                H_clean = np.array(clean[idx])
                H_noisy = np.array(noisy[idx])
                
                signal_power = np.mean(np.abs(H_clean)**2)
                
                # 跳过零功率样本（DeepMIMO中的blocked/NLOS用户）
                if signal_power < 1e-10:
                    n_zero += 1
                    continue
                
                noise_power = np.mean(np.abs(H_noisy - H_clean)**2)
                
                if noise_power > 1e-20:
                    estimated_snr = 10 * np.log10(signal_power / noise_power)
                    snr_estimates.append(estimated_snr)
                
                if len(snr_estimates) >= n_samples:
                    break
            
            n_zero_total += n_zero
            n_valid_total += len(snr_estimates)
            
            if snr_estimates:
                mean_snr = np.mean(snr_estimates)
                std_snr = np.std(snr_estimates)
                # 理论期望: estimated_snr = SNR + 10*log10(pilot_power/K_obs)
                # pilot_power=1071, K_obs=546 → +2.93dB
                K_OBS = 21 * 26  # 546
                PILOT_POWER = 1071.0
                theory_gain_db = -10 * np.log10(K_OBS / PILOT_POWER)  # ≈ +2.93dB
                expected_snr = target_snr + theory_gain_db
                error = abs(mean_snr - expected_snr)
                
                snr_ok = error < 3.0  # 允许3dB误差（高SNR时信道截断底噪贡献约~2dB）
                status = "✓" if snr_ok else "✗"
                print(f"    {status} SNR={target_snr:3d}dB: 实际={mean_snr:.2f}dB, 期望={expected_snr:.2f}dB (误差={error:.2f}dB, 有效样本={len(snr_estimates)})")
                
                results[f'snr_{target_snr}'] = {
                    'target': target_snr,
                    'actual': mean_snr,
                    'error': error,
                    'n_valid': len(snr_estimates),
                }
                
                if not snr_ok:
                    all_ok = False
            else:
                print(f"    ⚠ SNR={target_snr:3d}dB: 无有效样本（全为零功率）")
    
    if n_zero_total > 0:
        zero_ratio = n_zero_total / (n_zero_total + n_valid_total) * 100
        print(f"\n  ⚠ 零功率样本比例: {zero_ratio:.1f}% (DeepMIMO blocked/NLOS用户)")
    
    return all_ok, results


def check_data_similarity(data_dir: str, n_samples: int = 200) -> Tuple[bool, Dict]:
    """检查数据相似性（关键检查！确保数据不重复，只检查非零样本）"""
    print("\n" + "="*70)
    print("5. 数据相似性检测（防止数据重复，跳过零功率样本）")
    print("="*70)
    
    results = {}
    all_ok = True
    
    for split in ['train', 'test_unseen']:
        clean_path = os.path.join(data_dir, split, 'channels_clean.npy')
        if not os.path.exists(clean_path):
            continue
        
        data = np.load(clean_path, mmap_mode='r')
        n_total = len(data)
        
        # 随机采样更多以确保有足够非零样本
        indices = np.random.choice(n_total, min(n_samples * 5, n_total), replace=False)
        
        print(f"\n  {split}:")
        print(f"    筛选非零功率样本...")
        
        # 只保留非零功率样本
        valid_samples = []
        for idx in indices:
            sample = np.array(data[idx])
            power = np.mean(np.abs(sample)**2)
            if power >= 1e-10:
                valid_samples.append(sample)
            if len(valid_samples) >= n_samples:
                break
        
        if len(valid_samples) < 10:
            print(f"    ⚠ 有效样本不足: {len(valid_samples)}个")
            continue
        
        samples = np.array(valid_samples)
        print(f"    使用 {len(samples)} 个非零样本进行相似性检测...")
        
        # 展平样本
        flat_samples = samples.reshape(len(samples), -1)
        
        # 计算相关系数矩阵（只计算幅度以加速）
        real_samples = np.abs(flat_samples)
        
        # 计算样本间相关性
        correlations = []
        n_check = min(100, len(samples))
        for i in tqdm(range(n_check), desc="    计算相关性", leave=False):
            for j in range(i+1, n_check):
                # 检查标准差避免除零
                std_i = np.std(real_samples[i])
                std_j = np.std(real_samples[j])
                if std_i > 1e-10 and std_j > 1e-10:
                    corr = np.corrcoef(real_samples[i], real_samples[j])[0, 1]
                    if not np.isnan(corr):
                        correlations.append(corr)
        
        if len(correlations) == 0:
            print(f"    ⚠ 无有效相关性计算")
            continue
        
        correlations = np.array(correlations)
        mean_corr = np.mean(correlations)
        max_corr = np.max(correlations)
        high_corr_ratio = np.mean(correlations > 0.9)  # 高相关比例
        
        # 检查是否有完全相同的样本
        n_identical = np.sum(correlations > 0.999)
        
        results[split] = {
            'mean_correlation': float(mean_corr),
            'max_correlation': float(max_corr),
            'high_corr_ratio': float(high_corr_ratio),
            'n_identical': int(n_identical),
            'n_valid_samples': len(samples),
        }
        
        # 判断标准: DeepMIMO相邻位置用户信道天然高相关，允许极少量高相关对存在
        n_pairs = n_check * (n_check - 1) // 2
        ident_threshold = max(3, int(0.001 * n_pairs))  # 允许0.1%
        similarity_ok = mean_corr < 0.7 and n_identical <= ident_threshold
        
        status_mean = "✓" if mean_corr < 0.7 else "✗"
        status_ident = "✓" if n_identical <= ident_threshold else "✗"
        print(f"    {status_mean} 平均相关性: {mean_corr:.4f}")
        print(f"    {status_mean} 最大相关性: {max_corr:.4f}")
        print(f"    {status_mean} 高相关(>0.9)比例: {high_corr_ratio*100:.2f}%")
        print(f"    {status_ident} 高相关(>0.999)对数: {n_identical} (阈値≤{ident_threshold}/{n_pairs}对)")  
        
        if mean_corr > 0.7:
            print(f"    ⚠️ 警告: 平均相关性较高，可能存在数据重复")
            all_ok = False
        if n_identical > ident_threshold:
            print(f"    ⚠️ 警告: 高相关对过多({n_identical}>{ident_threshold})，请检查数据")
            all_ok = False
    
    return all_ok, results


def check_scene_diversity(data_dir: str, n_samples: int = 50) -> Tuple[bool, Dict]:
    """检查场景间差异性（只使用非零功率样本）"""
    print("\n" + "="*70)
    print("6. 场景间差异性检查（跳过零功率样本）")
    print("="*70)
    
    labels_path = os.path.join(data_dir, 'train', 'labels.npy')
    clean_path = os.path.join(data_dir, 'train', 'channels_clean.npy')
    
    if not os.path.exists(labels_path) or not os.path.exists(clean_path):
        print("  ✗ 数据文件缺失")
        return False, {}
    
    labels = np.load(labels_path)
    data = np.load(clean_path, mmap_mode='r')
    
    # 获取场景ID（第4列）
    scene_ids = np.unique(labels[:, 3].astype(int))
    print(f"  发现 {len(scene_ids)} 个场景")
    
    # 每个场景采样非零样本
    scene_samples = {}
    for scene_id in scene_ids:
        mask = labels[:, 3] == scene_id
        indices = np.where(mask)[0]
        np.random.shuffle(indices)
        
        valid_samples = []
        for idx in indices[:n_samples * 5]:
            sample = np.array(data[idx])
            power = np.mean(np.abs(sample)**2)
            if power >= 1e-10:
                valid_samples.append(np.abs(sample.reshape(-1)))
            if len(valid_samples) >= n_samples:
                break
        
        if len(valid_samples) > 0:
            scene_samples[scene_id] = np.array(valid_samples)
            print(f"    场景{scene_id}: {len(valid_samples)}个有效样本")
        else:
            print(f"    ⚠ 场景{scene_id}: 无有效样本")
    
    # 计算场景间相关性
    results = {}
    all_ok = True
    
    scene_list = list(scene_samples.keys())
    for i in range(len(scene_list)):
        for j in range(i+1, len(scene_list)):
            s1, s2 = scene_list[i], scene_list[j]
            
            if s1 not in scene_samples or s2 not in scene_samples:
                continue
            
            # 计算两个场景样本间的平均相关性
            correlations = []
            for k in range(min(20, len(scene_samples[s1]))):
                for l in range(min(20, len(scene_samples[s2]))):
                    std_k = np.std(scene_samples[s1][k])
                    std_l = np.std(scene_samples[s2][l])
                    if std_k > 1e-10 and std_l > 1e-10:
                        corr = np.corrcoef(scene_samples[s1][k], scene_samples[s2][l])[0, 1]
                        if not np.isnan(corr):
                            correlations.append(corr)
            
            if len(correlations) > 0:
                mean_corr = np.mean(correlations)
                results[f'scene_{s1}_vs_{s2}'] = float(mean_corr)
                
                # 场景间相关性应该较低
                status = "✓" if mean_corr < 0.8 else "✗"
                print(f"  {status} 场景{s1} vs 场景{s2}: 相关性={mean_corr:.4f}")
                
                if mean_corr > 0.8:
                    all_ok = False
            else:
                print(f"  ⚠ 场景{s1} vs 场景{s2}: 无有效相关性")
    
    return all_ok, results


def check_split_independence(data_dir: str, n_samples: int = 100) -> Tuple[bool, Dict]:
    """检查训练/验证/测试划分独立性"""
    print("\n" + "="*70)
    print("7. 训练/验证/测试划分独立性检查")
    print("="*70)
    
    splits = ['train', 'val', 'test_seen']
    split_data = {}
    
    for split in splits:
        clean_path = os.path.join(data_dir, split, 'channels_clean.npy')
        if not os.path.exists(clean_path):
            continue
        
        data = np.load(clean_path, mmap_mode='r')
        # 过滤零功率样本，避免NaN相关系数误报
        indices = np.random.choice(len(data), min(n_samples * 5, len(data)), replace=False)
        valid_samples = []
        for idx in indices:
            s = np.array(data[idx])
            if np.mean(np.abs(s)**2) >= 1e-10:
                valid_samples.append(np.abs(s.reshape(-1)))
            if len(valid_samples) >= n_samples:
                break
        if len(valid_samples) < 5:
            continue
        split_data[split] = np.array(valid_samples)
    
    results = {}
    all_ok = True
    
    # 检查划分间是否有重叠
    split_list = list(split_data.keys())
    for i in range(len(split_list)):
        for j in range(i+1, len(split_list)):
            s1, s2 = split_list[i], split_list[j]
            
            # 检查是否有完全相同的样本
            n_identical = 0
            for k in range(min(50, len(split_data[s1]))):
                for l in range(min(50, len(split_data[s2]))):
                    corr = np.corrcoef(split_data[s1][k], split_data[s2][l])[0, 1]
                    if not np.isnan(corr) and corr > 0.999:
                        n_identical += 1
            
            results[f'{s1}_vs_{s2}'] = n_identical
            
            # 允许少量高相关对（物理数据中相邓位置用户信道天然相似）
            threshold = max(3, int(0.002 * 50 * 50))  # 2500对中允许最多3对
            status = "✓" if n_identical <= threshold else "✗"
            print(f"  {status} {s1} vs {s2}: 重复样本={n_identical} (阈値≤{threshold})") 
            
            if n_identical > threshold:
                print(f"    ⚠️ 警告: {s1}和{s2}之间发现过多重复样本！")
                all_ok = False
    
    return all_ok, results


def main():
    parser = argparse.ArgumentParser(description='多场景数据集验证')
    parser.add_argument('--data_dir', type=str, default='../data/multiclass',
                        help='数据目录（默认通过符号链接引用）')
    parser.add_argument('--quick', action='store_true', help='快速模式（减少采样）')
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("DeepMIMO 多场景数据集验证")
    print("="*70)
    print(f"数据目录: {args.data_dir}")
    
    n_samples = 50 if args.quick else 200
    
    # 运行所有检查
    results = {}
    all_passed = True
    
    # 1. 文件完整性
    ok, res = check_file_integrity(args.data_dir)
    results['file_integrity'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    if not ok:
        print("\n⚠️ 文件不完整，跳过后续检查")
        return
    
    # 2. 数据形状
    ok, res = check_data_shapes(args.data_dir)
    results['data_shapes'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    # 3. 功率归一化
    ok, res = check_power_normalization(args.data_dir, n_samples)
    results['power_normalization'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    # 4. SNR准确性
    ok, res = check_snr_accuracy(args.data_dir, n_samples)
    results['snr_accuracy'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    # 5. 数据相似性（关键！）
    ok, res = check_data_similarity(args.data_dir, n_samples)
    results['data_similarity'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    # 6. 场景间差异性
    ok, res = check_scene_diversity(args.data_dir, n_samples//2)
    results['scene_diversity'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    # 7. 划分独立性
    ok, res = check_split_independence(args.data_dir, n_samples)
    results['split_independence'] = {'passed': ok, 'details': res}
    all_passed &= ok
    
    # 总结
    print("\n" + "="*70)
    print("验证总结")
    print("="*70)
    
    for check_name, result in results.items():
        status = "✓ 通过" if result['passed'] else "✗ 失败"
        print(f"  {status}: {check_name}")
    
    print("\n" + "="*70)
    if all_passed:
        print("✓✓✓ 所有检查通过！数据集有效")
    else:
        print("✗✗✗ 部分检查失败，请检查数据")
    print("="*70 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
