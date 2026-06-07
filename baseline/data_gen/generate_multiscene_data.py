#!/usr/bin/env python3
"""
DeepMIMO多场景OTFS信道数据生成器
================================

基于5个城市场景生成多场景OTFS信道数据（DeepMIMO v3）：
- 训练场景（4个）：city_1_losangeles, city_2_chicago, city_3_houston, city_4_phoenix
- 测试场景（1个）：city_0_newyork

数据生成策略：
- 先生成后划分：每个场景生成完整数据后再划分train/val/test
- 60个类别：12速度（10-120km/h）× 5个SNR（0,3,5,8,10dB）
- 每类样本数：5000（4个训练场景各1250）

输出结构：
../data/multiclass/
├── train/
│   ├── channels_clean.npy
│   └── H_noisy.npy
├── val/
│   ├── channels_clean.npy
│   └── H_noisy.npy
├── test_seen/
│   ├── channels_clean.npy
│   └── H_noisy.npy
├── test_unseen/
│   ├── channels_clean.npy
│   └── H_noisy.npy
└── metadata.json

作者: DeepMIMO Multi-Scene Generator
版本: 1.0.0
"""

import os
import sys
import numpy as np
import json
import argparse
from tqdm import tqdm
from typing import Tuple, Dict, List, Optional
from pathlib import Path
import time
import shutil
from datetime import datetime, timezone, timedelta

# ============================================================================
# 时间工具函数
# ============================================================================

def get_beijing_time() -> str:
    """获取北京时间字符串"""
    beijing_tz = timezone(timedelta(hours=8))
    return datetime.now(beijing_tz).strftime('%Y-%m-%d %H:%M:%S')

def format_duration(seconds: float) -> str:
    """格式化时间间隔"""
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        mins = seconds / 60
        return f"{mins:.1f}分钟"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}小时"

def log_time(message: str, start_time: float = None):
    """打印带时间戳的日志"""
    beijing_time = get_beijing_time()
    if start_time is not None:
        duration = format_duration(time.time() - start_time)
        print(f"[{beijing_time}] {message} (耗时: {duration})")
    else:
        print(f"[{beijing_time}] {message}")

# GPU加速
try:
    import torch
    TORCH_AVAILABLE = True
    print(f"[INFO] PyTorch {torch.__version__} 导入成功")
    if torch.cuda.is_available():
        print(f"[INFO] CUDA 可用: {torch.cuda.get_device_name(0)}")
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARN] PyTorch 未安装")

# DeepMIMO
DEEPMIMO_AVAILABLE = False
try:
    import DeepMIMOv3 as DeepMIMO
    DEEPMIMO_AVAILABLE = True
    print(f"[INFO] DeepMIMOv3 导入成功")
except ImportError:
    print("[ERROR] DeepMIMOv3 未安装，无法继续")
    sys.exit(1)

# ============================================================================
# 配置参数
# ============================================================================

# 场景配置
TRAIN_SCENARIOS = [
    'city_1_losangeles',    # 洛杉矶
    'city_2_chicago',       # 芝加哥
    'city_3_houston',       # 休斯顿
    'city_4_phoenix',       # 凤凰城
]

TEST_SCENARIOS = [
    'city_0_newyork',       # 纽约（测试场景）
]

ALL_SCENARIOS = TRAIN_SCENARIOS + TEST_SCENARIOS

# OTFS参数
N_DELAY = 128           # 时延bins
N_DOPPLER = 64          # 多普勒bins
CARRIER_FREQ_GHZ = 3.5  # 载频 (GHz) - DeepMIMO v3城市场景使用3.5GHz
BANDWIDTH_MHZ = 38.4    # 带宽 (MHz)
FRAME_DURATION_MS = 25.0  # 帧时长 (ms) - 控制多普勒分辨率

# MIMO配置
N_TX = 4                # 发射天线
N_RX = 4                # 接收天线

# 分类配置
SPEED_VALUES = list(range(10, 121, 10))  # [10, 20, ..., 120] km/h - 12个速度
SNR_VALUES = [0, 3, 5, 8, 10]            # 5个SNR值 (dB)
N_CLASSES = len(SPEED_VALUES) * len(SNR_VALUES)  # 60类

# 每场景每类样本数
SAMPLES_PER_CLASS_PER_SCENE_TRAIN = 1250  # 训练场景：4场景×1250 = 5000/类
SAMPLES_PER_CLASS_PER_SCENE_TEST = 500    # 测试场景：1场景×500 = 500/类

# 数据划分（先生成后划分）
# 训练场景：每场景1250样本划分为 1000训练 + 125验证 + 125测试
TRAIN_RATIO = 0.8       # 80% = 1000
VAL_RATIO = 0.1         # 10% = 125
TEST_RATIO = 0.1        # 10% = 125

# 物理常数
SPEED_OF_LIGHT = 3e8


# ============================================================================
# 噪声添加函数
# ============================================================================

def add_realistic_noise_batch(H_clean_batch: np.ndarray, snr_db: float, seed: int = None,
                               k_max: int = 10, l_max: int = 25,
                               pilot_position: tuple = (32, 64),
                               pilot_power: float = 1071.0) -> np.ndarray:
    """
    标准OTFS信号传输模型 + Embedded Pilot LS估计
    
    标准OTFS链路 (Raviteja 2019):
    1. 构造发射帧：导频脉冲(k_p,l_p) + guard置零 + QPSK数据
    2. DD域2D周期循环卷积：Y = IFFT2(FFT2(H) * FFT2(X)) + N
    3. 从guard region提取LS估计：h_est(k',l') = Y[(k_p+k')%M,(l_p+l')%N] / x_p
    
    Args:
        H_clean_batch: DD域干净信道 [batch, n_rx, n_tx, n_doppler, n_delay]
        snr_db: 信噪比 (dB)
        seed: 随机种子
        k_max: 信道最大多普勒扩展
        l_max: 信道最大时延扩展
        pilot_position: 导频脉冲位置 (k_p, l_p)
    
    Returns:
        H_ls_batch: LS估计结果 [batch, n_rx, n_tx, n_doppler, n_delay] complex64
    """
    if seed is not None:
        np.random.seed(seed)
    
    batch_size = H_clean_batch.shape[0]
    n_rx, n_tx = H_clean_batch.shape[1], H_clean_batch.shape[2]
    M, N = H_clean_batch.shape[3], H_clean_batch.shape[4]
    H_ls_batch = np.zeros_like(H_clean_batch)
    
    k_p, l_p = pilot_position
    
    # QPSK数据符号 (功率归一化)
    qpsk_symbols = np.array([1+1j, 1-1j, -1+1j, -1-1j], dtype=np.complex64) / np.sqrt(2)
    
    # 预计算guard掩码（布尔矩阵）
    # 标准OTFS Embedded Pilot (Raviteja 2019): guard = 信道扩展的对称双边
    # Doppler维: ±2*k_max（因Doppler展宽两侧均需保护）
    # Delay维:   ±l_max（因果信道delay≥0，但Tx侧左右均需置零防止数据尾巴泄漏）
    # 开销: (4*k_max+1)×(2*l_max+1) / (M*N) = 41×51/8192 = 25.5%
    guard_mask = np.zeros((M, N), dtype=bool)
    for dk in range(-2*k_max, 2*k_max + 1):
        for dl in range(-l_max, l_max + 1):
            guard_mask[(k_p + dk) % M, (l_p + dl) % N] = True
    data_mask = ~guard_mask
    
    for i in range(batch_size):
        H = H_clean_batch[i]  # [n_rx, n_tx, M, N]
        
        # ---- 1. 构造发射帧 X [M, N] ----
        X = np.zeros((M, N), dtype=np.complex64)
        # 导频脉冲（已知恒定值，功率补偿guard开销）
        x_p = np.float32(np.sqrt(pilot_power))
        X[k_p, l_p] = x_p
        # Guard区域保持为0
        # 数据区域填充随机QPSK
        data_indices = np.where(data_mask)
        num_data = len(data_indices[0])
        X[data_indices] = qpsk_symbols[np.random.randint(0, 4, num_data)]
        
        # ---- 2. 2D周期循环卷积 Y = IFFT2(FFT2(H) * FFT2(X)) + N ----
        # 对每个(rx, tx)天线对独立卷积
        X_fft = np.fft.fft2(X)  # [M, N]
        
        # 计算干净接收信号（用于SNR计算）
        Y_clean_all = np.zeros((n_rx, n_tx, M, N), dtype=np.complex64)
        for rx in range(n_rx):
            for tx in range(n_tx):
                H_fft = np.fft.fft2(H[rx, tx])  # [M, N]
                Y_clean_all[rx, tx] = np.fft.ifft2(H_fft * X_fft)
        
        # Es/N0 噪声模型（与论文公式(1)一致：n[k,l]~CN(0,σ²), σ²固定不依赖信道）
        snr_linear = 10 ** (snr_db / 10)
        noise_power = 1.0 / snr_linear
        
        # 生成复数高斯噪声
        noise_std = np.sqrt(noise_power / 2)
        noise_real = np.random.randn(n_rx, n_tx, M, N).astype(np.float32) * noise_std
        noise_imag = np.random.randn(n_rx, n_tx, M, N).astype(np.float32) * noise_std
        Noise = (noise_real + 1j * noise_imag).astype(np.complex64)
        
        Y_noisy = Y_clean_all + Noise  # [n_rx, n_tx, M, N]
        
        # ---- 3. 从guard region提取LS估计 ----
        # delay support: dl ∈ [0, l_max]（标准LS提取窗口，覆盖物理delay [0,l_max]）
        # h_est(dk, dl) = Y[(k_p+dk)%M, (l_p+dl)%N] / x_p
        H_ls = np.zeros((n_rx, n_tx, M, N), dtype=np.complex64)
        x_p_inv = 1.0 / (x_p + 1e-8)
        
        for dk in range(-k_max, k_max + 1):
            for dl in range(0, l_max + 1):  # delay support [0, l_max]（标准语义：最大时延tap=l_max）
                k_rx = (k_p + dk) % M
                l_rx = (l_p + dl) % N
                k_h = dk % M
                l_h = dl % N
                H_ls[:, :, k_h, l_h] = Y_noisy[:, :, k_rx, l_rx] * x_p_inv
        
        H_ls_batch[i] = H_ls
    
    return H_ls_batch.astype(np.complex64)


def verify_noise_addition(H_clean: np.ndarray, H_noisy: np.ndarray, snr_db: float) -> dict:
    """
    验证噪声添加是否正确
    
    Returns:
        dict: 验证结果，包含NMSE和是否通过
    """
    # 计算NMSE
    mse = np.mean(np.abs(H_noisy - H_clean)**2)
    power = np.mean(np.abs(H_clean)**2)
    
    if power < 1e-10:
        return {'nmse_db': float('nan'), 'passed': True, 'reason': 'zero_power'}
    
    nmse_linear = mse / power
    nmse_db = 10 * np.log10(nmse_linear + 1e-10)
    
    # 理论NMSE ≈ 1/SNR (线性)
    expected_nmse_db = -snr_db
    
    # 允许3dB的误差范围
    passed = abs(nmse_db - expected_nmse_db) < 3.0
    
    # 检查是否完全相同（这是错误的）
    is_identical = np.allclose(H_noisy, H_clean, rtol=1e-5, atol=1e-8)
    if is_identical:
        passed = False
    
    return {
        'nmse_db': nmse_db,
        'expected_nmse_db': expected_nmse_db,
        'passed': passed and not is_identical,
        'is_identical': is_identical
    }


# ============================================================================
# DeepMIMO v3 数据加载器
# ============================================================================

def check_scenario_exists(scenario: str, scenario_dir: str = './Raytracing_scenarios') -> bool:
    """检查DeepMIMO v3场景数据是否已下载"""
    scenario_path = Path(scenario_dir) / scenario
    # v3格式使用 params.mat
    params_file = scenario_path / "params.mat"
    return params_file.exists()


class DeepMIMOv3DataLoader:
    """DeepMIMO v3数据加载器（支持城市场景）"""
    
    def __init__(self, scenario: str, scenario_dir: str = './Raytracing_scenarios'):
        self.scenario = scenario
        self.scenario_dir = scenario_dir
        self.dataset = None  # 保存原始数据集以获取路径信息
        self.channels = None
        self.num_users = 0
        
    def load_scenario(self) -> bool:
        """加载DeepMIMO v3场景"""
        if not check_scenario_exists(self.scenario, self.scenario_dir):
            print(f"[ERROR] 场景数据不存在: {self.scenario}")
            return False
        
        print(f"\n[INFO] 加载DeepMIMO v3场景: {self.scenario}")
        
        # 配置参数 (DeepMIMOv3 API)
        parameters = DeepMIMO.default_params()
        parameters['scenario'] = self.scenario
        parameters['dataset_folder'] = self.scenario_dir
        
        # 天线配置
        parameters['bs_antenna']['shape'] = np.array([N_TX, 1])
        parameters['bs_antenna']['spacing'] = 0.5
        parameters['ue_antenna']['shape'] = np.array([N_RX, 1])
        parameters['ue_antenna']['spacing'] = 0.5
        
        # 激活多行用户以增加用户数量和数据多样性
        # 使用44行用户（所有场景最小值，约4400用户）
        # New York场景只有44行(0-43)，必须适配最小场景
        parameters['user_rows'] = list(range(0, 44))  # 使用前44行用户（0-43）
        parameters['user_subsampling'] = 1  # 不跳过采样
        
        # 路径数
        parameters['num_paths'] = 25
        
        # OFDM参数
        parameters['OFDM_channels'] = 1
        parameters['OFDM']['subcarriers'] = N_DELAY
        parameters['OFDM']['selected_subcarriers'] = np.arange(N_DELAY)
        parameters['OFDM']['bandwidth'] = BANDWIDTH_MHZ / 1000  # 转为GHz
        
        # 生成数据集
        try:
            raw_dataset = DeepMIMO.generate_data(parameters)
        except Exception as e:
            print(f"[ERROR] 加载场景失败: {e}")
            return False
        
        if raw_dataset is None or len(raw_dataset) == 0:
            print("[ERROR] 数据集生成失败")
            return False
        
        # 提取信道数据并保存原始数据集
        self.dataset = raw_dataset  # 保存原始数据集
        self.channels = raw_dataset[0]['user']['channel']
        self.num_users = self.channels.shape[0]
        
        print(f"  用户数: {self.num_users}")
        print(f"  信道形状: {self.channels.shape}")
        
        return True
    
    def get_user_channel(self, user_idx: int) -> np.ndarray:
        """获取用户OFDM信道"""
        if self.channels is None or user_idx >= self.num_users:
            return None
        return self.channels[user_idx]
    
    def get_user_paths(self, user_idx: int) -> dict:
        """获取用户的路径信息（DoA等）"""
        if self.dataset is None or user_idx >= self.num_users:
            return None
        
        # DeepMIMOv3格式：dataset[bs_idx]['user']
        user_data = self.dataset[0]['user']
        paths = {}
        
        # 尝试提取路径信息
        if 'DoA_phi' in user_data:
            paths['DoA'] = user_data['DoA_phi'][user_idx] if user_idx < len(user_data['DoA_phi']) else None
        if 'DoD_phi' in user_data:
            paths['DoD'] = user_data['DoD_phi'][user_idx] if user_idx < len(user_data['DoD_phi']) else None
        if 'ToA' in user_data:
            paths['ToA'] = user_data['ToA'][user_idx] if user_idx < len(user_data['ToA']) else None
        if 'path_power' in user_data:
            paths['power'] = user_data['path_power'][user_idx] if user_idx < len(user_data['path_power']) else None
        
        return paths


# ============================================================================
# 多场景信道生成器
# ============================================================================

class MultiSceneChannelGenerator:
    """多场景时变信道生成器"""
    
    def __init__(self, use_gpu: bool = True, gpu_id: int = 0):
        self.data_loader = DeepMIMOv3DataLoader('', '')
        self.current_scenario = None
        self.use_gpu = use_gpu and TORCH_AVAILABLE and torch.cuda.is_available()
        self.device = torch.device(f'cuda:{gpu_id}' if self.use_gpu else 'cpu')
        
        # 物理参数
        self.carrier_freq = CARRIER_FREQ_GHZ * 1e9
        self.wavelength = SPEED_OF_LIGHT / self.carrier_freq
        self.frame_duration = FRAME_DURATION_MS * 1e-3
        self.doppler_resolution = 1 / self.frame_duration
        
        print(f"\n[INFO] 多场景信道生成器初始化:")
        print(f"  设备: {self.device}")
        print(f"  载频: {CARRIER_FREQ_GHZ} GHz")
        print(f"  波长: {self.wavelength*100:.2f} cm")
        print(f"  帧时长: {self.frame_duration*1e3:.2f} ms")
        print(f"  多普勒分辨率: {self.doppler_resolution:.1f} Hz")
    
    def compute_doppler_shift(self, speed_mps: float, doa_angles: np.ndarray) -> np.ndarray:
        """计算多普勒频移（与旧版O1一致）"""
        if doa_angles is None or len(doa_angles) == 0:
            return np.array([speed_mps / self.wavelength])
        
        angles_rad = np.deg2rad(doa_angles)
        doppler_shifts = (speed_mps / self.wavelength) * np.cos(angles_rad)
        return doppler_shifts
    
    def load_scenario(self, scenario: str, scenario_dir: str = './Raytracing_scenarios') -> bool:
        """加载新场景"""
        if self.current_scenario == scenario and self.data_loader is not None:
            return True
        
        self.data_loader = DeepMIMOv3DataLoader(scenario, scenario_dir)
        if not self.data_loader.load_scenario():
            return False
        
        self.current_scenario = scenario
        return True
    
    def generate_time_varying_channel(self, user_idx: int, speed_kmh: float, seed: int = None) -> Tuple[np.ndarray, float]:
        """生成时变信道"""
        if seed is not None:
            np.random.seed(seed)
            if TORCH_AVAILABLE:
                torch.manual_seed(seed)
        
        # 获取OFDM信道
        H_ofdm = self.data_loader.get_user_channel(user_idx)
        if H_ofdm is None:
            return np.zeros((N_RX, N_TX, N_DOPPLER, N_DELAY), dtype=np.complex64), 1.0
        
        # 调整维度（与旧版O1一致）
        # DeepMIMOv3返回 (bs_ant, ue_ant, subcarriers)，直接reshape为(N_RX, N_TX, N_DELAY)
        if H_ofdm.ndim == 3:
            H_ofdm = H_ofdm.reshape(N_RX, N_TX, -1)
        if H_ofdm.shape[-1] < N_DELAY:
            pad_len = N_DELAY - H_ofdm.shape[-1]
            H_ofdm = np.pad(H_ofdm, ((0,0), (0,0), (0, pad_len)))
        else:
            H_ofdm = H_ofdm[:, :, :N_DELAY]
        
        # 计算多普勒（使用真实DoA数据）
        speed_mps = speed_kmh / 3.6
        paths = self.data_loader.get_user_paths(user_idx)
        doa = paths.get('DoA', None) if paths else None
        doa_flat = doa.flatten()[:10] if doa is not None and doa.size > 0 else None
        doppler_shifts = self.compute_doppler_shift(speed_mps, doa_flat)
        
        # 应用多普勒效应
        if self.use_gpu:
            H_tf = self._apply_doppler_gpu(H_ofdm, doppler_shifts)
        else:
            H_tf = self._apply_doppler_numpy(H_ofdm, doppler_shifts)
        
        # 转换到时延-多普勒域
        H_dd = self._transform_to_dd(H_tf)
        
        # 功率归一化：使 mean(|h|²) = 1/(M*N)，即每个(rx,tx)对的 sum(|h|²) ≈ 1
        # 这是 Es/N0 噪声模型下 NMSE(dB) = -SNR(dB) 的必要条件
        M, N = H_dd.shape[-2], H_dd.shape[-1]
        power = np.mean(np.abs(H_dd)**2)
        if power > 1e-20:
            H_norm = H_dd / np.sqrt(power * M * N)
        else:
            H_norm = H_dd
            power = 1.0
        
        return H_norm, power
    
    def _apply_doppler_gpu(self, H_ofdm: np.ndarray, doppler_shifts: np.ndarray) -> np.ndarray:
        """GPU加速应用多普勒效应"""
        H = torch.from_numpy(H_ofdm.astype(np.complex64)).to(self.device)
        doppler = torch.from_numpy(doppler_shifts.astype(np.float32)).to(self.device)
        
        t = torch.linspace(0, self.frame_duration, N_DOPPLER, device=self.device)
        H_tf = torch.zeros(N_RX, N_TX, N_DOPPLER, N_DELAY, dtype=torch.complex64, device=self.device)
        
        mean_doppler = torch.mean(doppler)
        doppler_spread = torch.std(doppler) if len(doppler) > 1 else torch.tensor(0.0, device=self.device)
        
        phase_all = torch.exp(1j * 2 * np.pi * mean_doppler * t)
        
        for ti in range(N_DOPPLER):
            main_phase = phase_all[ti]
            spread_phase = torch.exp(1j * 2 * np.pi * doppler_spread * t[ti] * 
                                    torch.randn(N_RX, N_TX, 1, device=self.device) * 0.3)
            H_tf[:, :, ti, :] = H * main_phase * spread_phase
        
        return H_tf.cpu().numpy()
    
    def _apply_doppler_numpy(self, H_ofdm: np.ndarray, doppler_shifts: np.ndarray) -> np.ndarray:
        """NumPy版多普勒效应"""
        t = np.linspace(0, self.frame_duration, N_DOPPLER)
        H_tf = np.zeros((N_RX, N_TX, N_DOPPLER, N_DELAY), dtype=np.complex64)
        
        mean_doppler = np.mean(doppler_shifts)
        doppler_spread = np.std(doppler_shifts) if len(doppler_shifts) > 1 else 0.0
        
        for ti in range(N_DOPPLER):
            main_phase = np.exp(1j * 2 * np.pi * mean_doppler * t[ti])
            spread_phase = np.exp(1j * 2 * np.pi * doppler_spread * t[ti] * 
                                 np.random.randn(N_RX, N_TX, 1) * 0.3)
            H_tf[:, :, ti, :] = H_ofdm * main_phase * spread_phase
        
        return H_tf
    
    def _transform_to_dd(self, H_tf: np.ndarray) -> np.ndarray:
        """转换到时延-多普勒域 (SFFT: FFT沿时间轴, IFFT沿频率轴)
        
        标准OTFS SFFT变换:
          H_dd[k,l] = FFT_time(IFFT_freq(H_tf[m,n]))
        结果: Doppler轴k=0在index 0, 延迟轴l=0在index 0
        信道拍位于小索引处: k∈[-k_max,k_max] (wrap), l∈[0,l_max]
        不做fftshift——保持与OTFS embedded pilot LS估计一致。
        """
        H_dd = np.fft.fft(H_tf, axis=2)    # 时间 → 多普勒
        H_dd = np.fft.ifft(H_dd, axis=3)   # 频率 → 时延
        return H_dd.astype(np.complex64)
    
    def generate_samples_for_class(self, speed_kmh: float, num_samples: int, 
                                   base_seed: int, class_id: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """为特定速度生成样本
        
        支持循环采样：当用户数不足时，会重复使用用户但使用不同的随机种子
        确保即使重复使用同一用户，生成的信道也不同（因为多普勒相位是随机的）
        """
        channels = []
        powers = []
        
        num_users = max(self.data_loader.num_users, 1)
        
        # 使用大素数作为步长，确保采样多样性
        prime_steps = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61]
        step = prime_steps[class_id % len(prime_steps)]
        start_idx = (class_id * 541) % num_users
        
        for i in tqdm(range(num_samples), desc=f"    速度={speed_kmh}km/h", leave=False):
            # 循环采样：即使用户数不足，也能生成足够样本
            # 每个样本使用不同的seed，确保同一用户生成不同的信道
            user_idx = (start_idx + i * step) % num_users
            sample_seed = base_seed + i  # 与旧版O1保持一致
            H, power = self.generate_time_varying_channel(user_idx, speed_kmh, sample_seed)
            channels.append(H)
            powers.append(power)
        
        return np.array(channels, dtype=np.complex64), np.array(powers, dtype=np.float32)


# ============================================================================
# 数据划分与合并
# ============================================================================

def split_data(data: np.ndarray, train_ratio: float, val_ratio: float, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """先生成后划分：将数据按比例划分为train/val/test"""
    np.random.seed(seed)
    n = len(data)
    indices = np.random.permutation(n)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    return data[train_idx], data[val_idx], data[test_idx]


def save_split_data(output_dir: str, split_name: str, channels_clean: np.ndarray, 
                    channels_noisy: np.ndarray, labels: np.ndarray, power_factors: np.ndarray):
    """保存单个split的数据
    
    每个文件夹包含完整的4个文件：
    - channels_clean.npy  干净信道
    - H_noisy.npy         带噪信道
    - labels.npy          标签
    - power_factors.npy   功率因子
    """
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    
    # 所有文件都放在各自的文件夹中，命名统一
    np.save(os.path.join(split_dir, 'channels_clean.npy'), channels_clean)
    np.save(os.path.join(split_dir, 'H_noisy.npy'), channels_noisy)
    np.save(os.path.join(split_dir, 'labels.npy'), labels)
    np.save(os.path.join(split_dir, 'power_factors.npy'), power_factors)
    
    print(f"  ✓ {split_name}: {len(channels_clean)} 样本")


def merge_split_streaming(output_dir, split_name, scene_dirs):
    """使用memmap流式合并多个场景的数据，避免内存溢出
    
    支持读取raw memmap文件（直接重命名为.npy的二进制文件）
    
    Args:
        output_dir: 输出目录
        split_name: 'train', 'val', 'test_seen', 'test_unseen'
        scene_dirs: 场景目录列表，每个目录包含 {split}_clean.npy 等文件
    """
    import gc
    
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    
    # 输出文件路径
    clean_path = os.path.join(split_dir, 'channels_clean.npy')
    noisy_path = os.path.join(split_dir, 'H_noisy.npy')
    labels_path = os.path.join(split_dir, 'labels.npy')
    powers_path = os.path.join(split_dir, 'power_factors.npy')
    
    # 确定输入文件的前缀（train/val/test或test_unseen）
    input_prefix = split_name.replace('_seen', '')  # test_seen -> test
    if split_name == 'test_unseen':
        input_prefix = 'test_unseen'
    
    def load_raw_memmap(filepath, dtype):
        """加载raw memmap文件（非标准.npy格式）"""
        file_size = os.path.getsize(filepath)
        element_size = np.dtype(dtype).itemsize
        total_elements = file_size // element_size
        return np.memmap(filepath, dtype=dtype, mode='r', shape=(total_elements,))
    
    def infer_sample_shape(clean_file, powers_file):
        """从文件大小推断样本形状"""
        # powers是(N,) float32，可以直接算出N
        powers_size = os.path.getsize(powers_file)
        n_samples = powers_size // 4  # float32 = 4 bytes
        
        # clean是(N, ...) complex64，计算每个样本的元素数
        clean_size = os.path.getsize(clean_file)
        elements_per_sample = clean_size // 8 // n_samples  # complex64 = 8 bytes
        
        # 根据元素数推断形状 (应该是 4*4*14*128=28672 或其他)
        # 尝试常见的形状
        possible_shapes = [
            (4, 4, 64, 128),   # 32768 - 当前配置
            (4, 4, 14, 128),   # 7168
            (4, 4, 32, 256),   # 131072
            (4, 4, 16, 128),   # 8192
            (4, 4, 14, 256),   # 14336
        ]
        
        for shape in possible_shapes:
            if np.prod(shape) == elements_per_sample:
                return n_samples, shape
        
        # 如果都不匹配，尝试分解
        # 假设格式是 (N_RX, N_TX, N_DOPPLER, N_DELAY)
        # N_RX=4, N_TX=4 是固定的
        remaining = elements_per_sample // 16
        # 尝试找到合理的 N_DOPPLER * N_DELAY
        for doppler in [14, 16, 32, 64]:
            if remaining % doppler == 0:
                delay = remaining // doppler
                if delay in [64, 128, 256, 512]:
                    return n_samples, (4, 4, doppler, delay)
        
        raise ValueError(f"无法推断样本形状: elements_per_sample={elements_per_sample}")
    
    # 第一遍：统计总样本数和获取形状
    print(f"  统计样本数...")
    total_samples = 0
    sample_shape = None
    scene_sample_counts = []
    
    for scene_dir in scene_dirs:
        clean_file = os.path.join(scene_dir, f'{input_prefix}_clean.npy')
        powers_file = os.path.join(scene_dir, f'{input_prefix}_powers.npy')
        
        if os.path.exists(clean_file) and os.path.exists(powers_file):
            n_samples, shape = infer_sample_shape(clean_file, powers_file)
            if sample_shape is None:
                sample_shape = shape
            scene_sample_counts.append(n_samples)
            total_samples += n_samples
        else:
            scene_sample_counts.append(0)
    
    if total_samples == 0:
        print(f"  ⚠ {split_name}: 无数据")
        return
    
    print(f"  总样本数: {total_samples}, 样本形状: {sample_shape}")
    
    # 创建目标memmap文件
    clean_shape = (total_samples,) + sample_shape
    labels_shape = (total_samples, 4)
    powers_shape = (total_samples,)
    
    clean_mmap = np.memmap(clean_path + '.tmp', dtype=np.complex64, mode='w+', shape=clean_shape)
    noisy_mmap = np.memmap(noisy_path + '.tmp', dtype=np.complex64, mode='w+', shape=clean_shape)
    labels_mmap = np.memmap(labels_path + '.tmp', dtype=np.float32, mode='w+', shape=labels_shape)
    powers_mmap = np.memmap(powers_path + '.tmp', dtype=np.float32, mode='w+', shape=powers_shape)
    
    # 第二遍：逐场景写入memmap
    offset = 0
    for i, scene_dir in enumerate(scene_dirs):
        n_samples = scene_sample_counts[i]
        if n_samples == 0:
            continue
            
        print(f"  [{i+1}/{len(scene_dirs)}] 写入场景: {os.path.basename(scene_dir)} ({n_samples}样本)")
        
        # 加载场景数据（作为raw memmap读取）
        clean_file = os.path.join(scene_dir, f'{input_prefix}_clean.npy')
        noisy_file = os.path.join(scene_dir, f'{input_prefix}_noisy.npy')
        labels_file = os.path.join(scene_dir, f'{input_prefix}_labels.npy')
        powers_file = os.path.join(scene_dir, f'{input_prefix}_powers.npy')
        
        # 以raw memmap方式读取，指定正确的形状
        scene_clean = np.memmap(clean_file, dtype=np.complex64, mode='r', 
                                shape=(n_samples,) + sample_shape)
        scene_noisy = np.memmap(noisy_file, dtype=np.complex64, mode='r',
                                shape=(n_samples,) + sample_shape)
        scene_labels = np.memmap(labels_file, dtype=np.float32, mode='r',
                                 shape=(n_samples, 4))
        scene_powers = np.memmap(powers_file, dtype=np.float32, mode='r',
                                 shape=(n_samples,))
        
        # 写入对应位置
        clean_mmap[offset:offset+n_samples] = scene_clean[:]
        noisy_mmap[offset:offset+n_samples] = scene_noisy[:]
        labels_mmap[offset:offset+n_samples] = scene_labels[:]
        powers_mmap[offset:offset+n_samples] = scene_powers[:]
        
        offset += n_samples
        del scene_clean, scene_noisy, scene_labels, scene_powers
        gc.collect()
    
    # 刷新并关闭memmap
    clean_mmap.flush()
    noisy_mmap.flush()
    labels_mmap.flush()
    powers_mmap.flush()
    del clean_mmap, noisy_mmap, labels_mmap, powers_mmap
    gc.collect()
    
    # 将raw memmap文件转换为标准npy格式（带numpy头，可直接np.load读取）
    # 注意：不能用np.save()因为会把整个数组加载到内存导致OOM
    # 改为手动写入npy头 + 流式复制数据
    print(f"  转换为标准npy格式...")
    
    def convert_raw_to_npy(tmp_path, final_path, dtype, shape):
        """将raw memmap文件转换为标准npy格式（流式，不加载到内存）"""
        import struct
        
        # 创建numpy头
        header_dict = {'descr': np.dtype(dtype).str, 'fortran_order': False, 'shape': shape}
        header_str = str(header_dict)
        # numpy 1.0格式头
        header_bytes = header_str.encode('latin1')
        # 头部需要对齐到64字节
        header_len = len(header_bytes)
        pad_len = 64 - ((10 + header_len) % 64)
        if pad_len == 64:
            pad_len = 0
        header_bytes = header_bytes + b' ' * (pad_len - 1) + b'\n'
        
        with open(final_path, 'wb') as f_out:
            # 写入magic number和版本
            f_out.write(b'\x93NUMPY')
            f_out.write(struct.pack('<BB', 1, 0))  # 版本1.0
            f_out.write(struct.pack('<H', len(header_bytes)))  # 头长度
            f_out.write(header_bytes)
            
            # 流式复制数据（分块读写）
            chunk_size = 100 * 1024 * 1024  # 100MB chunks
            with open(tmp_path, 'rb') as f_in:
                while True:
                    chunk = f_in.read(chunk_size)
                    if not chunk:
                        break
                    f_out.write(chunk)
        
        # 删除临时文件
        os.remove(tmp_path)
    
    for tmp_path, final_path, dtype, shape in [
        (clean_path + '.tmp', clean_path, np.complex64, clean_shape),
        (noisy_path + '.tmp', noisy_path, np.complex64, clean_shape),
        (labels_path + '.tmp', labels_path, np.float32, labels_shape),
        (powers_path + '.tmp', powers_path, np.float32, powers_shape),
    ]:
        convert_raw_to_npy(tmp_path, final_path, dtype, shape)
        gc.collect()
    
    print(f"  ✓ {split_name}: {total_samples} 样本 (标准npy格式)")


# ============================================================================
# 主函数
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='DeepMIMO多场景OTFS信道数据生成器')
    parser.add_argument('--output_dir', type=str, default='../data/multiclass')
    parser.add_argument('--samples_per_class_train', type=int, default=SAMPLES_PER_CLASS_PER_SCENE_TRAIN,
                        help='训练场景每类样本数 (默认1250)')
    parser.add_argument('--samples_per_class_test', type=int, default=SAMPLES_PER_CLASS_PER_SCENE_TEST,
                        help='测试场景每类样本数 (默认500)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scenario_dir', type=str, default='./Raytracing_scenarios')
    parser.add_argument('--gpu', type=int, default=0, help='GPU编号 (默认0)')
    parser.add_argument('--no_gpu', action='store_true', help='禁用GPU')
    parser.add_argument('--keep_temp', action='store_true', help='保留临时文件用于调试')
    return parser.parse_args()


def main():
    args = parse_args()
    use_gpu = not args.no_gpu
    
    np.random.seed(args.seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(args.seed)
    
    # 计算样本数
    n_speeds = len(SPEED_VALUES)
    n_snrs = len(SNR_VALUES)
    n_classes = n_speeds * n_snrs
    n_train_scenes = len(TRAIN_SCENARIOS)
    n_test_scenes = len(TEST_SCENARIOS)
    
    # 训练场景样本数计算
    samples_per_class_train_total = args.samples_per_class_train * n_train_scenes  # 1250 × 4 = 5000
    
    # 训练场景每类划分
    train_per_scene = int(args.samples_per_class_train * TRAIN_RATIO)  # 1000
    val_per_scene = int(args.samples_per_class_train * VAL_RATIO)      # 125
    test_per_scene = args.samples_per_class_train - train_per_scene - val_per_scene  # 125
    
    # 总样本数
    total_train = n_classes * train_per_scene * n_train_scenes        # 60 × 1000 × 4 = 240,000
    total_val = n_classes * val_per_scene * n_train_scenes            # 60 × 125 × 4 = 30,000
    total_test_seen = n_classes * test_per_scene * n_train_scenes     # 60 × 125 × 4 = 30,000
    total_test_unseen = n_classes * args.samples_per_class_test * n_test_scenes  # 60 × 500 × 1 = 30,000
    
    print("\n" + "="*80)
    print("DeepMIMO 多场景 OTFS 信道数据生成器")
    print("="*80)
    print(f"\n场景配置:")
    print(f"  训练场景 ({n_train_scenes}个): {', '.join(TRAIN_SCENARIOS)}")
    print(f"  测试场景 ({n_test_scenes}个): {', '.join(TEST_SCENARIOS)}")
    print(f"\n分类配置:")
    print(f"  速度: {SPEED_VALUES[0]}-{SPEED_VALUES[-1]} km/h ({n_speeds}个)")
    print(f"  SNR: {SNR_VALUES} dB ({n_snrs}个)")
    print(f"  总类别: {n_classes}")
    print(f"\n样本配置:")
    print(f"  训练场景每类: {args.samples_per_class_train} (划分为 {train_per_scene}训练 + {val_per_scene}验证 + {test_per_scene}测试)")
    print(f"  测试场景每类: {args.samples_per_class_test} (全部用于unseen测试)")
    print(f"  划分比例: 训练{TRAIN_RATIO*100:.0f}% / 验证{VAL_RATIO*100:.0f}% / 测试{TEST_RATIO*100:.0f}%")
    print(f"\n预计输出:")
    print(f"  训练集: {total_train:,} 样本")
    print(f"  验证集: {total_val:,} 样本")
    print(f"  测试集(seen): {total_test_seen:,} 样本")
    print(f"  测试集(unseen): {total_test_unseen:,} 样本")
    print(f"\n输出目录: {args.output_dir}")
    print(f"GPU加速: {use_gpu} (GPU {args.gpu})")
    print("="*80)
    
    # 检查所有场景
    print("\n检查场景...")
    for scenario in ALL_SCENARIOS:
        if check_scenario_exists(scenario, args.scenario_dir):
            print(f"  ✓ {scenario}")
        else:
            print(f"  ✗ {scenario} - 未找到!")
            print(f"\n[ERROR] 请先下载所有场景数据")
            return
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 初始化生成器
    generator = MultiSceneChannelGenerator(use_gpu=use_gpu, gpu_id=args.gpu)
    
    # 生成类别信息
    class_info = []
    class_id = 0
    for speed in SPEED_VALUES:
        for snr in SNR_VALUES:
            max_doppler = (speed / 3.6) / generator.wavelength
            class_info.append({
                'class_id': class_id,
                'speed_kmh': speed,
                'snr_db': snr,
                'max_doppler_hz': round(max_doppler, 2),
                'label': f"speed{speed}_snr{snr}"
            })
            class_id += 1
    
    with open(os.path.join(args.output_dir, 'class_info.json'), 'w') as f:
        json.dump(class_info, f, indent=2)
    
    # 创建临时目录存储各场景数据
    temp_dir = '../data/temp'
    os.makedirs(temp_dir, exist_ok=True)
    
    start_time = time.time()
    program_start = start_time
    
    log_time("程序开始执行")
    
    # ========================================
    # 阶段1: 处理训练场景（生成后划分）
    # ========================================
    phase1_start = time.time()
    print("\n" + "="*80)
    print("阶段1: 处理训练场景（先生成后划分）")
    print("="*80)
    log_time("阶段1开始")
    
    for scene_idx, scenario in enumerate(TRAIN_SCENARIOS):
        scene_start = time.time()
        print(f"\n[场景 {scene_idx+1}/{n_train_scenes}] {scenario}")
        print("-"*60)
        log_time(f"场景 {scenario} 开始")
        
        # 加载场景
        if not generator.load_scenario(scenario, args.scenario_dir):
            print(f"[ERROR] 无法加载场景: {scenario}")
            continue
        
        # 创建该场景的临时目录
        scene_temp_dir = os.path.join(temp_dir, f'scene_{scene_idx}')
        os.makedirs(scene_temp_dir, exist_ok=True)
        
        # 为每个类别生成数据
        for cls_info in class_info:
            cls_id = cls_info['class_id']
            speed = cls_info['speed_kmh']
            snr = cls_info['snr_db']
            label = cls_info['label']
            
            print(f"  [类别 {cls_id+1}/{n_classes}] {label}")
            
            # 生成干净信道（训练场景）
            channel_seed = args.seed + scene_idx * 1000000 + cls_id * 10000
            channels_clean, _ = generator.generate_samples_for_class(
                speed, args.samples_per_class_train, channel_seed, class_id=cls_id
            )
            
            # 添加噪声并进行LS估计
            noise_seed = args.seed + scene_idx * 500000 + cls_id * 5000
            channels_noisy = add_realistic_noise_batch(channels_clean, snr, seed=noise_seed)
            
            # 验证噪声添加（抽样检查）
            verify_result = verify_noise_addition(channels_clean[0], channels_noisy[0], snr)
            if not verify_result['passed']:
                if verify_result.get('is_identical', False):
                    print(f"    ⚠ 警告: H_noisy与H_clean相同! 重新生成噪声...")
                    # 使用不同的种子重试
                    channels_noisy = add_realistic_noise_batch(channels_clean, snr, seed=noise_seed + 999999)
                    verify_result = verify_noise_addition(channels_clean[0], channels_noisy[0], snr)
                    if not verify_result['passed']:
                        print(f"    ✗ 错误: 噪声添加失败! NMSE={verify_result['nmse_db']:.2f}dB")
            
            # 创建标签 [class_id, speed, snr, scene_id]
            labels = np.array([[cls_id, speed, snr, scene_idx]] * len(channels_clean), dtype=np.float32)
            
            # 计算功率因子（归一化前的功率）
            powers = np.array([np.mean(np.abs(ch)**2) for ch in channels_clean], dtype=np.float32)
            
            # 先生成后划分
            n_train = train_per_scene
            n_val = val_per_scene
            n_test = test_per_scene
            
            # 划分数据
            train_clean = channels_clean[:n_train]
            train_noisy = channels_noisy[:n_train]
            train_labels = labels[:n_train]
            train_powers = powers[:n_train]
            
            val_clean = channels_clean[n_train:n_train+n_val]
            val_noisy = channels_noisy[n_train:n_train+n_val]
            val_labels = labels[n_train:n_train+n_val]
            val_powers = powers[n_train:n_train+n_val]
            
            test_clean = channels_clean[n_train+n_val:]
            test_noisy = channels_noisy[n_train+n_val:]
            test_labels = labels[n_train+n_val:]
            test_powers = powers[n_train+n_val:]
            
            # 立即保存该类别数据到临时文件
            class_temp_dir = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
            os.makedirs(class_temp_dir, exist_ok=True)
            
            np.savez_compressed(
                os.path.join(class_temp_dir, 'train.npz'),
                clean=train_clean, noisy=train_noisy,
                labels=train_labels, powers=train_powers
            )
            np.savez_compressed(
                os.path.join(class_temp_dir, 'val.npz'),
                clean=val_clean, noisy=val_noisy,
                labels=val_labels, powers=val_powers
            )
            np.savez_compressed(
                os.path.join(class_temp_dir, 'test.npz'),
                clean=test_clean, noisy=test_noisy,
                labels=test_labels, powers=test_powers
            )
            
            # 释放所有变量
            del channels_clean, channels_noisy, labels, powers
            del train_clean, train_noisy, train_labels, train_powers
            del val_clean, val_noisy, val_labels, val_powers
            del test_clean, test_noisy, test_labels, test_powers
        
        # 场景生成完毕，使用memmap流式合并所有类别数据（仿照O1旧代码，避免OOM）
        print(f"\n  合并场景 {scenario} 的60个类别数据 (memmap流式写入)...")
        import shutil
        import gc
        
        # 逐个split合并，使用memmap避免内存溢出
        for split_name in ['train', 'val', 'test']:
            print(f"    合并 {split_name} split (memmap模式)...")
            
            # 第一次遍历：计算总样本数和形状
            total_samples = 0
            sample_shape = None
            for cls_id in range(n_classes):
                class_temp_dir = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
                split_file = os.path.join(class_temp_dir, f'{split_name}.npz')
                if os.path.exists(split_file):
                    data = np.load(split_file)
                    if sample_shape is None:
                        sample_shape = data['clean'].shape[1:]  # (16, 4, 4, 128)
                    total_samples += data['clean'].shape[0]
                    data.close()
            
            if total_samples == 0:
                continue
            
            # 创建memmap文件用于流式写入
            clean_shape = (total_samples,) + sample_shape
            noisy_shape = (total_samples,) + sample_shape
            labels_shape = (total_samples, 4)  # [class_id, speed, snr, scene_id]
            powers_shape = (total_samples,)
            
            clean_mmap = np.memmap(
                os.path.join(scene_temp_dir, f'{split_name}_clean.tmp'),
                dtype=np.complex64, mode='w+', shape=clean_shape
            )
            noisy_mmap = np.memmap(
                os.path.join(scene_temp_dir, f'{split_name}_noisy.tmp'),
                dtype=np.complex64, mode='w+', shape=noisy_shape
            )
            labels_mmap = np.memmap(
                os.path.join(scene_temp_dir, f'{split_name}_labels.tmp'),
                dtype=np.float32, mode='w+', shape=labels_shape
            )
            powers_mmap = np.memmap(
                os.path.join(scene_temp_dir, f'{split_name}_powers.tmp'),
                dtype=np.float32, mode='w+', shape=powers_shape
            )
            
            # 第二次遍历：逐类别写入memmap
            offset = 0
            for cls_id in range(n_classes):
                class_temp_dir_cls = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
                split_file = os.path.join(class_temp_dir_cls, f'{split_name}.npz')
                if os.path.exists(split_file):
                    data = np.load(split_file)
                    n = data['clean'].shape[0]
                    clean_mmap[offset:offset+n] = data['clean']
                    noisy_mmap[offset:offset+n] = data['noisy']
                    labels_mmap[offset:offset+n] = data['labels']
                    powers_mmap[offset:offset+n] = data['powers']
                    offset += n
                    data.close()
            
            # 刷新并关闭memmap
            clean_mmap.flush()
            noisy_mmap.flush()
            labels_mmap.flush()
            powers_mmap.flush()
            del clean_mmap, noisy_mmap, labels_mmap, powers_mmap
            gc.collect()
            
            # 直接重命名memmap文件为npy格式（不加载到内存，零拷贝）
            # 这与O1旧代码的做法一致
            os.rename(
                os.path.join(scene_temp_dir, f'{split_name}_clean.tmp'),
                os.path.join(scene_temp_dir, f'{split_name}_clean.npy')
            )
            os.rename(
                os.path.join(scene_temp_dir, f'{split_name}_noisy.tmp'),
                os.path.join(scene_temp_dir, f'{split_name}_noisy.npy')
            )
            os.rename(
                os.path.join(scene_temp_dir, f'{split_name}_labels.tmp'),
                os.path.join(scene_temp_dir, f'{split_name}_labels.npy')
            )
            os.rename(
                os.path.join(scene_temp_dir, f'{split_name}_powers.tmp'),
                os.path.join(scene_temp_dir, f'{split_name}_powers.npy')
            )
            
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # 清理类别临时文件
        for cls_id in range(n_classes):
            class_temp_dir = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
            if os.path.exists(class_temp_dir):
                shutil.rmtree(class_temp_dir)
        
        # 清理GPU内存
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        log_time(f"场景 {scenario} 完成", scene_start)
        print(f"  ✓ 场景 {scenario} 完成")
    
    log_time("阶段1完成", phase1_start)
    
    # ========================================
    # 阶段2: 处理测试场景（全部用于unseen测试）
    # ========================================
    phase2_start = time.time()
    print("\n" + "="*80)
    print("阶段2: 处理测试场景（unseen）")
    print("="*80)
    log_time("阶段2开始")
    
    for scene_idx, scenario in enumerate(TEST_SCENARIOS):
        scene_start = time.time()
        print(f"\n[测试场景] {scenario}")
        print("-"*60)
        log_time(f"测试场景 {scenario} 开始")
        
        # 加载场景
        if not generator.load_scenario(scenario, args.scenario_dir):
            print(f"[ERROR] 无法加载场景: {scenario}")
            continue
        
        # 创建该场景的临时目录
        test_scene_idx = len(TRAIN_SCENARIOS) + scene_idx
        scene_temp_dir = os.path.join(temp_dir, f'scene_{test_scene_idx}')
        os.makedirs(scene_temp_dir, exist_ok=True)
        
        # 为每个类别生成数据
        for cls_info in class_info:
            cls_id = cls_info['class_id']
            speed = cls_info['speed_kmh']
            snr = cls_info['snr_db']
            label = cls_info['label']
            
            print(f"  [类别 {cls_id+1}/{n_classes}] {label}")
            
            # 生成干净信道（测试场景）
            channel_seed = args.seed + 9000000 + scene_idx * 1000000 + cls_id * 10000
            channels_clean, _ = generator.generate_samples_for_class(
                speed, args.samples_per_class_test, channel_seed, class_id=cls_id
            )
            
            # 添加噪声并进行LS估计
            noise_seed = args.seed + 8000000 + scene_idx * 500000 + cls_id * 5000
            channels_noisy = add_realistic_noise_batch(channels_clean, snr, seed=noise_seed)
            
            # 验证噪声添加（抽样检查）
            verify_result = verify_noise_addition(channels_clean[0], channels_noisy[0], snr)
            if not verify_result['passed']:
                if verify_result.get('is_identical', False):
                    print(f"    ⚠ 警告: H_noisy与H_clean相同! 重新生成噪声...")
                    channels_noisy = add_realistic_noise_batch(channels_clean, snr, seed=noise_seed + 999999)
            
            # 计算功率因子（归一化前的功率）
            powers = np.array([np.mean(np.abs(ch)**2) for ch in channels_clean], dtype=np.float32)
            
            # 创建标签 [class_id, speed, snr, scene_id]
            scene_id = len(TRAIN_SCENARIOS) + scene_idx  # 测试场景ID从4开始
            labels = np.array([[cls_id, speed, snr, scene_id]] * len(channels_clean), dtype=np.float32)
            
            # 立即保存该类别数据到临时文件
            class_temp_dir = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
            os.makedirs(class_temp_dir, exist_ok=True)
            
            np.savez_compressed(
                os.path.join(class_temp_dir, 'test_unseen.npz'),
                clean=channels_clean, noisy=channels_noisy,
                labels=labels, powers=powers
            )
            
            # 释放所有变量
            del channels_clean, channels_noisy, labels, powers
        
        # 场景生成完毕，使用memmap流式合并所有类别数据（与训练场景一致）
        print(f"\n  合并测试场景 {scenario} 的60个类别数据 (memmap流式写入)...")
        import shutil
        import gc
        
        # 第一次遍历：计算总样本数和形状
        total_samples = 0
        sample_shape = None
        for cls_id in range(n_classes):
            class_temp_dir_cls = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
            split_file = os.path.join(class_temp_dir_cls, 'test_unseen.npz')
            if os.path.exists(split_file):
                data = np.load(split_file)
                if sample_shape is None:
                    sample_shape = data['clean'].shape[1:]
                total_samples += data['clean'].shape[0]
                data.close()
        
        if total_samples > 0:
            # 创建memmap文件
            clean_shape = (total_samples,) + sample_shape
            labels_shape = (total_samples, 4)
            powers_shape = (total_samples,)
            
            clean_mmap = np.memmap(
                os.path.join(scene_temp_dir, 'test_unseen_clean.tmp'),
                dtype=np.complex64, mode='w+', shape=clean_shape
            )
            noisy_mmap = np.memmap(
                os.path.join(scene_temp_dir, 'test_unseen_noisy.tmp'),
                dtype=np.complex64, mode='w+', shape=clean_shape
            )
            labels_mmap = np.memmap(
                os.path.join(scene_temp_dir, 'test_unseen_labels.tmp'),
                dtype=np.float32, mode='w+', shape=labels_shape
            )
            powers_mmap = np.memmap(
                os.path.join(scene_temp_dir, 'test_unseen_powers.tmp'),
                dtype=np.float32, mode='w+', shape=powers_shape
            )
            
            # 第二次遍历：逐类别写入memmap
            offset = 0
            for cls_id in range(n_classes):
                class_temp_dir_cls = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
                split_file = os.path.join(class_temp_dir_cls, 'test_unseen.npz')
                if os.path.exists(split_file):
                    data = np.load(split_file)
                    n = data['clean'].shape[0]
                    clean_mmap[offset:offset+n] = data['clean']
                    noisy_mmap[offset:offset+n] = data['noisy']
                    labels_mmap[offset:offset+n] = data['labels']
                    powers_mmap[offset:offset+n] = data['powers']
                    offset += n
                    data.close()
            
            # 刷新并关闭memmap
            clean_mmap.flush()
            noisy_mmap.flush()
            labels_mmap.flush()
            powers_mmap.flush()
            del clean_mmap, noisy_mmap, labels_mmap, powers_mmap
            gc.collect()
            
            # 重命名为最终npy文件
            os.rename(
                os.path.join(scene_temp_dir, 'test_unseen_clean.tmp'),
                os.path.join(scene_temp_dir, 'test_unseen_clean.npy')
            )
            os.rename(
                os.path.join(scene_temp_dir, 'test_unseen_noisy.tmp'),
                os.path.join(scene_temp_dir, 'test_unseen_noisy.npy')
            )
            os.rename(
                os.path.join(scene_temp_dir, 'test_unseen_labels.tmp'),
                os.path.join(scene_temp_dir, 'test_unseen_labels.npy')
            )
            os.rename(
                os.path.join(scene_temp_dir, 'test_unseen_powers.tmp'),
                os.path.join(scene_temp_dir, 'test_unseen_powers.npy')
            )
        
        # 清理类别临时文件
        for cls_id in range(n_classes):
            class_temp_dir_cls = os.path.join(scene_temp_dir, f'class_{cls_id:02d}')
            if os.path.exists(class_temp_dir_cls):
                shutil.rmtree(class_temp_dir_cls)
        
        # 清理GPU内存
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        log_time(f"测试场景 {scenario} 完成", scene_start)
        print(f"  ✓ 测试场景 {scenario} 完成")
    
    log_time("阶段2完成", phase2_start)
    
    # ========================================
    # 阶段3: 合并并保存数据
    # ========================================
    phase3_start = time.time()
    print("\n" + "="*80)
    print("阶段3: 合并并保存数据")
    print("="*80)
    log_time("阶段3开始")
    
    # 合并训练数据（memmap流式合并，避免内存峰值）
    print("\n合并训练集...")
    train_scene_dirs = [os.path.join(temp_dir, f'scene_{i}') for i in range(len(TRAIN_SCENARIOS))]
    merge_split_streaming(args.output_dir, 'train', train_scene_dirs)
    import gc
    gc.collect()
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 合并验证数据（memmap流式合并）
    print("\n合并验证集...")
    val_scene_dirs = [os.path.join(temp_dir, f'scene_{i}') for i in range(len(TRAIN_SCENARIOS))]
    merge_split_streaming(args.output_dir, 'val', val_scene_dirs)
    gc.collect()
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 合并seen测试数据（memmap流式合并）
    print("\n合并测试集(seen)...")
    test_scene_dirs = [os.path.join(temp_dir, f'scene_{i}') for i in range(len(TRAIN_SCENARIOS))]
    merge_split_streaming(args.output_dir, 'test_seen', test_scene_dirs)
    gc.collect()
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 合并unseen测试数据（memmap流式合并）
    print("\n合并测试集(unseen)...")
    unseen_scene_dirs = [os.path.join(temp_dir, f'scene_{len(TRAIN_SCENARIOS)+i}') for i in range(len(TEST_SCENARIOS))]
    merge_split_streaming(args.output_dir, 'test_unseen', unseen_scene_dirs)
    gc.collect()
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 保存元数据
    elapsed_time = time.time() - start_time
    metadata = {
        'version': '1.0.0',
        'description': 'Multi-scene OTFS channel dataset',
        'train_scenarios': TRAIN_SCENARIOS,
        'test_scenarios': TEST_SCENARIOS,
        'n_classes': n_classes,
        'speed_values': SPEED_VALUES,
        'snr_values': SNR_VALUES,
        'samples_per_class_train': args.samples_per_class_train,
        'samples_per_class_test': args.samples_per_class_test,
        'split_ratios': {
            'train': TRAIN_RATIO,
            'val': VAL_RATIO,
            'test': TEST_RATIO
        },
        'samples_per_scene': {
            'train_scenes': f'{args.samples_per_class_train} per class (split: {train_per_scene} train + {val_per_scene} val + {test_per_scene} test)',
            'test_scenes': f'{args.samples_per_class_test} per class (all for unseen testing)'
        },
        'data_shape': {
            'train': [total_train, N_RX, N_TX, N_DOPPLER, N_DELAY],
            'val': [total_val, N_RX, N_TX, N_DOPPLER, N_DELAY],
            'test_seen': [total_test_seen, N_RX, N_TX, N_DOPPLER, N_DELAY],
            'test_unseen': [total_test_unseen, N_RX, N_TX, N_DOPPLER, N_DELAY],
        },
        'label_format': '[class_id, speed_kmh, snr_db, scene_id]',
        'scene_id_mapping': {
            0: 'city_1_losangeles',
            1: 'city_2_chicago',
            2: 'city_3_houston',
            3: 'city_4_phoenix',
            4: 'city_0_newyork (unseen)',
        },
        'carrier_freq_ghz': CARRIER_FREQ_GHZ,
        'bandwidth_mhz': BANDWIDTH_MHZ,
        'frame_duration_ms': FRAME_DURATION_MS,
        'n_rx': N_RX,
        'n_tx': N_TX,
        'n_doppler': N_DOPPLER,
        'n_delay': N_DELAY,
        'generation_time_minutes': round(elapsed_time / 60, 1),
        'seed': args.seed,
    }
    
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # 总结
    print("\n" + "="*80)
    print("✓✓✓ 数据生成完成!")
    print("="*80)
    print(f"\n输出目录: {args.output_dir}")
    print(f"\n生成的文件结构 (每个文件夹包含完整4个文件):")
    for split, n_samples in [('train', total_train), ('val', total_val), 
                              ('test_seen', total_test_seen), ('test_unseen', total_test_unseen)]:
        print(f"  {split}/")
        print(f"    - channels_clean.npy: [{n_samples}, {N_RX}, {N_TX}, {N_DOPPLER}, {N_DELAY}]")
        print(f"    - H_noisy.npy: [{n_samples}, {N_RX}, {N_TX}, {N_DOPPLER}, {N_DELAY}]")
        print(f"    - labels.npy: [{n_samples}, 4]")
        print(f"    - power_factors.npy: [{n_samples}]")
    print(f"  class_info.json, metadata.json")
    log_time("阶段3完成", phase3_start)
    print(f"\n耗时: {elapsed_time/60:.1f} 分钟")
    
    # 清理临时文件
    if args.keep_temp:
        print(f"\n保留临时文件用于调试: {temp_dir}")
    else:
        print(f"\n清理临时文件...")
        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"  ✓ 已删除临时目录: {temp_dir}")
    
    log_time("程序执行完成", program_start)
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
