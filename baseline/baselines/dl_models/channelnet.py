"""
ChannelNet: 基于图像超分辨率的信道估计网络

参考论文: Soltani et al., "Deep Learning-Based Channel Estimation", 2019
GitHub: https://github.com/Mehran-Soltani/ChannelNet

核心思想:
1. SRCNN: 将稀疏导频位置的LS估计插值到全部子载波 (超分辨率)
2. DnCNN: 去除LS估计中的噪声 (去噪)

适配OTFS场景:
- 输入: H_ls [batch, 2, 4, 4, 64, 128] (实部+虚部, Rx, Tx, Doppler, Delay)
- 输出: H_est [batch, 2, 4, 4, 64, 128]
- 由于OTFS场景导频已覆盖全域，主要使用DnCNN去噪部分
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class SRCNN(nn.Module):
    """
    Super-Resolution CNN
    用于将低分辨率信道估计放大到高分辨率
    
    在OTFS全导频场景下，此模块主要起特征提取作用
    """
    
    def __init__(
        self, 
        in_channels: int = 2,
        channels: List[int] = [64, 32, 2],
        kernels: List[int] = [9, 1, 5]
    ):
        super().__init__()
        
        layers = []
        prev_ch = in_channels
        
        for i, (ch, k) in enumerate(zip(channels, kernels)):
            layers.append(nn.Conv2d(prev_ch, ch, kernel_size=k, padding=k//2))
            if i < len(channels) - 1:
                layers.append(nn.ReLU(inplace=True))
            prev_ch = ch
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DnCNN(nn.Module):
    """
    Denoising CNN
    用于去除信道估计中的噪声
    
    结构: Conv -> [Conv+LeakyReLU] x (depth-2) -> Conv
    使用残差学习: 学习噪声，最后用输入减去噪声
    
    修复:
    - 减少深度到9层避免梯度消失
    - 使用LeakyReLU避免死神经元
    - 添加中间残差连接提升梯度流
    - 使用Kaiming初始化
    """
    
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        num_features: int = 64,
        depth: int = 9,  # 减少深度避免梯度消失
        kernel_size: int = 3
    ):
        super().__init__()
        
        self.depth = depth
        padding = kernel_size // 2
        
        # 第一层: Conv + LeakyReLU
        self.first = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size, padding=padding),
            nn.LeakyReLU(0.1, inplace=True)
        )
        
        # 中间层: Conv + LeakyReLU
        # 每3层添加一个残差连接
        self.middle = nn.ModuleList()
        self.num_blocks = (depth - 2) // 3
        self.layers_per_block = 3
        
        for block_idx in range(self.num_blocks):
            block_layers = nn.ModuleList()
            for _ in range(self.layers_per_block):
                block_layers.append(nn.Sequential(
                    nn.Conv2d(num_features, num_features, kernel_size, padding=padding),
                    nn.LeakyReLU(0.1, inplace=True)
                ))
            self.middle.append(block_layers)
        
        # 剩余层
        self.remaining = nn.ModuleList()
        remaining_layers = (depth - 2) % 3
        for _ in range(remaining_layers):
            self.remaining.append(nn.Sequential(
                nn.Conv2d(num_features, num_features, kernel_size, padding=padding),
                nn.LeakyReLU(0.1, inplace=True)
            ))
        
        # 最后一层: Conv
        self.last = nn.Conv2d(num_features, out_channels, kernel_size, padding=padding)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu', a=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # 最后一层使用小初始化（残差学习：初始残差接近0）
        nn.init.xavier_uniform_(self.last.weight, gain=0.01)
        
        nn.init.zeros_(self.last.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 保存输入用于全局残差连接
        identity = x
        
        # 第一层
        out = self.first(x)
        
        # 中间层（带局部残差连接）
        for block in self.middle:
            block_input = out
            for layer in block:
                out = layer(out)
            out = out + block_input  # 局部残差连接
        
        # 剩余层
        for layer in self.remaining:
            out = layer(out)
        
        # 最后一层
        residual = self.last(out)
        
        # 全局残差学习: 输出 = 输入 + 残差 (网络学习 residual = H_clean - H_ls)
        return identity + residual


class ChannelNet(nn.Module):
    """
    ChannelNet: SRCNN + DnCNN 级联网络
    
    对于OTFS全导频场景:
    - 由于导频已覆盖整个时延-多普勒域，不需要插值
    - 主要使用DnCNN进行去噪
    - SRCNN作为可选的特征预处理模块
    
    输入: H_ls [batch, 2, n_rx, n_tx, n_doppler, n_delay]
    输出: H_est [batch, 2, n_rx, n_tx, n_doppler, n_delay]
    """
    
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        srcnn_channels: List[int] = [64, 32, 2],
        srcnn_kernels: List[int] = [9, 1, 5],
        dncnn_features: int = 64,
        dncnn_depth: int = 17,
        use_srcnn: bool = False  # OTFS全导频场景默认不使用SRCNN
    ):
        super().__init__()
        
        self.use_srcnn = use_srcnn
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # SRCNN (可选)
        if use_srcnn:
            self.srcnn = SRCNN(in_channels, srcnn_channels, srcnn_kernels)
            dncnn_in = srcnn_channels[-1]
        else:
            self.srcnn = None
            dncnn_in = in_channels
        
        # DnCNN (主要去噪模块)
        self.dncnn = DnCNN(
            in_channels=dncnn_in,
            out_channels=out_channels,
            num_features=dncnn_features,
            depth=dncnn_depth
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: [batch, 2, n_rx, n_tx, n_doppler, n_delay] 或展平的 [batch, 2, H, W]
        
        Returns:
            [batch, 2, n_rx, n_tx, n_doppler, n_delay] 或 [batch, 2, H, W]
        """
        original_shape = x.shape
        
        # 如果是6D输入，展平为4D进行处理
        if len(original_shape) == 6:
            batch, ch, n_rx, n_tx, n_doppler, n_delay = original_shape
            # 先permute再view，确保数据顺序正确
            # [B, Ch, Rx, Tx, D, T] -> [B, Rx, Tx, Ch, D, T] -> [B*Rx*Tx, Ch, D, T]
            x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
            x = x.view(batch * n_rx * n_tx, ch, n_doppler, n_delay)
        
        # SRCNN (可选)
        if self.use_srcnn and self.srcnn is not None:
            x = self.srcnn(x)
        
        # DnCNN
        x = self.dncnn(x)
        
        # 恢复原始形状
        if len(original_shape) == 6:
            # [B*Rx*Tx, Ch, D, T] -> [B, Rx, Tx, Ch, D, T] -> [B, Ch, Rx, Tx, D, T]
            x = x.view(batch, n_rx, n_tx, self.out_channels, n_doppler, n_delay)
            x = x.permute(0, 3, 1, 2, 4, 5).contiguous()
        
        return x


class ChannelNetEstimator:
    """
    ChannelNet估计器包装类
    用于与评估框架集成
    """
    
    def __init__(
        self, 
        checkpoint_path: str,
        device: str = 'cuda'
    ):
        self.device = device
        
        # 加载权重
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # 从checkpoint读取模型配置（兼容不同训练配置）
        saved_config = checkpoint.get('config', {})
        dncnn_features = saved_config.get('dncnn_features', 64)
        dncnn_depth = saved_config.get('dncnn_depth', 17)
        use_srcnn = saved_config.get('use_srcnn', False)
        
        # 加载模型
        self.model = ChannelNet(
            in_channels=2,
            out_channels=2,
            dncnn_features=dncnn_features,
            dncnn_depth=dncnn_depth,
            use_srcnn=use_srcnn
        ).to(device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        print(f"  ChannelNet配置: dncnn_features={dncnn_features}, dncnn_depth={dncnn_depth}")
    
    @torch.no_grad()
    def estimate(self, H_ls: torch.Tensor, snr_db: float = None) -> torch.Tensor:
        """
        信道估计
        
        Args:
            H_ls: [batch, n_rx, n_tx, n_doppler, n_delay] complex64
            snr_db: SNR (未使用，保持接口一致)
        
        Returns:
            H_est: [batch, n_rx, n_tx, n_doppler, n_delay] complex64
        """
        # 转换为实部虚部分离的格式
        H_ls_real = torch.stack([H_ls.real, H_ls.imag], dim=1).float()
        H_ls_real = H_ls_real.to(self.device)
        
        # 前向传播
        H_est_real = self.model(H_ls_real)
        
        # 转回复数格式
        H_est = torch.complex(H_est_real[:, 0], H_est_real[:, 1])
        
        return H_est


if __name__ == '__main__':
    # 测试
    print("Testing ChannelNet...")
    
    # 创建模型
    model = ChannelNet(in_channels=2, out_channels=2, use_srcnn=False)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试输入
    batch_size = 4
    x = torch.randn(batch_size, 2, 4, 4, 64, 128)  # [batch, 2, rx, tx, doppler, delay]
    
    # 前向传播
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    assert x.shape == y.shape, "Shape mismatch!"
    print("✓ ChannelNet test passed!")
