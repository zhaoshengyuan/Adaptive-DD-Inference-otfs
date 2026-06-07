"""
深度学习基线模型
- ChannelNet: SRCNN + DnCNN 双网络架构
"""

from .channelnet import ChannelNet, SRCNN, DnCNN

__all__ = ['ChannelNet', 'SRCNN', 'DnCNN']
