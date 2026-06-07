#!/usr/bin/env python3
"""
DeepMIMO多场景自动下载脚本
===========================

下载5个室外城市场景用于多场景训练（DeepMIMO v3）：
- 训练场景（4个）：city_1_losangeles, city_2_chicago, city_3_houston, city_4_phoenix
- 测试场景（1个）：city_0_newyork

使用方法：
    python download_multiscene.py
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from tqdm import tqdm

# 场景配置
TRAIN_SCENARIOS = [
    'city_1_losangeles',        # 洛杉矶
    'city_2_chicago',           # 芒加哥
    'city_3_houston',           # 休斯顿
    'city_4_phoenix',           # 凤凰城
]

TEST_SCENARIOS = [
    'city_0_newyork',           # 纽约 (测试场景)
]

SCENARIO_DIR = Path(__file__).parent / 'Raytracing_scenarios'


def check_scenario_exists(scenario: str) -> bool:
    """检查场景是否已下载（DeepMIMO v3格式）"""
    scenario_path = SCENARIO_DIR / scenario
    # v3格式使用 params.mat 而不是 场景名.params.mat
    params_file = scenario_path / "params.mat"
    return params_file.exists()


def download_with_deepmimo_v4(scenario: str) -> bool:
    """使用DeepMIMO v4下载场景"""
    try:
        import deepmimo as dm
        print(f"  使用DeepMIMO v4下载: {scenario}")
        dm.download(scenario, path=str(SCENARIO_DIR))
        return True
    except ImportError:
        return False
    except Exception as e:
        print(f"  DeepMIMO v4下载失败: {e}")
        return False


def print_manual_download_instructions():
    """打印手动下载指引"""
    print("\n" + "="*70)
    print("手动下载指引")
    print("="*70)
    print("""
DeepMIMO场景需要从官网手动下载。

【步骤1】访问DeepMIMO场景页面
   https://deepmimo.net/scenarios/

【步骤2】在搜索框中搜索并下载以下场景（选择3.5GHz版本）：

   训练场景（4个城市）：
   ┌─────────────────────────────┬────────────────────────────────────────────┐
   │ 场景名                       │ 搜索关键词                                  │
   ├─────────────────────────────┼────────────────────────────────────────────┤
   │ city_0_newyork_3p5          │ newyork 或 city_0                          │
   │ city_4_phoenix_3p5          │ phoenix 或 city_4                          │
   │ city_8_dallas_3p5           │ dallas 或 city_8                           │
   │ city_12_fortworth_3p5       │ fortworth 或 city_12                       │
   └─────────────────────────────┴────────────────────────────────────────────┘
   
   测试场景（1个城市）：
   ┌─────────────────────────────┬────────────────────────────────────────────┐
   │ city_18_denver_3p5          │ denver 或 city_18                          │
   └─────────────────────────────┴────────────────────────────────────────────┘

【步骤3】下载后解压到以下目录：
   {}

【步骤4】确保目录结构如下：
   Raytracing_scenarios/
   ├── city_0_newyork_3p5/
   │   └── city_0_newyork_3p5.params.mat
   ├── city_4_phoenix_3p5/
   │   └── city_4_phoenix_3p5.params.mat
   ├── city_8_dallas_3p5/
   │   └── city_8_dallas_3p5.params.mat
   ├── city_12_fortworth_3p5/
   │   └── city_12_fortworth_3p5.params.mat
   └── city_18_denver_3p5/
       └── city_18_denver_3p5.params.mat

【步骤5】重新运行此脚本验证
   python download_multiscene.py
""".format(SCENARIO_DIR.absolute()))
    print("="*70)


def main():
    print("="*70)
    print("DeepMIMO 多场景下载工具")
    print("="*70)
    
    # 创建目录
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    
    # 检查现有场景
    print("\n检查场景状态...")
    print("-"*50)
    
    missing_train = []
    missing_test = []
    
    print("\n训练场景（4个）：")
    for scen in TRAIN_SCENARIOS:
        if check_scenario_exists(scen):
            print(f"  ✓ {scen}")
        else:
            print(f"  ✗ {scen} (需要下载)")
            missing_train.append(scen)
    
    print("\n测试场景（1个）：")
    for scen in TEST_SCENARIOS:
        if check_scenario_exists(scen):
            print(f"  ✓ {scen}")
        else:
            print(f"  ✗ {scen} (需要下载)")
            missing_test.append(scen)
    
    all_missing = missing_train + missing_test
    
    if not all_missing:
        print("\n" + "="*70)
        print("✓ 所有场景已就绪！")
        print("="*70)
        print("\n可以开始生成多场景数据：")
        print("  python generate_multiscene_data.py")
        return 0
    
    print(f"\n需要下载 {len(all_missing)} 个场景...")
    
    # 尝试使用DeepMIMO v4自动下载
    print("\n尝试自动下载...")
    downloaded = []
    failed = []
    
    for scen in all_missing:
        success = download_with_deepmimo_v4(scen)
        if success and check_scenario_exists(scen):
            downloaded.append(scen)
            print(f"  ✓ {scen} 下载成功")
        else:
            failed.append(scen)
            print(f"  ✗ {scen} 下载失败")
    
    # 报告结果
    print("\n" + "="*70)
    print("下载结果")
    print("="*70)
    
    if downloaded:
        print(f"\n成功下载 {len(downloaded)} 个场景：")
        for scen in downloaded:
            print(f"  ✓ {scen}")
    
    if failed:
        print(f"\n需要手动下载 {len(failed)} 个场景：")
        for scen in failed:
            print(f"  ✗ {scen}")
        print_manual_download_instructions()
        return 1
    
    print("\n✓ 所有场景已就绪！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
