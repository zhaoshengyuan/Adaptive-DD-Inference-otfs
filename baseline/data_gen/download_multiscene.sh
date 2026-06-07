#!/bin/bash
# ============================================================================
# DeepMIMO多场景下载脚本
# ============================================================================
# 
# 需要下载的5个室外城市场景（DeepMIMO v3）：
#   训练场景（4个）：city_1_losangeles, city_2_chicago, city_3_houston, city_4_phoenix
#   测试场景（1个）：city_0_newyork
#
# 使用方法：
#   1. 手动从DeepMIMO网站下载场景文件
#   2. 将下载的zip文件放到本目录
#   3. 运行此脚本解压
#
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCENARIO_DIR="${SCRIPT_DIR}/Raytracing_scenarios"

echo "=============================================="
echo "DeepMIMO 多场景下载指南"
echo "=============================================="
echo ""
echo "目标目录: ${SCENARIO_DIR}"
echo ""

# 创建场景目录
mkdir -p "${SCENARIO_DIR}"

# 定义需要的场景
TRAIN_SCENARIOS=(
    "city_1_losangeles"
    "city_2_chicago"
    "city_3_houston"
    "city_4_phoenix"
)

TEST_SCENARIOS=(
    "city_0_newyork"
)

echo "需要的训练场景（4个）："
for scen in "${TRAIN_SCENARIOS[@]}"; do
    if [ -d "${SCENARIO_DIR}/${scen}" ] && [ -f "${SCENARIO_DIR}/${scen}/${scen}.params.mat" ]; then
        echo "  ✓ ${scen} (已存在)"
    else
        echo "  ✗ ${scen} (需要下载)"
    fi
done

echo ""
echo "需要的测试场景（1个）："
for scen in "${TEST_SCENARIOS[@]}"; do
    if [ -d "${SCENARIO_DIR}/${scen}" ] && [ -f "${SCENARIO_DIR}/${scen}/${scen}.params.mat" ]; then
        echo "  ✓ ${scen} (已存在)"
    else
        echo "  ✗ ${scen} (需要下载)"
    fi
done

echo ""
echo "=============================================="
echo "下载步骤"
echo "=============================================="
echo ""
echo "【方法1】使用Python自动下载（推荐）"
echo "  运行: python download_multiscene.py"
echo ""
echo "【方法2】手动下载"
echo ""
echo "  步骤1: 访问 https://deepmimo.net/scenarios/"
echo ""
echo "  步骤2: 搜索并下载以下场景（选择3.5GHz版本）："
echo "    - city_18_denver_3p5    (丹佛)"
echo "    - city_15_sandiego_3p5  (圣地亚哥)"
echo "    - city_12_fortworth_3p5 (沃思堡)"
echo "    - asu_campus_3p5        (ASU校园)"
echo ""
echo "  步骤3: 将下载的zip文件放到: ${SCRIPT_DIR}"
echo ""
echo "  步骤4: 运行以下命令解压："
echo "    cd ${SCRIPT_DIR}"
echo "    for f in *.zip; do unzip -o \"\$f\" -d Raytracing_scenarios/; done"
echo ""
echo "=============================================="

# 检查是否有待解压的zip文件
ZIP_FILES=(${SCRIPT_DIR}/*.zip)
if [ -f "${ZIP_FILES[0]}" ]; then
    echo ""
    echo "发现zip文件，是否解压？(y/n)"
    read -r answer
    if [ "$answer" = "y" ]; then
        for f in ${SCRIPT_DIR}/*.zip; do
            echo "解压: $f"
            unzip -o "$f" -d "${SCENARIO_DIR}/"
        done
        echo "解压完成！"
    fi
fi

echo ""
echo "验证场景..."
echo ""

ALL_OK=true
for scen in "${TRAIN_SCENARIOS[@]}" "${TEST_SCENARIOS[@]}"; do
    if [ -d "${SCENARIO_DIR}/${scen}" ] && [ -f "${SCENARIO_DIR}/${scen}/${scen}.params.mat" ]; then
        echo "  ✓ ${scen}"
    else
        echo "  ✗ ${scen} - 缺失"
        ALL_OK=false
    fi
done

echo ""
if [ "$ALL_OK" = true ]; then
    echo "✓ 所有场景已就绪！可以开始生成数据。"
    echo "  运行: python generate_multiscene_data.py"
else
    echo "✗ 部分场景缺失，请按上述步骤下载。"
fi
