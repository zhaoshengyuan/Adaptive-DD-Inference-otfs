#!/usr/bin/env python3
"""
DDIM 步数分析图：
  (a) NMSE vs DDIM Steps（按SNR分曲线）
  (b) NMSE vs 推理时间（精度-效率权衡）
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['TeX Gyre Termes', 'Nimbus Roman', 'Times New Roman']
matplotlib.rcParams['mathtext.fontset'] = 'stix'

# ============================================================
# 数据
# ============================================================
base = '../data/results-last'
steps_list = [1, 2, 3, 4, 5, 10, 15, 20, 25, 50]
snrs = [0, 3, 5, 8, 10]

# NMSE 数据 — 所有速度 (10-120 km/h) 平均
speeds = list(range(10, 121, 10))  # [10, 20, ..., 120]
data_by_steps = {}
for s in steps_list:
    path = f'{base}/results-{s}-steps-seen-best/multidim_results.json'
    with open(path) as f:
        data = json.load(f)
    per_snr = {}
    for snr in snrs:
        # 对所有速度取平均
        vals = [data[f'speed{sp}_snr{snr}']['avg_diffusion'] for sp in speeds]
        per_snr[snr] = np.mean(vals)
    per_snr['overall'] = np.mean([per_snr[snr] for snr in snrs])
    data_by_steps[s] = per_snr

# 推理时间 (ms) — 实测数据 RTX PRO 6000 Blackwell, batch=1, GPU独占
inference_time = {
    1: 10.6, 2: 22.1, 3: 31.5, 4: 43.0, 5: 53.4,
    10: 107.3, 15: 159.7, 20: 212.9, 25: 266.0, 50: 531.9
}
baseline_time = 11.8  # UNet baseline 单次前传

# ============================================================
# 配色
# ============================================================
snr_colors = {0: '#e74c3c', 3: '#e67e22', 5: '#2ecc71', 8: '#3498db', 10: '#9b59b6'}
snr_markers = {0: 'o', 3: 's', 5: '^', 8: 'D', 10: 'v'}

# ============================================================
# Figure: 两张子图并排
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(30, 11))

# ---------- (a) NMSE vs DDIM Steps ----------
for snr in snrs:
    nmse_vals = [data_by_steps[s][snr] for s in steps_list]
    ax1.plot(steps_list, nmse_vals,
             color=snr_colors[snr], marker=snr_markers[snr], markersize=16,
             linewidth=3.2, label=f'SNR = {snr} dB')

# 标注拐点区域
ax1.axvspan(3, 5, alpha=0.10, color='gold', zorder=0)
ax1.annotate('Sweet spot\n(3-5 steps)', xy=(4, -14), fontsize=44,
             ha='center', color='#856404', style='italic')

ax1.set_xscale('log')
ax1.set_xticks(steps_list)
ax1.set_xticklabels([str(s) for s in steps_list], fontsize=36)
ax1.set_xlabel('Number of DDIM Sampling Steps', fontsize=44)
ax1.set_ylabel('NMSE (dB)', fontsize=44)
ax1.set_title('(a) NMSE vs. DDIM Steps (Avg. 10-120 km/h)', fontsize=46)
ax1.legend(fontsize=36, loc='upper right')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylim([-26, 2])
ax1.tick_params(axis='both', labelsize=36)

# ---------- (b) NMSE vs Inference Time ----------
# Overall NMSE
overall_nmse = [data_by_steps[s]['overall'] for s in steps_list]
times = [inference_time[s] for s in steps_list]

ax2.plot(times, overall_nmse, 'o-', color='#2c3e50', linewidth=2.8,
         markersize=12, markerfacecolor='#3498db', markeredgecolor='#2c3e50',
         markeredgewidth=1.5, label='Diffusion (DDIM)', zorder=5)

# 标注每个点的步数（手动调整每个标签位置避免重叠）
label_offsets = {
    1:  (8, 0.6),
    2:  (8, 0.6),
    3:  (-18, 1.2),
    4:  (-18, 0.8),
    5:  (-6, 1.2),
    10: (6, 0.8),
    15: (6, 0.6),
    20: (6, 0.6),
    25: (6, 0.6),
    50: (6, 0.6),
}
for s, t, n in zip(steps_list, times, overall_nmse):
    ox, oy = label_offsets[s]
    ax2.annotate(f'{s}', xy=(t, n), xytext=(ox, oy),
                 textcoords='offset points', fontsize=36, color='#2c3e50',
                 fontweight='bold')

# 标注推荐区域 (5步)
ax2.scatter([inference_time[5]], [data_by_steps[5]['overall']],
            s=200, facecolors='none', edgecolors='#27ae60', linewidths=2.5,
            zorder=10)
ax2.annotate('Recommended\n(T=5, 53 ms)',
             xy=(inference_time[5], data_by_steps[5]['overall']),
             xytext=(250, -10), fontsize=40, color='#27ae60', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#27ae60', lw=2.0))

ax2.set_xlabel('Inference Time per Sample (ms)', fontsize=44)
ax2.set_ylabel('NMSE (dB)', fontsize=44)
ax2.set_title('(b) Accuracy-Efficiency Tradeoff (Avg. 10-120 km/h)', fontsize=46)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_ylim([-26, -2])
ax2.set_xlim([-10, 560])
ax2.tick_params(axis='both', labelsize=36)

plt.tight_layout(pad=3.0, w_pad=4.0)
fig.subplots_adjust(top=0.88, bottom=0.12)
out_path = '../data/results-last/ddim_steps_analysis.png'
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
print(f'Saved: {out_path}')
print(f'Saved: {out_path.replace(".png", ".pdf")}')

# ============================================================
# 额外：per-SNR 精度 vs 时间 (补充图，可选)
# ============================================================
fig2, ax3 = plt.subplots(figsize=(14, 9))
for snr in snrs:
    nmse_vals = [data_by_steps[s][snr] for s in steps_list]
    t_vals = [inference_time[s] for s in steps_list]
    ax3.plot(t_vals, nmse_vals, color=snr_colors[snr], marker=snr_markers[snr],
             markersize=12, linewidth=2.8, label=f'SNR = {snr} dB')

ax3.set_xlabel('Inference Time per Sample (ms)', fontsize=44)
ax3.set_ylabel('NMSE (dB)', fontsize=44)
ax3.set_title('DDIM: Accuracy vs. Inference Time (Avg. 10-120 km/h)', fontsize=46)
ax3.legend(fontsize=36)
ax3.tick_params(axis='both', labelsize=36)
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.set_ylim([-26, 2])
ax3.set_xlim([-10, 560])

plt.tight_layout()
out_path2 = '../data/results-last/ddim_time_vs_nmse_per_snr.png'
plt.savefig(out_path2, dpi=300, bbox_inches='tight')
plt.savefig(out_path2.replace('.png', '.pdf'), bbox_inches='tight')
print(f'Saved: {out_path2}')

# ============================================================
# 打印精确数据表（方便论文引用）
# ============================================================
print('\n=== 精确数据表 ===')
print(f'{"Steps":>5} | {"Time(ms)":>8} | {"SNR=0":>7} | {"SNR=3":>7} | {"SNR=5":>7} | {"SNR=8":>7} | {"SNR=10":>7} | {"Overall":>8}')
print('-' * 75)
for s in steps_list:
    d = data_by_steps[s]
    print(f'{s:>5} | {inference_time[s]:>8.1f} | {d[0]:>7.2f} | {d[3]:>7.2f} | {d[5]:>7.2f} | {d[8]:>7.2f} | {d[10]:>7.2f} | {d["overall"]:>8.2f}')
