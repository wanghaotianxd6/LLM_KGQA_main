import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Patch

# =============================================
# Font Configuration (Times New Roman)
# =============================================
try:
    # Method 1: Try to find and use Times New Roman directly
    font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
    font_manager.fontManager.addfont(font_path)
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix'

    # Verify the font is loaded
    if 'Times New Roman' not in font_manager.fontManager.get_font_names():
        raise RuntimeError("Times New Roman not found in font manager")
except Exception as e:
    print(f"Times New Roman configuration failed: {e}")
    # Fallback to serif font with Times New Roman as preferred
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    print("Using fallback serif font configuration")

# =============================================
# Data Configuration
# =============================================
model_sizes = ['0.6B', '1.7B', '4B', '8B']
vanilla_name = ['Vanilla Qwen3-0.6B', 'Vanilla Qwen3-1.7B', 'Vanilla Qwen3-4B', 'Vanilla Qwen3-8B']
proposed_name = ['Proposed-1', 'Proposed-2', 'Proposed-3', 'Proposed-4']


# Load F1 data function
def load_f1_data(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            f1 = min(item['f1'], 1.0)  # Ensure f1 <= 1.0
            data.append({'f1': f1 * 100})  # Convert to percentage
    return [item['f1'] for item in data]

# Load actual data (replace with your actual file paths)
vanilla_f1_0_6B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-0.6B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')
vanilla_f1_1_7B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-1.7B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')
vanilla_f1_4B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-4B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')
vanilla_f1_8B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-8B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')

proposed_f1_0_6B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-0.6B-250610+M-kgqa-Qwen3-0.6B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')
proposed_f1_1_7B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-1.7B-250610+M-kgqa-Qwen3-1.7B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')
proposed_f1_4B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-4B-250610+M-kgqa-Qwen3-4B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')
proposed_f1_8B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-8B-250610+M-kgqa-Qwen3-8B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')
vanilla_f1_dist = {
    '0.6B': np.array(vanilla_f1_0_6B),
    '1.7B': np.array(vanilla_f1_1_7B),
    '4B': np.array(vanilla_f1_4B),
    '8B': np.array(vanilla_f1_8B)
}
proposed_f1_dist = {
    '0.6B': np.array(proposed_f1_0_6B),
    '1.7B': np.array(proposed_f1_1_7B),
    '4B': np.array(proposed_f1_4B),
    '8B': np.array(proposed_f1_8B)
}

# =============================================
# Plot Configuration
# =============================================
vanilla_colors = ['#f1cdbe', '#e2b8a6', '#e0a78d', '#e09676']
proposed_colors = ['#b7ded7', '#9cd4c7', '#83caba', '#6bc2af']

box_width = 0.4
x_spacing = 1.3
x_positions = np.arange(len(model_sizes)) * x_spacing
positions_vanilla = x_positions - box_width / 2
positions_proposed = x_positions + box_width / 2

fig, ax = plt.subplots(figsize=(3.5, 3))

# Vanilla boxes
for i, size in enumerate(model_sizes):
    bp = ax.boxplot(
        [vanilla_f1_dist[size]],
        positions=[positions_vanilla[i]],
        widths=box_width,
        patch_artist=True,
        boxprops=dict(facecolor=vanilla_colors[i], color='black', linewidth=0.5),
        medianprops=dict(color='black', linewidth=0.5),
        whiskerprops=dict(color='black', linewidth=0.5),
        capprops=dict(color='black', linewidth=0.5),
        flierprops=dict(marker='o', markersize=3, linestyle='none',
                        markerfacecolor=vanilla_colors[i], markeredgecolor='black', markeredgewidth=0.5)
    )

# Proposed boxes
for i, size in enumerate(model_sizes):
    bp = ax.boxplot(
        [proposed_f1_dist[size]],
        positions=[positions_proposed[i]],
        widths=box_width,
        patch_artist=True,
        boxprops=dict(facecolor=proposed_colors[i], color='black', linewidth=0.5),
        medianprops=dict(color='black', linewidth=0.5),
        whiskerprops=dict(color='black', linewidth=0.5),
        capprops=dict(color='black', linewidth=0.5),
        flierprops=dict(marker='o', markersize=3, linestyle='none',
                        markerfacecolor=proposed_colors[i], markeredgecolor='black', markeredgewidth=0.5)
    )

# Axes
ax.set_xticks(x_positions)
ax.set_xticklabels(model_sizes, fontsize=9)
ax.set_xlabel('Model', fontsize=9)
ax.set_ylabel('Score (%)', fontsize=9)
ax.set_ylim(0, 102)
ax.set_yticks(range(0, 101, 20))

# 图例：左边 Vanilla，右边 Proposed
legend_elements = []
for i in range(len(model_sizes)):
    legend_elements.append(Patch(facecolor=vanilla_colors[i], edgecolor='black',
                                 linewidth=0.5, label=vanilla_name[i]))
for i in range(len(model_sizes)):
    legend_elements.append(Patch(facecolor=proposed_colors[i], edgecolor='black',
                                 linewidth=0.5, label=proposed_name[i]))

# 上方 legend 设置
fig.subplots_adjust(top=0.6)
ax.legend(handles=legend_elements,
          loc='upper center',
          bbox_to_anchor=(0.5, 1.45),
          ncol=2,
          fontsize=7,
          columnspacing=1.5)

# 添加 Proposed 中位数标签
for i in range(len(model_sizes)):
    median = np.median(proposed_f1_dist[model_sizes[i]])
    ax.text(positions_proposed[i], median + 1.5, f'{median:.1f}',
            ha='center', va='bottom', fontweight='bold', color='black', fontsize=7)

# 字体设置
for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
             ax.get_xticklabels() + ax.get_yticklabels()):
    item.set_fontname(plt.rcParams['font.family'])

plt.tight_layout()
plt.savefig('fig5b.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.close()
