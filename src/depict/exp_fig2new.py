import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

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
model_sizes = ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-4B', 'Qwen3-8B']
vanilla_hit = [14.4, 35.7, 42.6, 53.5]
proposed_hit = [56.6, 67.4, 78.1, 84.5]
improvement_hit = [293.0, 88.8, 83.3, 57.9]  # Percentage improvement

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

# Create F1 distribution data
vanilla_f1_dist = {
    'Qwen3-0.6B': np.array(vanilla_f1_0_6B),
    'Qwen3-1.7B': np.array(vanilla_f1_1_7B),
    'Qwen3-4B': np.array(vanilla_f1_4B),
    'Qwen3-8B': np.array(vanilla_f1_8B)
}
proposed_f1_dist = {
    'Qwen3-0.6B': np.array(proposed_f1_0_6B),
    'Qwen3-1.7B': np.array(proposed_f1_1_7B),
    'Qwen3-4B': np.array(proposed_f1_4B),
    'Qwen3-8B': np.array(proposed_f1_8B)
}

# =============================================
# Figure 1: Hit@1 Performance Comparison (Bar plot)
# =============================================
plt.figure(figsize=(5, 4))
x = np.arange(len(model_sizes))
width = 0.3

# Create bars
rects1 = plt.bar(x - width/2, vanilla_hit, width,
                 label='Vanilla', color='#F9BEBB',
                 edgecolor='black', linewidth=0.75)
rects2 = plt.bar(x + width/2, proposed_hit, width,
                 label='Proposed', color='#89C9C8',
                 edgecolor='black', linewidth=0.75)

# Configure plot
plt.title('Hit@1 Performance Comparison', fontsize=11)
plt.ylabel('Score (%)', fontsize=10)
plt.xticks(x, model_sizes, fontsize=10)
plt.xlabel('Model', fontsize=10)
plt.ylim(0, 99)
plt.legend(loc='upper left', fontsize=9)

# Add improvement percentages
for i, rect in enumerate(rects2):
    height = rect.get_height()
    plt.annotate(f'+{improvement_hit[i]}%',
                 xy=(rect.get_x() + rect.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9)

# Set font for all text elements
for item in ([plt.gca().title, plt.gca().xaxis.label, plt.gca().yaxis.label] +
             plt.gca().get_xticklabels() + plt.gca().get_yticklabels()):
    item.set_fontname(plt.rcParams['font.family'])

plt.tight_layout()
plt.savefig('exp_fig2a.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.close()

# =============================================
# Figure 2: F1 Score Distribution (Box plot) - UPDATED
# =============================================
# Define consistent colors and legend style
colors = {
    'Vanilla': '#F9BEBB',
    'Proposed': '#89C9C8'
}

# Prepare data
vanilla_data = [vanilla_f1_dist[model] for model in model_sizes]
proposed_data = [proposed_f1_dist[model] for model in model_sizes]

# Set positions - 让同一个模型的两个盒子直接贴住，无空隙，但保持与第一张图相同的X轴间距
box_width = 0.4  # 增加盒子宽度
x_spacing = 1.3  # 与第一张图的np.arange()间距保持一致
x_positions = np.arange(len(model_sizes)) * x_spacing
positions_vanilla = x_positions - box_width/2
positions_proposed = x_positions + box_width/2

fig, ax = plt.subplots(figsize=(5, 4))

# Plot Vanilla - 使盒子更粗，边框更细
bp1 = ax.boxplot(
    vanilla_data,
    positions=positions_vanilla,
    widths=box_width,  # 使用更大的宽度
    patch_artist=True,
    boxprops=dict(facecolor=colors['Vanilla'], color='black', linewidth=0.5),  # 更细的边框
    medianprops=dict(color='black', linewidth=0.5),
    whiskerprops=dict(color='black', linewidth=0.5),
    capprops=dict(color='black', linewidth=0.5),
    flierprops=dict(marker='o', markersize=3, linestyle='none',
                    markerfacecolor=colors['Vanilla'], markeredgecolor='black', markeredgewidth=0.5)
)

# Plot Proposed - 使盒子更粗，边框更细
bp2 = ax.boxplot(
    proposed_data,
    positions=positions_proposed,
    widths=box_width,  # 使用更大的宽度
    patch_artist=True,
    boxprops=dict(facecolor=colors['Proposed'], color='black', linewidth=0.5),  # 更细的边框
    medianprops=dict(color='black', linewidth=0.5),
    whiskerprops=dict(color='black', linewidth=0.5),
    capprops=dict(color='black', linewidth=0.5),
    flierprops=dict(marker='o', markersize=3, linestyle='none',
                    markerfacecolor=colors['Proposed'], markeredgecolor='black', markeredgewidth=0.5)
)

# Configure axes
ax.set_xticks(x_positions)  # 使用与第一张图相同的X轴刻度位置
ax.set_xticklabels(model_sizes, fontsize=10)
ax.set_xlabel('Model', fontsize=10)
ax.set_ylabel('Score (%)', fontsize=10)
ax.set_title('F1 Score Distribution', fontsize=11)
ax.set_ylim(0, 120)
ax.set_yticks(range(0, 101, 20))

# Create legend with same style as first figure
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=colors['Vanilla'], edgecolor='black', label='Vanilla'),
    Patch(facecolor=colors['Proposed'], edgecolor='black', label='Proposed')
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

# Add median annotations
for i in range(len(model_sizes)):
    median = np.median(proposed_data[i])
    ax.text(positions_proposed[i], median + 1.5, f'{median:.1f}',
            ha='center', va='bottom', fontweight='bold', color='black', fontsize=9)

# Set font for all text elements
for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
             ax.get_xticklabels() + ax.get_yticklabels()):
    item.set_fontname(plt.rcParams['font.family'])

plt.tight_layout()
plt.savefig('exp_fig2b.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.close()
