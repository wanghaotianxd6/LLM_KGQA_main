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
    font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
    font_manager.fontManager.addfont(font_path)
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['mathtext.fontset'] = 'stix'
except Exception:
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'Liberation Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

# =============================================
# Data Configuration
# =============================================
model_sizes = ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-4B', 'Qwen3-8B']
vanilla_hit = [14.4, 35.7, 42.6, 53.5]
proposed_hit = [56.6, 67.4, 78.1, 84.5]

# Assuming vanilla_f1_dist and proposed_f1_dist are preloaded dicts
# with arrays of F1 percentages for each model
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

# Compute median F1 for each model
median_vanilla = [np.median(vanilla_f1_dist[m]) for m in model_sizes]
median_proposed = [np.median(proposed_f1_dist[m]) for m in model_sizes]

# =============================================
# Improved Combined Visualization
# =============================================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Panel (a): Hit@1 and Median F1 Line Plot
ax1 = axes[0]
x = np.arange(len(model_sizes))
ax1.plot(x, vanilla_hit, marker='o', label='Hit@1 Vanilla')
ax1.plot(x, proposed_hit, marker='o', label='Hit@1 Proposed')
ax1.plot(x, median_vanilla, marker='s', linestyle='--', label='Median F1 Vanilla')
ax1.plot(x, median_proposed, marker='s', linestyle='--', label='Median F1 Proposed')
ax1.set_xticks(x)
ax1.set_xticklabels(model_sizes)
ax1.set_ylabel('Score (%)')
ax1.set_xlabel('Model')
ax1.set_title('Hit@1 and Median F1 across Models', fontsize=11)
ax1.legend(fontsize=8)

# Panel (b): F1 Distribution with Violin & Swarm
ax2 = axes[1]
# Prepare DataFrame for seaborn
records = []
for m in model_sizes:
    for val in vanilla_f1_dist[m]:
        records.append({'Model': m, 'F1': val, 'Method': 'Vanilla'})
    for val in proposed_f1_dist[m]:
        records.append({'Model': m, 'F1': val, 'Method': 'Proposed'})
df = pd.DataFrame(records)

sns.violinplot(x='Model', y='F1', hue='Method', data=df,
               split=True, inner=None, ax=ax2)
sns.swarmplot(x='Model', y='F1', hue='Method', data=df,
              dodge=True, size=2, ax=ax2)
ax2.set_title('F1 Distribution by Model and Method', fontsize=11)
ax2.set_ylabel('F1 (%)')
ax2.set_xlabel('Model')
# Adjust legend to avoid duplicate entries
handles, labels = ax2.get_legend_handles_labels()
unique = dict(zip(labels, handles))
ax2.legend(unique.values(), unique.keys(), title='Method', fontsize=8)

# Apply consistent font
for ax in axes:
    for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
                 ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_fontname(plt.rcParams['font.family'])

plt.tight_layout()
plt.savefig('exp_combined.pdf', dpi=300, bbox_inches='tight')
plt.show()
