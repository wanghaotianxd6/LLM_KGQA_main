import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set global font to Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'  # For mathematical symbols

# 数据配置
model_sizes = ['Qwen3-0.6B', 'Qwen3-1.7B', 'Qwen3-4B']
vanilla_hit = [14.4, 35.7, 42.6]
proposed_hit = [56.6, 67.4, 78.1]
improvement_hit = [293.0, 88.8, 83.3]  # 百分比提升

# 1. 加载实际F1数据函数
def load_f1_data(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            f1 = min(item['f1'], 1.0)  # 确保 f1 <= 1.0
            data.append({'f1': f1})  # 替换原数据
    return [item['f1'] * 100 for item in data]

# 2. 加载实际数据 (替换为你的实际文件路径)
vanilla_f1_0_6B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-0.6B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')
vanilla_f1_1_7B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-1.7B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')
vanilla_f1_4B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250528+R-no_rule+M-Qwen3-4B+test/no_rule/detailed_eval_result_final_id_f1.jsonl')

proposed_f1_0_6B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-0.6B-250610+M-kgqa-Qwen3-0.6B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')
proposed_f1_1_7B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-1.7B-250610+M-kgqa-Qwen3-1.7B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')
proposed_f1_4B = load_f1_data('/home/lx/kgqa_results/QA/webqsp/250611+R-kgqa-Qwen3-4B-250610+M-kgqa-Qwen3-4B-250610+test/predictions_3_False.jsonl/detailed_eval_result_final_id_f1.jsonl')

# 3. 创建F1分布数据 (保留其他模型的模拟数据)
# 填充模拟数据到相同长度
vanilla_f1_dist = {
    'Qwen3-0.6B': np.array(vanilla_f1_0_6B),
    'Qwen3-1.7B': np.array(vanilla_f1_1_7B),
    'Qwen3-4B': np.array(vanilla_f1_4B)
}
proposed_f1_dist = {
    'Qwen3-0.6B': np.array(proposed_f1_0_6B),
    'Qwen3-1.7B': np.array(proposed_f1_1_7B),
    'Qwen3-4B': np.array(proposed_f1_4B)
}

# 4. 创建DataFrame用于箱线图
df_vanilla = pd.DataFrame(vanilla_f1_dist).melt(var_name='Model', value_name='F1')
df_vanilla['Type'] = 'Vanilla'
df_proposed = pd.DataFrame(proposed_f1_dist).melt(var_name='Model', value_name='F1')
df_proposed['Type'] = 'Proposed'
df_f1 = pd.concat([df_vanilla, df_proposed])

# =============================================
# Figure 1: Hit@1 Performance Comparison (Bar plot)
# =============================================
plt.figure(figsize=(5, 4))
x = np.arange(len(model_sizes))
width = 0.4
rects1 = plt.bar(x - 0.2, vanilla_hit, width, label='Vanilla', color='skyblue', edgecolor='black', linewidth=0.75)
rects2 = plt.bar(x + 0.2, proposed_hit, width, label='Proposed', color='royalblue', edgecolor='black', linewidth=0.75)
plt.title('Hit@1 Performance Comparison', fontname='Times New Roman')
plt.ylabel('Score (%)', fontname='Times New Roman')
plt.xticks(x, model_sizes, fontname='Times New Roman')
plt.xlabel('Model', fontname='Times New Roman')
plt.ylim(0, 99)
plt.legend(loc='upper left', prop={'family': 'Times New Roman'})

# 添加提升百分比标签
for i, rect in enumerate(rects2):
    height = rect.get_height()
    plt.annotate(f'+{improvement_hit[i]}%',
                 xy=(rect.get_x() + rect.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9, fontname='Times New Roman')

# 设置轴刻度标签字体
for tick in plt.gca().get_xticklabels():
    tick.set_fontname("Times New Roman")
for tick in plt.gca().get_yticklabels():
    tick.set_fontname("Times New Roman")

plt.tight_layout()
plt.savefig('webqsp_hit1_performance.pdf', dpi=300, bbox_inches='tight')
plt.close()

# =============================================
# Figure 2: F1 Score Distribution (Box plot)
# =============================================
plt.figure(figsize=(5, 4))
sns.boxplot(x='Model', y='F1', hue='Type', data=df_f1,
            palette={'Vanilla': 'lightgreen', 'Proposed': 'forestgreen'},
            width=0.8, linewidth=0.75, fliersize=3)
plt.title('F1 Score Distribution', fontname='Times New Roman')
plt.ylabel('Score (%)', fontname='Times New Roman')
plt.xlabel('Model', fontname='Times New Roman')
plt.ylim(0, 130)  # 调整为0-100%范围
plt.legend(loc='upper left', prop={'family': 'Times New Roman'})

# 设置轴刻度标签字体
for tick in plt.gca().get_xticklabels():
    tick.set_fontname("Times New Roman")
for tick in plt.gca().get_yticklabels():
    tick.set_fontname("Times New Roman")

# 计算并添加中位数标注
for i, model in enumerate(model_sizes):
    vanilla_median = df_f1[(df_f1['Model'] == model) & (df_f1['Type'] == 'Vanilla')]['F1'].median()
    proposed_median = df_f1[(df_f1['Model'] == model) & (df_f1['Type'] == 'Proposed')]['F1'].median()

    # 标注 Proposed 中位数，并处理提升百分比
    if vanilla_median == 0:
        # 如果 Vanilla 中位数为 0，仅显示 Proposed 的绝对分数
        plt.text(i+0.21, proposed_median, f'{proposed_median:.1f}',
                 ha='center', va='bottom', fontweight='bold', color='black', fontname='Times New Roman')
    else:
        # 否则计算并显示提升百分比
        improvement = (proposed_median - vanilla_median) / vanilla_median * 100
        plt.text(i+0.21, proposed_median, f'{proposed_median:.1f} (+{improvement:.1f}%)',
                 ha='center', va='bottom', fontweight='bold', color='black', fontname='Times New Roman')

plt.tight_layout()
plt.savefig('webqsp_f1_distribution.pdf', dpi=300, bbox_inches='tight')
plt.close()
