import matplotlib.pyplot as plt
import numpy as np

# 数据配置
model_sizes = ['Qwen2.5-0.5B', 'Qwen2.5-1.5B', 'Qwen2.5-3B']
vanilla_hit = [32.1, 45.3, 35.0]
ours_hit = [68.5, 72.6, 76.7]
vanilla_f1 = [21.1, 25.3, 23.8]
ours_f1 = [46.3, 54.1, 60.7]
improvement_hit = [113.5, 60.3, 119.1]  # 百分比提升
improvement_f1 = [119.4, 113.8, 155.0]  # 百分比提升

# 创建画布（更紧凑的尺寸）
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4, 7))

# Hit@1 图表（顶部）
x = np.arange(len(model_sizes))
width = 0.3  # 增大柱宽以减小间距
rects1 = ax1.bar(x - 0.15, vanilla_hit, width, label='Vanilla', color='skyblue')  # x - width/2 → x - 0.15
rects2 = ax1.bar(x + 0.15, ours_hit, width, label='Ours', color='royalblue')       # x + width/2 → x + 0.15
ax1.set_title('Hit@1 Performance Comparison')
ax1.set_ylabel('Score (%)')
ax1.set_xticks(x)
ax1.set_xticklabels(model_sizes)
ax1.set_xlabel('Model')
ax1.set_ylim(0, 99)
ax1.legend(loc='upper left')

# 添加提升百分比标签
for i, rect in enumerate(rects2):
    height = rect.get_height()
    ax1.annotate(f'+{improvement_hit[i]}%',
                 xy=(rect.get_x() + rect.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9)

# F1 图表（底部）
rects3 = ax2.bar(x - 0.15, vanilla_f1, width, label='Vanilla', color='lightgreen')
rects4 = ax2.bar(x + 0.15, ours_f1, width, label='Ours', color='forestgreen')
ax2.set_title('F1 Score Comparison')
ax2.set_ylabel('Score (%)')
ax2.set_xticks(x)
ax2.set_xticklabels(model_sizes)
ax2.set_xlabel('Model')
ax2.set_ylim(0, 69)
ax2.legend(loc='upper left')


# 添加提升百分比标签
for i, rect in enumerate(rects4):
    height = rect.get_height()
    ax2.annotate(f'+{improvement_f1[i]}%',
                 xy=(rect.get_x() + rect.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9)

# 全局设置
plt.tight_layout()  # 自动调整子图间距
plt.savefig('webqsp_performance_compact.pdf', dpi=300, bbox_inches='tight')  # bbox_inches进一步压缩空白
plt.show()
