import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt

# =============================================
# Font Configuration (Times New Roman)
# =============================================
try:
    font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
    font_manager.fontManager.addfont(font_path)
    font_prop = font_manager.FontProperties(fname=font_path)
    plt.rcParams['font.family'] = font_prop.get_name()
    print(f"Using font: {font_prop.get_name()}")
except Exception as e:
    print(f"Failed to load Times New Roman: {e}")
    font_prop = font_manager.FontProperties(family='serif')
    plt.rcParams['font.family'] = 'serif'

# 其他图表样式设置
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
plt.style.use('seaborn-v0_8-whitegrid')    # 使用seaborn风格

# =============================================
# 数据定义
# =============================================
methods = ['S-Bert', 'BGE', 'OpenAI-Emb.', 'RoG(FFT)', 'StructGPT(ChatGPT)', 'ToG(ChatGPT)', 'Proposed-6']
hit_at_1 = [66.9, 72.7, 79.0, 85.7, 72.6, 76.2, 87.6]
avg_runtime = [0.87, 1.05, 1.77, 2.60, 3.37, 16.14, 1.95]
avg_tokens = [293, 357, 330, 521, 6400, 7069, 498]

# 在颜色列表中添加（建议使用紫色系，与ToG保持色系一致但区分明度）
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#e377c2', '#66ccff', '#9467bd', '#d62728']

# 在标记列表中添加（建议使用向下三角形，与ToG的星号形成对比）
markers = ['o', 's', '^', 'D', 'v', 'P', '*']  # 新增'v'表示StructGPT

# 保持大小列表不变（所有基线方法统一100，Proposed-6突出显示）
sizes = [80, 80, 80, 80, 80, 80, 150]

# =============================================
# 图1: 运行时间 vs 准确率
# =============================================
fig1, ax1 = plt.subplots(figsize=(3.5, 3.45))
for i, method in enumerate(methods):
    ax1.scatter(avg_runtime[i], hit_at_1[i],
                color=colors[i], marker=markers[i], s=sizes[i],
                alpha=0.8, edgecolors='black', linewidth=1,
                label=method)

ax1.set_xlabel('Average runtime (s)', fontsize=11, fontproperties=font_prop)
ax1.set_ylabel('Accuracy (%)', fontsize=11, fontproperties=font_prop)
# ax1.set_title('(a) Inference Time vs. accuracy', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 18)
ax1.set_ylim(65, 91)

# 将图表外框线设置为实线黑色
for spine in ax1.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.0)

# ====== 修改部分 ======
# 增强刻度线（中划线）的显示效果
ax1.tick_params(axis='both', which='major', direction='out',
                length=6, width=1.2, pad=8, labelsize=10)
# =======================

# 设置刻度字体
for label in ax1.get_xticklabels() + ax1.get_yticklabels():
    label.set_fontproperties(font_prop)

# 设置图例字体
fig1.subplots_adjust(top=0.6)  # 调整为0.7以提供更多顶部空间

ax1.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, 1.4),  # 稍微降低一点
    ncol=2,
    fontsize=6.0,                # 减小字体大小 (从6.5降到6.0)
    prop=font_prop,
    framealpha=0.8,
    borderpad=0.2,               # 减小内边距 (从0.3降到0.2)
    labelspacing=0.2,            # 减小行间距 (从0.3降到0.2)
    handletextpad=0.3,           # 减小图标与文字间距 (从0.4降到0.3)
    columnspacing=0,           # 减小列间距 (从1.0降到0.8)
    frameon=True,
    edgecolor='gray',
    markerscale=0.7              # 减小图例标记大小 (从0.9降到0.7)
)

# 保存第一张图
plt.tight_layout()
plt.savefig('fig6a.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.close()
