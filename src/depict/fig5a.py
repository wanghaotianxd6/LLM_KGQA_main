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
vanilla_name = ['Vanilla Qwen3-0.6B', 'Vanilla Qwen3-1.7B', 'Vanilla Qwen3-4B', 'Vanilla Qwen3-8B']
proposed_name = ['Proposed-1', 'Proposed-2', 'Proposed-3', 'Proposed-4']
model_sizes = ['0.6B', '1.7B', '4B', '8B']
vanilla_hit = [14.4, 35.7, 42.6, 53.5]
proposed_hit = [56.6, 67.4, 78.1, 84.5]
improvement_hit = [293.0, 88.8, 83.3, 57.9]  # Percentage improvement

# =============================================
# Figure 1: Hit@1 Performance Comparison (Bar plot) - WITH HATCHING
# =============================================
plt.figure(figsize=(3.5, 3))
x = np.arange(len(model_sizes))
width = 0.3

# Define 8 distinct colors (4 for Vanilla, 4 for Proposed)
vanilla_colors = ['#f1cdbe', '#e2b8a6', '#e0a78d', '#e09676']  # 粉色调
proposed_colors = ['#b7ded7', '#9cd4c7', '#83caba', '#6bc2af']  # 绿色调

# Create bars with individual colors
rects1 = []
rects2 = []
for i in range(len(model_sizes)):
    rect1 = plt.bar(x[i] - width/2, vanilla_hit[i], width,
                    color=vanilla_colors[i],
                    edgecolor='black', linewidth=0.5)
    rect2 = plt.bar(x[i] + width/2, proposed_hit[i], width,
                    color=proposed_colors[i],
                    edgecolor='black', linewidth=0.5)
    rects1.append(rect1)
    rects2.append(rect2)

# Configure plot
plt.ylim(0, 99)
plt.ylabel('Score (%)', fontsize=9)
plt.xticks(x, model_sizes, fontsize=9)
plt.xlabel('Model', fontsize=9)

# 构建 legend 元素：左边 Vanilla，右边 Proposed
legend_elements = []
# 先添加 Vanilla（左列）
for i in range(len(model_sizes)):
    legend_elements.append(Patch(facecolor=vanilla_colors[i],
                                 edgecolor='black',
                                 linewidth=0.5,
                                 label=f'{vanilla_name[i]}'))
# 再添加 Proposed（右列）
for i in range(len(model_sizes)):
    legend_elements.append(Patch(facecolor=proposed_colors[i],
                                 edgecolor='black',
                                 linewidth=0.5,
                                 label=f'{proposed_name[i]}'))
# 创建图例（两列，左边是 Vanilla，右边是 Proposed）
plt.legend(handles=legend_elements,
           loc='upper center',
           bbox_to_anchor=(0.5, 1.15),
           ncol=2,
           fontsize=7,
           columnspacing=1.5)  # 控制列间距

# Place legend at top, outside the plot
plt.subplots_adjust(top=0.6)
plt.legend(handles=legend_elements, loc='upper center',
           bbox_to_anchor=(0.5, 1.45), ncol=2, fontsize=7)

# Add improvement percentages
for i, rect in enumerate(rects2):
    height = rect[0].get_height()
    plt.annotate(f'+{improvement_hit[i]}%',
                 xy=(rect[0].get_x() + rect[0].get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9)

# Set font for all text elements
for item in ([plt.gca().title, plt.gca().xaxis.label, plt.gca().yaxis.label] +
             plt.gca().get_xticklabels() + plt.gca().get_yticklabels()):
    item.set_fontname(plt.rcParams['font.family'])

plt.tight_layout()
plt.savefig('fig5a.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.close()