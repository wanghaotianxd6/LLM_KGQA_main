import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
import seaborn as sns
import random

# 设置随机种子保证可复现性
random.seed(42)
np.random.seed(42)

# ======================
# 1. 数据加载与预处理
# ======================
def load_jsonl(file_path):
    """加载JSONL文件为DataFrame"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)

# 加载数据文件（替换为您的实际路径）
our_data = load_jsonl('/home/lx/kgqa_results/QA/webqsp/250411+R-kgqa-llama-3.1-8B-250410-merged+M-kgqa-llama-3.1-8B-250410-merged+test/predictions_3_False.jsonl/detailed_eval_result_final.jsonl')
baseline_data = load_jsonl('/home/lx/kgqa_results/QA/webqsp/250416+R-no_rule+M-Meta-Llama-3.1-8B-Instruct+test/no_rule/detailed_eval_result_final.jsonl')

# 合并数据前先抽样样本
sample_ids = random.sample(list(our_data['id'].unique()), min(200, len(our_data)))
our_data = our_data[our_data['id'].isin(sample_ids)]
baseline_data = baseline_data[baseline_data['id'].isin(sample_ids)]

# 合并数据（确保id顺序一致）
df = pd.merge(
    our_data[['id', 'ground_truth', 'prediction']],
    baseline_data[['id', 'prediction']],
    on='id',
    suffixes=('_our', '_baseline')
)

# 规范化数据格式（确保所有答案都是列表形式）
def ensure_list(x):
    return x if isinstance(x, list) else [str(x)]

df['ground_truth'] = df['ground_truth'].apply(ensure_list)
df['prediction_our'] = df['prediction_our'].apply(ensure_list)
df['prediction_baseline'] = df['prediction_baseline'].apply(ensure_list)

# ======================
# 2. 特征提取
# ======================
# 初始化文本编码器（建议使用与实验相同的embedding模型）
encoder = SentenceTransformer('/home/lx/models/all-mpnet-base-v2', device='cpu')  # 可替换为'sentence-t5-xl'

# 提取所有唯一文本的嵌入（优化计算效率）
all_texts = set()
for answers in df['ground_truth'] + df['prediction_our'] + df['prediction_baseline']:
    all_texts.update(answers)
text_to_embedding = {text: encoder.encode(text, convert_to_tensor=True) for text in all_texts}

# 为每个问题的答案生成聚合嵌入（处理多答案情况）
def get_avg_embedding(answers):
    embeddings = [text_to_embedding[ans] for ans in answers if ans in text_to_embedding]
    return np.mean(embeddings, axis=0) if embeddings else np.zeros(encoder.get_sentence_embedding_dimension())

def get_cluster_center_embedding(answers):
    embeddings = [text_to_embedding[ans] for ans in answers if ans in text_to_embedding]
    if not embeddings:
        return np.zeros(encoder.get_sentence_embedding_dimension())
    if len(embeddings) == 1:
        return embeddings[0]
    kmeans = KMeans(n_clusters=1, random_state=42)
    kmeans.fit(np.vstack(embeddings))
    return kmeans.cluster_centers_[0]

df['gt_embedding'] = df['ground_truth'].apply(get_cluster_center_embedding)
df['our_embedding'] = df['prediction_our'].apply(get_avg_embedding)
df['base_embedding'] = df['prediction_baseline'].apply(get_avg_embedding)

# 转换为numpy数组
gt_emb = np.vstack(df['gt_embedding'].values)
our_emb = np.vstack(df['our_embedding'].values)
base_emb = np.vstack(df['base_embedding'].values)

# ======================
# 3. 降维与可视化
# ======================
# t-SNE降维
combined_emb = np.vstack([gt_emb, our_emb, base_emb])
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(df)-1))
reduced_emb = tsne.fit_transform(combined_emb)

n = len(df)
gt_2d = reduced_emb[:n]
our_2d = reduced_emb[n:2*n]
base_2d = reduced_emb[2*n:]

# 创建可视化
plt.figure(figsize=(12, 10))

# 绘制散点图
sns.scatterplot(x=gt_2d[:,0], y=gt_2d[:,1], color='#2ecc71', marker='o',
                s=120, edgecolor='black', linewidth=0.5, label='Ground Truth')
sns.scatterplot(x=our_2d[:,0], y=our_2d[:,1], color='#3498db', marker='^',
                s=100, edgecolor='black', linewidth=0.5, label='Our Model')
sns.scatterplot(x=base_2d[:,0], y=base_2d[:,1], color='#e74c3c', marker='X',
                s=100, edgecolor='black', linewidth=0.5, label='Baseline')

# 标注典型区域
def add_ellipse(x, y, ax, color, label):
    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=np.std(x)*2, height=np.std(y)*2,
        angle=0, edgecolor=color, linestyle='--',
        facecolor='none', linewidth=2, label=label
    )
    ax.add_patch(ellipse)

# 高对齐区域
add_ellipse(
    np.concatenate([gt_2d[::3,0], our_2d[::3,0]]),
    np.concatenate([gt_2d[::3,1], our_2d[::3,1]]),
    plt.gca(), '#27ae60', 'High Alignment Zone'
)

# 误差区域
add_ellipse(
    base_2d[::5,0], base_2d[::5,1],
    plt.gca(), '#c0392b', 'Error Concentration'
)

# 添加示例连接线
sample_ids = np.random.choice(n, size=min(5, n), replace=False)
for i in sample_ids:
    plt.plot([gt_2d[i,0], our_2d[i,0]], [gt_2d[i,1], our_2d[i,1]],
             'b:', alpha=0.5, linewidth=1)
    plt.plot([gt_2d[i,0], base_2d[i,0]], [gt_2d[i,1], base_2d[i,1]],
             'r:', alpha=0.5, linewidth=1)
    plt.annotate(
        f"Q{df.iloc[i]['id']}", (gt_2d[i,0], gt_2d[i,1]),
        textcoords="offset points", xytext=(5,5),
        fontsize=8, alpha=0.8
    )

# 美化图形
plt.title("Semantic Clustering of LLM Outputs vs Ground Truth\n(t-SNE Projection of Answer Embeddings) [Sampled 200]", pad=20)
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(alpha=0.2)
sns.despine()
plt.tight_layout()

# ======================
# 4. 定量分析
# ======================
print("\n=== Quantitative Analysis (Sampled 200) ===")
print(f"1. Silhouette Score: {silhouette_score(combined_emb, [0]*n + [1]*n + [2]*n):.3f}")
print(f"2. Avg Cosine Similarity to Ground Truth:")
print(f"   - Our Model: {np.mean(cosine_similarity(gt_emb, our_emb).diagonal()):.3f}")
print(f"   - Baseline: {np.mean(cosine_similarity(gt_emb, base_emb).diagonal()):.3f}")
print(f"3. Alignment Distance (Lower is Better):")
print(f"   - Our Model: {np.mean(np.linalg.norm(gt_2d - our_2d, axis=1)):.2f}")
print(f"   - Baseline: {np.mean(np.linalg.norm(gt_2d - base_2d, axis=1)):.2f}")

# 保存图像
plt.savefig('llm_answer_clustering_sampled_200.pdf', bbox_inches='tight', dpi=300)
plt.show()