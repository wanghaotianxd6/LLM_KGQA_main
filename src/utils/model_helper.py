"""
BERT模型调用的帮助类
@Author: Aqua Li(@ideallove)
"""
from sentence_transformers import SentenceTransformer


def load_embedding_model(model_path_or_name="all-MiniLM-L6-v2"):
    print(f"✨ 加载模型 ➡️ {model_path_or_name}")
    return SentenceTransformer(model_path_or_name)
