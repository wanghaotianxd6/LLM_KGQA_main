import pandas as pd
import networkx as nx

import time

# 数据加载
url = "/home/lx/datasets2025/cit-Patents.csv"
df = pd.read_csv(url, sep=" ", names=["src", "dst"], dtype="int32")

# 构建图
G = nx.from_pandas_edgelist(df, source="src", target="dst")

# 计算介数中心性
start_time = time.time()
result = nx.betweenness_centrality(G, k=10)
print(f"Time taken: {time.time() - start_time:.2f} seconds")
