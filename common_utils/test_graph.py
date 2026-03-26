from src.utils.util_file import read_graph_file
from src.utils.util_graph import build_graph, get_truth_paths

import time

# 检查运行时间
start_time = time.time()

graph_path = "/home/lx/datasets2025/standard/graphs_in_list/graphs_medkgqa_list.txt"
global_graph = build_graph(read_graph_file(graph_path))

q_entities = ["Metformin","Glibenclamide","Fatigue","Chronic lymphocytic leukaemia","Obesity","Alcohols","Thrombotic thrombocytopenic purpura","Male sex","Cerebrovascular accident","Ethanol"]
a_entities = ["Parvovirus B19 infection"]

# 获取问题实体和答案实体之间的真实路径
paths = get_truth_paths(q_entities, a_entities, global_graph)
# result = []  # 初始化结果列表
# rel_paths = []  # 初始化真实路径列表，用于去重
# # 对每个Q-P对进行拆分，形成单独的数据项 Split each Q-P pair into a single data
# for path in paths:
#     rel_path = [p[1] for p in path]  # 提取关系路径 extract relation path
#     if tuple(rel_path) in rel_paths:  # 如果路径已存在，则跳过以去除重复
#         continue
#     if len(rel_path) == 0:
#         continue                        # 如果路径为空，则跳过
#     rel_paths.append(tuple(rel_path))  # 添加到已处理的路径列表中
#
# print(rel_paths)
print(len(paths))

# 检查运行时间
end_time = time.time()
print(f"Time cost: {end_time - start_time:.4f} seconds")
