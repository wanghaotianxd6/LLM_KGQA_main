import csv
import os
import time
from itertools import combinations

from tqdm import tqdm

from src.utils.util_file import load_entities_from_csv, read_graph_file
from src.utils.util_graph import get_truth_paths, build_graph

# 检查运行时间
start_time = time.time()

entities = load_entities_from_csv('/home/lx/datasets2025/medkgqa/kge_result_csv/241114_4/train.csv')

graph_path = "/home/lx/datasets2025/standard/graphs_in_list/graphs_medkgqa_list.txt"
graph = build_graph(read_graph_file(graph_path))

# 遍历entities，首先打印一共有多少个实体对
# 计算所有实体对
entity_pairs = list(combinations(entities, 2))

# 打印实体对的数量
print(f"一共有 {len(entity_pairs)} 个实体对")

# # 创建图构建器对象
# graph_builder = Neo4jGraphBuilder()
# # 检查连接
# graph_builder.check_connection()

# 保存实体对的路径
# 定义文件路径
output_path = '/home/lx/datasets2025/standard/graphs_in_list/truth_paths_medkgqa.csv'

# 定义已处理的集合
processed_pairs = set()

# 如果输出文件已经存在，读取已处理的实体对
if os.path.exists(output_path):
    with open(output_path, 'r', encoding='utf-8') as csvfile:
        csvreader = csv.reader(csvfile)
        # 跳过第一行标题
        next(csvreader)
        for row in csvreader:
            if len(row) >= 2:
                entity1, entity2 = row[:2]
                processed_pairs.add((entity1, entity2))

# 打开文件继续写入
with open(output_path, 'a', newline='', encoding='utf-8') as csvfile:
    csvwriter = csv.writer(csvfile)

    # 如果文件是新创建的，写入标题
    if not processed_pairs:
        csvwriter.writerow(["entity1", "entity2", "paths"])

    # 使用 tqdm 创建进度条
    total_pairs = len(entity_pairs)
    with tqdm(total=total_pairs, desc="Processing entity pairs") as pbar:
        for pair in entity_pairs:
            # 跳过已经处理的实体对
            if pair in processed_pairs or (pair[1], pair[0]) in processed_pairs:
                pbar.update(1)
                continue

            entity1, entity2 = pair
            entity_list1 = [entity1]
            entity_list2 = [entity2]
            paths = get_truth_paths(entity_list1, entity_list2, graph)
            if paths:
                # 使用 csv 模块写入，自动处理逗号和其他特殊字符
                csvwriter.writerow([entity1, entity2, paths])
                csvfile.flush()

            # 更新进度条
            pbar.update(1)

# 检查运行时间
end_time = time.time()
print(f"Time cost: {end_time - start_time:.4f} seconds")
