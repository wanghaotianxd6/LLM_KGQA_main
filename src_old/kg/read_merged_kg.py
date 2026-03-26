import ast
import os
import time

import networkx as nx
import psutil

import utils


def build_graph(graph: list) -> nx.Graph:
    G = nx.Graph()
    for triplet in graph:
        h, r, t = triplet
        G.add_edge(h, t, relation=r.strip())
    return G

def count_edges(graph: nx.Graph, h) -> int:
    if h in graph:
        return graph.degree[h]
    else:
        return 0

def read_graph_file(file_path: str) -> list:
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    return ast.literal_eval(content)

def get_memory_usage():
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return mem_info.rss / (1024 ** 2)  # Convert bytes to MB


# def bfs_with_rule(graph, start_node, target_rule):
#     result_paths = []
#     entity_count = 0
#     path_count = 0
#
#     queue = deque([(start_node, [])])  # 使用队列存储待探索节点和对应路径
#
#     while queue:
#         current_node, current_path = queue.popleft()
#
#         # 如果当前路径符合规则，将其添加到结果列表中
#         if len(current_path) == len(target_rule):
#             result_paths.append(current_path)
#             path_count += 1
#
#         # 如果当前路径长度小于规则长度，继续探索
#         if len(current_path) < len(target_rule):
#             if current_node not in graph:
#                 continue
#             for neighbor in graph.neighbors(current_node):
#                 # 剪枝：如果当前边类型与规则中的对应位置不匹配，不继续探索该路径
#                 rel = graph[current_node][neighbor]['relation']
#                 if rel != target_rule[len(current_path)] or len(current_path) > len(target_rule):
#                     continue
#                 queue.append((neighbor, current_path + [(current_node, rel, neighbor)]))
#                 entity_count += 1
#
#     print("entity_count")
#     print(entity_count)
#     print("path_count")
#     print(path_count)
#
#     return result_paths

def apply_rules(graph, rules, srouce_entities):
    # 初始化结果列表，用于存放应用规则后得到的所有结果
    results = []
    # 遍历每个源实体
    for entity in srouce_entities:
        # 遍历每条规则
        for rule in rules:
            # 使用工具函数 广度优先搜索 和规则在图上搜索与当前实体匹配的结果
            res = utils.bfs_with_rule(graph, entity, rule)
            # 将搜索得到的结果添加到结果列表中
            # extend 方法用于合并列表，将 res 列表中的所有元素添加到 results 列表中
            results.extend(res)
    # 返回应用所有规则后得到的所有结果
    return results

dataset_name = "webqsp"
file_path = f'/home/lx/datasets/kg/all/merged_{dataset_name}_graphs.txt'

# Measure memory usage before loading the graph
memory_before = get_memory_usage()
print(f"Memory usage before loading the graph: {memory_before:.2f} MB")

graph_data = read_graph_file(file_path)
G = build_graph(graph_data)

# # count_edge_from_h = count_edges(G, "Northern District")
# # print(count_edge_from_h)
# start_node = ["Central America","Alta Verapaz Department"]
# target_rules = [["common.topic.notable_types"], ["location.location.containedby"], ["location.location.contains"]]
# reasoning_paths = apply_rules(G, target_rules, start_node)
# print(reasoning_paths)
# print(len(reasoning_paths))
# # for target_rule in target_rules:
# #     result_paths = bfs_with_rule(G, start_node, target_rule)
# #     if result_paths:
# #         print(result_paths)

# Measure memory usage after loading the graph
memory_after = get_memory_usage()
print(f"Memory usage after loading the graph: {memory_after:.2f} MB")

# Calculate the memory used by the graph
memory_used = memory_after - memory_before
print(f"Memory used by the graph: {memory_used:.2f} MB")

# Print the number of nodes and edges as a basic check
print(f"Number of nodes: {G.number_of_nodes()}")
print(f"Number of edges: {G.number_of_edges()}")

# Optional: Print some edges to verify
# print("Some edges from the graph:")
# for edge in list(G.edges(data=True))[:10]:  # Print first 10 edges
#     print(edge)

# Continuously monitor memory usage until manually terminated
try:
    while True:
        current_memory = get_memory_usage()
        print(f"Current memory usage: {current_memory:.2f} MB")
        time.sleep(10)  # Sleep for 10 seconds before checking memory usage again
except KeyboardInterrupt:
    print("Program terminated manually.")
