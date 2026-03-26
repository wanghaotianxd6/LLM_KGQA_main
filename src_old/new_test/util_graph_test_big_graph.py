import json
import time

import networkx as nx
from datasets import load_dataset

from common.util_graph import read_graph_file


def build_graph(graph: list) -> nx.Graph:
    G = nx.Graph()
    for triplet in graph:
        h, r, t = triplet
        G.add_edge(h, t, relation=r.strip())
    return G


def get_n_hop_subgraph(G: nx.Graph, head_entity, hops: int) -> nx.Graph:
    subgraph = nx.Graph()
    current_level_nodes = {head_entity}
    visited_nodes = set()

    for _ in range(hops):
        next_level_nodes = set()
        for node in current_level_nodes:
            neighbors = set(G.neighbors(node)) - visited_nodes
            for neighbor in neighbors:
                relation = G[node][neighbor]['relation']
                subgraph.add_edge(node, neighbor, relation=relation)
                next_level_nodes.add(neighbor)
        visited_nodes.update(current_level_nodes)
        current_level_nodes = next_level_nodes

    return subgraph


def print_paths(G: nx.Graph, head_entity) -> None:
    path_count = 0
    for node in G.nodes:
        if node != head_entity:
            try:
                path = nx.shortest_path(G, source=head_entity, target=node)
                path_edges = [(path[i], path[i + 1], G[path[i]][path[i + 1]]['relation']) for i in range(len(path) - 1)]
                path_count += 1
                print(f"Path from {head_entity} to {node}: {path_edges}")
            except nx.NetworkXNoPath:
                print(f"No path found from {head_entity} to {node}")
    print(f"\nTotal number of paths from {head_entity}: {path_count}")


def get_graph_statistics(G: nx.Graph) -> None:
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    print(f"Graph has {num_nodes} nodes and {num_edges} edges.")


def generate_subgraphs_for_entities(G: nx.Graph, head_entities: list, hops: int) -> dict:
    subgraphs = {}
    for entity in head_entities:
        subgraph = get_n_hop_subgraph(G, entity, hops)
        subgraphs[entity] = subgraph
    return subgraphs


def merge_subgraphs(subgraphs: dict) -> nx.Graph:
    merged_graph = nx.Graph()
    for subgraph in subgraphs.values():
        for u, v, data in subgraph.edges(data=True):
            if not merged_graph.has_edge(u, v):
                merged_graph.add_edge(u, v, **data)
    return merged_graph


def determine_hops(paths: list) -> list:
    hops_count_list = [len(path) for path in paths]
    return hops_count_list


def get_max_hops(paths: list) -> int:
    hops_count_list = determine_hops(paths)
    max_hop_count = max(hops_count_list)
    return max_hop_count

def main():
    # # 构建原始图
    # G = build_graph(graph_data)
    # # 打印原始图的统计信息
    # get_graph_statistics(G)
    #
    # # 示例多个实体
    # head_entities = ['A', 'B']
    # hops = 2  # 这里可以指定跳数
    # subgraphs = generate_subgraphs_for_entities(G, head_entities, hops)
    #
    # # 合并子图
    # merged_subgraph = merge_subgraphs(subgraphs)
    #
    # # 打印合并后子图的统计信息
    # print("\nMerged subgraph statistics:")
    # get_graph_statistics(merged_subgraph)
    #
    # # 打印合并子图中的所有边及其关系
    # print("\nEdges in the merged n-hop subgraph:")
    # for edge in merged_subgraph.edges(data=True):
    #     print(edge)

    # # 打印从每个头实体节点到各个尾实体节点的路径
    # for entity in head_entities:
    #     print(f"\nPaths from {entity} to other nodes in the merged subgraph:")
    #     print_paths(merged_subgraph, entity)

    # 加载数据集
    dataset_name = "webqsp"

    file_path = f'/home/lx/datasets/kg/all/merged_{dataset_name}_graphs.txt'
    graph = read_graph_file(file_path)

    # dataset_path = f"/home/lx/datasets/RoG-{dataset_name}"
    # test_dataset = load_dataset(dataset_path)
    # # 获取第一个测试数据
    # first_test_data = test_dataset["test"][319]
    # # 将该条目转换为字符串格式
    # first_test_data_str = json.dumps(first_test_data)
    # # 使用json.loads解析字符串
    # parsed_data = json.loads(first_test_data_str)
    # # 获取graph
    # graph = parsed_data.get("graph")

    graph_data = graph
    # 记录开始时间
    start_time2 = time.time()
    # 构建原始图
    G = build_graph(graph_data)
    # 打印原始图的统计信息
    get_graph_statistics(G)
    # 记录结束时间
    end_time2 = time.time()

    # 计算并打印执行时间
    print(f"执行加载时间: {end_time2 - start_time2} 秒")
    # predicted_paths = [
    #     ["base.culturalevent.event.entity_involved"],
    #     ["base.culturalevent.event.entity_involved", "people.person.gender", "people.person.gender"],
    #     ["military.military_conflict.military_personnel_involved", "people.person.gender", "people.person.gender"]
    # ]
    # hops = get_max_hops(predicted_paths)
    # print(f"Predicted hops for the paths: {hops}")

    # 生成以节点 'A' 为中心的动态跳数子图
    head_entities = ['Battle of Gettysburg']
    hops = 1  # 这里可以指定跳数
    subgraphs = generate_subgraphs_for_entities(G, head_entities, hops)

    # 合并子图
    merged_subgraph = merge_subgraphs(subgraphs)

    # 打印合并后子图的统计信息
    print("\nMerged subgraph statistics:")
    get_graph_statistics(merged_subgraph)

    # # 打印合并子图中的所有边及其关系
    # print("\nEdges in the merged n-hop subgraph:")
    # for edge in merged_subgraph.edges(data=True):
    #     print(edge)
    #
    # # 打印从每个头实体节点到各个尾实体节点的路径
    # for entity in head_entities:
    #     print(f"\nPaths from {entity} to other nodes in the merged subgraph:")
    #     print_paths(merged_subgraph, entity)


# 记录开始时间
start_time = time.time()

if __name__ == '__main__':
    main()

# 记录结束时间
end_time = time.time()

# 计算并打印执行时间
print(f"执行时间: {end_time - start_time} 秒")
