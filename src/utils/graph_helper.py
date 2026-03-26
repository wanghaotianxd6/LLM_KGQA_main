"""
知识图谱基础算法帮助类
@Author: Aqua Li(@ideallove)
"""
from collections import deque

import networkx as nx
import walker


def build_graph(graph: list) -> nx.Graph:
    """
    从列表中构建图
    """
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
                path_edges = [(path[i], path[i+1], G[path[i]][path[i+1]]['relation']) for i in range(len(path)-1)]
                path_count += 1
                print(f"Path from {head_entity} to {node}: {path_edges}")
            except nx.NetworkXNoPath:
                print(f"No path found from {head_entity} to {node}")
    print(f"\nTotal number of paths from {head_entity}: {path_count}")


def get_graph_statistics(G: nx.Graph) -> None:
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    print(f"Original graph has {num_nodes} nodes and {num_edges} edges.")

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


def get_truth_paths(q_entity: list, a_entity: list, graph: nx.Graph) -> list:
    """
    Get the shortest paths connecting question and answer entities.
    """
    # Select paths
    paths = []
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                for p in nx.all_shortest_paths(graph, h, t):
                    paths.append(p)
            except:
                pass
    # Add relation to paths
    result_paths = []
    for p in paths:
        tmp = []
        for i in range(len(p) - 1):
            u = p[i]
            v = p[i + 1]
            tmp.append((u, graph[u][v]['relation'], v))
        if len(tmp) == 0:
            continue
        result_paths.append(tmp)
    return result_paths


def get_simple_paths(q_entity: list, a_entity: list, graph: nx.Graph, hop=2) -> list:
    """
    Get all simple paths connecting question and answer entities within given hop
    """
    # Select paths
    paths = []
    for h in q_entity:
        if h not in graph:
            continue
        for t in a_entity:
            if t not in graph:
                continue
            try:
                for p in nx.all_simple_edge_paths(graph, h, t, cutoff=hop):
                    paths.append(p)
            except:
                pass
    # Add relation to paths
    result_paths = []
    for p in paths:
        result_paths.append([(e[0], graph[e[0]][e[1]]['relation'], e[1]) for e in p])
    return result_paths


def get_negative_paths(q_entity: list, a_entity: list, graph: nx.Graph, n_neg: int, hop=2) -> list:
    """
    Get negative paths for question witin hop
    """
    # sample paths
    start_nodes = []
    end_nodes = []
    node_idx = list(graph.nodes())
    for h in q_entity:
        if h in graph:
            start_nodes.append(node_idx.index(h))
    for t in a_entity:
        if t in graph:
            end_nodes.append(node_idx.index(t))
    paths = walker.random_walks(graph, n_walks=n_neg, walk_len=hop, start_nodes=start_nodes, verbose=False)
    # Add relation to paths
    result_paths = []
    for p in paths:
        tmp = []
        # remove paths that end with answer entity
        if p[-1] in end_nodes:
            continue
        for i in range(len(p) - 1):
            u = node_idx[p[i]]
            v = node_idx[p[i + 1]]
            tmp.append((u, graph[u][v]['relation'], v))
        result_paths.append(tmp)
    return result_paths


def get_random_paths(q_entity: list, graph: nx.Graph, n=3, hop=2) -> tuple[list, list]:
    """
    Get negative paths for question witin hop
    """
    # sample paths
    start_nodes = []
    node_idx = list(graph.nodes())
    for h in q_entity:
        if h in graph:
            start_nodes.append(node_idx.index(h))
    paths = walker.random_walks(graph, n_walks=n, walk_len=hop, start_nodes=start_nodes, verbose=False)
    # Add relation to paths
    result_paths = []
    rules = []
    for p in paths:
        tmp = []
        tmp_rule = []
        for i in range(len(p) - 1):
            u = node_idx[p[i]]
            v = node_idx[p[i + 1]]
            tmp.append((u, graph[u][v]['relation'], v))
            tmp_rule.append(graph[u][v]['relation'])
        result_paths.append(tmp)
        rules.append(tmp_rule)
    return result_paths, rules


# 定义一个函数来进行宽度优先搜索
def bfs_with_rule(graph, start_node, target_rule, max_p=10):
    result_paths = []
    queue = deque([(start_node, [])])  # 使用队列存储待探索节点和对应路径
    while queue:
        current_node, current_path = queue.popleft()

        # 如果当前路径符合规则，将其添加到结果列表中
        if len(current_path) == len(target_rule):
            result_paths.append(current_path)
            # if len(result_paths) >= max_p:
            #     break

        # 如果当前路径长度小于规则长度，继续探索
        if len(current_path) < len(target_rule):
            if current_node not in graph:
                continue
            for neighbor in graph.neighbors(current_node):
                # 剪枝：如果当前边类型与规则中的对应位置不匹配，不继续探索该路径
                rel = graph[current_node][neighbor]['relation']
                if rel != target_rule[len(current_path)] or len(current_path) > len(target_rule):
                    continue
                queue.append((neighbor, current_path + [(current_node, rel, neighbor)]))

    return result_paths

def bfs_with_rule_new(graph, start_node, target_rule):
    result_paths = []
    queue = deque([(start_node, [])])  # 使用队列存储待探索节点和对应路径
    target_length = len(target_rule)

    while queue:
        current_node, current_path = queue.popleft()

        # 如果当前路径符合规则，将其添加到结果列表中
        if len(current_path) == target_length:
            result_paths.append(current_path)
            continue  # 当前路径已经符合规则，继续下一次循环

        if current_node not in graph:
            continue

        for neighbor in graph.neighbors(current_node):
            rel = graph[current_node][neighbor]['relation']
            current_length = len(current_path)

            # 剪枝：如果当前边类型与规则中的对应位置不匹配，不继续探索该路径
            if current_length < target_length and rel == target_rule[current_length]:
                if neighbor not in [n for _, _, n in current_path]:  # 避免重复访问
                    queue.append((neighbor, current_path + [(current_node, rel, neighbor)]))

    return result_paths


def check_same_entity(entity_list, entity):
    """
    检查实体是否在实体列表中
    :param entity_list: list of str, 实体列表
    :param entity: str, 待检查实体
    :return: bool, 是否存在
    """
    if entity in entity_list:
        print(f"实体 {entity} 存在于实体列表中")
        return True
    else:
        print(f"实体 {entity} 不存在于实体列表中")
        return False
