import time

import cudf
import cugraph
from src.utils.util_file import read_graph_file


def build_graph_cugraph(graph: list) -> cugraph.Graph:
    """
    从列表中构建 cuGraph 图
    参数:
        graph (list): 包含三元组 (h, r, t) 的列表，其中 h 是源节点，t 是目标节点，r 是关系。
    返回:
        cugraph.Graph: 构建好的 cuGraph 图
    """
    # 将边列表转换为 cudf.DataFrame，仅包含源节点和目标节点
    df = cudf.DataFrame(graph, columns=['source', 'relation', 'target'])

    # 创建 cuGraph 图对象
    G = cugraph.Graph()

    # 使用 from_cudf_edgelist 方法构建图，不传递 edge_attr
    G.from_cudf_edgelist(df, source='source', destination='target')

    return G


def build_predecessors(G, source):
    """
    使用cugraph的BFS从source出发获取距离，并基于距离信息构建每个节点的前驱节点列表。
    G: cugraph中的Graph对象（假设无权、无向）
    source: BFS的起点节点

    返回值:
    distances: cudf.Series(index=node, value=distance)
    predecessors_dict: dict{node: [list_of_predecessors]}
    """
    # 1. 利用BFS获取节点的最短距离(无权图)
    distances, _ = cugraph.bfs(G, source)

    # 初始化前驱字典
    predecessors_dict = {int(node): [] for node in distances['vertex'].to_pandas()}

    # 从图中获取边列表
    df_edges = G.view_edge_list().to_pandas()  # 转换为 pandas DataFrame

    # 构造前驱字典
    for _, row in df_edges.iterrows():
        u, v = row['src'], row['dst']
        if u in predecessors_dict and v in predecessors_dict:
            if distances.loc[distances['vertex'] == v, 'distance'].values[0] == \
                    distances.loc[distances['vertex'] == u, 'distance'].values[0] + 1:
                predecessors_dict[v].append(u)
            if distances.loc[distances['vertex'] == u, 'distance'].values[0] == \
                    distances.loc[distances['vertex'] == v, 'distance'].values[0] + 1:
                predecessors_dict[u].append(v)

    return distances, predecessors_dict


def backtrack_all_paths(predecessors_dict, source, target):
    """
    根据前驱字典，从target回溯到source，生成所有的最短路径。

    predecessors_dict: dict{node: [list_of_predecessors]}
    source: 源点
    target: 终点

    返回值:
    all_paths: list of paths（每条路径是一个节点列表）
    """
    all_paths = []

    def backtrack(current_node, path):
        if current_node == source:
            all_paths.append(path[::-1])  # 反转路径
            return
        for p_node in predecessors_dict.get(current_node, []):
            backtrack(p_node, path + [p_node])

    backtrack(target, [target])
    return all_paths


def all_shortest_paths_gpu(G, source, target):
    """
    使用GPU上的cugraph BFS计算source到target的所有最短路径。

    G: cugraph中的Graph对象
    source: 起点节点
    target: 终点节点

    返回值:
    all_paths: list of all shortest paths from source to target
    """
    distances, predecessors_dict = build_predecessors(G, source)

    # 检查目标是否可达
    target_distance = distances.loc[distances['vertex'] == target, 'distance'].values
    if len(target_distance) == 0 or target_distance[0] == float('inf'):
        return []

    # 回溯生成所有最短路径
    return backtrack_all_paths(predecessors_dict, source, target)


def get_truth_paths(q_entity: list, a_entity: list, graph: cugraph.Graph) -> list:
    """
    Get the shortest paths connecting question and answer entities using GPU.

    q_entity: list of source entities
    a_entity: list of target entities
    graph: cugraph.Graph对象

    返回值:
    paths: list of all shortest paths between entities
    """
    paths = []

    # 创建一个节点集合以提高查找效率
    node_set = set(graph.nodes().to_pandas())

    for h in q_entity:
        if h not in graph.nodes:
            continue
        for t in a_entity:
            if t not in graph.nodes:
                continue
            try:
                # 调用 GPU 实现的 all_shortest_paths
                all_paths = all_shortest_paths_gpu(graph, h, t)
                paths.extend(all_paths)
            except Exception as e:
                print(f"Error finding paths from {h} to {t}: {e}")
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


if __name__ == '__main__':
    # 检查运行时间
    start_time = time.time()

    graph_path = "/home/lx/datasets2025/standard/graphs_in_list/graphs_medkgqa_list.txt"
    global_graph = build_graph_cugraph(read_graph_file(graph_path))

    q_entities = ["Metformin","Glibenclamide","Fatigue","Chronic lymphocytic leukaemia","Obesity","Alcohols","Thrombotic thrombocytopenic purpura","Male sex","Cerebrovascular accident","Ethanol"]
    a_entities = ["Parvovirus B19 infection"]

    # 获取问题实体和答案实体之间的真实路径
    paths = get_truth_paths(q_entities, a_entities, global_graph)
    print(len(paths))