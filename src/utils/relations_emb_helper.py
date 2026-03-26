"""
关系嵌入相似度计算的帮助类
@Author: Aqua Li(@ideallove)
"""
import networkx as nx
import numpy as np
from datasets import load_dataset

from .graph_helper import bfs_with_rule, build_graph
from .kge_predictor import KGPredictor, path_to_string_with_score
from .model_helper import load_embedding_model


# # 加载关系-ID文件
# relations_file = "/home/lx/datasets/graph_train_set/webqsp/relation2id.txt"
# relations = []
#
# with open(relations_file, "r", encoding="utf-8") as f:
#     for line in f:
#         relation, _ = line.strip().split("\t")
#         relations.append(relation)


def load_target_relations(data_path, split="test", data_index=93):
    test_dataset = load_dataset(data_path)
    test_data = test_dataset[split][data_index]
    entry_id = test_data.get("id")
    question = test_data.get("question")
    q_entity = test_data.get("q_entity")
    graph = test_data.get("graph")
    print(f"ID: {entry_id}")
    print(f"question: {question}")
    print(f"q_entity: {q_entity}")
    # print(f"graph: {graph}")

    # 提取关系并添加到 relations 列表中
    rels = []
    for triple in graph:
        rel = triple[1]  # 获取中间的关系
        rels.append(rel)

    rels = list(set(rels))
    return q_entity, rels, graph


def find_similar_relations(emb, target_emb, relations, similar_rate=0.5):
    # Calculate cosine similarities
    similarities = np.dot(emb, target_emb) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(target_emb))
    # Get indices of sorted similarities in descending order
    top_indices = np.argsort(similarities)[::-1]
    # Get top relations and their similarities
    top_relations = [(relations[idx], similarities[idx]) for idx in top_indices]
    similar_relations = []
    count = 0
    # Collect relations with similarity greater than the threshold
    for relation, similarity in top_relations:
        if similarity > similar_rate:
            count += 1
            similar_relations.append(relation)
            # print(f"Relation: {relation}, Similarity: {similarity:.4f}")
    # print(f"Total relations with similarity > {similar_rate}: {count}")
    return similar_relations


def get_adjacent_relations(G: nx.Graph, head_entity):
    if head_entity not in G:
        print(f"{head_entity} not found in the graph.")
        return
    # 获取与头实体相邻的所有节点
    neighbors = G.neighbors(head_entity)
    count = 0
    neighbor_relations = []
    # 打印头实体与相邻节点之间的关系
    for neighbor in neighbors:
        relation = G[head_entity][neighbor]['relation']
        count += 1
        print(f"Head Entity: {head_entity}, Neighbor: {neighbor}, Relation: {relation}")
        neighbor_relations.append(relation)
    neighbor_relations = list(set(neighbor_relations))
    print(f"Total neighbors: {count}")
    return neighbor_relations


# def print_adjacent_relations(G: nx.Graph, head_entity):
#     print(f"✨ 打印节点 {head_entity} 的相邻关系 ⬇️")
#     if head_entity not in G:
#         print(f"{head_entity} not found in the graph.")
#         return
#     # 获取与头实体相邻的所有节点
#     neighbors = G.neighbors(head_entity)
#     count = 0
#     second_entities = []
#     # 打印头实体与相邻节点之间的关系
#     for neighbor in neighbors:
#         relation = G[head_entity][neighbor]['relation']
#         if relation in similar_relations:
#             count += 1
#             second_entities.append(neighbor)
#             print(f"Head Entity: {head_entity}, Neighbor: {neighbor}, Relation: {relation}")
#     print(f"Total neighbors: {count}")


# def print_second_neighbors_relation(G: nx.Graph, entity):
#     print(f"✨ 打印节点 {entity} 的相邻关系 ⬇️")
#     if entity not in G:
#         print(f"{entity} not found in the graph.")
#         return
#     # 获取与头实体相邻的所有节点
#     neighbors = G.neighbors(entity)
#     count = 0
#     # 打印头实体与相邻节点之间的关系
#     for neighbor in neighbors:
#         relation = G[entity][neighbor]['relation']
#         if relation in similar_relations2:
#             count += 1
#             print(f"Entity: {entity}, Neighbor: {neighbor}, Relation: {relation}")
#     print(f"Total neighbors: {count}")

def apply_rules(graph, rules, srouce_entities):
    # 初始化结果列表，用于存放应用规则后得到的所有结果
    results = []
    # 遍历每个源实体
    for entity in srouce_entities:
        # 遍历每条规则
        for rule in rules:
            # 使用工具函数 广度优先搜索 和规则在图上搜索与当前实体匹配的结果
            res = bfs_with_rule(graph, entity, rule)
            # 将搜索得到的结果添加到结果列表中
            # extend 方法用于合并列表，将 res 列表中的所有元素添加到 results 列表中
            results.extend(res)
    # 返回应用所有规则后得到的所有结果
    return results


def generate_path_rules(model, target_relation1, target_relation2, relations):
    embeddings = model.encode(relations)
    target_embedding1 = model.encode([target_relation1])[0]
    target_embedding2 = model.encode([target_relation2])[0]

    # Find similar relations 寻找相似关系
    similar_relations1 = find_similar_relations(embeddings, target_embedding1, relations, similar_rate=0.5)
    similar_relations1 = list(set(similar_relations1))
    similar_relations2 = find_similar_relations(embeddings, target_embedding2, relations, similar_rate=0.5)
    similar_relations2 = list(set(similar_relations2))

    rules = []
    if target_relation1 in relations:
        for relation2 in similar_relations2:
            rules.append([target_relation1, relation2])
    if target_relation2 in relations:
        for relation1 in similar_relations1:
            rules.append([relation1, target_relation2])
    if target_relation1 in relations and target_relation2 in relations:
        rules.append([target_relation1, target_relation2])
    if target_relation1 not in relations and target_relation2 not in relations:
        for relation1 in similar_relations1:
            for relation2 in similar_relations2:
                rules.append([relation1, relation2])
    # print("✨ Rules ⬇️")
    # print(rules)
    return rules


def generate_path_rules_all(model, target_relations, relations):
    rules = []
    if len(target_relations) == 1:
        # 处理只有一个目标关系的特殊情况
        embeddings = model.encode(relations)
        target_embedding = model.encode([target_relations[0]])[0]
        similar_relations = find_similar_relations(embeddings, target_embedding, relations, similar_rate=0.58)
        similar_relations = list(set(similar_relations))
        rules = [[target_relations[0]]] + [[similar_relation] for similar_relation in similar_relations]
        return rules
    # 对所有关系进行编码
    embeddings = model.encode(relations)
    target_embeddings = model.encode(target_relations)
    # 寻找相似关系
    similar_relations_list = []
    for target_embedding in target_embeddings:
        similar_relations = find_similar_relations(embeddings, target_embedding, relations, similar_rate=0.58)
        similar_relations = list(set(similar_relations))
        similar_relations_list.append(similar_relations)
    # 生成规则
    for i, target_relation in enumerate(target_relations):
        for similar_relation in similar_relations_list[i]:
            rule = target_relations.copy()
            rule[i] = similar_relation
            rules.append(rule)
    return rules


if __name__ == '__main__':
    # 加载数据集
    dataset_path = "/home/lx/datasets/RoG-webqsp"
    split = "test"
    data_index = 7

    q_entity, relations, graph = load_target_relations(dataset_path, split, data_index)
    g = build_graph(graph)

    # 加载模型
    model = load_embedding_model("/home/lx/models/all-MiniLM-L6-v2")
    # 对所有关系进行编码

    # # 指定要查找相似关系的目标关系
    # target_relations = ["film.performance.special_performance_type", "film.performance.actor"]
    # target_embeddings = [model.encode([r])[0] for r in target_relations]
    # similar_relations = []
    #
    # for i, target_relation in enumerate(target_relations):
    #     similar_relations.append(find_similar_relations(embeddings, target_embeddings[i], relations, similar_rate=0.5))
    #     similar_relations[i] = list(set(similar_relations[i]))
    #     print(f"Similar relations for {target_relation}: {similar_relations[i]}")
    target_relation1 = "government.governmental_jurisdiction.governing_officials"
    target_relation2 = "government.politician.government_positions_held"

    rules = generate_path_rules(model, target_relation1, target_relation2, relations)
    # 应用规则
    reasoning_paths = apply_rules(g, rules, q_entity)

    print("✨ Reasoning Paths ⬇️")
    print(reasoning_paths)

    dataset_name = "webqsp"
    checkpoint_path = f'/home/lx/models/kg/rotatE_{dataset_name}/ckpt240602/my_checkpoint.pt'
    training_path = f'/home/lx/datasets/graph_train_set/{dataset_name}/train.txt'
    predictor = KGPredictor(checkpoint_path, training_path)
    lists_of_paths = [path_to_string_with_score(p, predictor) for p in reasoning_paths]
    print("✨ lists_of_paths ⬇️")
    print(lists_of_paths)

    # # 获取与头实体相邻的所有关系
    # q_neighbor_relations = get_adjacent_relations(g, q_entity[0])
    # # 交叉关系
    # crossed_relations = set(similar_relations1) & set(q_neighbor_relations)
    # print(f"Crossed relations: {crossed_relations}")
    # print(f"Total crossed relations: {len(crossed_relations)}")
