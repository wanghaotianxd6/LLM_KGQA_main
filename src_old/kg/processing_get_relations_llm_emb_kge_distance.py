import ast
import json
import os
import sys

import networkx as nx
import numpy as np

import torch
from pykeen.constants import PYKEEN_CHECKPOINTS
from pykeen.models import RotatE
from pykeen.triples import TriplesFactory
from datasets import load_dataset

from src.utils.util_model import load_embedding_model

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/..")
import utils
from src.process_kg.util_predictor import KGPredictor, path_to_string_with_score


def remove_duplicates(list_of_lists):
    # 将每个子列表转化为元组，进行去重
    unique_tuples = set(tuple(sublist) for sublist in list_of_lists)
    # 将去重后的元组转化回列表
    unique_lists = [list(t) for t in unique_tuples]
    return unique_lists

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

def read_graph_file(file_path: str) -> list:
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    return ast.literal_eval(content)

def read_and_collect_predicted_paths_with_ids(file_path):
    collected_predicted_paths = []
    with open(file_path, 'r') as file:
        for line in file:
            record = json.loads(line)
            ground_paths = record.get("ground_paths")
            if ground_paths and ground_paths != [[]]:
                predicted_paths = record.get("predicted_paths")
                record_id = record.get("id")
                for path in predicted_paths:
                    collected_predicted_paths.append({"id": record_id, "predicted_path": path})
    return collected_predicted_paths

def read_ground_paths_with_id(file_path, id):
    # collected_ground_paths = []
    with open(file_path, 'r') as file:
        for line in file:
            record = json.loads(line)
            if record.get("id") == id:
                ground_paths = record.get("ground_paths")
                # for path in ground_paths:
                #     collected_ground_paths.append({"id": id, "ground_paths": path})
    return ground_paths

def read_predicted_paths(file_path, id):
    with open(file_path, 'r') as file:
        for line in file:
            record = json.loads(line)
            if record.get("id") == id:
                predicted_paths = record.get("predicted_paths")
                return predicted_paths

def get_row_by_id(dataset, split, target_id):
    data_split = dataset[split]
    for data in data_split:
        if data.get("id") == target_id:
            return data
    return None

def generate_path_rules_all(model, target_relations, relations, similar_rate=0.5):
    if len(target_relations) == 1:
        # 处理只有一个目标关系的特殊情况
        embeddings = model.encode(relations)
        target_embedding = model.encode([target_relations[0]])[0]
        similar_relations = find_similar_relations(embeddings, target_embedding, relations, similar_rate=similar_rate)
        similar_relations = list(set(similar_relations))
        rules = [[target_relations[0]]] + [[similar_relation] for similar_relation in similar_relations]
        return remove_duplicates(rules)

    # 对所有关系进行编码
    embeddings = model.encode(relations)
    target_embeddings = model.encode(target_relations)

    # 寻找相似关系
    similar_relations_list = []
    for target_embedding in target_embeddings:
        similar_relations = find_similar_relations(embeddings, target_embedding, relations, similar_rate=similar_rate)
        similar_relations = list(set(similar_relations))
        similar_relations_list.append(similar_relations)

    # 生成规则
    rules = []
    for i, target_relation in enumerate(target_relations):
        for similar_relation in similar_relations_list[i]:
            rule = target_relations.copy()
            rule[i] = similar_relation
            rules.append(rule)
    return remove_duplicates(rules)

def find_best_matching_threshold(model, target_relations, relations, ground_paths, start_rate=0.01, end_rate=1.00, step=0.01):
    best_rate = None
    best_rules = None
    for rate in [round(x * 0.01, 2) for x in range(int(start_rate * 100), int(end_rate * 100) + 1, int(step * 100))]:
        rules = generate_path_rules_all(model, target_relations, relations, similar_rate=rate)
        for path in ground_paths:
            if path in rules:
                best_rate = rate
                best_rules = rules
    return best_rate, best_rules

def find_similar_relations_with_kge(my_model, target_relation, train, similarity_threshold=0.6):
    try:
        # 获取关系ID
        relation_id = train.relation_to_id[target_relation]
    except KeyError:
        # print(f"Error: The target relation '{target_relation}' does not exist in the training data.")
        return []

    # 获取所有关系的嵌入
    relation_representation_modules = my_model.relation_representations
    relation_embeddings = relation_representation_modules[0]
    relation_embedding_tensor = relation_embeddings(indices=None)

    # 获取特定关系的嵌入
    specific_relation_embedding = relation_embedding_tensor[relation_id]

    # 将复数嵌入向量转换为实数向量
    relation_embedding_real = relation_embedding_tensor.real
    relation_embedding_imag = relation_embedding_tensor.imag
    specific_relation_embedding_real = specific_relation_embedding.real
    specific_relation_embedding_imag = specific_relation_embedding.imag
    # 计算实部和虚部的余弦相似度
    cosine_similarities_real = torch.nn.functional.cosine_similarity(
        relation_embedding_real,
        specific_relation_embedding_real.unsqueeze(0),
        dim=1
    )
    cosine_similarities_imag = torch.nn.functional.cosine_similarity(
        relation_embedding_imag,
        specific_relation_embedding_imag.unsqueeze(0),
        dim=1
    )
    # 综合实部和虚部的余弦相似度
    cosine_similarities = (cosine_similarities_real + cosine_similarities_imag) / 2
    # 使用sigmoid函数将余弦相似度归一化到0-1之间
    normalized_cosine_similarities = torch.sigmoid(cosine_similarities)
    # 获取所有关系的ID并排序
    sorted_indices = torch.argsort(normalized_cosine_similarities, descending=True)
    # 获取所有相似关系的标签和相似度
    all_closest_relations = []
    all_closest_relations_with_similarity = []
    id_to_relation = {v: k for k, v in train.relation_to_id.items()}
    for idx in sorted_indices:
        if idx.item() in id_to_relation:
            similarity = normalized_cosine_similarities[idx].item()
            if similarity > similarity_threshold:
                relation_label = id_to_relation[idx.item()]
                all_closest_relations.append(relation_label)
                all_closest_relations_with_similarity.append((relation_label, similarity))
    return all_closest_relations

def generate_path_rules_all_with_kge(my_model, target_relations, train, similar_rate=0.5):
    if len(target_relations) == 1:
        similar_relations = find_similar_relations_with_kge(my_model, target_relations[0], train, similarity_threshold=similar_rate)
        similar_relations = list(set(similar_relations))
        rules = [[target_relations[0]]] + [[similar_relation] for similar_relation in similar_relations]
        return remove_duplicates(rules)

    # 寻找相似关系
    similar_relations_list = []
    for target_rel in target_relations:
        similar_relations = find_similar_relations_with_kge(my_model, target_rel, train, similarity_threshold=similar_rate)
        similar_relations = list(set(similar_relations))
        similar_relations_list.append(similar_relations)

    # 生成规则
    rules = []
    for i, target_relation in enumerate(target_relations):
        for similar_relation in similar_relations_list[i]:
            rule = target_relations.copy()
            rule[i] = similar_relation
            rules.append(rule)
    return remove_duplicates(rules)

def find_best_matching_threshold_with_kge(model, target_relations, train, ground_paths, start_rate=0.01, end_rate=1.00, step=0.01):
    best_rate = None
    best_rules = None
    for rate in [round(x * 0.01, 2) for x in range(int(start_rate * 100), int(end_rate * 100) + 1, int(step * 100))]:
        rules = generate_path_rules_all_with_kge(model, target_relations, train, similar_rate=rate)
        for path in ground_paths:
            if path in rules:
                best_rate = rate
                best_rules = rules
    return best_rate, best_rules


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = '/home/lx/models/kg/rotatE_webqsp/ckpt240602/my_checkpoint.pt'
    checkpoint = torch.load(PYKEEN_CHECKPOINTS.joinpath(checkpoint_path), map_location=device)
    training_path = '/home/lx/datasets/graph_train_set/webqsp/train.txt'

    train = TriplesFactory.from_path(
        path=training_path,
        entity_to_id=checkpoint['entity_to_id_dict'],
        relation_to_id=checkpoint['relation_to_id_dict'],
        create_inverse_triples=True,
    )

    my_model = RotatE(
        triples_factory=train,
        predict_with_sigmoid=True,
        random_seed=42,
    )
    my_model.load_state_dict(checkpoint['model_state_dict'])
    # 加载数据集
    dataset_path = "/home/lx/datasets/RoG-webqsp"
    split = "test"
    test_dataset = load_dataset(dataset_path)
    # 读取文件并返回所有符合条件的 predicted_paths 及其对应的id
    file_path = '/home/lx/ideallove/LLM-KGQA-dev-all/dev_removed_lines_webqsp.jsonl'
    predicted_paths_with_ids = read_and_collect_predicted_paths_with_ids(file_path)

    model = load_embedding_model("/home/lx/models/LaBSE")

    # target_id = "WebQTest-12"  # 替换为你要查找的实际ID
    #
    # predicted_paths = read_predicted_paths(file_path, target_id)
    # print(predicted_paths)
    #
    # rels = []
    # current_row = get_row_by_id(test_dataset, split, target_id)
    # graph = current_row.get("graph")
    # for triple in graph:
    #     rel = triple[1]  # 获取中间的关系
    #     rels.append(rel)
    # rels = list(set(rels))
    #
    # target_relations = ["government.governmental_jurisdiction.governing_officials", "government.politician.government_positions_held"]
    # rules1 = generate_path_rules_all(model, target_relations, rels, similar_rate=0.82)
    # rules2 = generate_path_rules_all_with_kge(my_model, target_relations, train, similar_rate=0.47)
    # # 找出共同值
    # common_rules = [rule for rule in rules1 if rule in rules2]
    # # 读取目标路径
    # target_ground_paths = read_ground_paths_with_id(file_path, target_id)
    # # 检查是否有匹配的路径
    # matched_paths = [path for path in target_ground_paths if path in common_rules]
    # if matched_paths:
    #     print("Matched Paths: ", matched_paths)
    # else:
    #     print("Not Matched")

    # # 查找最佳匹配的阈值
    # best_threshold, matched_rules = find_best_matching_threshold(model, target_relations, rels, target_ground_paths)
    # if best_threshold is not None:
    #     print(f"Best matched at threshold: {best_threshold}")
    #     print("Matched Rules:", matched_rules)
    # else:
    #     print("No matching threshold found")

    # 评测：查找最佳匹配的阈值
    with open(file_path, 'r') as file:
        # threshold_counts = {}  # 初始化记录阈值出现次数的字典
        for line in file:
            record = json.loads(line)
            record_id = record.get("id")
            ground_paths = record.get("ground_paths")

            rels = []
            current_row = get_row_by_id(test_dataset, split, record_id)
            graph = current_row.get("graph")
            for triple in graph:
                rel = triple[1]  # 获取中间的关系
                rels.append(rel)
            rels = list(set(rels))

            if ground_paths and ground_paths != [[]]:
                predicted_paths = record.get("predicted_paths")
                # print(f"ID: {record_id}, Predicted Path: {predicted_paths}")
                for target_path in predicted_paths:
                    # 查找最佳匹配的阈值
                    best_threshold1, matched_rules1 = find_best_matching_threshold(model, target_path, rels, ground_paths)
                    best_threshold2, matched_rules2 = find_best_matching_threshold_with_kge(my_model, target_path, train, ground_paths)
                    if best_threshold1 is not None and best_threshold2 is not None:
                        common_rules = [rule for rule in matched_rules1 if rule in matched_rules2]
                        matched_paths = [path for path in ground_paths if path in common_rules]
                        if matched_paths:
                            print(f"{record_id}➡️  {target_path}➡️  {len(common_rules)}")
                        else:
                            print(f"{record_id}➡️  {target_path}➡️  Not Matched")
                    else:
                        print(f"{record_id}➡️  {target_path}➡️  No matching threshold found")
        #             if best_threshold is not None:
        #                 print(f"{record_id}➡️  {target_path}➡️  Best matched at threshold: {best_threshold}")
        #                 # print("Matched Rules:", matched_rules)
        #                 # 记录阈值出现的次数
        #                 if best_threshold in threshold_counts:
        #                     threshold_counts[best_threshold] += 1
        #                 else:
        #                     threshold_counts[best_threshold] = 1
        #             else:
        #                 print(f"{record_id}➡️  {target_path}➡️  No matching threshold found")
        #                 # 记录未匹配成功的情况
        #                 if 'No matching threshold' in threshold_counts:
        #                     threshold_counts['No matching threshold'] += 1
        #                 else:
        #                     threshold_counts['No matching threshold'] = 1
        # # 输出每个阈值出现的次数
        # print("Threshold counts:", threshold_counts)


    # # 加载数据集
    # dataset_path = "/home/lx/datasets/RoG-webqsp"
    # split = "test"
    # data_index = 7
    #
    # _, relations, graph = load_target_relations(dataset_path, split, data_index)
    # g = utils.build_graph(graph)
    #
    # # 加载模型
    # model = load_embedding_model("/home/lx/models/LaBSE")
    #
    # target_relation1 = "government.governmental_jurisdiction.governing_officials"
    # embeddings = model.encode(relations)
    # target_embedding1 = model.encode([target_relation1])[0]
    # similar_relations1 = find_similar_relations(embeddings, target_embedding1, relations, similar_rate=0.5)
    # similar_relations1 = list(set(similar_relations1))






    #
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # checkpoint_path = '/home/lx/models/kg/rotatE_webqsp/ckpt240602/my_checkpoint.pt'
    # training_path = '/home/lx/datasets/graph_train_set/webqsp/train.txt'
    # checkpoint = torch.load(PYKEEN_CHECKPOINTS.joinpath(checkpoint_path))
    #
    # train = TriplesFactory.from_path(
    #     path=training_path,
    #     entity_to_id=checkpoint['entity_to_id_dict'],
    #     relation_to_id=checkpoint['relation_to_id_dict'],
    #     create_inverse_triples=True,
    # )
    #
    # my_model = RotatE(
    #     triples_factory=train,
    #     predict_with_sigmoid=True,
    #     random_seed=42,
    # )
    # my_model.load_state_dict(checkpoint['model_state_dict'])
    #
    # # 获取 relation_to_id 字典
    # relation_label = "government.governmental_jurisdiction.governing_officials"
    # relation_id = train.relation_to_id[relation_label]
    #
    # # 获取所有关系的嵌入
    # relation_representation_modules = my_model.relation_representations
    # relation_embeddings = relation_representation_modules[0]
    # relation_embedding_tensor = relation_embeddings(indices=None)
    #
    # # 获取特定关系的嵌入
    # specific_relation_embedding = relation_embedding_tensor[relation_id]
    #
    # # 计算所有关系与特定关系之间的欧氏距离
    # distances = torch.norm(relation_embedding_tensor - specific_relation_embedding, dim=1)
    # closest_relation_ids = torch.argsort(distances)  # 排序所有距离
    #
    # # 第一步方法：基于余弦相似度的关系检索
    # similar_relations1 = find_similar_relations(embeddings, target_embedding1, relations, similar_rate=0.6)
    # similar_relations1 = list(set(similar_relations1))
    #
    # # 第二步方法：基于欧氏距离的关系检索
    # closest_relations = []
    # id_to_relation = {v: k for k, v in train.relation_to_id.items()}
    # for idx in closest_relation_ids:
    #     if idx.item() in id_to_relation:
    #         relation_label = id_to_relation[idx.item()]
    #         distance = distances[idx].item()
    #         closest_relations.append((relation_label, distance))
    #
    # print("✨ closest_relations ⬇️")
    # # 输出结果 包含排序序号
    # for i, relation in enumerate(closest_relations, 1):
    #     print(f"Relation {i}: '{relation[0]}' Distance: {relation[1]:.4f}")
    # print("✨ closest_relations ⬆️")
    #
    # # 获取关系标签
    # # 定义比率
    # ratio = 1
    #
    # # 计算实际需要的数量 N
    # total_count = len([relation for relation in closest_relations if relation[0] in relations])
    # N = int(total_count * ratio)
    #
    # # 使用传统的 for 循环来获取关系标签
    # closest_relation_labels = []
    # for relation in closest_relations:
    #     if relation[0] in relations:
    #         closest_relation_labels.append(relation[0])
    #         if len(closest_relation_labels) == N:
    #             break
    #
    # # 求两种方法的交集并保持顺序
    # common_relations = [relation for relation in closest_relation_labels if relation in similar_relations1]
    #
    # # 输出结果
    # for i, relation in enumerate(common_relations, 1):
    #     print(f"Common relation {i}: '{relation}'")
