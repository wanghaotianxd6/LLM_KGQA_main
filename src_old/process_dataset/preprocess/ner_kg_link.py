import json

import numpy as np
from tqdm import tqdm

from src.utils.util_file import load_jsonl, load_entities_from_txt
from src.utils.util_model import load_embedding_model


# class EntityLinker:
#     def __init__(
#             self,
#             emb_model_path="/home/lx/models/all-mpnet-base-v2",
#             entities_path="/home/lx/datasets2025/medkgqa/graph_train_set/entity2id.txt"
#     ):
#         self.emb_model = load_embedding_model(emb_model_path)
#         self.entity_list = load_entities_from_txt(entities_path)


# 核心函数：计算一组向量与目标向量的余弦相似度
def calculate_cosine_similarity(entity_list_emb, source_emb):
    """
    计算一组向量与目标向量的余弦相似度
    :param entity_list_emb: 2D numpy array, shape (n, d), n是实体个数，d是向量维度
    :param source_emb: 1D numpy array, shape (d,), 源实体向量
    :return: 1D numpy array, shape (n,), 每个实体与源实体的相似度
    """
    # 防止分母为0的情况，添加一个微小值epsilon
    epsilon = 1e-10
    # 计算分子：点积
    dot_product = np.dot(entity_list_emb, source_emb)
    # 计算分母：向量模长的乘积
    norm_entity_list = np.linalg.norm(entity_list_emb, axis=1)
    norm_source = np.linalg.norm(source_emb)
    cosine_similarities = dot_product / (norm_entity_list * norm_source + epsilon)
    return cosine_similarities


# 主函数：找到相似实体
def find_similar_entity(entity_list, source_entity, similar_rate=0.5):
    """
    找到与源实体相似的实体
    :param entity_list: list of str, 实体列表
    :param source_entity: str, 源实体
    :param similar_rate: float, 相似度阈值
    :return: list of str, 相似实体列表
    """
    # 获取向量表示
    entity_list_emb = emb_model.encode(entity_list)
    source_emb = emb_model.encode([source_entity])[0]

    # 使用核心函数计算相似度
    similarities = calculate_cosine_similarity(entity_list_emb, source_emb)

    # 获取相似度降序排列的索引
    top_indices = np.argsort(similarities)[::-1]

    # 获取前几个关系及其相似度
    top_relations = [(entity_list[idx], similarities[idx]) for idx in top_indices]
    similar_relations = []

    # 收集相似度大于阈值的关系
    for relation, similarity in top_relations:
        if similarity > similar_rate:
            similar_relations.append(relation)
            print(f"Relation: {relation}, Similarity: {similarity:.2f}")

    return similar_relations


def find_similar_entity_by_emb(target_emb_list, source_emb, similar_rate=0.5):
    """
    找到与源实体相似的实体
    :param target_emb_list: list of numpy array, 实体向量列表
    :param source_emb: numpy array, 源实体向量
    :param similar_rate: float, 相似度阈值
    """
    # 使用核心函数计算相似度
    similarities = calculate_cosine_similarity(target_emb_list, source_emb)

    # 获取相似度降序排列的索引
    top_indices = np.argsort(similarities)[::-1]
    # 获取索引对应的名称
    top_entities = [(entity_list[idx], similarities[idx]) for idx in top_indices]
    similar_entities = []
    # 收集相似度大于阈值的实体
    for entity, similarity in top_entities:
        if similarity > similar_rate:
            similar_entities.append(entity)
            # print(f"Entity: {entity}, Similarity: {similarity:.2f}")
    # 返回大于阈值里相似度最高的一个实体和相似度
    # 如果相似度大于阈值的实体存在，则返回相似度最高的实体和相似度
    if len(similar_entities) > 0:
        return similar_entities[0], similarities[top_indices[0]]

    else:  # 否则返回 None
        return None, None


def test1():
    test_data = "acute lung injury"
    test_data_emb = emb_model.encode([test_data])[0]
    get_entity, _ = find_similar_entity_by_emb(entity_emb_list, test_data_emb, 0.8)


def test2():
    test_list = ["acute lung injury", "cell type", "diffuse pulmonary viral infection", "48 years",
                 "alveolar epithelium"]
    for test in test_list:
        test_emb = emb_model.encode([test])[0]
        get_entity, _ = find_similar_entity_by_emb(entity_emb_list, test_emb, 0.5)
        if get_entity:
            print(f"实体 {test} 的相似实体为 {get_entity}")
        else:
            print(f"实体 {test} 不存在相似大于0.5的实体")


if __name__ == '__main__':
    # 加载embedding模型
    emb_model = load_embedding_model("/home/lx/models/all-mpnet-base-v2")
    # 加载实体集
    entity_path = "/home/lx/datasets2025/medkgqa/graph_train_set/entity2id.txt"
    entity_list = load_entities_from_txt(entity_path)
    entity_emb_list = emb_model.encode(entity_list)
    # 加载数据集
    split_list = ['train', 'validation', 'test']
    for split in split_list:
        data_path = f"/home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/{split}.jsonl"
        data_path_q1 = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_q1.jsonl"
        data_path_a1 = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_a1.jsonl"

        # 加载数据
        data = load_jsonl(data_path)
        data_q1 = load_jsonl(data_path_q1)
        data_a1 = load_jsonl(data_path_a1)

        # 保存到新文件
        count = 0
        with open(f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_q2.jsonl", "w", encoding="utf-8") as f:
            for item in tqdm(data_q1, desc="Processing items", unit="item"):
                processed_entities = set()
                if "error_obj" not in item['q_entity_process1']:
                    for entity in item['q_entity_process1']:
                        entity_emb = emb_model.encode([entity])[0]
                        get_entity, similarity = find_similar_entity_by_emb(entity_emb_list, entity_emb, 0.5)
                        if get_entity:
                            print(f"q_ner_entity实体 {entity} 的相似实体为 {get_entity}，相似度为 {similarity:.2f}")
                            processed_entities.add(get_entity)
                        else:
                            print(f"q_ner_entity实体 {entity} 不存在相似大于0.5的实体")
                else:
                    entity_emb = emb_model.encode(item["question"])[0]
                    get_entity, similarity = find_similar_entity_by_emb(entity_emb_list, entity_emb, 0.5)
                    if get_entity:
                        print(f"question实体 {item['question']} 的相似实体为 {get_entity}，相似度为 {similarity:.2f}")
                        processed_entities.add(get_entity)
                    else:
                        print(f"question实体 {item['question']} 不存在相似大于0.5的实体")
                item['q_entity_process2'] = list(processed_entities)
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                f.flush()
                count += 1
        print(f"处理完成，共处理 {count} 条数据")

        count2 = 0
        with open(f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_a2.jsonl", "w", encoding="utf-8") as f:
            for item in tqdm(data_a1, desc="Processing items", unit="item"):
                processed_entities = set()
                if "error_obj" not in item['a_entity_process1']:
                    for entity in item['a_entity_process1']:
                        entity_emb = emb_model.encode([entity])[0]
                        get_entity, similarity = find_similar_entity_by_emb(entity_emb_list, entity_emb, 0.5)
                        if get_entity:
                            print(f"a_ner_entity实体 {entity} 的相似实体为 {get_entity}，相似度为 {similarity:.2f}")
                            processed_entities.add(get_entity)
                        else:
                            print(f"a_ner_entity实体 {entity} 不存在相似大于0.5的实体")
                else:
                    for entity in item['answer']:
                        entity_emb = emb_model.encode([entity])[0]
                        get_entity, similarity = find_similar_entity_by_emb(entity_emb_list, entity_emb, 0.5)
                        if get_entity:
                            print(f"answer实体 {entity} 的相似实体为 {get_entity}，相似度为 {similarity:.2f}")
                            processed_entities.add(get_entity)
                        else:
                            print(f"answer实体 {entity} 不存在相似大于0.5的实体")
                item['a_entity_process2'] = list(processed_entities)
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                f.flush()
                count2 += 1
        print(f"处理完成，共处理 {count2} 条数据")
