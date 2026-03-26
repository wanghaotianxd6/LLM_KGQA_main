import json


def collect_entities_from_jsonl(jsonl_file_path):
    """
    从 JSONL 文件中收集 q_entity 和 a_entity 中的所有实体。
    :param jsonl_file_path: JSONL 文件路径
    :return: 包含所有实体的集合
    """
    entity_set = set()
    with open(jsonl_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                data = json.loads(line.strip())
                entity_set.update(data.get("q_entity", []))
                entity_set.update(data.get("a_entity", []))
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
    print(f"Total: {len(entity_set)} entities in JSONL file")
    return entity_set


def collect_entities_from_alias_jsonl(jsonl_file_path):
    entity_set = set()
    with open(jsonl_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                data = json.loads(line.strip())
                # primary为字符串，首选需要转换为列表
                entity_set.add(data.get("primary"))
                # secondary为列表，直接添加
                entity_set.update(data.get("secondary", []))
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
    # print(entity_set)
    print(f"Total: {len(entity_set)} entities in Alias JSONL file")
    return entity_set


def check_missing_entities_from_jsonl(jsonl_file_path, alias_jsonl_file_path):
    entity_set = collect_entities_from_jsonl(jsonl_file_path)
    alias_entity_set = collect_entities_from_alias_jsonl(alias_jsonl_file_path)
    missing_entities = alias_entity_set - entity_set
    print(f"Total: {len(missing_entities)} entities not in JSONL file")
    return missing_entities


def find_missing_entities(entity_set, entity2id_file_path):
    """
    比对实体集合与 entity2id 文件，找出不存在于 entity2id 中的实体。
    :param entity_set: 从 JSONL 文件中收集的实体集合
    :param entity2id_file_path: entity2id.txt 文件路径
    :return: 不在 entity2id 文件中的实体集合
    """
    entity2id_set = set()
    with open(entity2id_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            entity_name, _ = line.strip().split('\t', 1)
            entity2id_set.add(entity_name)
    # print(entity2id_set)
    missing_entities = entity_set - entity2id_set
    print(f"Total: {len(missing_entities)} entities not in entity2id.txt")
    return missing_entities


def main():
    # 定义文件路径
    jsonl_file_path = "/home/lx/datasets2025/medkgqa/standard_qa_jsonl/test.jsonl"
    entity2id_file_path = "/home/lx/datasets2025/medkgqa/graph_train_set/entity2id.txt"

    # 收集 JSONL 文件中的实体
    entity_set = collect_entities_from_jsonl(jsonl_file_path)

    # 比对并找出缺失实体
    missing_entities = find_missing_entities(entity_set, entity2id_file_path)

    # 打印缺失实体（如需要）
    # for entity in missing_entities:
    #     print(entity)


if __name__ == "__main__":
    alias_jsonl_file_path = "/home/lx/datasets2025/medkgqa/graph_entity_alias/sorted_ddb_names_output.jsonl"
    entity_set1 = collect_entities_from_alias_jsonl(alias_jsonl_file_path)
    # jsonl_file_path = "/home/lx/datasets2025/medkgqa/standard_qa_jsonl/train.jsonl"
    # entity_set2 = collect_entities_from_jsonl(jsonl_file_path)
    # missing_entities = entity_set2 - entity_set1
    # print(f"Total: {len(missing_entities)} entities not in JSONL file")
    # # 百分比
    # print(f"Percentage: {len(missing_entities) / len(entity_set2) * 100:.2f}%")

    jsonl_file_path = "/home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/validation.jsonl"
    entity_set2 = collect_entities_from_jsonl(jsonl_file_path)
    missing_entities = entity_set2 - entity_set1
    print(f"Total: {len(missing_entities)} entities not in JSONL file")
    # 百分比
    print(f"Percentage: {len(missing_entities) / len(entity_set2) * 100:.2f}%")

    # jsonl_file_path = "/home/lx/datasets2025/medkgqa/standard_qa_jsonl/test.jsonl"
    # entity_set2 = collect_entities_from_jsonl(jsonl_file_path)
    # missing_entities = entity_set2 - entity_set1
    # print(f"Total: {len(missing_entities)} entities not in JSONL file")
    # # 百分比
    # print(f"Percentage: {len(missing_entities) / len(entity_set2) * 100:.2f}%")
