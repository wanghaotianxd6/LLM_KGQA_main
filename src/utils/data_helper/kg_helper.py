import random


def convert_triples_to_list_and_save(input_file, output_file):
    """
    将制表符分隔的三元组文本文件转换为列表形式并保存到新文件

    参数:
        input_file (str): 输入文件路径
        output_file (str): 输出文件路径
    """
    triples_list = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            # 移除首尾空白字符
            line = line.strip()
            if not line:  # 跳过空行
                continue

            # 按制表符分割成三元组
            parts = line.split('\t')
            if len(parts) == 3:
                triples_list.append(parts)
            else:
                print(f"警告：跳过格式不正确的行: {line}")

    # 将列表保存到输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(str(triples_list))

    print(f"转换完成！结果已保存到 {output_file}")


def write_mapping_to_file_path(mapping, file_dir, file_name):
    with open(f"{file_dir}/{file_name}", "w", encoding='utf-8') as file:
        for item, item_id in sorted(mapping.items(), key=lambda item: item[1]):
            file.write(f"{item}\t{item_id}\n")
    print(f"Mapping has been written to {file_name} at {file_dir}")


def create_mapping(graph):
    seen_triples = set()
    entity_to_id = {}
    relation_to_id = {}
    current_entity_id = 0
    current_relation_id = 0
    for sublist in graph:
        head_entity, relation, tail_entity = sublist
        h = head_entity.strip()
        r = relation.strip()
        t = tail_entity.strip()
        triple = (h, r, t)
        if triple not in seen_triples:
            seen_triples.add(triple)
            if h not in entity_to_id:
                entity_to_id[h] = current_entity_id
                current_entity_id += 1
            if t not in entity_to_id:
                entity_to_id[t] = current_entity_id
                current_entity_id += 1
            if r not in relation_to_id:
                relation_to_id[r] = current_relation_id
                current_relation_id += 1

    # Check for uniqueness
    if len(set(entity_to_id.values())) != len(entity_to_id):
        raise ValueError("Duplicate entity IDs found")
    if len(set(relation_to_id.values())) != len(relation_to_id):
        raise ValueError("Duplicate relation IDs found")

    return entity_to_id, relation_to_id


def gen_split(train_file_path, save_path):
    # 读取 train.txt 中的所有行
    with open(train_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        # 随机抽取 x% 行用于 valid.txt 和 test.txt
        valid_lines = random.sample(lines, int(len(lines) * 0.1))
        test_lines = random.sample(lines, int(len(lines) * 0.1))
        # 写入 valid.txt
        with open(f"{save_path}/valid.txt", 'w', encoding='utf-8') as f:
            f.writelines(valid_lines)
        # 写入 test.txt
        with open(f"{save_path}/test.txt", 'w', encoding='utf-8') as f:
            f.writelines(test_lines)
    print(f"已从 {train_file_path} 中抽取 {len(valid_lines)} 行用于 valid 和 {len(test_lines)} 行用于 test")