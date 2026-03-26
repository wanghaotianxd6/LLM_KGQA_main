import json
import os

def merge_medkgqa_data(statement_jsonl_path, entity_ground_path, entity_id2name_path, merged_jsonl_path, readable_merged_jsonl_path):
    """
    合并MedKGQA数据集的grounded文件。

    参数：
    - statement_jsonl_path: 问题和答案的JSONL文件路径
    - entity_ground_path: 已grounded的JSONL文件路径
    - entity_id2name_path: 实体ID到名称映射的JSON文件路径
    - merged_jsonl_path: 合并结果输出路径
    - readable_merged_jsonl_path: 人类可读的合并结果输出路径
    """
    # 加载entity_ground_path中的数据，形式为dict的列表
    entity_ground_data = []
    with open(entity_ground_path, 'r', encoding='utf-8') as f:
        for line in f:
            entity_ground_data.append(json.loads(line))

    # 加载entity_id2name_path中的json数据，形式为dict
    with open(entity_id2name_path, 'r', encoding='utf-8') as f:
        entity_id2name = json.load(f)

    merged_data = {}
    id_counter = 1  # 用于生成id的计数器
    duplicate_counter = 0  # 重复问题计数器

    with open(statement_jsonl_path, 'r', encoding='utf-8') as f1:
        for line in f1:
            data1 = json.loads(line)
            question = data1['question']['stem']
            choices = data1['question']['choices']
            answer_key = data1['answerKey']
            # 通过answer_key找到正确答案
            correct_answer = next(
                choice['text']
                for choice in choices
                if choice['label'] == answer_key
            )

            # 从entity_ground_data中找到对应的a_entities，由多个行组成
            a_entities_id = set()
            for data2 in entity_ground_data:
                if data2['sent'] == question:
                    # 确保兼容 ac 是列表的情况
                    if isinstance(data2['ac'], list):
                        a_entities_id.update(data2['ac'])  # 将列表元素逐一添加到集合
                    else:
                        a_entities_id.add(data2['ac'])  # 如果是单个值，直接添加
            # 遍历a_entities，找到对应的实体名
            a_entities = []
            for a_entity_id in a_entities_id:
                # 如果不存在该实体
                if a_entity_id not in entity_id2name:
                    print(f"Entity ID {a_entity_id} not found in entity_id2name. (Question: {question})")
                a_entities.append(entity_id2name[a_entity_id]['primary'])
            # 构建a_entities的实体名choices列表，形式为[{'text': '实体名'}, ...]
            choices_a_entities = []
            for e in a_entities:
                choices_a_entities.append({'text': e})

            # 从entity_ground_data中找到对应的qc和ac
            for data2 in entity_ground_data:
                if data2['sent'] == question and data2['ans'] == correct_answer:
                    q_entity_id = data2['qc']
                    a_entity_id = data2['ac']
                    break
                else:
                    q_entity_id = []
                    a_entity_id = []
            # 遍历qc和ac，找到对应的实体名
            q_entity = []
            a_entity = []
            for entity_id in q_entity_id:
                # 如果不存在该实体
                if entity_id not in entity_id2name:
                    print(f"Entity ID {entity_id} not found in entity_id2name.")
                q_entity.append(entity_id2name[entity_id]['primary'])
            for entity_id in a_entity_id:
                # 如果不存在该实体
                if entity_id not in entity_id2name:
                    print(f"Entity ID {entity_id} not found in entity_id2name.")
                a_entity.append(entity_id2name[entity_id]['primary'])

            # 如果该问题尚未在字典中，初始化字典
            if question not in merged_data:
                merged_data[question] = {
                    # 生成的ID前缀，数字补满五位
                    'id': f"MedKGQA-{os.path.basename(merged_jsonl_path).split('.')[0]}-{id_counter:05d}",
                    'question': question,
                    'answer': set(),
                    'choices': choices,
                    'answer_key': answer_key,
                    'q_entity_id': set(),
                    'q_entity': set(),
                    'a_entity_id': set(),
                    'a_entity': set(),
                    'a_entities_id': set(),
                    'a_entities': set(),
                    'choices_a_entities': choices_a_entities
                }
                id_counter += 1  # 更新ID计数器

                # 合并答案和其他信息
                merged_data[question]['answer'].add(correct_answer)
                merged_data[question]['q_entity'].update(q_entity)
                merged_data[question]['a_entity'].update(a_entity)
                merged_data[question]['q_entity_id'].update(q_entity_id)
                merged_data[question]['a_entity_id'].update(a_entity_id)
                merged_data[question]['a_entities_id'].update(a_entities_id)
                merged_data[question]['a_entities'].update(a_entities)

                # 将set()转换为[]
                merged_data[question]['answer'] = list(merged_data[question]['answer']) if isinstance(merged_data[question]['answer'], set) else merged_data[question]['answer']
                merged_data[question]['q_entity'] = list(merged_data[question]['q_entity']) if isinstance(merged_data[question]['q_entity'], set) else merged_data[question]['q_entity']
                merged_data[question]['a_entity'] = list(merged_data[question]['a_entity']) if isinstance(merged_data[question]['a_entity'], set) else merged_data[question]['a_entity']
                merged_data[question]['q_entity_id'] = list(merged_data[question]['q_entity_id']) if isinstance(merged_data[question]['q_entity_id'], set) else merged_data[question]['q_entity_id']
                merged_data[question]['a_entity_id'] = list(merged_data[question]['a_entity_id']) if isinstance(merged_data[question]['a_entity_id'], set) else merged_data[question]['a_entity_id']
                merged_data[question]['a_entities_id'] = list(merged_data[question]['a_entities_id']) if isinstance(merged_data[question]['a_entities_id'], set) else merged_data[question]['a_entities_id']
                merged_data[question]['a_entities'] = list(merged_data[question]['a_entities']) if isinstance(merged_data[question]['a_entities'], set) else merged_data[question]['a_entities']
            else:
                duplicate_counter += 1
                print(f"Duplicate question count: {duplicate_counter}")

    # 写入新的JSONL文件
    with open(merged_jsonl_path, 'w', encoding='utf-8') as f2:
        for item in merged_data.values():
            f2.write(json.dumps(item, ensure_ascii=False) + '\n')
    with open(readable_merged_jsonl_path, 'w', encoding='utf-8') as f3:
        for item in merged_data.values():
            f3.write(json.dumps(item, ensure_ascii=False, indent=4) + '\n')
    print(f"✨ 合并完成，结果已输出到 ➡️ {merged_jsonl_path}")


if __name__ == '__main__':
    # 示例：合并MedQA-USMLE数据集的grounded文件
    split_list = ['train', 'validation', 'test']
    base_path = "/home/lx/datasets2025/medkgqa/qa_data_clean"

    for split_name in split_list:
        merge_medkgqa_data(
            statement_jsonl_path=f"{base_path}/raw/statement/{split_name}.statement.jsonl",
            entity_ground_path=f"{base_path}/raw/grounded/{split_name}.grounded.jsonl",
            entity_id2name_path="/home/lx/datasets2025/medkgqa/graph_entity_alias/ddb_names_output.json",
            merged_jsonl_path=f"{base_path}/cleaned/{split_name}.jsonl",
            readable_merged_jsonl_path=f"{base_path}/cleaned/{split_name}_readable.jsonl"
        )
