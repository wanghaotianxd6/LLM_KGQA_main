import json


def merge_jsonl_by_sent(input_file, output_file, id_prefix='train'):
    """
    合并JSONL文件中相同问题的答案，并输出到新的JSONL文件。

    输出的列包括：id、question、answer、q_entity、a_entity。

    :param id_prefix: 生成的ID前缀
    :param input_file: 输入的JSONL文件路径
    :param output_file: 输出的JSONL文件路径
    """
    # 创建一个空字典，用于存储合并后的数据
    merged_data = {}
    id_counter = 1  # 用于生成id的计数器

    # 读取JSONL文件并合并相同问题的答案
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            sent = data['sent']

            # 如果该问题尚未在字典中，初始化字典
            if sent not in merged_data:
                merged_data[sent] = {
                    'id': f"MedQA-{id_prefix}-{id_counter}",
                    'question': sent,
                    'answer': set(),
                    'q_entity': set(),
                    'a_entity': set()
                }
                id_counter += 1  # 更新ID计数器

            # 合并答案和其他信息，update()方法会自动去重，add()方法不会去重
            merged_data[sent]['answer'].add(data['ans'])    # 用update()会变成只输出一个字符
            merged_data[sent]['q_entity'].update(data['qc_names'])
            merged_data[sent]['a_entity'].update(data['ac_names'])

    # 将集合转换回列表，并写入新的JSONL文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in merged_data.values():
            # 如果元素是集合，转换为列表并排序
            item['answer'] = sorted(item['answer']) if isinstance(item['answer'], set) else item['answer']
            item['q_entity'] = sorted(item['q_entity']) if isinstance(item['q_entity'], set) else item['q_entity']
            item['a_entity'] = sorted(item['a_entity']) if isinstance(item['a_entity'], set) else item['a_entity']
            item['choices'] = []

            # 写入文件
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"✨ 合并完成，结果已输出到 ➡️ {output_file}")


if __name__ == '__main__':
    # 示例：合并MedQA-USMLE数据集的grounded文件
    split_list = ['train', 'validation', 'test']
    for split_name in split_list:
        merge_jsonl_by_sent(
            f'/home/lx/datasets_new/data_preprocessed_biomed/medqa_usmle/grounded/{split_name}.grounded.jsonl',
            f'/home/lx/datasets_new/data_preprocessed_biomed/medqa_usmle/grounded/medkgqa_{split_name}.jsonl',
            f'{split_name}'
        )
