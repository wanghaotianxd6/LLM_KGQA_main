import json

from src.utils.util_file import load_jsonl

if __name__ == '__main__':
    # 加载数据集
    split_list = ['train', 'validation', 'test']
    for split in split_list:
        data_path = f"/home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/{split}.jsonl"
        data_path_q = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_q2.jsonl"
        data_path_a = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_a2.jsonl"
        output_path = f"/home/lx/datasets2025/medkgqa/qa_data_clean/processed/{split}.jsonl"

        # 加载输入数据
        data = load_jsonl(data_path)
        data_q = load_jsonl(data_path_q)
        data_a = load_jsonl(data_path_a)

        # 处理数据
        # 创建一个字典用于存储q2和a2文件的内容，方便根据id查找
        q2_dict = {entry['id']: entry['q_entity_process2'] for entry in data_q}
        a2_dict = {entry['id']: entry['a_entity_process2'] for entry in data_a}

        # 更新data中的q_entity和a_entity字段，同时保证原有数据不丢失
        for entry in data:
            # 更新q_entity字段，如果在q2中找到了匹配的id
            if entry['id'] in q2_dict:
                entry['q_entity'] = q2_dict[entry['id']]

            # 更新a_entity字段，如果在a2中找到了匹配的id
            if entry['id'] in a2_dict:
                entry['a_entity'] = a2_dict[entry['id']]

        # 保存更新后的数据到output文件
        with open(output_path, 'w', encoding='utf-8') as output_file:
            for entry in data:
                output_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"处理完成，已保存到文件 {output_path}")
