import json
import os

from src.utils.util_file import load_jsonl


def filter_jsonl_data(input_file, duplicate_file_path, output_file):
    """
    从指定的JSONL文件中筛选出q_entity为空或a_entity为空或q_entity、a_entity都为空的数据,并将结果写入新的JSONL文件。

    参数:
    input_file (str): 输入JSONL文件的路径
    output_file (str): 输出JSONL文件的路径

    返回值:
    int: 筛选出的数据条数
    """
    # 读取JSONL文件
    data = load_jsonl(input_file)

    # 筛选出满足要求的数据
    duplicate_data = []
    filtered_data = []
    all_count = 0
    duplicate_count = 0
    filtered_count = 0
    for item in data:
        all_count += 1
        if not item['q_entity'] or not item['a_entity']:
            duplicate_count += 1
            duplicate_data.append(item)
        else:
            filtered_count += 1
            filtered_data.append(item)
    # 将筛选出的不需要的数据写入新的JSONL文件
    with open(duplicate_file_path, 'w') as f:
        for item in duplicate_data:
            f.write(json.dumps(item) + '\n')
    # 将筛选后的数据写入新的JSONL文件
    with open(output_file, 'w') as f:
        for item in filtered_data:
            f.write(json.dumps(item) + '\n')

    print(f'📝 Input file: {input_file}')
    print(f'All data count: {all_count}')
    print(f'Duplicate data count: {duplicate_count}')
    print(f'Filtered data count: {filtered_count}')
    print(f'Filtered data count percentage: {filtered_count / all_count * 100:.3f}%')
    print(f'✨ 筛选完成，结果已输出到 ➡️ {output_file}')


if __name__ == '__main__':
    input_dir = '/home/lx/datasets2025/medkgqa/qa_data_clean/processed'
    duplicate_dir = '/home/lx/datasets2025/medkgqa/qa_data_clean/processed/duplicate'
    output_dir = '/home/lx/datasets2025/medkgqa/qa_data_clean/processed/cleaned'
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(duplicate_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    split_list = ['train', 'validation', 'test']
    for split_name in split_list:
        input_path = f'{input_dir}/{split_name}.jsonl'
        duplicate_path = f'{duplicate_dir}/{split_name}_duplicate_data.jsonl'
        output_path = f'{output_dir}/{split_name}_filtered_data.jsonl'
        filter_jsonl_data(input_path, duplicate_path, output_path)

# Output:
# 📝 Input file: /home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/train.jsonl
# All data count: 10176
# Duplicate data count: 6354
# Filtered data count: 3822
# Filtered data count percentage: 37.559%
# ✨ 筛选完成，结果已输出到 ➡️ /home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/train_filtered_data.jsonl
# 📝 Input file: /home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/validation.jsonl
# All data count: 1272
# Duplicate data count: 794
# Filtered data count: 478
# Filtered data count percentage: 37.579%
# ✨ 筛选完成，结果已输出到 ➡️ /home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/validation_filtered_data.jsonl
# 📝 Input file: /home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/test.jsonl
# All data count: 1273
# Duplicate data count: 766
# Filtered data count: 507
# Filtered data count percentage: 39.827%
# ✨ 筛选完成，结果已输出到 ➡️ /home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/test_filtered_data.jsonl
