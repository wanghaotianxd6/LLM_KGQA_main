"""
此文件用于处理 JSONL 文件，将其转换为 DataFrame，并保存为 parquet 格式。
作者：Aqua Li(@ideallove)
创建日期：2024-09-12
修改日期：2025-05-23
"""

import os

from src.utils.file_helper import read_jsonl, jsonl_to_dataframe, save_to_parquet

if __name__ == '__main__':
    # 示例：将 MedKGQA 数据集的 JSONL 文件转换为 parquet 格式
    # 数据集名称和目录
    dataset_name = 'medkgqa'  # 数据集名称
    input_dataset_dir = f'/home/lx/datasets2025/{dataset_name}/qa_data_clean/processed/cleaned'  # 数据集目录
    output_dataset_dir = f'/home/lx/datasets2025/standard/{dataset_name}/data'  # 输出目录

    # 如果输出目录不存在，则创建目录
    os.makedirs(output_dataset_dir, exist_ok=True)

    # 分割列表
    split_list = ['train', 'validation', 'test']

    # 遍历分割列表，处理每个分割的数据
    for split_name in split_list:
        input_file = f'{input_dataset_dir}/{split_name}_filtered_data.jsonl'
        output_file = f'{output_dataset_dir}/{split_name}.parquet'  # 输出文件路径

        # 读取 JSONL 文件并转换为 DataFrame
        jsonl_data = read_jsonl(input_file)
        dataframe_data = jsonl_to_dataframe(jsonl_data)

        # 保存为 parquet 格式
        save_to_parquet(dataframe_data, output_file)

        # 打印转换成功的消息
        print(f"✨ 已成功将 {input_file} 转换为 {output_file} 格式")
