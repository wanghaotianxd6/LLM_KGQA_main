"""
微调数据合成
用于将jsonl文件合成为llama-factory识别的alpaca类型的json文件
@Author: Aqua Li(@ideallove)
"""
import argparse
import json
import os
import random


def merge_jsonl_files(folder_path, output_file):
    with open(output_file, 'w', encoding='utf-8') as outfile:
        for filename in os.listdir(folder_path):
            if filename.endswith('.jsonl'):
                filepath = os.path.join(folder_path, filename)
                print(f"Merging {filepath}...")
                with open(filepath, 'r', encoding='utf-8') as infile:
                    for line in infile:
                        outfile.write(line)


def modify_jsonl_file(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as input_file:
        with open(output_file_path, 'w', encoding='utf-8') as output_file:
            for line in input_file:
                # 解析每一行的JSON
                data = json.loads(line)
                # 修改字段名称
                modified_data = {
                    "instruction": data.get("instruction"),
                    "input": data.get("input"),
                    "output": data.get("output"),
                    "system": "",  # You are a helpful Knowledge Graph assistant.
                    "history": []
                }
                # 将修改后的数据写入新文件
                output_file.write(json.dumps(modified_data, ensure_ascii=False) + '\n')


def jsonl_to_json(input_file, output_file):
    # 初始化行数计数器
    jsonl_line_count = 0
    json_element_count = 0

    # 读取jsonl文件并解析内容
    with open(input_file, 'r', encoding='utf-8') as infile:
        data = []
        for line in infile:
            jsonl_line_count += 1  # 增加jsonl行数计数
            data.append(json.loads(line.strip()))

    json_element_count = len(data)  # JSON数组中的元素个数

    # 将数据写入到JSON文件
    with open(output_file, 'w', encoding='utf-8') as outfile:
        json.dump(data, outfile, indent=4)

    # 返回行数信息
    return jsonl_line_count, json_element_count


def shuffle_dataset(input_file, output_file, random_seed=None):
    if random_seed is not None:
        random.seed(random_seed)

    with open(input_file, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    random.shuffle(dataset)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False)


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/lx/data_kgqa/llm_train_set")
    parsed_args = parser.parse_args(arguments)

    return parsed_args


if __name__ == "__main__":
    user_args = parse_args()

    folder_path = os.path.abspath(user_args.data_dir)
    output_dir = os.path.join(user_args.data_dir, "merged")
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "sft_train_original.jsonl")
    merge_jsonl_files(folder_path, output_file)
    print("合并完成！")

    input_file_path = output_file
    output_file_path = os.path.join(output_dir, "sft_train_factory.jsonl")
    modify_jsonl_file(input_file_path, output_file_path)
    print("修改格式完成！")

    input_file = os.path.join(output_dir, "sft_train_factory.jsonl")
    output_file = os.path.join(output_dir, "sft_train_factory.json")
    jsonl_line_count, json_element_count = jsonl_to_json(input_file, output_file)
    print(f"jsonl文件行数: {jsonl_line_count}")
    print(f"JSON文件元素个数: {json_element_count}")
    print("转换完成！")

    input_file = os.path.join(output_dir, "sft_train_factory.json")
    output_file = os.path.join(output_dir, "training_set.json")
    # 指定随机种子为 42
    random_seed = 42
    shuffle_dataset(input_file, output_file, random_seed)
    print(f"数据集已经被随机排序并保存到{output_file}文件中。")

    # python -m src.process.sft.jsonl2json
