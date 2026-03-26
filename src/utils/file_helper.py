"""
文件帮助类
@Author: Aqua Li(@ideallove)
"""
import ast
import csv
import json
import os
import shutil

import pandas as pd
from tqdm import tqdm


def copy_file_to_directory(src_path, dest_dir, new_file_name, overwrite=False):
    """
    复制文件到指定目录
    :param src_path: 源文件路径，含文件名
    :param dest_dir: 目标目录
    :param new_file_name: 新文件名
    :param overwrite: 是否覆盖同名文件
    """
    try:
        # 确保目标目录存在
        if not os.path.exists(dest_dir):
            os.makedirs(dest_dir)
        # 构建目标文件路径
        dest_file = str(os.path.join(dest_dir, new_file_name))
        # 复制文件，如果文件已存在则覆盖
        if overwrite:
            shutil.copy(src_path, dest_file)
        else:
            shutil.copy2(src_path, dest_file)
        print(f"✨ 文件 {src_path} 已成功复制到 {dest_file}")
    except Exception as e:
        print(f"⚠️ 复制文件时出错: {e}")


def read_prompt_template(template_file):
    # 打开传入的模板文件
    with open(template_file) as fin:
        # 读取文件内容，并将其格式化为字符串，通过f-string保持原有格式
        prompt_template = f"""{fin.read()}"""
    # 返回读取并格式化后的提示模板字符串
    return prompt_template


def save_args(args, output_dir, filename="args.txt"):
    """
    保存命令行参数到文件。

    :param args: argparse.Namespace 对象，命令行参数集合。
    :param output_dir: str，输出文件夹路径。
    :param filename: str，保存的文件名，默认为 "args.txt"。
    """
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(os.path.abspath(output_dir), filename)
    with open(file_path, "w", encoding='utf-8') as f:
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
    print(f"Arguments saved to {file_path}")


def save_debug_info(debug_info, output_dir, filename="debug_info.txt"):
    """
    保存调试信息到文件。

    :param debug_info: str，调试信息。
    :param output_dir: str，输出文件夹路径。
    :param filename: str，保存的文件名，默认为 "debug_info.txt"。
    """
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(os.path.abspath(output_dir), filename)
    if isinstance(debug_info, dict):
        debug_info = json.dumps(debug_info, indent=4)
    with open(file_path, "w", encoding='utf-8') as f:
        f.write(debug_info)
    print(f"Debug info saved to {file_path}")


# 读取 JSONL 文件
def read_jsonl(file_path):
    """
    读取 JSONL 文件，并将其转换为列表形式的数据。

    参数:
    file_path: str，JSONL 文件的路径。

    返回:
    list，包含 JSON 对象的列表。
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def load_entities_from_csv(csv_path: str) -> list:
    entity_list = set()
    with open(csv_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in tqdm(reader, desc="Loading triples"):
            head = row['head_entity'].strip()
            tail = row['tail_entity'].strip()
            entity_list.add(head)
            entity_list.add(tail)
    return list(entity_list)


def load_entities_from_txt(txt_path: str) -> list:
    entity_set = set()
    with open(txt_path, 'r', encoding='utf-8') as txt_file:
        for line in txt_file:
            entity = line.strip().split('\t')[0]    # 去掉行首尾的空白符，并按 '\t' 分割
            entity_set.add(entity)  # 添加 \t 前的部分到集合
    return list(entity_set)  # 转换为列表并返回


def read_graph_file(file_path: str) -> list:
    """
    读取图数据文件，图是Python列表存在文件中的
    :param file_path: 文件路径
    :return: 图数据列表
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    return ast.literal_eval(content)


def check_md5_for_file(file_path: str, md5_hash: str) -> bool:
    """
    检查文件的 MD5 哈希值是否与给定的哈希值匹配
    :param file_path: 文件路径
    :param md5_hash: 预期的 MD5 哈希值
    :return: 如果哈希值匹配，则为 True，否则为 False
    """
    import hashlib
    # 创建一个 MD5 哈希对象
    md5 = hashlib.md5()
    # 打开文件并读取内容
    with open(file_path, 'rb') as file:
        while chunk := file.read(8192):
            md5.update(chunk)
    # 获取文件的实际 MD5 哈希值
    actual_md5_hash = md5.hexdigest()
    # 检查实际的哈希值是否与给定的哈希值匹配
    return actual_md5_hash == md5_hash


def generate_file_md5(file_path: str) -> str:
    """
    生成文件的 MD5 哈希值
    :param file_path: 文件路径
    :return: 文件的 MD5 哈希值
    """
    import hashlib
    # 创建一个 MD5 哈希对象
    md5 = hashlib.md5()
    # 打开文件并读取内容
    with open(file_path, 'rb') as file:
        while chunk := file.read(8192):
            md5.update(chunk)
    # 返回文件的 MD5 哈希值
    return md5.hexdigest()


def get_output_file(path, force=False):
    """
    根据给定的路径创建或打开一个输出文件，并处理已存在的文件内容。
    返回:一个文件对象file_out和已处理的结果列表processed_results。如果文件是新建的，则processed_results为空列表。
    """
    # 如果文件不存在，或者设置了强制覆盖force=True，则创建新文件用于写入
    if not os.path.exists(path) or force:
        file_out = open(path, "w")  # 打开文件用于写入（如果文件不存在，则创建文件）
        return file_out, []  # 返回文件对象和空的已处理结果列表
    else:
        with open(path, "r") as f:  # 如果文件已存在，打开文件用于读取
            processed_results = []  # 初始化已处理结果列表
            for line in f:  # 遍历文件的每一行
                try:
                    results = json.loads(line)  # 尝试将行内容从JSON格式字符串转换成Python字典
                except json.JSONDecodeError:  # 如果转换失败，捕获JSON解码错误
                    raise ValueError("Error in line: ", line)  # 如果转换失败，抛出异常，并给出错误行信息
                processed_results.append(results["id"])  # 将解析出的ID添加到已处理结果列表中
        file_out = open(path, "a")  # 打开文件用于追加内容
        return file_out, processed_results  # 返回文件对象和已处理结果列表


def is_small_graph(sample):
    """
    检查是否为小图
    """
    if 'graph' in sample:
        return True
    else:
        return False


# 将数据转换为 DataFrame
def jsonl_to_dataframe(data):
    """
    将 JSONL 数据转换为 DataFrame。

    参数:
    data: list，包含 JSON 对象的列表。

    返回:
    DataFrame，由 JSONL 数据转换而来的 DataFrame。
    """
    return pd.DataFrame(data)


# 将 DataFrame 保存为 parquet 格式
def save_to_parquet(df, output_path):
    """
    将 DataFrame 保存为 parquet 格式。

    参数:
    df: DataFrame，需要保存的数据。
    output_path: str，输出文件的路径。
    """
    df.to_parquet(output_path, engine='pyarrow')
