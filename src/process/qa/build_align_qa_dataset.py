"""
对齐数据集的真实路径
用于下一步构建大模型识别的path
@Author: Aqua Li(@ideallove)
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from functools import partial

from datasets import load_dataset
from tqdm import tqdm

from src.utils import graph_helper
from src.utils.file_helper import read_graph_file, save_args
from src.utils.format_helper import ensure_question_format, print_args

global_graph = []


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="/home/lx/data_kgqa/dataset")
    parser.add_argument("--output_dir", type=str, default="/home/lx/data_kgqa/align_data")
    parser.add_argument("--dataset_name", "-d", type=str, default="webqsp")
    parser.add_argument("--split", type=str, default="")
    parser.add_argument("--save_name", type=str, default="")
    parser.add_argument("--n_cpus", type=int, default=1)
    parser.add_argument("--remove_duplicate", action='store_true')

    parser.add_argument(
        "--debug_time",
        type=str,
        default=time.strftime("UTC+8 %Y-%m-%d %H:%M:%S", time.localtime())
    )

    parsed_args = parser.parse_args(arguments)

    if parsed_args.save_name == "":
        parsed_args.save_name = parsed_args.dataset_name + "_" + parsed_args.split + ".jsonl"

    if parsed_args.dataset_name != "webqsp" or parsed_args.dataset_name != "cwq":
        global global_graph
        graph_path = os.path.join(parsed_args.dataset_dir, f"graphs_in_list/graphs_{parsed_args.dataset_name}_list.txt")
        global_graph = graph_helper.build_graph(read_graph_file(str(graph_path)))

    print_args(parsed_args)
    # Save user_args file 保存参数到文件
    save_args(parsed_args, parsed_args.output_dir, f"user_args_{parsed_args.debug_time}.txt")

    return parsed_args


def process_data(sample_data, remove_duplicate=False):
    # 使用工具函数确保问题格式正确 即含问号
    question = ensure_question_format(sample_data['question'])
    # 使用工具函数构建图
    if 'graph' not in sample_data:
        graph = global_graph    # 如果没有小图数据，则使用全局图数据
    elif not sample_data['graph']:
        graph = global_graph    # 如果没有小图数据，则使用全局图数据
    else:
        graph = graph_helper.build_graph(sample_data['graph'])
    # 获取问题实体和答案实体之间的真实路径
    paths = graph_helper.get_truth_paths(sample_data['q_entity'], sample_data['a_entity'], graph)
    result = []  # 初始化结果列表
    rel_paths = []  # 初始化真实路径列表，用于去重
    # 对每个Q-P对进行拆分，形成单独的数据项 Split each Q-P pair into a single data
    for path in paths:
        rel_path = [p[1] for p in path]  # 提取关系路径 extract relation path
        if remove_duplicate:
            if tuple(rel_path) in rel_paths:  # 如果路径已存在，则跳过以去除重复
                continue
        if len(rel_path) == 0:
            continue                        # 如果路径为空，则跳过
        rel_paths.append(tuple(rel_path))  # 添加到已处理的路径列表中
    # 将问题和关系路径组合成结果字典
    for rel_path in rel_paths:
        result.append({"question": question, "path": rel_path})

    return result


def build_data(args):
    """
    从数据集中提取问题与答案实体之间的路径。
    """
    input_dir = str(os.path.join(os.path.abspath(args.dataset_dir), args.dataset_name))  # 构建输入目录
    output_dir = str(os.path.join(args.output_dir, args.dataset_name))  # 构建输出目录
    output_path = str(os.path.join(os.path.abspath(output_dir), args.save_name))    # 构建输出文件的完整路径
    os.makedirs(output_dir, exist_ok=True)  # 如果不存在，则创建目录
    print("✨ Log - Load data from dir: ", os.path.abspath(input_dir))   # 打印 输入文件的完整目录
    print("✨ Log - Save results to path: ", os.path.abspath(output_path))  # 打印 输出文件的完整路径

    # 加载数据集 Load dataset
    dataset = load_dataset(input_dir, split=args.split)

    # 打开输出文件用于写入结果 Open output file for writing results
    with open(output_path, 'w', encoding="utf-8") as file_out:
        with mp.Pool(args.n_cpus) as pool:  # 创建一个多进程池，用于并行处理数据
            # 创建一个 partial 对象，固定 process_data 的 remove_duplicate 和 args 参数
            partial_process_data = partial(process_data, remove_duplicate=args.remove_duplicate)
            # 使用tqdm包装 imap_unordered 以显示进度条，对数据集中的每个元素调用process_data函数
            for res in tqdm(pool.imap_unordered(partial_process_data, dataset), total=len(dataset)):
                for r in res:
                    file_out.write(json.dumps(r) + '\n')  # 将结果写入文件，格式化为JSON字符串并添加换行符

    print(f"✨ Log - build_align_qa_dataset ➡️  {args.split}")


if __name__ == "__main__":
    user_args = parse_args()
    # 获取user_args中的数据
    if user_args.split == '' or user_args.split == 'all':
        split_list = ['train', 'validation', 'test']
        for split in split_list:
            user_args.split = split
            user_args.save_name = user_args.dataset_name + "_" + user_args.split + ".jsonl"
            build_data(user_args)
    else:
        build_data(user_args)

# 启动命令
# python src/process_dataset/build_align_qa_dataset.py -d webqsp --split train --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d webqsp --split validation --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d webqsp --split test --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d cwq --split train --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d cwq --split validation --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d cwq --split test --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d medkgqa --split train --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d medkgqa --split validation --remove_duplicate
# python src/process_dataset/build_align_qa_dataset.py -d medkgqa --split test --remove_duplicate
# python -m src.process.qa.build_align_qa_dataset --split all --remove_duplicate -d webqsp
# python -m src.process.qa.build_align_qa_dataset --split all --remove_duplicate -d cwq
# python -m src.process.qa.build_align_qa_dataset --split all --remove_duplicate -d medkgqa
# python -m src.process.qa.build_align_qa_dataset --split train --remove_duplicate --n_cpus 24 -d MetaQA
# python -m src.process.qa.build_align_qa_dataset --split all --remove_duplicate --n_cpus 24 -d pql
