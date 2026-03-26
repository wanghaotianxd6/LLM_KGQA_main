"""
预测任务1：大模型预测路径
数据集webqsp、cwq、medkgqa
@Author: Aqua Li(@ideallove)
"""
import json
import os
import argparse
import re
from datasets import load_dataset
from tqdm import tqdm

from src.utils.file_helper import read_graph_file, get_output_file
from src.utils.format_helper import print_args, ensure_question_format
from src.utils.graph_helper import get_truth_paths, build_graph
from src.utils.llm_predictor import LLMChat

os.environ["SLURM_CPUS_PER_TASK"] = "1"
N_CPUS = (int(os.environ["SLURM_CPUS_PER_TASK"]) if "SLURM_CPUS_PER_TASK" in os.environ else 1)

PATH_RE = r"<PATH>(.*)<\/PATH>"

global_graph = []
INSTRUCTION = """Please generate a valid relation path that can be helpful for answering the following question: """


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="results/gen_rule_path")
    parser.add_argument("--model_path", type=str, help="model_path", default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--model_name", type=str, help="model_name", default="Llama-2-7b-hf")
    parser.add_argument("--dataset_dir", type=str, default="/home/datasets")
    parser.add_argument("--dataset_name", "-d", type=str, default="RoG-webqsp")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--n_beam", type=int, default=3)
    parser.add_argument("--n_cpus", type=int, default=1)

    parser.add_argument("--force", "-f", action="store_true", help="force to overwrite the results")
    parser.add_argument("--debug", action="store_true", help="Debug")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--do_sample", action="store_true", help="do sampling")
    
    parsed_args = parser.parse_args(arguments)

    if parsed_args.dataset_name == "medkgqa":
        global global_graph
        graph_path = os.path.join(parsed_args.dataset_dir, f"graphs_in_list/graphs_medkgqa_list.txt")
        global_graph = build_graph(read_graph_file(str(graph_path)))

    # 确保输出目录和数据集目录是绝对路径
    parsed_args.output_dir = os.path.abspath(parsed_args.output_dir)
    parsed_args.dataset_dir = os.path.abspath(parsed_args.dataset_dir)
    # 创建输出目录，如果不存在则创建，exist_ok=True 表示如果目录已经存在则不会抛出异常
    os.makedirs(parsed_args.output_dir, exist_ok=True)

    print_args(parsed_args)
    return parsed_args


def parse_prediction(prediction):
    """
    解析预测结果中的路径列表为规则列表。
    参数: prediction (list of str): 预测的路径列表，每个路径可能包含规则和相关分隔符。
    返回: list of list of str: 每个路径解析后得到的规则列表的列表。
    """
    results = []  # 初始化结果列表，用于存储解析后的规则
    for p in prediction:  # 遍历每个预测的路径
        # 使用正则表达式搜索匹配的路径部分
        # PATH_RE 是一个预定义的正则表达式模式，用于匹配路径
        path = re.search(PATH_RE, p)
        if path is None:  # 如果没有找到匹配，则跳过当前路径
            continue
        # 提取匹配到的路径部分
        path = path.group(1)
        # 将路径分割成单独的规则，假设规则之间由 "<SEP>" 分隔
        path = path.split("<SEP>")  # -->
        if len(path) == 0:  # 如果分割后的列表为空，则跳过当前路径
            continue
        rules = []  # 初始化规则列表，用于存储当前路径的规则
        for rel in path:  # 遍历路径中的每个规则
            rel = rel.strip()  # 去除规则前后的空白字符
            if rel == "":  # 如果规则为空，则跳过
                continue
            rules.append(rel)  # 将规则添加到规则列表中
        results.append(rules)  # 将当前路径的规则列表添加到最终结果列表中
    return results  # 返回解析后的规则列表的列表


def gen_prediction(args):
    # 构建输入文件的完整路径
    input_file = str(os.path.join(args.dataset_dir, args.dataset_name))
    # 构建输出目录的完整路径，包含数据集名称、模型名称和分割名称
    path_output_dir = str(os.path.join(args.output_dir, args.dataset_name, args.model_name, args.split))
    os.makedirs(path_output_dir, exist_ok=True)
    print("✨ Save results to ➡️ ", path_output_dir)

    # Load dataset 加载数据集
    dataset = load_dataset(os.path.abspath(input_file), split=args.split)

    def prepare_dataset(sample_data):
        # Prepare input prompt 准备输入提示
        question_str = ensure_question_format(sample_data['question'])
        sample_data["llm_input"] = INSTRUCTION + '\n' + question_str

        # Find ground-truth paths for each Q-P pair 为每个 Q-P 对找到真实路径
        if 'graph' not in sample_data:
            graph = global_graph
        else:
            graph = build_graph(sample_data['graph'])

        paths = get_truth_paths(sample_data["q_entity"], sample_data["a_entity"], graph)  # 找到问题实体和答案实体之间的真实路径
        ground_paths = set()  # 提取关系路径并构建真实路径集合
        for path in paths:
            ground_paths.add(tuple([p[1] for p in path]))  # extract relation path 从路径中提取关系（忽略实体，只保留关系）
        sample_data["ground_paths"] = list(ground_paths)  # 将真实路径列表添加到样本中

        return sample_data  # 返回预处理后的样本

    # 使用 map 方法对整个数据集应用 prepare_dataset 函数
    # 使用多个进程并行处理（如果 N_CPUS 被设置为一个大于1的值）
    dataset = dataset.map(
        prepare_dataset,
        num_proc=args.n_cpus,  # N_CPUS 定义了并行处理时使用的CPU核心数
    )

    # Predict 预测阶段
    # 构建预测结果的文件路径，包含beam search的大小和是否进行采样
    prediction_path = os.path.join(path_output_dir, f"predictions_{args.n_beam}_{args.do_sample}.jsonl")
    # 获取输出文件句柄和已经处理的结果集合 get_output_file 是一个自定义函数，用于处理文件创建和读取，force参数控制是否覆盖现有文件
    f, processed_results = get_output_file(prediction_path, force=args.force)

    llm_generator = LLMChat(model_name_or_path=args.model_path)

    # 遍历数据集的每个样本
    for data in tqdm(dataset):
        # 如果当前样本已经处理过，则跳过
        if data["id"] in processed_results:
            continue
        # 生成序列 使用模型、分词器和其他参数生成预测结果
        msg = [
            {
                "role": "system",
                "content": ""
            },
            {
                "role": "user",
                "content": data["llm_input"]
            }
        ]
        raw_output = llm_generator.generate_text_pipe_beam(
            message=msg,
            num_beams=args.n_beam,
        )
        # 解析预测结果，获取关系路径
        rel_paths = parse_prediction(raw_output["paths"])
        # 构建要写入文件的数据字典
        data = {
            "id": data["id"],  # 样本的ID
            "question": data["question"],  # 问题文本
            "prediction": rel_paths,  # 预测的关系路径
            "ground_paths": data["ground_paths"],  # 真实路径
            "raw_input": data["llm_input"],  # 输入文本
            "raw_output": raw_output,  # 原始输出结果
        }
        if args.debug:
            print("🔍 Debugging ⬇️")
            print(data)
            print("🔍 Debugging ⬆️")

        f.write(json.dumps(data) + "\n")  # 将数据字典转换为JSON格式，并写入文件
        f.flush()  # 刷新文件以确保数据被写入磁盘
    f.close()  # 关闭文件


if __name__ == "__main__":
    user_args = parse_args()

    gen_prediction(user_args)
