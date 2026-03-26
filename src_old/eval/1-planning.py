import json
import sys
import os
import argparse
import re
from datasets import load_dataset
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/..")
import utils
from common.util_llm_predict import *

os.environ["SLURM_CPUS_PER_TASK"] = "1"
N_CPUS = (int(os.environ["SLURM_CPUS_PER_TASK"]) if "SLURM_CPUS_PER_TASK" in os.environ else 1)
PATH_RE = r"<PATH>(.*)<\/PATH>"
INSTRUCTION="""Please generate a valid relation path that can be helpful for answering the following question: """

def load_med_kg():
    kg_file_path = '/home/lx/datasets/medqa2024/data/train.txt'
    # 初始化一个空的列表用于存储结果
    triples = []
    # 打开文件并逐行读取
    with open(kg_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            # 移除行末的换行符，并以制表符分割每一行
            head, relation, tail = line.strip().split('\t')
            # 将分割后的元素以列表的形式添加到triples中
            triples.append([head, relation, tail])
    # 输出转换后的结果
    return triples

def get_output_file(path, force=False):
    if not os.path.exists(path) or force:
        fout = open(path, "w")
        return fout, []
    else:
        with open(path, "r") as f:
            processed_results = []
            for line in f:
                try:
                    results = json.loads(line)
                except:
                    raise ValueError("Error in line: ", line)
                processed_results.append(results["id"])
        fout = open(path, "a")
        return fout, processed_results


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
        path = path.split("<SEP>") ## -->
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
    input_file = os.path.join(args.data_path, args.d)
    # 构建输出目录的完整路径，包含数据集名称、模型名称和分割名称
    output_dir = os.path.join(args.output_path, args.d, args.model_name, args.split)
    # 打印输出目录的路径，以便用户知道预测结果将保存到哪里
    print("✨ Save results to ➡️ ", output_dir)
    # Load dataset 加载数据集
    dataset = load_dataset(os.path.abspath(input_file), split=args.split)
    # Load prompt template 加载提示模板
    # prompter = utils.InstructFormater(args.prompt_path)

    def prepare_dataset(sample):
        # Prepare input prompt 准备输入提示
        question_str = sample['question']  # 获取问题
        if not question_str.endswith('?'):
            question_str += '?'  # 如果问题不以问号结尾，则添加问号
        # sample["text"] = prompter.format(instruction=INSTRUCTION, message=sample["question"])
        sample["text"] = INSTRUCTION + '\n' + question_str
        # Find ground-truth paths for each Q-P pair 为每个 Q-P 对找到真实路径
        # 构建图结构
        graph = utils.build_graph(load_med_kg())
        # graph = utils.build_graph(sample["graph"])
        # 使用图结构找到问题实体和答案实体之间的真实路径
        paths = utils.get_truth_paths(sample["q_entity"], sample["a_entity"], graph)
        # 提取关系路径并构建地面真实路径集合
        ground_paths = set()
        for path in paths:
            # 从路径中提取关系（忽略实体，只保留关系）
            ground_paths.add(tuple([p[1] for p in path]))  # extract relation path
        # 将真实路径列表添加到样本中
        sample["ground_paths"] = list(ground_paths)
        # 返回预处理后的样本
        return sample

    # 使用 map 方法对整个数据集应用 prepare_dataset 函数
    # 使用多个进程并行处理（如果 N_CPUS 被设置为一个大于1的值）
    dataset = dataset.map(
        prepare_dataset,
        num_proc=N_CPUS,    # N_CPUS 定义了并行处理时使用的CPU核心数
    )

    # Predict 预测阶段
    # 检查输出目录是否存在，如果不存在则创建
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # 构建预测结果的文件路径，包含beam search的大小和是否进行采样
    prediction_file = os.path.join(os.path.abspath(output_dir), f"predictions_{args.n_beam}_{args.do_sample}.jsonl")
    # 获取输出文件句柄和已经处理的结果集合 get_output_file 是一个自定义函数，用于处理文件创建和读取，force参数控制是否覆盖现有文件
    f, processed_results = get_output_file(prediction_file, force=args.force)
    llm_generator = LLMChat(
        model_name_or_path=args.model_path,            # 预训练模型的路径
        # torch_dtype=torch.float16,  # 设置模型的数据类型为float16
    )
    # 遍历数据集的每个样本
    for data in tqdm(dataset):
        # 提取问题和输入文本，以及样本的ID
        question = data["question"]
        input_text = data["text"]
        qid = data["id"]
        # 如果当前样本已经处理过，则跳过
        if qid in processed_results:
            continue
        # 生成序列 使用模型、分词器和其他参数生成预测结果
        msg = [
            {
                "role": "system",
                "content": ""
            },
            {
                "role": "user",
                "content": input_text
            }
        ]
        raw_output = llm_generator.generate_text_pipe_beam(
            message=msg,
            # max_new_tokens=args.max_new_tokens,
            num_beams=args.n_beam,
            # do_sample=args.do_sample,
        )
        # 解析预测结果，获取关系路径
        rel_paths = parse_prediction(raw_output["paths"])
        # 如果在调试模式下，打印出问题和预测结果
        if args.debug:
            print("ID: ", qid)
            print("Question: ", question)
            print("Prediction: ", rel_paths)
            print("Ground truth: ", data["ground_paths"])
            print("Input: ", input_text)
            print("Raw output: ", raw_output)
        # 构建要写入文件的数据字典
        data = {
            "id": qid,                  # 样本的ID
            "question": question,       # 问题文本
            "prediction": rel_paths,    # 预测的关系路径
            "ground_paths": data["ground_paths"],  # 真实路径
            "input": input_text,        # 输入文本
            "raw_output": raw_output,   # 原始输出结果
        }
        # 将数据字典转换为JSON格式，并写入文件
        f.write(json.dumps(data) + "\n")
        # 刷新文件以确保数据被写入磁盘
        f.flush()
    f.close()

    return prediction_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="/home/datasets")
    parser.add_argument("--d", "-d", type=str, default="RoG-webqsp")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output_path", type=str, default="results/gen_rule_path")
    parser.add_argument("--model_name", type=str, help="model_name",
                        default="Llama-2-7b-hf")
    parser.add_argument("--model_path", type=str, help="model_path",
                        default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--prompt_path", type=str, help="prompt_path",
                        default="prompts/llama2.txt")
    # parser.add_argument("--rel_dict", nargs="+", default=["datasets/KG/fbnet/relations.dict"], help="relation dictionary")
    parser.add_argument("--force", "-f", action="store_true", help="force to overwrite the results")
    parser.add_argument("--debug", action="store_true", help="Debug")
    # parser.add_argument("--lora", action="store_true", help="load lora weights")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--n_beam", type=int, default=1)
    parser.add_argument("--do_sample", action="store_true",
                        help="do sampling")

    parsed_args = parser.parse_args()

    # 打印参数及其值，使用制表符对齐
    max_length = max(len(arg) for arg in parsed_args.__dict__)
    print("✨=====输入的参数=====⬇️")
    for arg, value in parsed_args.__dict__.items():
        print(f"    {arg:<{max_length}}   :   {value} ")
    print("✨====================⬆️")

    gen_path = gen_prediction(parsed_args)
