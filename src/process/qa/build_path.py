"""
构建大模型微调的真实路径path
用于大模型预测path的任务
@Author: Aqua Li(@ideallove)
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import datasets
from tqdm import tqdm

from src.utils.file_helper import save_debug_info, generate_file_md5, save_args

# 模型名称或路径
model_name_or_path = "/home/lx/models/Meta-Llama-3.1-8B-Instruct"
# 指令文本，用于生成关系路径
INSTRUCTION = """Please generate a valid relation path that can be helpful for answering the following question: """
SEP = '<SEP>'       # 分隔符，用于在生成的路径中分隔关系
BOP = '<PATH>'      # 路径开始标记
EOP = '</PATH>'     # 路径结束标记


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--align_data_dir", type=str, default="/home/lx/data_kgqa/align_data")
    parser.add_argument("--output_dir", type=str, default="/home/lx/data_kgqa/llm_train_set")
    parser.add_argument(
        "--data_list",
        type=str,
        nargs='+',  # 允许接收多个值
        default=['webqsp', 'cwq', 'medkgqa'],  # 默认值
        help="List of datasets to process, e.g., 'webqsp cwq medkgqa'"
    )
    parser.add_argument("--n_cpus", type=int, default=1)
    parser.add_argument("--output_file_type", type=str, default="jsonl")
    parser.add_argument(
        "--debug_time",
        type=str,
        default=time.strftime("UTC+8 %Y-%m-%d %H:%M:%S", time.localtime())
    )

    parsed_args = parser.parse_args(arguments)
    # Save user_args file 保存参数到文件
    save_args(parsed_args, parsed_args.output_dir, f"user_args_{parsed_args.debug_time}.txt")

    return parsed_args


def format_prompt_factory(example):
    # 定义函数rule_to_string，用于将规则列表转换为字符串
    def rule_to_string(rule: list, sep_token=SEP, bop=BOP, eop=EOP) -> str:
        if len(rule) == 1:  # 如果规则列表只有一个元素
            rule_string = rule[0]  # 直接使用该元素
        else:
            rule_string = sep_token.join(rule)  # 否则使用分隔符连接所有元素
        return bop + rule_string + eop  # 返回带有开始和结束标记的字符串

    # 将样例中的路径转换为字符串形式
    model_answer = rule_to_string(example["path"], sep_token=SEP, bop=BOP, eop=EOP)
    # 输入文本
    user_instruction = INSTRUCTION
    user_msg = example["question"]
    output_str = model_answer

    input_data = {
        "instruction": user_instruction,
        "input": user_msg,
        "output": output_str,
    }

    # 返回格式化后的文本
    return input_data


def save_dataset(args, file_type, data_path, save_path, dataset_split_str="train"):
    # 加载当前数据集
    train_dataset = datasets.load_dataset(path='json', data_files=data_path, split=dataset_split_str)
    print(f"✨ Processing dataset ➡️ {data_path} ")
    print(f"✨ Number of process ➡️ {args.n_cpus} CPUS")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)  # 创建保存路径的目录，如果不存在则创建，存在则忽略
    # 保存处理后的数据
    with open(save_path, "w", encoding="utf-8") as f:
        # 使用多进程处理数据
        with mp.Pool(args.n_cpus) as pool:
            for example in tqdm(pool.imap(format_prompt_factory, train_dataset),
                                total=len(train_dataset)):
                f.write(json.dumps(example) + "\n")

    # 对数据集的每个样例应用formatting_prompts_func函数，并移除不再需要的列
    train_dataset = train_dataset.map(
        format_prompt_factory,
        remove_columns=["question", "path"],
        num_proc=args.n_cpus,  # 使用指定的CPU核心数进行并行处理
    )

    # 保存处理后的数据集
    if file_type == "jsonl":
        train_dataset.to_json(save_path, orient="records", lines=True)
    elif file_type == "csv":
        train_dataset.to_csv(save_path, index=False)
    else:
        raise ValueError("❎ Invalid file type: {}".format(file_type))


if __name__ == "__main__":
    # torch.multiprocessing.set_start_method('spawn')
    user_args = parse_args()
    save_file_type = user_args.output_file_type
    data_list = user_args.data_list     # 要处理的数据集列表
    dataset_dir = user_args.align_data_dir
    output_dir = user_args.output_dir

    for data_name in data_list:
        print(f"✨ Processing dataset ➡️ : {data_name} ")

        train_path = os.path.join(dataset_dir, f"{data_name}", f"{data_name}_train.jsonl")
        print("✨ Train dataset path ➡️ :", os.path.abspath(train_path))
        validation_path = os.path.join(dataset_dir, f"{data_name}", f"{data_name}_validation.jsonl")
        print("✨ Validation dataset path ➡️ :", os.path.abspath(validation_path))

        with open(train_path, 'r', encoding='utf-8') as f1:
            train_data = f1.readlines()
        with open(validation_path, 'r', encoding='utf-8') as f2:
            validation_data = f2.readlines()

        new_train_data = train_data + validation_data
        # new_train_data = train_data

        # 将合并后的内容写入新文件
        new_train_path = os.path.join(dataset_dir, f"{data_name}", f"{data_name}-new_train.jsonl")
        with open(new_train_path, 'w', encoding='utf-8') as outfile:
            outfile.writelines(new_train_data)
        print(f"✨ New train dataset path ➡️ : {os.path.abspath(new_train_path)}")

        # 构建当前数据集处理后的保存路径
        save_path = os.path.join(output_dir, f"align_{data_name}_train_factory.{save_file_type}")

        # 保存处理后的数据集
        save_dataset(user_args, save_file_type, new_train_path, save_path)

        debug_info = {
            "data_name": data_name,
            "train_path": train_path,
            "save_path": save_path,
            "debug_time": time.strftime("UTC+8 %Y-%m-%d %H:%M:%S", time.localtime())
        }
        save_debug_info(debug_info, output_dir, f"debug_info_{data_name}_1_planning.txt")

        file_md5 = generate_file_md5(save_path)
        print(f"✨ Results saved to ➡️ : {os.path.abspath(save_path)}")
        print(f"✨ MD5 hash for file ➡️ : {file_md5}")

        print(f"✨ Done! ✅ {data_name} ")

# 启动命令
# python -m src.process.qa.build_path --data_list MetaQA
# python -m src.process.qa.build_path --data_list pql
