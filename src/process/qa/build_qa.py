"""
构建大模型微调的问答数据
用于大模型QA任务
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import time

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from src.utils.file_helper import read_graph_file, save_args, generate_file_md5
from src.utils.format_helper import print_args
from src.utils.graph_helper import get_truth_paths, build_graph
from src.utils.qa_builder import QABuilder


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets_dir", type=str, default="/home/lx/data_kgqa/dataset")
    parser.add_argument("--output_dir", type=str, default="/home/lx/data_kgqa/llm_train_set")
    parser.add_argument(
        "--data_list",
        type=str,
        nargs='+',  # 允许接收多个值
        default=['webqsp', 'cwq'],  # 默认值
        help="List of datasets to process, e.g., 'webqsp cwq medkgqa'"
    )

    parser.add_argument("--n_cpus", type=int, default=1)
    parser.add_argument('--use_choices', action='store_true')           # 使用选项模式
    parser.add_argument('--use_entity_answer', action='store_true')     # 使用answer entity作为答案

    parser.add_argument(
        "--debug_time",
        type=str,
        default=time.strftime("UTC+8 %Y-%m-%d %H:%M:%S", time.localtime())
    )

    parsed_args = parser.parse_args(arguments)

    print_args(parsed_args)
    save_args(parsed_args, parsed_args.output_dir, "debug_info_2_qa.txt")  # Save user_args file 保存参数到文件

    return parsed_args


def format_prompt_factory(sample_data, input_builder):
    if user_args.use_entity_answer:
        str_model_answer = "\n".join(sample_data['a_entity'])  # 获取答案并转换为字符串
        sample_data["choices"] = sample_data['choices_a_entities']
    else:
        str_model_answer = "\n".join(set(sample_data['answer']))  # 获取答案并转换为字符串

    if 'graph' not in sample_data or sample_data['graph'] == []:
        # sample_data["global_graph_list"] = global_graph_list
        # graph = build_graph(sample_data["global_graph_list"])
        graph = global_graph    # 如果没有小图数据，则使用全局图数据
    else:
        graph = build_graph(sample_data['graph'])

    paths = get_truth_paths(sample_data["q_entity"], sample_data["a_entity"], graph)  # 获取真实路径
    paths = list({tuple(path) for path in paths})  # 先转元组去重，再转回列表

    ground_paths = set()
    # 提取关系路径
    for path in paths:
        # 将路径转换为元组，并检查是否为空
        path_tuple = tuple([p[1] for p in path])
        if path_tuple:
            ground_paths.add(path_tuple)

    if len(ground_paths) > 4:  # 过滤路径，只保留长度小于等于x的路径
        ground_paths = {path for path in ground_paths if len(path) <= 3}

    if len(ground_paths) == 0:
        # print(f"❌ 删除没有真实路径的样本 ➡️ {sample_data['id']}")
        # print(sample_data['question'])
        return None

    sample_data["ground_paths"] = list(ground_paths)  # 将真实路径列表加入到example中
    sample_data["output"] = str_model_answer  # 将正确答案保存到加入到example中

    output_data = input_builder.build_prompt(sample_data)

    return output_data


def process_data(data):
    sft_example = format_prompt_factory(data, input_builder)
    if sft_example is None:
        return data['id'], None
    return data['id'], sft_example


def save_dataset(data_path, save_path, dataset_split='train', max_workers=1):
    train_dataset = load_dataset(data_path, split=dataset_split)
    count_no_ground_paths = 0

    with open(save_path, "w", encoding='utf-8') as f:
        with mp.Pool(processes=max_workers) as pool:
            for data_id, sft_example in tqdm(
                # imap_unordered 和 imap
                    pool.imap_unordered(process_data, train_dataset),
                    total=len(train_dataset)
            ):
                if sft_example is None:
                    count_no_ground_paths += 1
                    continue
                f.write(json.dumps(sft_example, ensure_ascii=False) + "\n")

    total = len(train_dataset)
    remaining = total - count_no_ground_paths
    print(f"✨ 没有真实路径的数量 ➡️ {count_no_ground_paths} / {total}")
    print(f"✨ 剩余样本数 ➡️ {remaining}")
    print(f"✨ 剩余样本百分比 ➡️ {remaining / total * 100:.2f}%")


def reorder_jsonl_keys(input_file_path, output_file_path):
    """
    重新排列JSONL文件中每个JSON对象的键的顺序，并保存到新的文件中。
    """
    # 打开原始JSONL文件进行读取
    with open(input_file_path, 'r', encoding='utf-8') as infile:
        # 打开新的JSONL文件进行写入
        with open(output_file_path, 'w', encoding='utf-8') as outfile:
            # 遍历原始JSONL文件的每一行
            for line in infile:
                # 解析JSON对象
                data = json.loads(line)
                # 创建一个新的字典，按照要求的顺序排列键
                new_data = {
                    'instruction': data['instruction'],
                    'input': data['input'],
                    'output': data['output'],
                }
                # 将新的JSON对象写入新的文件
                outfile.write(json.dumps(new_data) + '\n')

    print('处理完成，新的JSONL文件已保存。')


def filter_lines_by_length(file_path, output_file_path, threshold, tokenizer):
    # 读取文件
    with open(file_path, 'r') as f:
        lines = f.readlines()
    # 统计原始行数
    original_line_count = len(lines)
    # 处理每一行
    new_lines = []
    count = 0
    for line in lines:
        count += 1
        # 分词并计算长度
        token_length = len(tokenizer.tokenize(line.strip()))
        # 如果长度小于阈值，则保留该行
        if token_length <= threshold:
            new_lines.append(line)
        else:
            # 输出行号和长度
            print(f"❌ 删除长度超过阈值的行➡️ {count} 长度➡️ {token_length}")
            # print(f"❌ 删除的行内容➡️ {line}")

    # 统计过滤后的行数
    filtered_line_count = len(new_lines)
    # 写回文件
    with open(output_file_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    # 计算差值
    print(f"原始文件行数: {original_line_count}")
    print(f"输出文件行数: {filtered_line_count}")
    line_difference = original_line_count - filtered_line_count
    print(f"删除的行数: {line_difference}")


if __name__ == "__main__":
    # torch.multiprocessing.set_start_method('spawn')   # 设置多进程启动方式为spawn
    user_args = parse_args()

    SAVE_FILE_TYPE = "jsonl"  # 保存文件类型

    model_name_or_path = "/home/lx/models_original/Meta-Llama-3.1-8B-Instruct"  # 模型名称或路径
    model_max_length = 1250
    file_max_length = 1500

    dataset_split: str = "train"  # 指定数据集的分割 train validation test
    prompt_path = "prompts/general_prompt.txt"  # 提示词文件路径

    bak_dir = os.path.join(user_args.output_dir, 'bak')
    os.makedirs(user_args.output_dir, exist_ok=True)
    os.makedirs(bak_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,  # 模型名称或路径
        trust_remote_code=True,  # 允许加载远程代码
        use_fast=False,  # 不使用快速分词器
    )

    for dataset_name in user_args.data_list:  # 对数据列表中的每个数据集执行以下操作
        # 构建当前数据集的文件路径 加载当前数据集
        dataset_path = os.path.join(user_args.datasets_dir, dataset_name)
        print("✨ Current dataset path: ", dataset_path)

        graph_path = os.path.join(user_args.datasets_dir, f"graphs_in_list/graphs_{dataset_name}_list.txt")
        # global_graph_list = read_graph_file(str(graph_path))
        global global_graph
        global_graph = build_graph(read_graph_file(str(graph_path)))

        input_builder = QABuilder(
            add_rule=True,  # 添加规则
            use_true=True,  # 使用真实数据
            maximum_token=model_max_length,  # 模型的最大token数
            tokenizer=tokenizer,  # 分词器
            dataset_name=dataset_name,  # 数据集名称
            use_external_prompt=False,  # 使用外部提示
            host_dataset_dir=user_args.datasets_dir,  # 数据集目录
        )

        # 构建当前数据集处理后的保存路径
        save_path_1 = os.path.join(user_args.output_dir, f"qa_{dataset_name}_{dataset_split}_factory.{SAVE_FILE_TYPE}")
        print("✨ Results saved to: ", os.path.abspath(save_path_1))
        # 保存处理后的数据集
        save_dataset(dataset_path, save_path_1, dataset_split, user_args.n_cpus)
        file_md5 = generate_file_md5(save_path_1)
        print(f"✨ File MD5 ➡️ {file_md5}")
        print(f"✨ 预处理 第1阶段 Done ✅")
        # 重新排列JSONL文件中每个JSON对象的键的顺序，并保存到新的文件中
        save_path_2 = os.path.join(user_args.output_dir,
                                   f"qa_{dataset_name}_{dataset_split}_factory_2.{SAVE_FILE_TYPE}")
        reorder_jsonl_keys(save_path_1, save_path_2)
        print(f"✨ 预处理 第2阶段 Done ✅")
        # 过滤长度超过阈值的行
        save_path_3 = os.path.join(user_args.output_dir,
                                   f"qa_{dataset_name}_{dataset_split}_factory_3.{SAVE_FILE_TYPE}")
        filter_lines_by_length(save_path_2, save_path_3, file_max_length, tokenizer)
        print(f"✨ 预处理 第3阶段 Done ✅")
        # 备份文件
        bak_save_path_1 = os.path.join(bak_dir, os.path.basename(save_path_1))
        shutil.move(save_path_1, bak_save_path_1)
        bak_save_path_2 = os.path.join(bak_dir, os.path.basename(save_path_2))
        shutil.move(save_path_2, bak_save_path_2)
        print("✨ Backup Done ✅")

# 启动命令
# python -m src.process.qa.build_qa --data_list MetaQA --n_cpus 24
# python -m src.process.qa.build_qa --data_list webqsp --n_cpus 24
# python -m src.process.qa.build_qa --data_list pql2h --n_cpus 1
