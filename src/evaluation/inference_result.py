"""
预测任务2：大模型QA
数据集webqsp、cwq、medkgqa
@Author: Aqua Li(@ideallove)
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset
from tqdm import tqdm

from common_utils.util_logger import logger
from src.evaluation.eval_results import eval_result
from src.utils import api_chat_helper
from src.utils.file_helper import save_args, get_output_file, read_jsonl
from src.utils.format_helper import print_args
from src.utils.jsonl2readable import jsonl2readable
from src.utils.llm_predictor import LLMChat
from src.utils.qa_builder4eval import QABuilder


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict_dir", type=str, default="results-KGQA")
    parser.add_argument("--model_name_or_path", type=str, default="glm-4-flash")
    parser.add_argument("--dataset_dir", type=str, default="/home/lx/datasets")
    parser.add_argument("--dataset_name", type=str, default="RoG-webqsp")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--prompt_path", type=str, default="prompts/llama2_predict.txt")
    parser.add_argument("--rule_path", type=str, default="")
    parser.add_argument("--n_cpus", default=1, type=int, help="number of processes")
    # store_true表示如果有这个参数，则为True，否则为False
    parser.add_argument("--add_rule", action="store_true")
    parser.add_argument("--use_true", action="store_true")
    parser.add_argument("--cot", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--use_random", action="store_true")
    parser.add_argument("--each_line", action="store_true")
    parser.add_argument("--force", action="store_true", help="force to overwrite the results")
    parser.add_argument("--filter_empty", action="store_true")
    parser.add_argument("--debug", action="store_true")
    # 新增参数
    parser.add_argument("--use_choices", action="store_true")
    parser.add_argument("--use_choices_entity", action="store_true")
    parser.add_argument("--use_answer_entity", action="store_true")
    parser.add_argument("--use_llm_api", action="store_true")

    parsed_args = parser.parse_args(arguments)

    print_args(parsed_args)

    return parsed_args


def merge_rule_result(parquet_dataset, rule_dataset, n_proc=1, filter_empty=False):
    """
    将规则预测的结果合并到问答数据集中。

    参数:
    - parquet_dataset: 原始问答数据集
    - rule_dataset: 规则预测数据集
    - n_proc: 并行处理的进程数
    - filter_empty: 是否过滤掉没有真实路径的样本

    返回:
    合并后的问答数据集。
    """
    # 使用字典推导式一步创建映射
    question_to_rule = {
        sample_data["id"]: {
            "predicted_paths": sample_data["prediction"],
            "ground_paths": sample_data["ground_paths"]
        }
        for sample_data in rule_dataset
    }

    # 定义一个内部函数，用于在问答数据集中查找并合并规则预测结果
    def find_rule(sample):
        # 直接从字典获取预测和真实路径
        qid = sample["id"]
        sample.update(question_to_rule.get(qid, {
            "predicted_paths": [],
            "ground_paths": []
        }))
        return sample

    # 使用 map 方法应用 find_rule 函数到问答数据集的每个样本，并行处理
    parquet_dataset = parquet_dataset.map(find_rule, num_proc=n_proc, desc="Processing")

    # 可选的过滤操作
    if filter_empty:
        parquet_dataset = parquet_dataset.filter(
            lambda x: len(x["ground_paths"]) > 0,
            num_proc=n_proc
        )

    return parquet_dataset


def prepare_input(data, processed_list, input_builder):
    # data["choices"] = []
    # 检查是否已处理该数据
    if data["id"] in processed_list:
        return None
    # 处理输入数据
    # input_str, input_data = input_builder.process_input_reason2(data)
    str_raw_input, input_data = input_builder.build_prompt(data)
    # 构建结果字典并返回
    return {
        "id": data["id"],  # 问题的唯一标识符
        "question": data["question"],  # 原始问题
        "ground_paths": data.get("ground_paths", []),  # 真实路径
        "predicted_paths": data.get("predicted_paths", []),  # 预测路径
        "ground_truth": data["answer"],  # 真实答案（用于对比）
        "input": str_raw_input,  # 处理后的输入数据（用于模型生成预测）
        "tokens_num": input_data['tokens_num'],  # 输入数据的token数量
        "flag_lists_of_paths_empty": input_data['flag_lists_of_paths_empty'],  # 路径是否为空
        "flag_has_answer": input_data['flag_has_answer'],  # 是否有答案
        "flag_has_ground_paths": input_data['flag_has_ground_paths'],  # 是否有真实路径
        "flag_using_changed_rules": input_data['flag_using_changed_rules'],  # 是否使用了二次检索后的规则
    }


def merge_input_result(qa_dataset, prediction_input_dataset):
    """
    将预测的结果合并到问答数据集中。
    返回: 合并后的问答数据集。
    """
    llm_input_to_dataset = dict()
    for data in prediction_input_dataset:
        qid = data["id"]  # 获取问题ID
        str_to_llm_chat = data["input"]
        tokens_num = data["tokens_num"]
        flag_lists_of_paths_empty = data["flag_lists_of_paths_empty"]
        flag_has_answer = data["flag_has_answer"]
        flag_has_ground_paths = data["flag_has_ground_paths"]
        flag_using_changed_rules = data["flag_using_changed_rules"]
        llm_input_to_dataset[qid] = {
            "str_to_llm_chat": str_to_llm_chat,
            "tokens_num": tokens_num,
            "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
            "flag_has_answer": flag_has_answer,
            "flag_has_ground_paths": flag_has_ground_paths,
            "flag_using_changed_rules": flag_using_changed_rules,
        }  # 将预测和真实路径存储在字典中，以问题ID为键

    def find_input(sample):
        qid = sample["id"]
        sample["str_to_llm_chat"] = llm_input_to_dataset[qid]["str_to_llm_chat"]
        sample["tokens_num"] = llm_input_to_dataset[qid]["tokens_num"]
        sample["flag_lists_of_paths_empty"] = llm_input_to_dataset[qid]["flag_lists_of_paths_empty"]
        sample["flag_has_answer"] = llm_input_to_dataset[qid]["flag_has_answer"]
        sample["flag_has_ground_paths"] = llm_input_to_dataset[qid]["flag_has_ground_paths"]
        sample["flag_using_changed_rules"] = llm_input_to_dataset[qid]["flag_using_changed_rules"]
        return sample

    qa_dataset = qa_dataset.map(find_input, num_proc=1)
    return qa_dataset


def prediction(data, processed_list):
    # 从数据字典中提取问题、答案和ID
    qid = data["id"]
    if qid in processed_list:
        return None
    # 处理输入数据
    input_str = data["str_to_llm_chat"]
    msg = [
        {
            "role": "system",
            "content": ""
            # "content": "You are a helpful Knowledge Graph assistant."
        },
        {
            "role": "user",
            "content": input_str
        }
    ]
    # 使用模型生成预测答案
    # prediction_answer = llm_generator.generate_text(msg)    # 本地模型
    prediction_answer = api_chat_helper.simple_chat(input_str)    # api接入
    # 如果预测结果为空，则返回None
    if prediction_answer is None:
        logger.error(f"❌ Prediction failed for question: {qid}")
        prediction_answer = "❌ No answer"
    # prediction按照换行符切分为prediction_entity
    prediction_entity = prediction_answer.split('\n')
    # 构建结果字典并返回
    result = {
        "id": data["id"],  # 问题的唯一标识符
        "question": data["question"],  # 原始问题
        "str_to_llm_chat": data["str_to_llm_chat"],  # 处理后的输入数据(用于模型生成预测答案)
        "prediction": prediction_answer,  # 预测答案(大模型的回答)
        "tokens_num": data["tokens_num"],  # 输入大模型提问的token数量
        "flag_lists_of_paths_empty": data["flag_lists_of_paths_empty"],  # 路径是否为空(提示词中为空路径的情况)
        "flag_has_answer": data["flag_has_answer"],  # 是否有答案
        "flag_has_ground_paths": data["flag_has_ground_paths"],  # 是否有真实路径
        "flag_using_changed_rules": data["flag_using_changed_rules"],  # 是否使用了二次检索后的规则
        "ground_paths": data.get("ground_paths", []),  # 真实路径
        "predicted_paths": data.get("predicted_paths", []),  # 预测路径
        "a_entity": data["a_entity"],  # 答案实体(用于评估)
        "ground_truth": data["answer"],  # 答案(用于评估)
        "prediction_entity": prediction_entity,  # 预测答案(按换行符切分)
    }
    # 返回包含预测结果和相关信息的结果字典
    return result


def load_data_from_file(args):
    dataset_file_path = str(os.path.join(args.dataset_dir, args.dataset_name))    # 获取输入数据文件的路径
    data_set = load_dataset(dataset_file_path, split=str(args.split))
    print(f"✨ 加载数据集 ➡️ {args.dataset_name}")
    return data_set


def parallel_process_data(data):    # 定义一个封装函数用于并行调用
    return prepare_input(data, processed_list1, input_builder)


if __name__ == '__main__':
    user_args = parse_args()    # 解析用户输入
    dataset = load_data_from_file(user_args)    # 加载数据集

    rule_postfix = "no_rule"  # 默认规则后缀
    if user_args.add_rule:  # 如果添加了规则参数
        rule_postfix = user_args.rule_path.split('/')[-1]  # 设置规则后缀为规则文件的名称
        rule_dataset = read_jsonl(user_args.rule_path)  # 加载规则数据集
        dataset = merge_rule_result(dataset, rule_dataset, user_args.n_cpus, user_args.filter_empty)  # 将规则和数据集合并
        if user_args.use_true:
            rule_postfix = "ground_rule"  # 如果使用真实标签，更新后缀
        elif user_args.use_random:
            rule_postfix = "random_rule"  # 如果使用随机标签，更新后缀
    # 根据参数更新规则后缀
    rule_postfix += "_cot" if user_args.cot else ""
    rule_postfix += "_explain" if user_args.explain else ""
    rule_postfix += "_filter_empty" if user_args.filter_empty else ""
    rule_postfix += "_each_line" if user_args.each_line else ""
    print(f"✨ Finished load rule_dataset ➡️ {user_args.rule_path}")

    output_dir = str(os.path.join(user_args.predict_dir, rule_postfix))  # 设置输出目录的路径
    os.makedirs(output_dir, exist_ok=True)  # 如果输出目录不存在，创建目录
    print(f"✨ 结果保存到 ➡️ {output_dir}")

    save_args(user_args, output_dir, "user_args.txt")  # Save user_args file 保存参数到文件

    dataset_id = user_args.dataset_name.split('-')[-1]  # 获取数据集ID
    print(f"✨ 使用数据集 ➡️ {dataset_id}")

    llm_generator = LLMChat(user_args.model_name_or_path)  # 加载语言模型生成器

    # input_builder = PromptBuilder(
    #     prompt_path=user_args.prompt_path,
    #     add_rule=user_args.add_rule,
    #     use_true=user_args.use_true,
    #     cot=user_args.cot,
    #     explain=user_args.explain,
    #     use_random=user_args.use_random,
    #     each_line=user_args.each_line,
    #     maximum_token=llm_generator.maximum_token,
    #     tokenize=llm_generator.tokenize,
    #     dataset_name=dataset_id
    # )
    input_builder = QABuilder(
        prompt_path=user_args.prompt_path,
        tokenizer=llm_generator.tokenizer,
        add_rule=user_args.add_rule,
        use_true=user_args.use_true,
        cot=user_args.cot,
        explain=user_args.explain,
        use_random=user_args.use_random,
        each_line=user_args.each_line,
        maximum_token=llm_generator.maximum_token,
        dataset_name=dataset_id,
        embedding_model_path="/home/lx/models/LaBSE",
        use_external_prompt=True,
        eval_mode=True,
        use_choices=user_args.use_choices,
        use_choices_entity=user_args.use_choices_entity,
        host_dataset_dir=user_args.dataset_dir,  # 数据集目录
    )

    ### LLM输入 RAW数据
    prediction_input_file_path = os.path.join(os.path.abspath(output_dir), "prediction_input_file.jsonl")
    print(f"✨ 保存 LLM Raw Input ➡️ {prediction_input_file_path}")
    prediction_input_file, processed_list1 = get_output_file(prediction_input_file_path, force=user_args.force)
    print(f"✨ 已处理的文件长度 ➡️ {len(processed_list1)}")
    # 使用 ThreadPoolExecutor 进行多线程处理
    with ThreadPoolExecutor(max_workers=user_args.n_cpus) as executor:
        results = executor.map(parallel_process_data, dataset)
        for res in tqdm(results, total=len(dataset)):
            if res is not None:
                prediction_input_file.write(json.dumps(res) + "\n")
    prediction_input_file.close()
    # 合并处理结果
    dataset = merge_input_result(dataset, read_jsonl(prediction_input_file_path))

    ### LLM输出
    output_file = os.path.join(os.path.abspath(output_dir), f"predictions.jsonl")
    print(f"✨ 保存大模型输出 ➡️ {output_file}")
    # 获取输出文件句柄，如果force参数为True，则覆盖现有文件
    file_out, processed_list = get_output_file(output_file, force=user_args.force)
    print(f"✨ 已处理的文件长度 ➡️ {len(processed_list)}")
    # 遍历数据集，生成预测结果
    for data in tqdm(dataset):
        res = prediction(data, processed_list)
        if res is not None:
            # 如果预测结果不为None，则进行以下操作
            print(json.dumps(res)) if user_args.debug else None
            # 将预测结果转换为JSON格式字符串，并写入到文件file_out中，后面加上换行符
            file_out.write(json.dumps(res) + "\n")
            # 强制将缓冲区的内容写入到文件中，确保即使程序在写入操作后立即终止也能保存数据
            file_out.flush()
    file_out.close()

    ### 保存可读性强的JSONL结果（可选）
    result_read_file = os.path.join(os.path.abspath(output_dir), f"predictions_analysis_readable.jsonl")
    jsonl2readable(output_file, result_read_file)
    print(f"✨ 保存可读的jsonl文件 ➡️ {result_read_file}")

    ### 对结果进行评估
    eval_result(output_file)
