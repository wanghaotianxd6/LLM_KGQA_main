import sys
import os
import json
import argparse
from tqdm import tqdm
from datasets import load_dataset
from multiprocessing import get_context
from functools import partial


sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/..")
import utils
from llms.language_models import get_registed_model
from preprocess_dataset.preprocess_qa_input import PromptBuilder
from eval.eval_results import eval_result
from common.util_llm_predict import *
# from qa_prediction.build_qa_input import PromptBuilder
# from qa_prediction.evaluate_results import eval_result


def get_output_file(path, force=False):
    """
    根据给定的路径创建或打开一个输出文件，并处理已存在的文件内容。
    返回:一个文件对象file_out和已处理的结果列表processed_results。如果文件是新建的，则processed_results为空列表。
    """
    # 如果文件不存在，或者设置了强制覆盖force=True，则创建新文件用于写入
    if not os.path.exists(path) or force:
        file_out = open(path, "w")  # 打开文件用于写入（如果文件不存在，则创建文件）
        return file_out, []         # 返回文件对象和空的已处理结果列表
    else:
        with open(path, "r") as f:  # 如果文件已存在，打开文件用于读取
            processed_results = []  # 初始化已处理结果列表
            for line in f:          # 遍历文件的每一行
                try:
                    results = json.loads(line)      # 尝试将行内容从JSON格式字符串转换成Python字典
                except:
                    raise ValueError("Error in line: ", line)   # 如果转换失败，抛出异常，并给出错误行信息
                processed_results.append(results["id"])         # 将解析出的ID添加到已处理结果列表中
        file_out = open(path, "a")  # 打开文件用于追加内容
        return file_out, processed_results  # 返回文件对象和已处理结果列表


def merge_rule_result(qa_dataset, rule_dataset, n_proc=1, filter_empty=False):
    """
    将规则预测的结果合并到问答数据集中。
    参数:
    - qa_dataset: 问答数据集。
    - rule_dataset: 包含规则预测结果的数据集。
    - n_proc: 并行处理时的进程数，默认为1。
    - filter_empty: 是否过滤掉没有地面真实路径的样本，默认为False。
    返回:
    - 合并后的问答数据集。
    """
    question_to_rule = dict()   # 创建字典，用于将问题ID映射到规则预测结果
    for data in rule_dataset:   # 遍历规则数据集中的每个样本
        qid = data["id"]        # 获取问题ID
        predicted_paths = data["prediction"]    # 获取预测的路径
        ground_paths = data["ground_paths"]     # 获取真实的路径
        # 将预测和真实路径存储在字典中，以问题ID为键
        question_to_rule[qid] = {
            "predicted_paths": predicted_paths,
            "ground_paths": ground_paths,
        }
    # 定义一个内部函数，用于在问答数据集中查找并合并规则预测结果
    def find_rule(sample):
        qid = sample["id"]      # 获取当前样本的问题ID
        # 初始化预测路径和真实路径列表
        sample["predicted_paths"] = []
        sample["ground_paths"] = []
        # 从 question_to_rule 字典中获取预测和真实路径，并赋值给当前样本
        sample["predicted_paths"] = question_to_rule[qid]["predicted_paths"]
        sample["ground_paths"] = question_to_rule[qid]["ground_paths"]
        # 返回更新后的样本
        return sample  # TODO: ignore the sample with zero paths.如果路径数量为零，可能需要忽略此样本

    # 使用 map 方法应用 find_rule 函数到问答数据集的每个样本，并行处理
    qa_dataset = qa_dataset.map(find_rule, num_proc=n_proc)
    # 如果 filter_empty 为 True，过滤掉没有地面真实路径的样本
    if filter_empty:
        qa_dataset = qa_dataset.filter(
            lambda x: len(x["ground_paths"]) > 0, num_proc=n_proc
        )
    # 返回合并后的问答数据集
    return qa_dataset


def prediction(data, processed_list, input_builder, model):
    # 从数据字典中提取问题、答案和ID
    question = data["question"]
    answer = data["answer"]
    id = data["id"]
    ground_paths = data["ground_paths"]
    predicted_paths = data["predicted_paths"]
    # 如果ID已经在处理列表中，则不处理该数据，直接返回None
    if id in processed_list:
        return None
    # 处理输入数据
    input_str, input_data = input_builder.process_input_reason(data)
    msg = [
        {
            "role": "system",
            # "content": ""
            "content": "You are a helpful Knowledge Graph assistant."
        },
        {
            "role": "user",
            "content": input_str
        }
    ]
    # 使用模型生成预测答案
    prediction_answer = llm_generator.generate_text(msg)
    # prediction_answer = simple_chat(input_str)
    # 如果预测结果为空，则返回None
    if prediction_answer is None:
        return None
    # 构建结果字典并返回
    result = {
        "id": id,                   # 问题的唯一标识符
        "question": question,       # 原始问题
        "prediction": prediction_answer,        # 预测答案
        "ground_truth": answer,     # 真实答案（用于对比）
        "input": input_str,         # 处理后的输入数据（用于模型生成预测）
        "ground_paths": ground_paths,           # 真实路径
        "predicted_paths": predicted_paths,     # 预测路径
        "flag_lists_of_paths_empty": input_data['flag_lists_of_paths_empty'],   # 路径是否为空
        "tokens_num": input_data['tokens_num'],     # 输入数据的token数量
        "flag_has_answer": input_data['flag_has_answer'],     # 是否有答案
        "flag_has_ground_paths": input_data['flag_has_ground_paths'],     # 是否有真实路径
    }
    # 返回包含预测结果和相关信息的结果字典
    return result

def init_cuda_context():
    torch.cuda.init()

def main(args, LLM):
    input_file = os.path.join(args.data_path, args.d)   # 获取输入数据文件的路径
    rule_postfix = "no_rule"    # 默认规则后缀
    # Load dataset 加载数据集
    dataset = load_dataset(os.path.abspath(input_file), split=args.split)
    if args.add_rule:   # 如果添加了规则参数
        rule_postfix = args.rule_path.replace("/", "_").replace(".", "_")   # 设置规则后缀为规则文件路径的替换形式
        rule_dataset = utils.load_jsonl(args.rule_path)     # 加载规则数据集
        dataset = merge_rule_result(dataset, rule_dataset, args.n, args.filter_empty)   # 将规则和数据集合并
        if args.use_true: rule_postfix = "ground_rule"      # 如果使用真实标签，更新后缀
        elif args.use_random: rule_postfix = "random_rule"  # 如果使用随机标签，更新后缀
    # 根据参数更新规则后缀
    rule_postfix += "_cot" if args.cot else ""
    rule_postfix += "_explain" if args.explain else ""
    rule_postfix += "_filter_empty" if args.filter_empty else ""
    rule_postfix += "_each_line" if args.each_line else ""
    print("✨ Load dataset from finished ⬅️")

    output_dir = os.path.join(args.predict_path, rule_postfix)  # 设置输出目录的路径
    print("✨ Save results to ➡️ ", output_dir)

    # Predict 如果输出目录不存在，创建目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # 如果传入的LLM模型不为None，则初始化模型和输入构建器
    model = LLM(args)
    if args.d == "RoG-webqsp":
        dataset_id = "webqsp"
    else:
        dataset_id = "cwq"
    input_builder = PromptBuilder(
        args.prompt_path,
        args.add_rule,
        use_true=args.use_true,
        cot=args.cot,
        explain=args.explain,
        use_random=args.use_random,
        each_line=args.each_line,
        maximum_token=model.maximun_token,
        tokenize=llm_generator.tokenize,
        dataset_name=dataset_id
    )

    # Save args file 保存参数到文件
    with open(os.path.join(os.path.abspath(output_dir), "args.txt"), "w") as f:
        json.dump(args.__dict__, f, indent=2)
    # 设置输出文件路径
    output_file = os.path.join(os.path.abspath(output_dir), f"predictions.jsonl")
    # 获取输出文件句柄，如果force参数为True，则覆盖现有文件
    file_out, processed_list = get_output_file(output_file, force=args.force)

    if args.n > 1:
        with get_context("spawn").Pool(args.n, initializer=init_cuda_context) as p:
            for res in tqdm(
                    p.imap(
                        partial(prediction,
                                processed_list=processed_list,
                                input_builder=input_builder,
                                model=model,
                                ),
                        dataset,
                    ),
                    total=len(dataset),
                    desc="Parallel processing"
            ):
                if res is not None:
                    if args.debug:
                        print(json.dumps(res))
                    file_out.write(json.dumps(res) + "\n")
                    file_out.flush()
    else:
        # 使用tqdm库以提供进度条的方式遍历数据集dataset
        for data in tqdm(dataset):
            res = prediction(data, processed_list, input_builder, model)
            if res is not None:     # 如果预测结果不为None，则进行以下操作
                # 如果命令行参数中设置了调试模式(args.debug为True)，则打印预测结果
                print(json.dumps(res)) if args.debug else None
                # 将预测结果转换为JSON格式字符串，并写入到文件file_out中，后面加上换行符
                file_out.write(json.dumps(res) + "\n")
                # 强制将缓冲区的内容写入到文件中，确保即使程序在写入操作后立即终止也能保存数据
                file_out.flush()

    # 关闭文件
    file_out.close()
    # 对输出文件进行评估
    eval_result(output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="rmanluo")
    parser.add_argument("--d", "-d", type=str, default="RoG-webqsp")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--predict_path", type=str, default="results/KGQA")
    parser.add_argument(
        "--model_name",
        type=str,
        help="model_name for save results",
        default="gpt-3.5-turbo",
    )
    parser.add_argument(
        "--prompt_path",
        type=str,
        help="prompt_path",
        default="prompts/llama2_predict.txt",
    )
    parser.add_argument("--add_rule", action="store_true")
    parser.add_argument("--use_true", action="store_true")
    parser.add_argument("--cot", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--use_random", action="store_true")
    parser.add_argument("--each_line", action="store_true")
    parser.add_argument(
        "--rule_path",
        type=str,
        default="results/gen_rule_path/webqsp/RoG/test/predictions_3_False.jsonl",
    )
    parser.add_argument(
        "--force", "-f", action="store_true", help="force to overwrite the results"
    )
    parser.add_argument("-n", default=1, type=int, help="number of processes")
    parser.add_argument("--filter_empty", action="store_true")
    parser.add_argument("--debug", action="store_true")

    args, _ = parser.parse_known_args()
    if args.model_name != "no-llm":
        LLM = get_registed_model(args.model_name)
        LLM.add_args(parser)
    else:
        LLM = None

    args = parser.parse_args()
    # 打印所有参数及其值
    max_length = max(len(arg) for arg in args.__dict__)
    print("✨=====输入的参数=====⬇️")
    for arg, value in args.__dict__.items():
        print(f"    {arg:<{max_length}}   :   {value} ")
    print("✨====================⬆️")

    llm_generator = LLMChat(args.model_path)

    # import cProfile
    # cProfile.run('main(args, LLM)')
    main(args, LLM)
