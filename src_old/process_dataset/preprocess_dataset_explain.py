import os
import sys

sys.path.append(os.path.dirname(os.path.realpath(__file__)) + "/..")
from common.util_llm_predict import LLMChat

def filter_lines_by_length(input_file_path, output_file_path, threshold, tokenizer):
    # 读取文件
    with open(input_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # 统计原始行数
    original_line_count = len(lines)
    # 处理每一行
    new_lines = []
    for line in lines:
        # 分词并计算长度
        token_length = len(tokenizer.tokenize(line))
        # 如果长度小于阈值，则保留该行
        if token_length <= threshold:
            new_lines.append(line)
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


if __name__ == '__main__':
    predictor = LLMChat("/home/lx/models/Meta-Llama-3-8B-Instruct")
    tokenizer = predictor.tokenizer
    threshold = 1536
    data_list = ["webqsp", "cwq"]
    for data_name in data_list:
        input_file_path = f"/home/lx/datasets/new_train_set/ExplainQAData_{data_name}_train_1000.jsonl"
        output_file_path = f"/home/lx/datasets/new_train_set/ExplainQAData_{data_name}_train_1000_filtered.jsonl"
        filter_lines_by_length(input_file_path, output_file_path, threshold, tokenizer)

