import json

from src.utils.checker.prediction_jsonl_recheck import reformat_jsonl_robust


def compute_tokens_stats(jsonl_path):
    total_tokens = 0
    line_count = 0

    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # 跳过空行
                data = json.loads(line)
                tokens = data.get('tokens_num', 0)
                total_tokens += tokens
                line_count += 1

    average_tokens = total_tokens / line_count if line_count > 0 else 0

    print(f"总 tokens 数: {total_tokens}")
    print(f"平均 tokens 数: {average_tokens:.2f}")


if __name__ == '__main__':
    input_path = "/home/lx/kgqa_results/QA/webqsp/250331+R-rog_llama3.1_240802_merged+M-rog_llama3.1_240802_merged+test/predictions_3_False.jsonl/predictions_analysis_readable.jsonl"
    output_path = "/home/lx/kgqa_results/QA/webqsp/250331+R-rog_llama3.1_240802_merged+M-rog_llama3.1_240802_merged+test/predictions_3_False.jsonl/predictions_analysis_readable_2.jsonl"

    reformat_jsonl_robust(input_path, output_path)

    compute_tokens_stats(output_path)
