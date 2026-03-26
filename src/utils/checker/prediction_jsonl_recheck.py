import json
import os

from src.evaluation.eval_results import eval_result


def reformat_jsonl_robust(input_path, output_path):
    """
    更健壮的JSONL格式转换，正确处理嵌套结构
    """
    decoder = json.JSONDecoder()

    with open(input_path, 'r', encoding='utf-8') as infile, \
            open(output_path, 'w', encoding='utf-8') as outfile:

        content = infile.read()
        idx = 0
        length = len(content)

        while idx < length:
            try:
                # 跳过空白字符
                while idx < length and content[idx].isspace():
                    idx += 1
                if idx >= length:
                    break

                # 解码JSON对象
                obj, end = decoder.raw_decode(content[idx:])
                idx += end

                # 写入紧凑格式
                outfile.write(json.dumps(obj, ensure_ascii=False) + '\n')

            except json.JSONDecodeError as e:
                print(f"在位置 {idx} 处解析错误: {e}")
                # 尝试跳过错误部分
                idx += 1


def remove_empty_lines_from_prediction(jsonl_file_path, output_file_path):
    with open(jsonl_file_path, 'r', encoding='utf-8') as infile, \
            open(output_file_path, 'w', encoding='utf-8') as outfile:

        for line in infile:
            # 解析JSON行
            data = json.loads(line.strip())

            # 处理prediction字段，去除空字符串
            if 'prediction' in data and isinstance(data['prediction'], list):
                data['prediction'] = [item for item in data['prediction'] if item.strip() != ""]

            # 将处理后的数据写回新文件
            outfile.write(json.dumps(data, ensure_ascii=False) + '\n')


def generate_all_hop_files(input_path, output_dir):
    """一次性生成 1hop/2hop/3hop 文件，自动创建缺失目录"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 初始化不同 hop 的输出文件和目录
    hop_config = {
        '1hop': os.path.join(output_dir, '1hop'),
        '2hop': os.path.join(output_dir, '2hop'),
        '3hop': os.path.join(output_dir, '3hop')
    }

    # 创建子目录并打开文件
    hop_files = {}
    for hop, sub_dir in hop_config.items():
        os.makedirs(sub_dir, exist_ok=True)  # 创建子目录（如果不存在）
        hop_files[hop] = open(os.path.join(sub_dir, 'predictions.jsonl'), 'w', encoding='utf-8')

    with open(input_path, 'r', encoding='utf-8') as infile:
        for line in infile:
            try:
                data = json.loads(line.strip())
                if 'id' in data:
                    for hop in ['1hop', '2hop', '3hop']:
                        if hop in data['id']:
                            hop_files[hop].write(json.dumps(data, ensure_ascii=False) + '\n')
                            break  # 假设一行只属于一个 hop 类型
            except json.JSONDecodeError as e:
                print(f"解析错误: {e}，跳过此行")

    # 关闭所有文件
    for f in hop_files.values():
        f.close()


def extract_id_f1(input_filepath, output_filepath):
    """
    从JSONL文件中提取id和f1字段，并写入新的JSONL文件

    参数:
        input_filepath (str): 输入JSONL文件路径
        output_filepath (str): 输出JSONL文件路径
    """
    with open(input_filepath, 'r', encoding='utf-8') as infile, \
            open(output_filepath, 'w', encoding='utf-8') as outfile:

        for line in infile:
            try:
                data = json.loads(line.strip())
                # 提取需要的字段
                extracted = {
                    "id": data["id"],
                    "f1": data["f1"]
                }
                # 写入新文件
                outfile.write(json.dumps(extracted) + '\n')
            except json.JSONDecodeError:
                print(f"警告: 跳过无效的JSON行: {line}")
            except KeyError as e:
                print(f"警告: 行缺少必要字段 {e}: {line}")


def filter_jsonl_by_id(input_file, output_file_dir, output_file, id_pattern):
    """
    从JSONL文件中筛选出包含特定ID模式的行，并保存到新文件
    适用于prediction.jsonl

    参数:
        input_file (str): 输入JSONL文件路径
        output_file (str): 输出JSONL文件路径
        id_pattern (str): 要匹配的ID模式字符串

    返回:
        int: 筛选出的行数
    """
    count = 0

    os.makedirs(output_file_dir, exist_ok=True)

    with open(input_file, 'r', encoding='utf-8') as infile, \
            open(output_file, 'w', encoding='utf-8') as outfile:

        for line in infile:
            try:
                data = json.loads(line)
                if id_pattern in data.get('id', ''):
                    outfile.write(line)
                    count += 1
            except json.JSONDecodeError:
                continue

    return count


if __name__ == '__main__':
    target_test_file_dir = '/home/lx/kgqa_results/QA/webqsp/250416+R-no_rule+M-Meta-Llama-3.1-8B-Instruct+test/no_rule'

    # input_file = f'{target_test_file_dir}/predictions.jsonl'
    # output_file_dir = f'{target_test_file_dir}/PQL-2hop'
    # output_file = f'{output_file_dir}/predictions.jsonl'
    # matched_lines = filter_jsonl_by_id(input_file, output_file_dir, output_file, 'PQL-2hop-all')
    # print(f"筛选完成，共找到{matched_lines}条匹配记录，已保存到{output_file}")
    # eval_result(output_file)


    reformat_jsonl_robust(
        f'{target_test_file_dir}/detailed_eval_result.jsonl',
        f'{target_test_file_dir}/detailed_eval_result_compact.jsonl'
    )
    remove_empty_lines_from_prediction(
        f'{target_test_file_dir}/detailed_eval_result_compact.jsonl',
        f'{target_test_file_dir}/detailed_eval_result_final.jsonl'
    )
    extract_id_f1(
        f'{target_test_file_dir}/detailed_eval_result_final.jsonl',
        f'{target_test_file_dir}/detailed_eval_result_final_id_f1.jsonl'
    )

    # target_dir = '/home/lx/kgqa_results/QA/MetaQA/250526+R-no_rule+M-Meta-Llama-3.1-8B-Instruct+test/no_rule'
    # generate_all_hop_files(
    #     f'{target_dir}/predictions.jsonl',
    #     target_dir
    # )

    # eval_result(f'{target_dir}/1hop/predictions.jsonl')
    # eval_result(f'{target_dir}/2hop/predictions.jsonl')
    # eval_result(f'{target_dir}/3hop/predictions.jsonl')
