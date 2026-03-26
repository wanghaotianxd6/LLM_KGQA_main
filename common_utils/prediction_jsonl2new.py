"""
把prediction按换行符切分，新建一个prediction_entity，并写入新的jsonl中。
@Author: Aqua Li(@ideallove)
@CreateDate: 2024-11-18
@UpdateDate: 2024-11-18
@Command: python prediction_jsonl2new.py --input_file input.jsonl --output_file output.jsonl
@CommandBash:
python common_utils/prediction_jsonl2new.py \
--input_file analysis/predictions_readable.jsonl \
--output_file analysis/predictions_readable2entities.jsonl
"""
import os
import argparse
import json


def process_jsonl(input_file, output_file):
    # 如果文件内容是缩进格式，先转为标准 JSONL 格式
    with open(input_file, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)  # 尝试作为 JSON 数组加载
            lines = [json.dumps(obj) for obj in data]
        except json.JSONDecodeError:
            # 如果无法作为 JSON 加载，假定是标准 JSONL 格式
            lines = f.readlines()

    # 处理 JSONL 文件内容
    with open(output_file, 'w', encoding='utf-8') as f2:
        for line in lines:
            data = json.loads(line)

            if "prediction" in data:
                data["prediction_entity"] = data["prediction"].split("\\n")

            f2.write(json.dumps(data, ensure_ascii=False, indent=4) + '\n')
    print(f"处理完成，结果保存在 {os.path.abspath(output_file)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', type=str, help='Input jsonl file', required=True)
    parser.add_argument('--output_file', type=str, help='Output jsonl file', required=True)
    args = parser.parse_args()

    process_jsonl(args.input_file, args.output_file)
