"""
将没有换行的jsonl文件转换为可读性更好的jsonl文件。
@Author: Aqua Li(@ideallove)
@Date: 2024-11-16
@Command: python jsonl2readable.py --input_file input.jsonl --output_file output.jsonl
@CommandBash:
python common_utils/jsonl2readable.py \
--input_file dev_removed_lines.jsonl \
--output_file dev_removed_lines_readable.jsonl

python common_utils/jsonl2readable.py \
--input_file results/QA_241115_test/medkgqa+R-rog_med_llama3.1_241115_merged+M-rog_med_llama3.1_241115_merged/predictions_3_False.jsonl/predictions.jsonl \
--output_file results/QA_241115_test/medkgqa+R-rog_med_llama3.1_241115_merged+M-rog_med_llama3.1_241115_merged/predictions_3_False.jsonl/predictions_readable.jsonl
"""
import os
import argparse
import json


def jsonl2readable(input_file, output_file):
    with open(input_file, 'r') as f, open(output_file, 'w') as f2:
        for line in f:
            data = json.loads(line)
            f2.write(json.dumps(data, indent=4) + '\n')
    print(f"转换完成，结果保存在 {os.path.abspath(output_file)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', type=str, help='Input jsonl file')
    parser.add_argument('--output_file', type=str, help='Output jsonl file')
    args = parser.parse_args()

    jsonl2readable(args.input_file, args.output_file)
