import transformers
import json


class MyTokenizer:
    def __init__(self, model_name_or_path):
        self.model_path = model_name_or_path
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            use_fast=False,
            trust_remote_code=True,
        )

    def get_tokenize_length(self, text):
        return len(self.tokenizer.tokenize(text.strip()))


if __name__ == '__main__':
    model_path = "/home/lx/models/Meta-Llama-3-8B-Instruct"
    tokenizer = MyTokenizer(model_name_or_path=model_path)
    file_path = "/home/lx/datasets/rog_train_shuffled_new.json"

    with open(file_path, 'r') as f:
        content = f.read()

    # 解析整个文件内容为 JSON 数组
    data_array = json.loads(content)

    # 统计原始行数
    original_line_count = len(data_array)
    print(f"Original line count: {original_line_count}")

    count = 0
    count_large = 0
    for data in data_array:
        count += 1

        # 将整个条目转换为字符串，包括key和value
        text_to_tokenize = json.dumps(data, ensure_ascii=False)

        # 分词并计算长度
        token_length = tokenizer.get_tokenize_length(text_to_tokenize)
        if token_length > 1536:
            count_large += 1
            print(f"Line {count} has a token length of {token_length}")
    print(f"Total lines with token length > 1536: {count_large}")
