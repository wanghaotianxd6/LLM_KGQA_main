import json

def read_jsonl_item(file_path):
    with open(file_path, 'r') as f:
        for line in f:
            yield json.loads(line)

# 获取其中第二行的数据
file_path = '/home/lx/datasets2025/standard/rog_train_set/qa_medkgqa_train_factory_3.jsonl'
second_item = next(read_jsonl_item(file_path))
print(second_item['input'])
