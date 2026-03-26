import json

# 定义输入和输出文件名
input_file = 'result/origin/detailed_eval_result.jsonl'
output_file = 'result/readable_data_wo_acc1.json'

# 初始化一个空列表来存储需要保留的 JSON 数据
filtered_data_list = []

# 需要移除的键值对
keys_to_remove = {
    "acc": 1.0,
    "hit": 1,
    "f1": 1.0,
    "precission": 1.0,
    "recall": 1.0
}

# 逐行读取 .jsonl 文件
with open(input_file, 'r', encoding='utf-8') as file:
    for line in file:
        # 解析每行 JSON 数据
        data = json.loads(line.strip())

        # 检查该行是否包含所有指定的键值对
        if all(data.get(k) == v for k, v in keys_to_remove.items()):
            continue  # 跳过包含指定键值对的行

        # 添加不包含指定键值对的行到列表中
        filtered_data_list.append(data)

# 将列表写入一个新的 JSON 文件，并设置缩进格式
with open(output_file, 'w', encoding='utf-8') as file:
    json.dump(filtered_data_list, file, ensure_ascii=False, indent=4)

print(f"已成功生成过滤后的 JSON 文件：{output_file}")
