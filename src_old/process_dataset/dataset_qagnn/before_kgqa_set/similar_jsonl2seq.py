import json

# 读取 JSON Lines 文件并存储每一行数据
with open('/home/lx/data_med/ddb_names_output.jsonl', 'r') as file:
    data = [json.loads(line) for line in file]

# 按照 id 字段进行排序
data_sorted = sorted(data, key=lambda x: x['id'])

# 将排序后的数据写入新的 JSON Lines 文件
with open('/home/lx/data_med/sorted_ddb_names_output.jsonl', 'w') as file:
    for entry in data_sorted:
        file.write(json.dumps(entry, ensure_ascii=False) + '\n')

print("排序完成，结果已保存到 sorted_output.jsonl")
