import json

# 读取原始JSON文件
with open('/home/lx/data_med/ddb_names.json', 'r') as file:
    data = json.load(file)

# 初始化新的字典列表
results = []

# 遍历原始数据
for compound, (key, priority) in data.items():
    # 查找现有的ID条目，如果不存在则新建一个条目
    existing_entry = next((item for item in results if item["id"] == key), None)

    if existing_entry:
        # 根据优先级将 compound 添加为 primary 或 secondary
        if priority == "1":
            existing_entry["primary"] = compound
        else:
            existing_entry["secondary"].append(compound)
    else:
        # 创建新条目
        new_entry = {
            "id": key,
            "primary": compound if priority == "1" else None,
            "secondary": [] if priority == "1" else [compound]
        }
        results.append(new_entry)

# 将结果写入 JSON Lines 文件，每行为一个 JSON 对象
with open('/home/lx/data_med/ddb_names_output.jsonl', 'w') as file:
    for result in results:
        file.write(json.dumps(result, ensure_ascii=False) + '\n')

print("处理完成，结果已保存到 /home/lx/data_med/ddb_names_output.jsonl")
