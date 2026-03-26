import json
from collections import defaultdict

# 读取原始JSON文件
with open('/home/lx/data_med/ddb_names.json', 'r') as file:
    data = json.load(file)

# 初始化新的字典
result = defaultdict(lambda: {"primary": None, "secondary": []})

# 遍历原始数据
for compound, (key, priority) in data.items():
    if priority == "1":  # 如果是首选
        result[key]["primary"] = compound
    else:  # 如果是备选
        result[key]["secondary"].append(compound)

# 将defaultdict转换为普通字典
result = {k: v for k, v in result.items()}

# 将结果写入新的JSON文件
with open('/home/lx/data_med/ddb_names_output.json', 'w') as file:
    json.dump(result, file, indent=4, ensure_ascii=False)

print("处理完成，结果已保存到output.json")
