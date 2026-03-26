import json

# 定义输入和输出文件名
input_file = 'result/origin/detailed_eval_result.jsonl'
output_file = 'result/readable_data.json'

# 初始化一个空列表来存储每行的 JSON 数据
data_list = []

# 逐行读取 .jsonl 文件
with open(input_file, 'r', encoding='utf-8') as file:
    for line in file:
        # 解析每行 JSON 数据并添加到列表中
        data = json.loads(line.strip())
        data_list.append(data)

# 将列表写入一个新的 JSON 文件，并设置缩进格式
with open(output_file, 'w', encoding='utf-8') as file:
    json.dump(data_list, file, ensure_ascii=False, indent=4)

print(f"已成功将文件转换为适合人类阅读的 JSON 文件：{output_file}")
