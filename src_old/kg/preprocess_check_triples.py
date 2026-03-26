from datasets import load_dataset
import json

# 加载数据集
dataset_path = "/home/lx/datasets/RoG-webqsp"
dataset = load_dataset(dataset_path)

# 创建一个空集合来存储所有的三元组
super_list = set()

# 遍历数据集中的每个分割（train, validation, test）
for split in ["train", "validation", "test"]:
    for data in dataset[split]:
        # 将条目转换为字符串格式，并解析
        data_str = json.dumps(data)
        parsed_data = json.loads(data_str)

        # 获取graph
        graph = parsed_data.get("graph")

        # 将图中的每个三元组添加到集合中
        for triple in graph:
            super_list.add(tuple(triple))

# 将集合转换为列表
super_list = list(super_list)

# 将super_list存入txt文件，格式为每行 头实体\t关系\t尾实体
with open("/home/lx/datasets/super_list.txt", "w", encoding="utf-8") as f:
    for triple in super_list:
        # 将元组转换为字符串，并使用制表符(\t)分隔
        line = "\t".join(triple)
        # 添加换行符
        f.write(line + "\n")

