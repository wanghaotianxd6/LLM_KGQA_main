from datasets import load_dataset

# 设置查询参数
dataset_path = "/home/lx/datasets/RoG-webqsp"
used_dataset = load_dataset(dataset_path)
split_name = "test"
find_index = 93

# 获取数据
find_data = used_dataset[split_name][find_index]

entry_id = find_data.get("id")
question = find_data.get("question")
a_entity = find_data.get("a_entity")
answer = find_data.get("answer")
graph = find_data.get("graph")

# 打印数据
print(f"ID: {entry_id}")
print(f"question: {question}")
print(f"a_entity: {a_entity}")
print(f"answer: {answer}")
print(f"graph: {graph}")
print(len(graph))
