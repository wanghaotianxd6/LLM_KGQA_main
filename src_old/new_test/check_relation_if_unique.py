from collections import defaultdict

# 定义文件路径
DATASET_NAME = "webqsp"
file_path = f'/home/lx/datasets/graph_train_set/{DATASET_NAME}/train.txt'

# 存储实体对之间的关系列表
relations_dict = defaultdict(list)

# 读取文件并解析内容
with open(file_path, 'r') as file:
    for line in file:
        # 假设文件格式是 "头实体\t关系\t尾实体"
        head_entity, relation, tail_entity = line.strip().split('\t')
        # 使用头实体和尾实体作为键，将关系添加到列表中
        relations_dict[(head_entity, tail_entity)].append(relation)

# 查找有多个关系的实体对
multiple_relations = [(entities, relations) for entities, relations in relations_dict.items() if len(relations) > 1]

# 输出结果
print("实体对之间有多个关系：")
count = 0
for entities, relations in multiple_relations:
    count += 1
    # print(f"({entities[0]}, {entities[1]}) - {relations}")
print(f"总共有 {count} 个实体对有多个关系。")
