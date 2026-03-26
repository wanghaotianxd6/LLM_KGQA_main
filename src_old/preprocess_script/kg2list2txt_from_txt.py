import json
import os

dataset_name = 'medkgqa'
kg_file_path = f'/home/lx/datasets/medkg/train.txt'

# 初始化一个空的列表用于存储结果
triples = []

# 打开文件并逐行读取
with open(kg_file_path, 'r', encoding='utf-8') as file:
    for line in file:
        # 移除行末的换行符，并以制表符分割每一行
        head, relation, tail = line.strip().split('\t')
        # 将分割后的元素以列表的形式添加到triples中
        triples.append([head, relation, tail])

# Output the merged and deduplicated graph list to a file
output_dir = '/home/lx/datasets_new/graph_large'
os.makedirs(output_dir, exist_ok=True)  # 如果不存在，则创建目录
output_file = os.path.join(output_dir, f'graphs_{dataset_name}_list.txt')
with open(output_file, 'w', encoding="utf-8") as f:
    json.dump(triples, f)

print(f"Merged graphs have been saved to {output_file}")
