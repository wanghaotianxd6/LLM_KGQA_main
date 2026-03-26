# 初始化实体集合
unique_entities = set()

# 打开文件进行读取
with open('/home/lx/datasets/kg240601/train.txt', 'r', encoding='utf-8') as file:
    # 逐行读取
    for line in file:
        # 使用制表符(\t)分割每行
        parts = line.strip().split('\t')
        if len(parts) == 3:
            # 添加头实体和尾实体到集合中
            unique_entities.add(parts[0])
            unique_entities.add(parts[2])

# 将不重复的实体及其唯一ID写入文件
with open('/home/lx/datasets/kg240601/unique_entities.txt', 'w', encoding='utf-8') as out_file:
    for idx, entity in enumerate(unique_entities):
        out_file.write(f'{entity}\t{idx}\n')

# 计算不重复的实体总数
unique_entities_count = len(unique_entities)

# 输出结果
print(f'不重复的实体总数: {unique_entities_count}')
