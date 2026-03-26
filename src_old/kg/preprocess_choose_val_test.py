import random
import os

# 指定原始数据文件和目标目录
input_directory = '/home/lx/datasets/graph/cwq'
input_file = f'{input_directory}/train.txt'
output_directory = '/home/lx/datasets/graph/cwq'

# 确保目标目录存在
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# 读取原始数据文件
with open(input_file, 'r', encoding='utf-8') as file:
    lines = file.readlines()

# 确保文件行数足够
if len(lines) < 20480 * 2:
    print("文件中的行数不足以创建两个包含20480行的文件。")
    exit()

# 随机选择行并写入新文件
for i in range(2):
    selected_lines = random.sample(lines, 20480)
    output_file = os.path.join(output_directory, f'selected_train_{i}.txt')
    with open(output_file, 'w', encoding='utf-8') as new_file:
        new_file.writelines(selected_lines)
