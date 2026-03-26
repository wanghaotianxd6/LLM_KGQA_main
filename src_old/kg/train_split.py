import random

# 文件路径
train_file = './graph/train.txt'
valid_file = './graph/valid.txt'
test_file = './graph/test.txt'

# 读取 train.txt 中的所有行
with open(train_file, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 检查文件行数是否足够
if len(lines) < 4096:
    raise ValueError("train.txt 文件中的行数不足 4096 行")

# 随机抽取 2048 行用于 valid.txt
valid_lines = random.sample(lines, 2048)

# 从原始行中移除抽取出的 valid_lines
remaining_lines = [line for line in lines if line not in valid_lines]

# 随机抽取 2048 行用于 test.txt
test_lines = random.sample(remaining_lines, 2048)

# 从剩余的行中移除抽取出的 test_lines
remaining_lines = [line for line in remaining_lines if line not in test_lines]

# 写入 valid.txt
with open(valid_file, 'w', encoding='utf-8') as f:
    f.writelines(valid_lines)

# 写入 test.txt
with open(test_file, 'w', encoding='utf-8') as f:
    f.writelines(test_lines)

# 重新写入 train.txt
with open(train_file, 'w', encoding='utf-8') as f:
    f.writelines(remaining_lines)

print("操作完成：已从 train.txt 中抽取 2048 行写入 valid.txt 和 2048 行写入 test.txt，并重新整理 train.txt")
