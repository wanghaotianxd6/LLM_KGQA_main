import random


def split_data(train_file, valid_file, test_file, valid_size=2048, test_size=2048):
    """
    从 train.txt 中抽取指定数量的行用于 valid.txt 和 test.txt，不修改原始的 train.txt 文件。

    参数：
    - train_file: str，训练数据文件路径
    - valid_file: str，验证数据文件路径
    - test_file: str，测试数据文件路径
    - valid_size: int，抽取用于验证的行数（默认为 2048）
    - test_size: int，抽取用于测试的行数（默认为 2048）
    """
    # 读取 train.txt 中的所有行
    with open(train_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 检查文件行数是否足够
    if len(lines) < valid_size + test_size:
        raise ValueError(f"{train_file} 文件中的行数不足 {valid_size + test_size} 行")

    # 随机抽取 valid_size 行用于 valid.txt
    valid_lines = random.sample(lines, valid_size)

    # 从剩余行中随机抽取 test_size 行用于 test.txt
    remaining_lines = [line for line in lines if line not in valid_lines]
    test_lines = random.sample(remaining_lines, test_size)

    # 写入 valid.txt
    with open(valid_file, 'w', encoding='utf-8') as f:
        f.writelines(valid_lines)

    # 写入 test.txt
    with open(test_file, 'w', encoding='utf-8') as f:
        f.writelines(test_lines)

    print(
        f"操作完成：已从 {train_file} 中抽取 {valid_size} 行用于 {valid_file} 和 {test_size} 行用于 {test_file}，且不修改原 {train_file}")


# 示例调用
split_data('/home/lx/datasets/medqa2024/data/train.txt',
           '/home/lx/datasets/medqa2024/data/valid.txt',
           '/home/lx/datasets/medqa2024/data/test.txt'
           )
