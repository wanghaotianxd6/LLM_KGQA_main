def check_duplicate_lines(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    seen_lines = set()
    for line in lines:
        if line in seen_lines:
            return True, line.strip()  # 找到重复行
        seen_lines.add(line)

    return False, None  # 没有找到重复行


# 使用示例
file_path = '/home/lx/coding2024/reasoning-on-graphs/src/datasets_parse/graph/train.txt'
has_duplicates, duplicate_line = check_duplicate_lines(file_path)

if has_duplicates:
    print(f"文件中有完全相同的两行: {duplicate_line}")
else:
    print("文件中没有完全相同的两行")
