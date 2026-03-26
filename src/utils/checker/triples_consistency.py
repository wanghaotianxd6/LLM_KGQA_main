def check_triples_in_kb(triples_file, kb_file):
    """
    检查triples_file中的所有三元组是否都存在于kb_file中

    参数:
        triples_file (str): 待检查的三元组文件路径
        kb_file (str): 知识库文件路径

    返回:
        bool: 如果所有三元组都存在则返回True，否则返回False
        list: 不存在的三元组列表
    """
    # 读取知识库中的所有三元组并存储在集合中
    kb_triples = set()
    with open(kb_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                kb_triples.add(line)

    # 检查待查文件中的每个三元组
    missing_triples = []
    all_exist = True

    with open(triples_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                if line not in kb_triples:
                    missing_triples.append(line)
                    all_exist = False

    return all_exist, missing_triples


# 使用示例
if __name__ == "__main__":
    triples_file = "/home/lx/data_kgqa/dataset/original/PathQuestion/course/PQL-2H-triples.txt"
    kb_file = "/home/lx/data_kgqa/dataset/original/PathQuestion/PQL2-KB.txt"

    all_exist, missing = check_triples_in_kb(triples_file, kb_file)

    if all_exist:
        print("所有三元组都在知识库中存在")
    else:
        print(f"有{len(missing)}个三元组不在知识库中:")
        for triple in missing:
            print(triple)
