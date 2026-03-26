def merge_knowledge_graphs(file1_path, file2_path, output_path=None):
    """
    合并两个知识图谱文件，去除重复的三元组

    参数:
        file1_path (str): 第一个图谱文件路径
        file2_path (str): 第二个图谱文件路径
        output_path (str, optional): 合并后输出文件路径。如果为None则不保存文件

    返回:
        set: 合并后的唯一三元组集合，每个三元组格式为(头实体, 关系, 尾实体)
    """
    merged_triples = set()

    # 读取第一个文件
    with open(file1_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                parts = line.split('\t')
                if len(parts) == 3:  # 确保是有效的三元组
                    merged_triples.add((parts[0], parts[1], parts[2]))

    # 读取第二个文件
    with open(file2_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                parts = line.split('\t')
                if len(parts) == 3:  # 确保是有效的三元组
                    merged_triples.add((parts[0], parts[1], parts[2]))

    # 如果需要，写入输出文件
    if output_path is not None:
        with open(output_path, 'w', encoding='utf-8') as f:
            for triple in merged_triples:
                f.write(f"{triple[0]}\t{triple[1]}\t{triple[2]}\n")

    return merged_triples


if __name__ == '__main__':
    file1_path = '/home/lx/data_kgqa/dataset/original/PathQuestion/PQL2-KB.txt'
    file2_path = '/home/lx/data_kgqa/dataset/original/PathQuestion/PQL3-KB.txt'
    output_path = '/home/lx/data_kgqa/dataset/KGs/pql/graph_train_set/train.txt'
    merged_triples = merge_knowledge_graphs(file1_path, file2_path, output_path)
