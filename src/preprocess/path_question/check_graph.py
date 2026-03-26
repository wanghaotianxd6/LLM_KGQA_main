import os


def restore_triples(combined_triples: str) -> list:
    """
    将用#连接的三元组字符串还原为原始的三元组列表

    Args:
        combined_triples: 用#连接的三元组字符串

    Returns:
        list: 还原后的三元组列表，每个元素是"subject\trelation\tobject"格式
    """
    parts = [p.strip() for p in combined_triples.split('#') if p.strip()]
    triples = []

    # 每三个部分构成一个三元组 (subject, relation, object)
    for i in range(0, len(parts) - 2, 2):
        subject = parts[i]
        relation = parts[i + 1]
        obj = parts[i + 2]
        triples.append(f"{subject}\t{relation}\t{obj}")

    return triples


def extract_triples_to_txt(input_file: str, output_file: str) -> None:
    """
    从输入文件中提取推理链并还原为三元组，保存到新的TXT文件中

    Args:
        input_file: 输入文本文件路径
        output_file: 输出TXT文件路径
    """
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    total_triples = 0

    with open(input_file, 'r', encoding='utf-8') as f_in, \
            open(output_file, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) != 3:
                continue

            # 第三个部分是推理链
            graph_part = parts[2]

            # 还原推理链为三元组
            triples = restore_triples(graph_part)

            # 将三元组写入输出文件
            for triple in triples:
                f_out.write(triple + '\n')
                total_triples += 1

    print(f"处理完成！共提取 {total_triples} 个三元组")
    print(f"结果已保存到: {output_file}")


if __name__ == '__main__':
    extract_triples_to_txt(
        input_file="/home/lx/data_kgqa/dataset/original/PathQuestion/PQL-2H.txt",
        output_file="/home/lx/data_kgqa/dataset/original/PathQuestion/course/PQL-2H-triples.txt"
    )
