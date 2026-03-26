def convert_kg_format(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', encoding='utf-8') as outfile:

        for line in infile:
            # 移除行尾的换行符
            line = line.strip()
            if not line:
                continue  # 跳过空行

            # 分割三元组
            parts = line.split('|')
            if len(parts) != 3:
                print(f"警告：跳过格式不正确的行: {line}")
                continue

            # 重新组合为新的格式
            new_line = f"{parts[0]}\t{parts[1]}\t{parts[2]}\n"
            outfile.write(new_line)
    print(f"转换完成！结果已保存到 {output_file}")


if __name__ == "__main__":
    convert_kg_format(
        "/home/lx/data_kgqa/dataset/original/MetaQA/kb.txt",
        "/home/lx/data_kgqa/dataset/KGs/MetaQA/graph_train_set/train.txt"
    )
