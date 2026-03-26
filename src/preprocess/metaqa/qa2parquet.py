import re
import pandas as pd
from tqdm import tqdm


def process_qa_file(input_file, output_file, split, hop_num):
    # 读取原始QA文件
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 准备存储处理后的数据
    data = {
        'id': [],
        'question': [],
        'answer': [],
        'q_entity': [],
        'a_entity': [],
        'graph': [],
        'choices': []
    }

    # 处理每一行
    for idx, line in tqdm(enumerate(lines), desc="Processing QAs"):
        # 分割问题和答案
        question_part, answer_part = line.strip().split('\t')

        # 提取问题中的实体
        q_entities = re.findall(r'\[(.*?)]', question_part)
        question = re.sub(r'\[(.*?)]', lambda m: m.group(1), question_part)

        # 处理答案部分
        answers = answer_part.split('|')

        # 填充数据
        data['id'].append(f"MetaQA-{hop_num}hop-{split}-{idx}")
        data['question'].append(question)
        data['answer'].append(answers)
        data['q_entity'].append(q_entities)
        data['a_entity'].append(answers)
        data['graph'].append([])
        data['choices'].append([])

    # 创建DataFrame
    df = pd.DataFrame(data)

    # 保存为Parquet文件
    df.to_parquet(output_file, index=False)
    print(f"Successfully saved to {output_file}")


if __name__ == '__main__':
    HOP_NUM = 2
    SPLIT = "train"

    process_qa_file(
        f"/home/lx/data_kgqa/dataset/original/MetaQA/{HOP_NUM}-hop/vanilla/qa_train.txt",
        f"/home/lx/data_kgqa/dataset/MetaQA/data/{SPLIT}-{HOP_NUM-1}-of-3.parquet",
        SPLIT,
        HOP_NUM
    )
