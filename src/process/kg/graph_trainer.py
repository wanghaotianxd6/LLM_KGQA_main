"""
使用pykeen库训练KGE模型
作者：Aqua Li(@ideallove)
创建日期：2024
修改日期：2025-05-23
"""

import csv
import os
from time import sleep

import pandas as pd
from pykeen import predict
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from tqdm import tqdm

from src.utils.file_helper import copy_file_to_directory, read_jsonl, jsonl_to_dataframe, save_to_parquet
from src.utils.kge_predictor import KGPredictor


def load_mapping(file_path):
    """
    从文件中加载映射关系，返回映射关系字典
    :param file_path: 文件路径
    :return: 映射关系字典
    """
    mapping = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            key, value = line.strip().split('\t')
            mapping[key] = int(value)
    return mapping


def check_result(result):
    triples_to_predict = [
        ("Jamaica", "language.human_language.countries_spoken_in", "Jamaican English"),
        ("Jamaica", "location.country.languages_spoken", "Jamaican Creole English Language"),
        ("Jamaica", "location.country.languages_spoken", "Book"),
        ("Jamaica", "location.country.languages_spoken", "Tropical Cyclone"),
        ("Jamaica", "location.country.languages_spoken", "Ocho Rios"),
    ]
    # triples_to_predict = [
    #     ("Dominant R wave in V1", "is_a_subtype_of", "EKG abnormalities"),
    # ]
    score_df = predict.predict_triples(
        model=result.model,
        triples=triples_to_predict,
        triples_factory=result.training,
    )
    print("✨score_df⬇️")
    print(score_df)
    print("✨score_df⬆️")
    # df = score_df.process(factory=train).df
    # df.nlargest(n=5, columns="score")
    # 假设 df 是你的 DataFrame
    df = score_df.process(factory=result.training).df
    # 检查列名和数据类型
    # print(df.columns)
    # print(df['score'].dtype)
    # 确认数据类型是数值型
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    # 检查数据是否有缺失值
    # print(df['score'].isnull().sum())
    # 筛选出score列前 5 个最大值
    top_n_scores = df.nlargest(n=7, columns='score')
    print(top_n_scores)
    sleep(5)


def train_set2csv(train_file_path, output_dir, output_file_name='train.csv'):
    """
    读取原始txt文件并写入csv文件
    默认覆盖原始文件
    :param train_file_path: 原始txt文件路径
    :param output_dir: 输出目录
    :param output_file_name: 输出文件名
    """
    os.makedirs(output_dir, exist_ok=True)  # 如果输出目录不存在，创建目录
    output_file_path = f'{output_dir}/{output_file_name}'

    # 读取txt文件并写入csv文件
    with (open(train_file_path, 'r', encoding='utf-8') as infile,
          open(output_file_path, 'w', newline='', encoding='utf-8') as outfile):
        reader = infile.readlines()
        writer = csv.writer(outfile)

        # 写入csv的表头
        writer.writerow(['head_entity', 'relation', 'tail_entity'])

        # 逐行处理txt文件并写入csv
        for line in reader:
            head, relation, tail = line.strip().split('\t')
            writer.writerow([head, relation, tail])

    print(f'✨ 转换完成，新的CSV文件已保存为 {output_file_path}')


def reverse_entities_in_csv(input_path, output_path):
    """
    读取原始CSV文件并添加新列，新列包含了反转头尾实体的数据
    默认覆盖原始文件
    :param input_path: 原始CSV文件路径
    :param output_path: 新的CSV文件路径
    """
    # 读取原始CSV文件并添加新列
    with (open(input_path, 'r', encoding='utf-8') as infile,
          open(output_path, 'w', newline='', encoding='utf-8') as outfile):
        reader = csv.DictReader(infile)
        fieldnames = (reader.fieldnames or []) + ['reverse', 'score']
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)

        # 写入新的表头
        writer.writeheader()

        # 处理原始数据并写入新数据
        for row in reader:
            # 原始数据行
            row['reverse'] = 0
            row['score'] = -1
            writer.writerow(row)

            # 反转头尾实体并添加新行
            reversed_row = {
                'head_entity': row['tail_entity'],
                'relation': row['relation'],
                'tail_entity': row['head_entity'],
                'reverse': 1,
                'score': -1
            }
            writer.writerow(reversed_row)

    print(f'✨ 处理完成，新的CSV文件已保存为 {output_path}')


def train_csv2score(checkpoint_path, train_file_path, input_path, output_path):
    """
    读取原始CSV文件并添加新列，新列包含了预测的分数
    默认覆盖原始文件
    :param checkpoint_path: 模型文件路径
    :param train_file_path: 训练集文件路径
    :param input_path: 原始CSV文件路径
    :param output_path: 新的CSV文件路径
    """
    # 初始化KGPredictor
    predictor = KGPredictor(checkpoint_path, train_file_path)
    # 打开输入和输出文件
    with (open(input_path, 'r', encoding='utf-8') as infile,
          open(output_path, 'w', newline='', encoding='utf-8') as outfile):
        reader = csv.DictReader(infile)
        fieldnames = reader.fieldnames  # 假设score列已经存在，理论上按流程运行应该已经存在
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        # 写入表头
        writer.writeheader()
        # 获取文件的行数以便初始化进度条
        total_lines = sum(1 for _ in open(input_path, 'r', encoding='utf-8')) - 1  # 减去表头行
        # 使用tqdm显示进度条
        with tqdm(total=total_lines, desc='Processing rows') as pbar:
            # 逐行处理
            for row in reader:
                if row['score'] == '-1':  # 只处理score为-1的行
                    triples = [(row['head_entity'], row['relation'], row['tail_entity'])]
                    all_triples_long_tensor = predictor.switch_to_long_tensor(triples)
                    score_df = predictor.predict_scores(all_triples_long_tensor)
                    score = score_df.scores.item() * 100
                    row['score'] = round(score, 4)  # 保留四位小数
                writer.writerow(row)
                pbar.update(1)
    print(f'✨ 处理完成，新的CSV文件已保存为 {output_path}')


class GraphLoader:
    """
    用于加载知识图谱的父类
    """

    def __init__(
            self,
            host_dir='/home/lx',
            dataset_root='datasets2025',
            dataset_name='webqsp',
            algorithm_name='RotatE',
            ckpt_date='241114'
    ):
        self.host_dir = host_dir
        self.dataset_root = dataset_root
        self.dataset_name = dataset_name
        self.algorithm_name = algorithm_name
        self.ckpt_date = ckpt_date
        self.split_list = ['train', 'validation', 'test']
        self.dataset_dir = f'{self.host_dir}/{self.dataset_root}/{self.dataset_name}'

    # def qa_origin2standard_jsonl(self):
    #     """
    #     适用于MedKGQA
    #     将原始QA数据转换为标准格式
    #     """
    #     original_dir = f'{self.dataset_dir}/data_preprocessed_biomed/medkgqa_usmle/grounded'
    #     jsonl_dir = f'{self.dataset_dir}/standard_qa_jsonl'
    #     os.makedirs(jsonl_dir, exist_ok=True)  # 如果输出目录不存在，创建目录
    #     for split_name in self.split_list:
    #         merge_jsonl_by_sent(
    #             f'{original_dir}/{split_name}.grounded.jsonl',
    #             f'{jsonl_dir}/{split_name}.jsonl',
    #             f'{split_name}'
    #         )
    #
    # def qa_jsonl2parquet(self):
    #     """
    #     适用于MedKGQA
    #     将标准QA数据转换为parquet格式
    #     """
    #     jsonl_dir = f'{self.dataset_dir}/standard_qa_jsonl'
    #     parquet_dir = f'{self.dataset_dir}/standard_qa_parquet/data'
    #     os.makedirs(parquet_dir, exist_ok=True)  # 如果输出目录不存在，创建目录
    #     # 遍历分割列表，处理每个分割的数据
    #     for split_name in self.split_list:
    #         input_file = f'{jsonl_dir}/{split_name}.jsonl'  # 输入文件路径
    #         output_file = f'{parquet_dir}/{split_name}.parquet'  # 输出文件路径
    #         # 读取 JSONL 文件并转换为 DataFrame
    #         jsonl_data = read_jsonl(input_file)
    #         dataframe_data = jsonl_to_dataframe(jsonl_data)
    #         # 保存为 parquet 格式
    #         save_to_parquet(dataframe_data, output_file)
    #         # 打印转换成功的消息
    #         print(f"✨ 已成功将 {input_file} 转换为 {output_file} 格式")


class GraphTrainer(GraphLoader):
    """
    用于训练知识图谱的类，使用pykeen库
    """

    def __init__(self, **kwargs):
        # 动态接收参数传递给父类的初始化，避免硬编码
        super().__init__(**kwargs)
        self.model_dir = f'{self.dataset_dir}/kge_model'
        self.checkpoint_dir = f'{self.model_dir}/{self.algorithm_name}_ckpt{self.ckpt_date}'
        self.train_set_path = {
            'train': f'{self.dataset_dir}/graph_train_set/train.txt',
            'test': f'{self.dataset_dir}/graph_train_set/test.txt',
            'valid': f'{self.dataset_dir}/graph_train_set/valid.txt',
            'entity2id': f'{self.dataset_dir}/graph_train_set/entity2id.txt',
            'relation2id': f'{self.dataset_dir}/graph_train_set/relation2id.txt'
        }
        self.entity_to_id = load_mapping(self.train_set_path['entity2id'])
        self.relation_to_id = load_mapping(self.train_set_path['relation2id'])

    def get_training_triples_factory(self):
        """
        从文件中加载训练集
        """
        return TriplesFactory.from_path(
            str(self.train_set_path['train']),
            entity_to_id=self.entity_to_id,
            relation_to_id=self.relation_to_id,
            create_inverse_triples=True,
        )

    def get_validation_triples_factory(self):
        """
        从文件中加载验证集
        """
        return TriplesFactory.from_path(
            str(self.train_set_path['valid']),
            entity_to_id=self.entity_to_id,
            relation_to_id=self.relation_to_id,
        )

    def get_testing_triples_factory(self):
        """
        从文件中加载测试集
        """
        return TriplesFactory.from_path(
            str(self.train_set_path['test']),
            entity_to_id=self.entity_to_id,
            relation_to_id=self.relation_to_id
        )

    def kg_train(self, epochs, batch_size=256):
        """
        训练知识图谱，并保存模型
        """
        result = pipeline(
            training=self.get_training_triples_factory(),
            validation=self.get_testing_triples_factory(),
            testing=self.get_validation_triples_factory(),
            model=str(self.algorithm_name),
            optimizer='Adam',
            training_kwargs=dict(
                num_epochs=epochs,
                batch_size=batch_size,
                checkpoint_name='my_checkpoint.pt',
                checkpoint_frequency=10,
                checkpoint_directory=self.checkpoint_dir
            ),
            random_seed=42,
            # result_tracker='wandb',
            # result_tracker_kwargs=dict(
            #     project='pykeen_project',
            # ),
            metadata=dict(
                title=f'kg_{self.algorithm_name}_{self.dataset_name}_{self.ckpt_date}',
            ),
            use_tqdm=True
        )
        # 保存模型
        result.save_to_directory(f'{self.checkpoint_dir}/graph_rotate')
        print(f"✨ 训练已完成，训练epoch数为 {epochs} ")
        self.save_latest_model()
        return result

    def save_latest_model(self):
        """
        保存最新的模型
        """
        src_file = f'{self.checkpoint_dir}/my_checkpoint.pt'
        dest_directory = f'{self.model_dir}/latest'
        save_model_name = f'{self.algorithm_name}_latest_checkpoint.pt'
        copy_file_to_directory(src_file, dest_directory, save_model_name, overwrite=True)
        print(f"✨ 模型已保存到 {dest_directory}/{save_model_name}")


class GraphPredictor(GraphTrainer):
    """
    用于预测知识图谱的类
    """

    def __init__(self, **kwargs):
        # 动态接收参数传递给父类的初始化，避免硬编码
        super().__init__(**kwargs)
        self.result_csv_dir = f'{self.dataset_dir}/kge_result_csv/{self.ckpt_date}'

    def train_txt2csv(self):
        train_set2csv(
            self.train_set_path['train'],
            self.result_csv_dir,
            'train.csv')

    def train_csv2reverse_mode(self):
        reverse_entities_in_csv(
            f'{self.result_csv_dir}/train.csv',
            f'{self.result_csv_dir}/train_with_reverse.csv'
        )

    def train_csv2score(self):
        train_csv2score(
            f'{self.model_dir}/latest/{self.algorithm_name}_latest_checkpoint.pt',
            self.train_set_path['train'],
            f'{self.result_csv_dir}/train_with_reverse.csv',
            f'{self.result_csv_dir}/train_with_scores.csv'
        )


if __name__ == '__main__':
    # 运行命令
    # CUDA_VISIBLE_DEVICES=1 python -m src.process.kg.graph_trainer

    # graph_loader = GraphLoader(
    #     dataset_name='medkgqa',
    #     algorithm_name='RotatE',
    #     ckpt_date='241114'
    # )
    # graph_loader.qa_origin2standard_jsonl()
    # graph_loader.qa_jsonl2parquet()

    # graph_trainer = GraphTrainer(
    #     host_dir='/home/lx',
    #     dataset_root='data_kgqa/dataset/KGs',
    #     dataset_name="MetaQA",
    #     algorithm_name="RotatE",
    #     ckpt_date='250523'
    # )
    # train_result = graph_trainer.kg_train(3000, 20480)
    # check_result(train_result)

    # graph_predictor = GraphPredictor(
    #     dataset_name="medkgqa",
    #     algorithm_name="RotatE",
    #     ckpt_date='241114_3'
    # )
    # graph_predictor.train_txt2csv()
    # graph_predictor.train_csv2reverse_mode()
    # graph_predictor.train_csv2score()

    # train_csv2score(
    #     f'/home/lx/datasets/medqa2024/model241112/medqa_checkpoint.pt',
    #     '/home/lx/datasets2025/medkgqa/graph_train_set/train.txt',
    #     '/home/lx/datasets2025/medkgqa/kge_result_csv/test/train_with_reverse.csv',
    #     '/home/lx/datasets2025/medkgqa/kge_result_csv/test/train_with_scores.csv'
    # )

    # 一次性完整
    data_name = 'pql'
    graph_builder = GraphPredictor(
        host_dir='/home/lx',
        dataset_root='data_kgqa/dataset/KGs',
        dataset_name=data_name,
        algorithm_name="RotatE",
        ckpt_date='250604'
    )
    train_result = graph_builder.kg_train(3000, 20480)
    # check_result(train_result)
    graph_builder.train_txt2csv()
    graph_builder.train_csv2reverse_mode()
    graph_builder.train_csv2score()

    print("✨ Done! ✅")

# python -m src.process.kg.graph_trainer
