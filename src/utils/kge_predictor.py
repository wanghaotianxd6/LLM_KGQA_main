"""
知识图谱嵌入模型
@Author: Aqua Li(@ideallove)
"""
import csv

import pandas as pd
import torch
from pykeen.constants import PYKEEN_CHECKPOINTS
from pykeen.models import RotatE
from pykeen.predict import predict_triples
from pykeen.triples import TriplesFactory
from tqdm import tqdm


def display_columns(df):
    print(df.columns)
    print(df['score'].dtype)
    print(df['score'].isnull().sum())
    return df.columns, df['score'].dtype, df['score'].isnull().sum()


class KGPredictor:
    def __init__(self, checkpoint_path, training_path):
        self.checkpoint_path = checkpoint_path
        self.training_path = training_path
        # self.device = torch.device("cpu")  # 强制使用CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 检查GPU是否可用
        # 确保在加载时使用CPU
        self.checkpoint = torch.load(
            PYKEEN_CHECKPOINTS.joinpath(checkpoint_path),
            map_location=self.device
        )
        self.train = self._load_training_data()
        self.model = self._load_model()

    def _load_training_data(self):
        return TriplesFactory.from_path(
            path=self.training_path,
            entity_to_id=self.checkpoint['entity_to_id_dict'],
            relation_to_id=self.checkpoint['relation_to_id_dict'],
            create_inverse_triples=True,
        )

    def _load_model(self):
        model = RotatE(
            triples_factory=self.train,
            predict_with_sigmoid=True,
            random_seed=42,
        )
        model.load_state_dict(
            self.checkpoint['model_state_dict'],
        )
        model.to(self.device)  # 将模型移动到CPU上
        return model

    def switch_to_long_tensor(self, triples):
        triples_long_tensors = [torch.LongTensor([
            self.train.entity_to_id[head],
            self.train.relation_to_id[relation],
            self.train.entity_to_id[tail]
        ]) for head, relation, tail in triples]
        # 将它们合并为一个大的LongTensor，保持二维结构
        all_triples_long_tensor = torch.stack(triples_long_tensors, dim=0)
        return all_triples_long_tensor

    def predict_scores(self, triples):
        triples = triples.to(self.device)  # 确保输入张量在CPU上
        score_df = predict_triples(
            model=self.model,
            triples=triples.to(self.device),
            triples_factory=self.train,
            # batch_size=2048
        )
        return score_df

    def process_scores(self, score_df, top_n=10):
        df = score_df.process(factory=self.train).df
        df['score'] = pd.to_numeric(df['score'], errors='coerce')
        top_scores = df.nlargest(n=top_n, columns='score')
        return top_scores


def path_to_string_with_score(path: list, predictor: KGPredictor) -> str:
    result = ""  # 初始化结果字符串
    score = 0
    for i, p in enumerate(path):  # 遍历路径列表
        if i == 0:  # 如果是第一个元素
            h, r, t = p  # 解构第一个元素的三元组
            result += f"{h.strip()} -> {r.strip()} -> {t.strip()}"  # 添加到结果字符串
            triples = [(h.strip(), r.strip(), t.strip())]
            all_triples_long_tensor = predictor.switch_to_long_tensor(triples)
            score_df = predictor.predict_scores(all_triples_long_tensor)
            score += score_df.scores.item()
            reversed_triples = [(t.strip(), r.strip(), h.strip())]
            all_reversed_triples_long_tensor = predictor.switch_to_long_tensor(reversed_triples)
            score_df2 = predictor.predict_scores(all_reversed_triples_long_tensor)
            score += score_df2.scores.item()
        else:
            h, r, t = p  # 解构后续元素的三元组（忽略第一个元素）
            result += f" -> {r.strip()} -> {t.strip()}"  # 添加到结果字符串
            triples = [(h.strip(), r.strip(), t.strip())]
            all_triples_long_tensor = predictor.switch_to_long_tensor(triples)
            score_df = predictor.predict_scores(all_triples_long_tensor)
            score += score_df.scores.item()
            reversed_triples = [(t.strip(), r.strip(), h.strip())]
            all_reversed_triples_long_tensor = predictor.switch_to_long_tensor(reversed_triples)
            score_df2 = predictor.predict_scores(all_reversed_triples_long_tensor)
            score += score_df2.scores.item()
    score = score * 500
    result += f" ({score:.3f})"
    return result.strip()  # 返回去除首尾空白的结果字符串


def load_entities_from_csv(csv_path: str) -> list:
    entities_set = set()
    with open(csv_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in tqdm(reader, desc="Loading entities"):
            head = row['head_entity'].strip()
            tail = row['tail_entity'].strip()
            entities_set.add(head)
            entities_set.add(tail)
    return list(entities_set)


def load_relations_from_csv(csv_path: str) -> list:
    relations_set = set()
    with open(csv_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in tqdm(reader, desc="Loading relations"):
            relation = row['relation'].strip()
            relations_set.add(relation)
    return list(relations_set)


def load_scores_from_csv(csv_path: str) -> dict:
    score_dict = {}
    with open(csv_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in tqdm(reader, desc="Loading scores"):
            head = row['head_entity'].strip()
            relation = row['relation'].strip()
            tail = row['tail_entity'].strip()
            score_value = float(row['score'])
            score_dict[(head, relation, tail)] = score_value
    return score_dict


def load_triples_from_csv2list(csv_path: str) -> list:
    triples_list = []
    with open(csv_path, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in tqdm(reader, desc="Loading triples"):
            head = row['head_entity'].strip()
            relation = row['relation'].strip()
            tail = row['tail_entity'].strip()
            triples_list.append((head, relation, tail))
    return triples_list


def path_to_string_with_score_from_dict(path: list, score_dict: dict) -> str:
    result = ""  # 初始化结果字符串
    score = 0

    for i, p in enumerate(path):  # 遍历路径列表
        h, r, t = p  # 解构元素的三元组
        if i == 0:  # 如果是第一个元素
            result += f"{h.strip()} -> {r.strip()} -> {t.strip()}"  # 添加到结果字符串
        else:
            result += f" -> {r.strip()} -> {t.strip()}"  # 添加到结果字符串
        # 累加分数
        score += score_dict.get((h.strip(), r.strip(), t.strip()), 0)
        # 也累加逆向关系的分数
        score += score_dict.get((t.strip(), r.strip(), h.strip()), 0)

    score = score * 10
    result += f" ({score:.3f})"
    return result.strip()  # 返回去除首尾空白的结果字符串


def path_rank_with_score_by_dict(path: list, score_dict: dict):
    """
    通过路径的分数对路径进行排序，输出路径字符串和分数（字典形式）
    """
    result = ""  # 初始化结果字符串
    score = 0

    for i, p in enumerate(path):  # 遍历路径列表
        h, r, t = p  # 解构元素的三元组
        if i == 0:  # 如果是第一个元素
            result += f"{h.strip()} -> {r.strip()} -> {t.strip()}"  # 添加到结果字符串
        else:
            result += f" -> {r.strip()} -> {t.strip()}"  # 添加到结果字符串
        # 累加分数
        score += score_dict.get((h.strip(), r.strip(), t.strip()), 0)
        # 也累加逆向关系的分数
        score += score_dict.get((t.strip(), r.strip(), h.strip()), 0)

    score = score * 10
    result += f" ({score:.3f}) "
    path_dict_with_score = {
        "path": result.strip(),
        "score": score
    }

    return path_dict_with_score  # 返回路径字符串和分数的字典


def test1():
    # checkpoint_path = '/home/lx/models/kg/rotatE_cwq/ckpt240602/my_checkpoint.pt'
    checkpoint_path = '/home/lx/models/kg/rotatE_webqsp/ckpt240602/my_checkpoint.pt'
    # training_path = '/home/lx/datasets/graph_train_set/cwq/train.txt'
    training_path = '/home/lx/datasets/graph_train_set/webqsp/train.txt'

    predictor = KGPredictor(checkpoint_path, training_path)

    triples = [
        # ("Polish", "base.rosetta.rosetta_document.document_class", "Miscellaneous"),
        # ("Jamaica", "language.human_language.countries_spoken_in", "Jamaican English"),
        # ("Jamaican English", "language.human_language.countries_spoken_in", "Jamaica"),
        # ("Jamaica", "location.country.languages_spoken", "Jamaican Creole English Language"),
        # ("Jamaican Creole English Language", "location.country.languages_spoken", "Jamaica"),
        # ("Jamaica", "location.country.languages_spoken", "Book"),
        # ("Jamaica", "location.country.languages_spoken", "Tropical Cyclone"),
        # ("Jamaica", "location.country.languages_spoken", "Ocho Rios"),
        # ("Serbia", "language.human_language.main_country", "Serbian language"),
        ("Serbia", "language.human_language.countries_spoken_in", "Torlakian dialect"),
        ("Serbia", "language.human_language.countries_spoken_in", "Hungarian language"),
        ("Serbia", "language.human_language.countries_spoken_in", "Albanian language"),
        ("Serbia", "language.human_language.main_country", "Serbian language"),
        ("Serbia", "language.human_language.main_country", "Serbo-Croatian Language"),

        ("Torlakian dialect", "language.human_language.countries_spoken_in", "Serbia"),
        ("Hungarian language", "language.human_language.countries_spoken_in", "Serbia"),
        ("Albanian language", "language.human_language.countries_spoken_in", "Serbia"),
        ("Serbian language", "language.human_language.main_country", "Serbia"),
        ("Serbo-Croatian Language", "language.human_language.main_country", "Serbia"),
    ]
    all_triples_long_tensor = predictor.switch_to_long_tensor(triples)
    score_df = predictor.predict_scores(all_triples_long_tensor)
    print("✨score_df⬇️")
    print(score_df)
    print("✨score_df⬆️")

    top_scores = predictor.process_scores(score_df, top_n=len(triples))
    print(top_scores)


if __name__ == "__main__":
    test1()
