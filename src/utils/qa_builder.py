"""
大模型API调用的帮助类
@Author: Aqua Li(@ideallove)
"""
import csv
import os.path
import random

from .file_helper import read_prompt_template, is_small_graph
from .format_helper import ensure_question_format
from .graph_helper import build_graph, get_random_paths, bfs_with_rule_new, bfs_with_rule
from .kge_predictor import load_scores_from_csv, load_relations_from_csv, load_entities_from_csv, \
    load_triples_from_csv2list, path_to_string_with_score_from_dict
from .model_helper import load_embedding_model


def apply_rules(graph, rules, source_entities):
    # 初始化结果列表，用于存放应用规则后得到的所有结果
    results = []
    # 遍历每个源实体
    for entity in source_entities:
        # 遍历每条规则
        for rule in rules:
            # 使用工具函数 广度优先搜索 和规则在图上搜索与当前实体匹配的结果
            res = bfs_with_rule(graph, entity, rule)
            # 将搜索得到的结果添加到结果列表中, extend方法用于合并列表, 将res列表中的所有元素添加到results列表中
            results.extend(res)
    # 返回应用所有规则后得到的所有结果
    return results


def check_and_cut_rules(check_rules, max_len=3):
    check_rules = [path[:max_len] for path in check_rules if path]  # 提取每个内部列表的前X个元素
    check_rules = sorted(check_rules, key=len)  # 根据内部列表的长剩下的度排序，从短到长
    return check_rules


def read_and_filter_triples_csv(file_path, rules, q_entities):
    """
    从CSV文件读取三元组并根据规则和问题实体过滤三元组
    :param file_path: CSV文件路径
    :param rules: 规则列表
    :param q_entities: 问题实体列表
    :return: 过滤后的三元组列表
    """
    filtered_triples = []

    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)  # 使用 DictReader 按列名访问数据
        for row in reader:
            head = row['head_entity']
            relation = row['relation']
            tail = row['tail_entity']

            for rule in rules:
                # 处理规则列表中的第一个关系并检查 q_entities
                if relation == rule[0] and (head in q_entities or tail in q_entities):
                    filtered_triples.append([head, relation, tail])
                    break
                # 处理规则列表中的其他关系
                elif relation in rule[1:]:
                    filtered_triples.append([head, relation, tail])
                    break

    return filtered_triples


class QABuilder:
    # 多项选择题提示指令，要求从给定选项中选择答案，并只返回答案。
    MCQ_INSTRUCTION = """Please answer the following questions. Please select the answers from the given choices and return the answer only."""
    # 简答题提示指令，要求尽可能简单地回答问题，并将所有可能的答案作为列表返回。
    SAQ_INSTRUCTION = """Please answer the following questions. Please keep the answer as simple as possible and return all the possible answer as a list."""
    # 基于推理路径的多项选择题提示指令，要求根据给定的推理路径从给定选项中选择答案，并只返回答案。
    MCQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please select the answers from the given choices and return the answers only."""
    # MCQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please select the answers from the given choices and return the answers only."""
    # 基于推理路径的简答题提示指令，要求根据给定的推理路径尽可能简单地回答问题，并将所有可能的答案作为列表返回。
    SAQ_RULE_INSTRUCTION = """Based on the reasoning paths with their respective scores, where a higher score indicates a better choice, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list."""
    # SAQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list."""
    # 思考提示，鼓励一步步思考问题。
    COT = """ Let's think it step by step."""
    # 解释提示，要求解释答案。
    EXPLAIN = """ Please explain your answer."""
    # 问题格式化模板，用于显示问题内容。
    QUESTION = """Question:\n{question}"""
    # 知识图谱图谱上下文格式化模板，用于显示推理路径上下文。
    GRAPH_CONTEXT = """Reasoning Paths:\n{context}\n\n"""
    # 选项格式化模板，用于显示问题的选项。
    CHOICES = """\nChoices:\n{choices}"""
    # 答案格式提示，要求每个答案在新的一行中返回。
    EACH_LINE = """ Please return each answer in a new line."""

    INSTRUCTION_MCQ_RULE_PATH = "prompts/instruction_mcq_rule_en.txt"

    def __init__(
            self,
            tokenizer,
            add_rule=False,
            use_true=False,
            cot=False,
            explain=False,
            use_random=False,
            each_line=False,
            maximum_token=4096,
            dataset_name="webqsp",
            use_external_prompt=False,
            host_dataset_dir="/home/lx/datasets2025/standard",
    ):
        self.tokenizer = tokenizer
        self.add_rule = add_rule
        self.use_true = use_true
        self.use_random = use_random
        self.cot = cot
        self.explain = explain
        self.each_line = each_line
        self.maximum_token = maximum_token
        self.dataset_name = dataset_name
        self.use_external_prompt = use_external_prompt

        if self.use_external_prompt:
            self.INSTRUCTION_MCQ_RULE = read_prompt_template(self.INSTRUCTION_MCQ_RULE_PATH)
            print(f"✨ 已加载外部提示 ➡️ {self.INSTRUCTION_MCQ_RULE_PATH}")

        # 加载知识图谱数据
        graph_csv_dir = os.path.join(host_dataset_dir, "kge_results", dataset_name)
        self.graph_csv_path = os.path.join(graph_csv_dir, "train.csv")
        graph_csv_score_path = os.path.join(graph_csv_dir, "train_with_scores.csv")

        graph_list = load_triples_from_csv2list(self.graph_csv_path)
        self.all_graph = build_graph(graph_list)
        print(f"✨ 已构建知识图谱 ➡️ {self.graph_csv_path}")
        self.entities = load_entities_from_csv(self.graph_csv_path)
        print(f"✨ 已加载实体 ➡️ {self.graph_csv_path}")
        self.relations = load_relations_from_csv(self.graph_csv_path)
        print(f"✨ 已加载关系 ➡️ {self.graph_csv_path}")
        self.score_dict = load_scores_from_csv(graph_csv_score_path)
        print(f"✨ 已加载相关性评分字典 ➡️ {graph_csv_score_path}")

    def get_text_token_length(self, text):
        return len(self.tokenizer.tokenize(text))

    def check_build_graph(self, sample):
        if 'graph' not in sample or sample['graph'] == []:
            return self.all_graph
        else:
            return build_graph(sample['graph'])

    def build_instruction(self, sample):
        # 构造指令
        instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""
        # 构造问题
        sample['question'] = ensure_question_format(sample['question'])
        input_question = self.QUESTION.format(question=sample['question'])

        return instruction, input_question

    def build_rules(self, sample, built_graph):
        # 根据不同的设置获取不同的规则
        if self.use_true:
            rules = sample['ground_paths']
        elif self.use_random:
            _, rules = get_random_paths(sample['q_entity'], built_graph)
        else:
            rules = sample.get("predicted_paths", [])
        return rules

    def build_prompt(self, sample):
        # 检查并构建知识图谱
        built_graph = self.check_build_graph(sample)
        # 构造指令和问题输入
        instruction, input_question = self.build_instruction(sample)
        input_last = input_question
        # 构造规则
        rules = self.build_rules(sample, built_graph)
        # 获取问题相关的三元组
        graph = built_graph

        # 初始化
        flag_has_answer = True
        flag_has_ground_paths = True
        flag_lists_of_paths_empty = True

        if not sample["ground_paths"] or sample["ground_paths"] == [[]]:
            flag_has_ground_paths = False

        # 添加规则
        if self.add_rule:
            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(graph, rules, sample['q_entity'])
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]
            else:
                lists_of_paths = []
                print(f"❌ 未找到规则 ➡️ {sample['id']}")

            if lists_of_paths:
                flag_lists_of_paths_empty = False

            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_len(
                instruction,
                lists_of_paths,
                input_question,
                list(set(sample['answer']))
            )
            input_last = self.GRAPH_CONTEXT.format(context=context) + input_question

        # 构造数据
        input_data = {
            "instruction": instruction + "\n",
            "input": input_last,
            "output": sample['output'].strip(),
            "system": "",
            "history": [],
            # "tokens_num": self.get_text_token_length(instruction + "\n" + input_last) + 15,
            # "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
            # "flag_has_answer": flag_has_answer,
            # "flag_has_ground_paths": flag_has_ground_paths,
        }
        return input_data

    def check_prompt_len(self, instruction, list_of_paths, question, answers):
        """
        检查输入提示是否太长。如果太长，则删除路径（除了包含答案的路径）直到长度符合要求。
        返回: str: 调整后的路径，符合令牌限制。
        """
        # 保留包含answer的路径 将路径分类到protected_paths和remaining_paths
        protected_paths = []
        remaining_paths = []
        for p in list_of_paths:
            if any(answer in p for answer in answers):
                protected_paths.append(p)
            else:
                remaining_paths.append(p)
        random.seed(42)  # 设置随机种子
        random.shuffle(remaining_paths)  # 随机打乱其余的路径

        new_list_of_paths = []
        # 处理 protected_paths
        for p in protected_paths:
            # 临时检查：假设加入当前路径后的总长度
            tmp_all_paths = "\n".join(new_list_of_paths + [p])  # 直接拼接，避免引用问题
            input_data = {
                "instruction": instruction + "\n",
                "input": self.GRAPH_CONTEXT.format(context=tmp_all_paths) + question,
                "output": "\n".join(answers),
                "system": "",
                "history": [],
            }
            if self.get_text_token_length(repr(f'{input_data}')) < self.maximum_token:
                new_list_of_paths.append(p)  # 只添加一次
            else:
                break  # 如果超长，直接终止

        # 处理 remaining_paths
        for p in remaining_paths:
            tmp_all_paths = "\n".join(new_list_of_paths + [p])
            input_data = {
                "instruction": instruction + "\n",
                "input": self.GRAPH_CONTEXT.format(context=tmp_all_paths) + question,
                "output": "\n".join(answers),
                "system": "",
                "history": [],
            }
            if self.get_text_token_length(repr(f'{input_data}')) < self.maximum_token:
                new_list_of_paths.append(p)
            else:
                break

        # 打乱路径的顺序
        random.shuffle(new_list_of_paths)
        # 返回调整后的路径
        return "\n".join(new_list_of_paths)

    def check_prompt_length(self, prompt, list_of_paths, maximum_token):
        """
        Check whether the input prompt is too long. If it is too long, remove the first path and check again.
        """
        all_paths = "\n".join(list_of_paths)
        all_tokens = prompt + all_paths
        if self.get_text_token_length(all_tokens) < maximum_token:
            return all_paths
        else:
            # Shuffle the paths
            random.shuffle(list_of_paths)
            new_list_of_paths = []
            # check the length of the prompt
            for p in list_of_paths:
                tmp_all_paths = "\n".join(new_list_of_paths + [p])
                tmp_all_tokens = prompt + tmp_all_paths
                if self.get_text_token_length(tmp_all_tokens) > maximum_token:
                    return "\n".join(new_list_of_paths)
                new_list_of_paths.append(p)
