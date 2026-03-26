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
from .relations_emb_helper import generate_path_rules_all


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


def flatten_and_remove_duplicates(nested_list):
    # 使用递归将嵌套列表平展为一维列表
    def flatten_list(nested):
        for item in nested:
            if isinstance(item, list):
                yield from flatten_list(item)
            else:
                yield item

    # 平展列表
    flattened = list(flatten_list(nested_list))
    # 去除重复元素，这里使用了集合来去重，然后再转回列表
    unique_items = list(set(flattened))
    return unique_items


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
            prompt_path,
            tokenizer,
            add_rule=False,
            use_true=False,
            cot=False,
            explain=False,
            use_random=False,
            each_line=False,
            maximum_token=4096,
            dataset_name="webqsp",
            embedding_model_path="/home/lx/models/LaBSE",
            use_external_prompt=False,
            eval_mode=False,
            use_choices=False,
            use_choices_entity=False,
            host_dataset_dir="/home/lx/datasets2025/standard",
    ):
        self.prompt_template = read_prompt_template(prompt_path)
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
        self.eval_mode = eval_mode
        self.use_choices = use_choices
        self.use_choices_entity = use_choices_entity

        if self.eval_mode:
            # 加载二次检索模型
            self.embedding_model = load_embedding_model(embedding_model_path)
            print(f"✨ 已加载文本嵌入模型 ➡️ {embedding_model_path}")

        if self.use_external_prompt:
            self.INSTRUCTION_MCQ_RULE = read_prompt_template(self.INSTRUCTION_MCQ_RULE_PATH)
            print(f"✨ 已加载外部提示 ➡️ {self.INSTRUCTION_MCQ_RULE_PATH}")

        if self.dataset_name == "pql2h" or self.dataset_name == "pql3h" or self.dataset_name == "pql3hm":
            self.dataset_name = 'pql'

        # 加载知识图谱数据
        graph_csv_dir = os.path.join(host_dataset_dir, "kge_results", dataset_name)
        self.graph_csv_path = os.path.join(graph_csv_dir, "train.csv")
        graph_csv_score_path = os.path.join(graph_csv_dir, "train_with_scores.csv")

        graph_list = load_triples_from_csv2list(self.graph_csv_path)
        self.all_graph = build_graph(graph_list)
        print(f"✨ 已构建知识图谱数据结构 ➡️ {self.graph_csv_path}")
        self.entities = load_entities_from_csv(self.graph_csv_path)
        print(f"✨ 已加载实体 ➡️ {self.graph_csv_path}")
        self.relations = load_relations_from_csv(self.graph_csv_path)
        print(f"✨ 已加载关系 ➡️ {self.graph_csv_path}")
        self.score_dict = load_scores_from_csv(graph_csv_score_path)
        print(f"✨ 已加载相关性评分字典 ➡️ {graph_csv_score_path}")

    def get_text_token_length(self, text):
        return len(self.tokenizer.tokenize(text))

    def check_build_graph(self, sample):
        if 'graph' not in sample:
            graph = self.all_graph
        else:
            graph = build_graph(sample['graph'])
        return graph

    def build_instruction(self, sample):
        # 初始化
        sample['question'] = ensure_question_format(sample['question'])
        # 构造基础问题输入
        input_question = self.QUESTION.format(question=sample['question'])
        # MCQ 如果存在选项（多项选择题）
        if self.use_choices:
            # 将选项连接成多行文本
            choices = "\n".join(choice["text"] for choice in sample['choices'])
            if self.use_choices_entity:
                choices = "\n".join(choice["text"] for choice in sample['choices_a_entities'])
            # choices = '\n'.join(sample['choices'])
            # 将选项添加到输入中
            input_question += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            instruction = self.MCQ_RULE_INSTRUCTION if self.add_rule else self.MCQ_INSTRUCTION
        # SAQ 如果没有选项（简答题）
        else:
            instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""

        return instruction, input_question

    def build_rules(self, sample, built_graph):
        # 根据不同的设置获取不同的规则
        if self.use_true:
            rules = sample['ground_paths']
        elif self.use_random:
            _, rules = get_random_paths(sample['q_entity'], built_graph)
        elif self.eval_mode:
            rules = sample.get("predicted_paths", [])
        else:
            rules = []
        return rules

    def build_prompt(self, sample):
        # 检查并构建知识图谱
        built_graph = self.check_build_graph(sample)
        # 构造指令和问题输入
        instruction, input_question = self.build_instruction(sample)
        input_last = input_question
        # 构造规则
        inited_rules = self.build_rules(sample, built_graph)
        rules = inited_rules
        # rules = check_and_cut_rules(inited_rules, max_len=3)
        # 获取问题相关的三元组
        if not is_small_graph(sample):
            question_entities = sample['q_entity']  # 获取问题相关的实体
            filtered_triples = read_and_filter_triples_csv(self.graph_csv_path, rules, question_entities)
            graph = build_graph(filtered_triples)
        else:
            graph = built_graph

        # 初始化
        flag_has_answer = True
        flag_has_ground_paths = True
        flag_using_changed_rules = False
        flag_lists_of_paths_empty = True

        # 整理正确答案
        unique_graph = flatten_and_remove_duplicates(sample['graph'])
        set1 = set(unique_graph)
        set2 = set(sample['answer'])
        intersection = set1 & set2
        unique_answer = list(intersection)
        if not unique_answer:
            flag_has_answer = False

        if not sample.get("ground_paths", []) or sample.get("ground_paths", []) == [[]]:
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

            # if not lists_of_paths:
            #     flag_using_changed_rules = True
            #     changed_rules = []
            #     for rule in rules:
            #         changed_rule = generate_path_rules_all(self.embedding_model, rule, self.relations)
            #         changed_rules.extend(changed_rule)
            #     reasoning_paths = apply_rules(self.all_graph, changed_rules, self.entities)
            #     # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
            #     lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if lists_of_paths:
                flag_lists_of_paths_empty = False

            if self.use_true:
                # 检查提示长度，并根据最大令牌数调整上下文
                context = self.check_prompt_len(
                    instruction,
                    lists_of_paths,
                    input_question,
                    list(set(sample['answer']))
                )
                input_last = self.GRAPH_CONTEXT.format(context=context) + input_question
            elif self.eval_mode:
                # 将调整后的上下文添加到输入中
                other_prompt = self.prompt_template.format(instruction=instruction,
                                                           input=self.GRAPH_CONTEXT.format(context="") + input_question)
                # 检查提示长度，并根据最大令牌数调整上下文
                context = self.check_prompt_length(other_prompt,
                                                   lists_of_paths,
                                                   self.maximum_token,
                                                   )
                input_last = self.GRAPH_CONTEXT.format(context=context) + input_question

            # 构造数据
            if self.use_external_prompt and not self.eval_mode:
                if self.use_choices:
                    instruction = self.INSTRUCTION_MCQ_RULE.format(real_txt=input_last)
                    return {
                        "instruction": instruction,
                        "input": "",
                        "output": sample['output'].strip(),
                    }
                else:
                    return {
                        "instruction": instruction,
                        "input": input_last,
                        "output": sample['output'].strip(),
                    }
            elif self.use_external_prompt and self.eval_mode:
                input_data = {
                    "instruction": instruction + "\n\n",
                    "input": input_last,
                    "output": sample['answer'],
                    "system": "",
                    "history": [],
                    "tokens_num": self.get_text_token_length(instruction + input_last),
                    "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
                    "flag_has_answer": flag_has_answer,
                    "flag_has_ground_paths": flag_has_ground_paths,
                    "flag_using_changed_rules": flag_using_changed_rules,
                }
                if self.use_choices:
                    str_llm_chat = self.INSTRUCTION_MCQ_RULE.format(real_txt=input_last)
                    return str_llm_chat, input_data
                else:
                    str_llm_chat = input_data["instruction"] + input_data["input"]
                    return str_llm_chat, input_data

        else:
            input_data = {
                "instruction": instruction + "\n\n",
                "input": input_last,
                "output": sample['answer'],
                "system": "",
                "history": [],
                "tokens_num": self.get_text_token_length(instruction + input_last),
                "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
                "flag_has_answer": flag_has_answer,
                "flag_has_ground_paths": flag_has_ground_paths,
                "flag_using_changed_rules": flag_using_changed_rules,
            }
            str_llm_chat = input_data["instruction"] + input_data["input"]
            return str_llm_chat, input_data

    def check_prompt_len(self, instruction, list_of_paths, question, answers):
        """
        检查输入提示是否太长。如果太长，则删除路径（除了包含答案的路径）直到长度符合要求。
        返回: str: 调整后的路径，符合令牌限制。
        """
        # # 将所有路径合并成一个字符串
        # all_paths = "\n".join(list_of_paths)
        # # 如果总令牌数在限制范围内，返回所有路径
        # all_tokens = prompt + all_paths + answer
        # if self.tokenize(all_tokens) < maximum_token:
        #     return all_paths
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
        # new_list_of_paths = protected_paths[:]  # 初始化新的路径列表，包括保护的路径
        # 检查包括保护路径在内的提示长度
        for p in protected_paths:
            tmp_new_list_of_paths = new_list_of_paths
            tmp_new_list_of_paths.append(p)
            tmp_all_paths = "\n".join(tmp_new_list_of_paths)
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
        for p in remaining_paths:
            tmp_new_list_of_paths = new_list_of_paths
            tmp_new_list_of_paths.append(p)
            tmp_all_paths = "\n".join(tmp_new_list_of_paths)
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
