import random
from typing import Callable

from src.utils.util_model import load_embedding_model
from src.common import util_format
from src.utils.util_graph import *
from src.kg.processing_get_relations_llm_emb import *
from src.process_kg.util_predictor import *
from src.utils import get_random_paths, bfs_with_rule_new


def _read_prompt_template(template_file):
    # 打开传入的模板文件
    with open(template_file) as fin:
        # 读取文件内容，并将其格式化为字符串，通过f-string保持原有格式
        prompt_template = f"""{fin.read()}"""
    # 返回读取并格式化后的提示模板字符串
    return prompt_template


def apply_rules(graph, rules, source_entities):
    # 初始化结果列表，用于存放应用规则后得到的所有结果
    results = []
    # 遍历每个源实体
    for entity in source_entities:
        # 遍历每条规则
        for rule in rules:
            # 使用工具函数 广度优先搜索 和规则在图上搜索与当前实体匹配的结果
            res = bfs_with_rule_new(graph, entity, rule)
            # 将搜索得到的结果添加到结果列表中, extend方法用于合并列表, 将res列表中的所有元素添加到results列表中
            results.extend(res)
    # 返回应用所有规则后得到的所有结果
    return results


def direct_answer(question_dict):
    """
    如果没有提供模型 直接使用input_builder的direct_answer方法生成预测
    """
    # 构建图，假设 build_graph 是一个外部定义的函数，它接受图数据并返回一个图对象
    graph = build_graph(question_dict['graph'])
    # 从问题字典中获取问题相关的实体
    entities = question_dict['q_entity']
    # 从问题字典中获取预测的路径（规则）
    rules = question_dict['predicted_paths']
    # 初始化预测列表，用于存放最终答案
    prediction = []
    # 如果存在预测的规则
    if len(rules) > 0:
        # 应用规则到图和实体上，得到推理路径
        reasoning_paths = apply_rules(graph, rules, entities)
        # 遍历所有的推理路径
        for p in reasoning_paths:
            # 如果路径非空
            if len(p) > 0:
                # 取得路径中的最后一个实体（或节点），并添加到预测列表中
                # 这里假设每条路径是一个实体列表的列表，因此 p[-1][-1] 表示最深层级中的最后一个实体
                prediction.append(p[-1][-1])
    # 返回预测结果列表，这可能是问题的答案
    return prediction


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


def check_and_cut_rules(check_rules):
    check_rules = [path[:3] for path in check_rules if path]  # 提取每个内部列表的前两个元素
    check_rules = sorted(check_rules, key=len)  # 根据内部列表的长剩下的度排序，从短到长
    return check_rules


def read_and_filter_triples(file_path, rules, q_entities):
    """
    读取文件并根据规则和问题实体过滤三元组
    :param file_path: 文件路径
    :param rules: 规则列表
    :param q_entities: 问题实体列表
    :return: 过滤后的三元组列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        triples = f.readlines()

    filtered_triples = []
    for triple in triples:
        head, relation, tail = triple.strip().split('\t')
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


def load_med_kg():
    kg_file_path = '/home/lx/datasets/medqa2024/data/train.txt'
    # 初始化一个空的列表用于存储结果
    triples = []
    # 打开文件并逐行读取
    with open(kg_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            # 移除行末的换行符，并以制表符分割每一行
            head, relation, tail = line.strip().split('\t')
            # 将分割后的元素以列表的形式添加到triples中
            triples.append([head, relation, tail])
    # 输出转换后的结果
    return triples


class PromptBuilder(object):
    # 多项选择题提示指令，要求从给定选项中选择答案，并只返回答案。
    MCQ_INSTRUCTION = """Please answer the following questions. Please select the answers from the given choices and return the answer only."""
    # 简答题提示指令，要求尽可能简单地回答问题，并将所有可能的答案作为列表返回。
    SAQ_INSTRUCTION = """Please answer the following questions. Please keep the answer as simple as possible and return all the possible answer as a list."""
    # 基于推理路径的多项选择题提示指令，要求根据给定的推理路径从给定选项中选择答案，并只返回答案。
    MCQ_RULE_INSTRUCTION = """Based on the reasoning paths, please answer the given question. Please select the answers from the given choices and return the answers only."""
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
    EACH_LINE = """ Please return each answer in a new_test line."""

    def __init__(self, prompt_path, add_rule=False, use_true=False, cot=False, explain=False, use_random=False,
                 each_line=False, maximum_token=4096, tokenize: Callable = lambda x: len(x), dataset_name="webqsp"):
        self.prompt_template = _read_prompt_template(prompt_path)
        self.add_rule = add_rule
        self.use_true = use_true
        self.use_random = use_random
        self.cot = cot
        self.explain = explain
        self.maximum_token = maximum_token
        self.tokenize = tokenize
        self.each_line = each_line
        self.dataset_name = dataset_name

        # KG处理
        # checkpoint_path = f'/home/lx/models/kg/rotatE_{dataset_name}/ckpt240602/my_checkpoint.pt'
        # training_path = f'/home/lx/datasets/graph_train_set/{dataset_name}/train.txt'
        # self.predictor = KGPredictor(checkpoint_path, training_path)

        # 加载二次检索模型
        embedding_model_name = "/home/lx/models/LaBSE"
        self.embedding_model = load_embedding_model(embedding_model_name)
        print(f"✨ Finished load embedding model: {embedding_model_name}")

        csv_path = f'/home/lx/datasets2025/{dataset_name}/kge_result_csv/241114_3/train_with_scores.csv'
        self.score_dict = load_scores_from_csv(csv_path)
        print(f"✨ Finished load scores from csv: {csv_path}")
        self.rels = load_relations_from_csv(csv_path)
        print(f"✨ Finished load relations from csv: {csv_path}")
        self.entities = load_entities_from_csv(csv_path)
        print(f"✨ Finished load entities from csv: {csv_path}")

        self.all_graph_path = f"/home/lx/datasets2025/standard/graphs_in_list/graphs_{dataset_name}_list.txt"
        graph_data = read_graph_file(self.all_graph_path)
        # graph_data = load_med_kg()  # 临时
        self.all_graph = build_graph(graph_data)
        print(f"✨ Finished load all graph from file: {self.all_graph_path}")

        self.graph_txt_path = f'/home/lx/datasets2025/{dataset_name}/graph_train_set/train.txt'

        # self.rels = set()
        # self.entities = set()
        # for triple in graph_data:
        #     rel = triple[1]  # 获取中间的关系
        #     head = triple[0]
        #     tail = triple[2]
        #     self.entities.add(head)
        #     self.entities.add(tail)
        #     self.rels.add(rel)
        # self.rels = list(self.rels)

    def process_input(self, question_dict):
        """
        Take question as input and return the input with prompt.
        接收问题作为输入并返回带有提示的输入。
        """
        # 从问题字典中提取原始问题文本
        question = question_dict['question']
        # 确保问题以问号结尾
        if not question.endswith('?'):
            question += '?'
        # 如果设置了添加规则
        if self.add_rule:
            # 构建图
            graph = build_graph(question_dict['graph'])
            # 获取问题相关的实体
            entities = question_dict['q_entity']
            # 根据不同的设置获取不同的规则
            if self.use_true:  # 如果使用真实规则
                rules = question_dict['ground_paths']
            elif self.use_random:  # 如果使用随机规则
                _, rules = get_random_paths(entities, graph)
            else:  # 否则使用预测的规则
                rules = question_dict['predicted_paths']
            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(graph, rules, entities)
                lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                # lists_of_paths = [utils.path_to_string(p) for p in reasoning_paths]

                # 展平嵌套列表
                # flattened_list = [item for sublist in reasoning_paths for item in sublist]
                # score_df = self.predictor.predict_scores(flattened_list)
                # print("✨score_df⬇️")
                # print(lists_of_paths)
                # print("✨score_df⬆️")

                # context = "\n".join([utils.path_to_string(p) for p in reasoning_paths])
            else:
                lists_of_paths = []
            # input += self.GRAPH_CONTEXT.format(context = context)
        # 构造基础问题输入
        input = self.QUESTION.format(question=question)
        # MCQ 如果存在选项（多项选择题）
        if len(question_dict['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(question_dict['choices'])
            # 将选项添加到输入中
            input += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            if self.add_rule:
                instruction = self.MCQ_RULE_INSTRUCTION
            else:
                instruction = self.MCQ_INSTRUCTION
        # SAQ 如果没有选项（简答题）
        else:
            # 根据是否添加规则设置不同的指令
            if self.add_rule:
                instruction = self.SAQ_RULE_INSTRUCTION
            else:
                instruction = self.SAQ_INSTRUCTION
        # 如果设置了cot标志，添加cot指令
        if self.cot:
            instruction += self.COT
        # 如果设置了解释标志，添加解释指令
        if self.explain:
            instruction += self.EXPLAIN
        # 如果设置了逐行标志，添加逐行指令
        if self.each_line:
            instruction += self.EACH_LINE
        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            other_prompt = self.prompt_template.format(instruction=instruction,
                                                       input=self.GRAPH_CONTEXT.format(context="") + input)
            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_length(other_prompt, lists_of_paths, self.maximum_token,
                                               question_dict['output'])
            # 将调整后的上下文添加到输入中
            input = self.GRAPH_CONTEXT.format(context=context) + input
        # 将指令和输入整合到最终输入中
        input = self.prompt_template.format(instruction=instruction, input=input)
        # print("✨input⬇️")
        # print(input)
        # print("✨input⬆️")
        # 返回构造好的 输入字符串
        return input

    def process_input4factory(self, sample):
        # 初始化
        lists_of_paths = []
        sample['question'] = util_format.ensure_question_format(sample['question'])

        # 添加规则
        if self.add_rule:
            if 'graph' not in sample:
                graph = build_graph(sample['global_graph_list'])
            else:
                graph = build_graph(sample['graph'])
            entities = sample['q_entity']
            # 根据不同的设置获取不同的规则
            if self.use_true:
                rules = sample['ground_paths']
            elif self.use_random:
                _, rules = get_random_paths(entities, graph)
            else:
                rules = sample['predicted_paths']
            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(graph, rules, entities)
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]
                # list_of_paths_with_score_dict = []
                # for p in reasoning_paths:
                #     list_of_paths_with_score_dict.append(path_rank_with_score_by_dict(p, self.score_dict))
                # # 给list_of_paths_with_score_dict按照"score"字段排序，从高到低
                # list_of_paths_with_score_dict_sorted = sorted(list_of_paths_with_score_dict, key=lambda x: x["score"], reverse=True)
                # # 取出排序后的最高的10条路径的"path"字段
                # for path in list_of_paths_with_score_dict_sorted[:10]:
                #     lists_of_paths.append(path["path"])
            else:
                lists_of_paths = []

        # 构造基础问题输入
        input_question = self.QUESTION.format(question=sample['question'])

        # MCQ 如果存在选项（多项选择题）
        if len(sample['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(sample['choices'])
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
        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_length_factory(
                instruction,
                lists_of_paths,
                input_question,
                list(set(sample['answer']))
            )
            # 将调整后的上下文添加到输入中
            input_last = self.GRAPH_CONTEXT.format(context=context) + input_question
        else:
            input_last = input_question

        input_data = {
            "instruction": instruction + "\n",
            "input": input_last,
            "output": sample['output'].strip(),
        }

        # input_data_tokens = self.tokenize(repr(input_data))
        # if input_data_tokens > self.maximum_token:
        #     print(f"❌ {question_dict['id']} too long, length: {input_data_tokens}")
        #     print(input_data)

        return input_data

    def process_input_reason_main(self, question_dict):
        # 整理问题
        question_dict['question'] = util_format.ensure_question_format(question_dict['question'])

        flag_has_answer = True
        flag_has_ground_paths = True

        # 整理正确答案
        unique_graph = flatten_and_remove_duplicates(question_dict['graph'])
        set1 = set(unique_graph)
        set2 = set(question_dict['answer'])
        intersection = set1 & set2
        unique_answer = list(intersection)
        if not unique_answer:
            flag_has_answer = False
        if not question_dict['ground_paths'] or question_dict['ground_paths'] == [[]]:
            flag_has_ground_paths = False
        lists_of_paths = []
        reasoning_paths = []
        flag_lists_of_paths_empty = True

        if self.add_rule:
            rules = question_dict['predicted_paths']  # 直接设置规则 获取问题的预测路径
            # 提取每个内部列表的前两个元素
            rules = [path[:2] for path in rules]
            # 根据内部列表的长度排序，从短到长
            rules = sorted(rules, key=len)

            hops_count = get_max_hops(rules)

            # graph = utils.build_graph(question_dict['graph'])     # 构建图
            subgraphs = generate_subgraphs_for_entities(self.all_graph, question_dict['q_entity'], hops_count)  # 生成子图
            merged_subgraph = merge_subgraphs(subgraphs)  # 合并子图

            entities = question_dict['q_entity']  # 获取问题相关的实体

            # 根据不同的参数 重新设置不同的规则
            if self.use_true:
                rules = question_dict['ground_paths']
            elif self.use_random:
                _, rules = get_random_paths(entities, merged_subgraph)

            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(merged_subgraph, rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if not lists_of_paths:
                # rels = []
                # for triple in question_dict['graph']:
                #     rel = triple[1]  # 获取中间的关系
                #     rels.append(rel)
                # rels = list(set(rels))
                changed_rules = []
                for rule in rules:
                    changed_rule = generate_path_rules_all(self.embedding_model, rule, self.rels)
                    changed_rules.extend(changed_rule)
                reasoning_paths = apply_rules(merged_subgraph, changed_rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if lists_of_paths:
                flag_lists_of_paths_empty = False

        if not flag_has_answer or not flag_has_ground_paths:
            lists_of_paths = []

        ##  构造基础问题输入
        input = self.QUESTION.format(question=question_dict['question'])
        # MCQ 如果存在选项（多项选择题）
        if len(question_dict['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(question_dict['choices'])
            # 将选项添加到输入中
            input += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            instruction = self.MCQ_RULE_INSTRUCTION if self.add_rule else self.MCQ_INSTRUCTION
        # SAQ 如果没有选项（简答题）
        else:
            instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""

        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            # 检查提示长度，并根据最大令牌数调整上下文
            other_prompt = self.prompt_template.format(instruction=instruction,
                                                       input=self.GRAPH_CONTEXT.format(context="") + input)
            context = self.check_prompt_length(other_prompt,
                                               lists_of_paths,
                                               self.maximum_token,
                                               )
            # print("✨lists_of_paths⬇️")
            # print(lists_of_paths)
            # print("✨lists_of_paths⬆️")
            # context = "\n".join(lists_of_paths)
            # 将调整后的上下文添加到输入中
            input = self.GRAPH_CONTEXT.format(context=context) + input
        input_data = {
            "instruction": instruction + "\n\n",
            "input": input,
            "output": question_dict['answer'],
            "system": "",
            "history": [],
            "tokens_num": self.tokenize(instruction) + self.tokenize(input),
            "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
            "flag_has_answer": flag_has_answer,
            "flag_has_ground_paths": flag_has_ground_paths,
        }
        input_str = input_data["instruction"] + input_data["input"]

        return input_str, input_data

    def process_input_reason(self, question_dict):
        # 整理问题
        question_dict['question'] = util_format.ensure_question_format(question_dict['question'])

        # 整理正确答案
        # set1 = set(self.entities)
        # set2 = set(question_dict['answer'])
        # intersection = set1 & set2
        # unique_answer = list(intersection)

        # 初始化标志
        flag_has_answer = True
        flag_has_ground_paths = True
        flag_using_changed_rules = False
        # if not unique_answer:
        #     flag_has_answer = False
        if not question_dict['ground_paths'] or question_dict['ground_paths'] == [[]]:
            flag_has_ground_paths = False
        lists_of_paths = []
        flag_lists_of_paths_empty = True

        if self.add_rule:
            graph = build_graph(question_dict['graph'])

            entities = question_dict['q_entity']  # 获取问题相关的实体

            rules = question_dict['predicted_paths']  # 默认直接设置规则 获取问题的预测路径
            rules = [path[:2] for path in rules]  # 提取每个内部列表的前两个元素
            rules = sorted(rules, key=len)  # 根据内部列表的长度排序，从短到长

            # 根据不同的设置获取不同的规则
            if self.use_true:
                rules = question_dict['ground_paths']
            elif self.use_random:
                _, rules = get_random_paths(entities, graph)

            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(graph, rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if not lists_of_paths:
                flag_using_changed_rules = True
                # rels = []
                # for triple in question_dict['graph']:
                #     rel = triple[1]     # 获取中间的关系
                #     rels.append(rel)
                # rels = list(set(rels))
                changed_rules = []
                for rule in rules:
                    changed_rule = generate_path_rules_all(self.embedding_model, rule, self.rels)
                    changed_rules.extend(changed_rule)
                reasoning_paths = apply_rules(graph, changed_rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if lists_of_paths:
                flag_lists_of_paths_empty = False

        if not flag_has_answer or not flag_has_ground_paths:
            lists_of_paths = []

        # 构造基础问题输入
        input = self.QUESTION.format(question=question_dict['question'])

        # MCQ 如果存在选项（多项选择题）
        if len(question_dict['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(question_dict['choices'])
            # 将选项添加到输入中
            input += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            instruction = self.MCQ_RULE_INSTRUCTION if self.add_rule else self.MCQ_INSTRUCTION
        else:  # SAQ 如果没有选项（简答题）
            instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""

        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            other_prompt = self.prompt_template.format(instruction=instruction,
                                                       input=self.GRAPH_CONTEXT.format(context="") + input)
            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_length(other_prompt,
                                               lists_of_paths,
                                               self.maximum_token,
                                               )
            # context = self.check_prompt_length(other_prompt,
            #                                    lists_of_paths,
            #                                    self.maximum_token,
            #                                    question_dict['output'].strip())
            # 将调整后的上下文添加到输入中
            input = self.GRAPH_CONTEXT.format(context=context) + input
        input_data = {
            "instruction": instruction + "\n\n",
            "input": input,
            "output": question_dict['answer'],
            "system": "",
            "history": [],
            "tokens_num": self.tokenize(instruction + "\n\n") + self.tokenize(input),
            "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
            "flag_has_answer": flag_has_answer,
            "flag_has_ground_paths": flag_has_ground_paths,
            "flag_using_changed_rules": flag_using_changed_rules,
        }
        input_str = input_data["instruction"] + input_data["input"]

        return input_str, input_data

    def process_input_reason_big(self, question_dict):
        # 整理问题
        question_dict['question'] = util_format.ensure_question_format(question_dict['question'])
        # 整理正确答案
        # unique_graph = flatten_and_remove_duplicates(question_dict['graph'])
        # set1 = set(unique_graph)
        # set2 = set(question_dict['answer'])
        # intersection = self.entities & set(question_dict['answer'])
        question_dict['answer'] = list(self.entities & set(question_dict['answer']))
        lists_of_paths = []
        reasoning_paths = []
        flag_lists_of_paths_empty = True
        # 如果设置了添加规则
        if self.add_rule:
            # 构建图
            # graph = utils.build_graph(question_dict['graph'])
            # 获取问题相关的实体
            entities = question_dict['q_entity']
            # 根据不同的设置获取不同的规则
            if self.use_true:  # 如果使用真实规则
                rules = question_dict['ground_paths']
            elif self.use_random:  # 如果使用随机规则
                _, rules = get_random_paths(entities, self.all_graph)
            else:  # 否则使用预测的规则
                rules = question_dict['predicted_paths']
            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(self.all_graph, rules, entities)
                lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]

            if not lists_of_paths:
                # rels = []
                # for triple in question_dict['graph']:
                #     rel = triple[1]  # 获取中间的关系
                #     rels.append(rel)
                # rels = list(set(rels))
                changed_rules = []
                for rule in rules:
                    changed_rule = generate_path_rules_all(self.embedding_model, rule, self.rels)
                    changed_rules.extend(changed_rule)
                reasoning_paths = apply_rules(self.all_graph, changed_rules, entities)
                lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]

            if lists_of_paths:
                flag_lists_of_paths_empty = False

        # 构造基础问题输入
        input = self.QUESTION.format(question=question_dict['question'])
        # MCQ 如果存在选项（多项选择题）
        if len(question_dict['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(question_dict['choices'])
            # 将选项添加到输入中
            input += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            instruction = self.MCQ_RULE_INSTRUCTION if self.add_rule else self.MCQ_INSTRUCTION
        # SAQ 如果没有选项（简答题）
        else:
            instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""
        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            other_prompt = self.prompt_template.format(instruction=instruction,
                                                       input=self.GRAPH_CONTEXT.format(context="") + input)
            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_length(other_prompt,
                                               lists_of_paths,
                                               self.maximum_token,
                                               )
            # context = self.check_prompt_length(other_prompt,
            #                                    lists_of_paths,
            #                                    self.maximum_token,
            #                                    question_dict['output'].strip())
            # 将调整后的上下文添加到输入中
            input = self.GRAPH_CONTEXT.format(context=context) + input
        input_data = {
            "instruction": instruction + "\n\n",
            "input": input,
            "output": question_dict['answer'],
            "system": "",
            "history": [],
            "tokens_num": self.tokenize(instruction) + self.tokenize(input),
            "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
        }
        input_str = input_data["instruction"] + input_data["input"]
        # 将指令和输入整合到最终输入中
        input = self.prompt_template.format(instruction=instruction, input=input)

        return input_str, input_data

    def process_input_reason2(self, question_dict):
        # 整理问题
        question_dict['question'] = util_format.ensure_question_format(question_dict['question'])

        # 整理正确答案
        # set1 = set(self.entities)
        # set2 = set(question_dict['answer'])
        # intersection = set1 & set2
        # unique_answer = list(intersection)

        # 初始化标志
        flag_has_answer = True
        flag_has_ground_paths = True
        flag_using_changed_rules = False
        # if not unique_answer:
        #     flag_has_answer = False
        if not question_dict['ground_paths'] or question_dict['ground_paths'] == [[]]:
            flag_has_ground_paths = False
        lists_of_paths = []
        flag_lists_of_paths_empty = True

        rules = question_dict['predicted_paths']  # 默认直接设置规则 获取问题的预测路径
        rules = check_and_cut_rules(rules)

        entities = question_dict['q_entity']  # 获取问题相关的实体
        filtered_triples = read_and_filter_triples(self.graph_txt_path, rules, entities)

        if self.add_rule:
            graph = build_graph(filtered_triples)

            # 根据不同的设置获取不同的规则
            if self.use_true:
                rules = question_dict['ground_paths']
            elif self.use_random:
                _, rules = get_random_paths(entities, graph)

            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(graph, rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if not lists_of_paths:
                flag_using_changed_rules = True

                changed_rules = []
                for rule in rules:
                    changed_rule = generate_path_rules_all(self.embedding_model, rule, self.rels)
                    changed_rules.extend(changed_rule)
                reasoning_paths = apply_rules(self.all_graph, changed_rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                lists_of_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if lists_of_paths:
                flag_lists_of_paths_empty = False

        if not flag_has_answer or not flag_has_ground_paths:
            lists_of_paths = []

        # 构造基础问题输入
        input = self.QUESTION.format(question=question_dict['question'])

        # MCQ 如果存在选项（多项选择题）
        if len(question_dict['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(question_dict['choices'])
            # 将选项添加到输入中
            input += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            instruction = self.MCQ_RULE_INSTRUCTION if self.add_rule else self.MCQ_INSTRUCTION
        else:  # SAQ 如果没有选项（简答题）
            instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""

        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            other_prompt = self.prompt_template.format(instruction=instruction,
                                                       input=self.GRAPH_CONTEXT.format(context="") + input)
            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_length(other_prompt,
                                               lists_of_paths,
                                               self.maximum_token,
                                               )
            # context = self.check_prompt_length(other_prompt,
            #                                    lists_of_paths,
            #                                    self.maximum_token,
            #                                    question_dict['output'].strip())
            # 将调整后的上下文添加到输入中
            input = self.GRAPH_CONTEXT.format(context=context) + input
        input_data = {
            "instruction": instruction + "\n\n",
            "input": input,
            "output": question_dict['answer'],
            "system": "",
            "history": [],
            "tokens_num": self.tokenize(instruction + "\n\n") + self.tokenize(input),
            "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
            "flag_has_answer": flag_has_answer,
            "flag_has_ground_paths": flag_has_ground_paths,
            "flag_using_changed_rules": flag_using_changed_rules,
        }
        input_str = input_data["instruction"] + input_data["input"]

        return input_str, input_data

    def check_prompt_length(self, prompt, list_of_paths, maximum_token):
        """
        Check whether the input prompt is too long. If it is too long, remove the first path and check again.
        """
        all_paths = "\n".join(list_of_paths)
        all_tokens = prompt + all_paths
        if self.tokenize(all_tokens) < maximum_token:
            return all_paths
        else:
            # Shuffle the paths
            random.shuffle(list_of_paths)
            new_list_of_paths = []
            # check the length of the prompt
            for p in list_of_paths:
                tmp_all_paths = "\n".join(new_list_of_paths + [p])
                tmp_all_tokens = prompt + tmp_all_paths
                if self.tokenize(tmp_all_tokens) > maximum_token:
                    return "\n".join(new_list_of_paths)
                new_list_of_paths.append(p)

    def check_prompt_length_factory(self, instruction, list_of_paths, question, answers):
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
            if self.tokenize(repr(f'{input_data}')) < self.maximum_token:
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
            if self.tokenize(repr(f'{input_data}')) < self.maximum_token:
                new_list_of_paths.append(p)
            else:
                break
        # 打乱路径的顺序
        random.shuffle(new_list_of_paths)
        # 返回调整后的路径
        return "\n".join(new_list_of_paths)

    def process_input_new(self, sample):
        # 整理问题
        sample['question'] = util_format.ensure_question_format(sample['question'])

        # 初始化标志
        flag_has_answer = True
        flag_has_ground_paths = True
        flag_using_changed_rules = False
        if not sample['ground_paths'] or sample['ground_paths'] == [[]]:
            flag_has_ground_paths = False
        prediction_paths = []
        flag_lists_of_paths_empty = True

        rules = sample['predicted_paths']  # 默认直接设置规则 获取问题的预测路径
        rules = check_and_cut_rules(rules)

        entities = sample['q_entity']  # 获取问题相关的实体
        filtered_triples = read_and_filter_triples(self.graph_txt_path, rules, entities)

        if self.add_rule:
            graph = build_graph(filtered_triples)

            # 根据不同的设置获取不同的规则
            if self.use_true:
                rules = sample['ground_paths']
            elif self.use_random:
                _, rules = get_random_paths(entities, graph)

            # 如果存在规则，应用规则并转换路径为字符串列表
            if len(rules) > 0:
                reasoning_paths = apply_rules(graph, rules, entities)
                # lists_of_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                prediction_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if not prediction_paths:
                flag_using_changed_rules = True

                changed_rules = []
                for rule in rules:
                    changed_rule = generate_path_rules_all(self.embedding_model, rule, self.rels)
                    changed_rules.extend(changed_rule)
                reasoning_paths = apply_rules(self.all_graph, changed_rules, entities)
                # prediction_paths = [path_to_string_with_score(p, self.predictor) for p in reasoning_paths]
                prediction_paths = [path_to_string_with_score_from_dict(p, self.score_dict) for p in reasoning_paths]

            if prediction_paths:
                flag_lists_of_paths_empty = False

        if not flag_has_answer or not flag_has_ground_paths:
            prediction_paths = []

        # 构造基础问题输入
        input = self.QUESTION.format(question=sample['question'])

        # MCQ 如果存在选项（多项选择题）
        if len(sample['choices']) > 0:
            # 将选项连接成多行文本
            choices = '\n'.join(sample['choices'])
            # 将选项添加到输入中
            input += self.CHOICES.format(choices=choices)
            # 根据是否添加规则设置不同的指令
            instruction = self.MCQ_RULE_INSTRUCTION if self.add_rule else self.MCQ_INSTRUCTION
        else:  # SAQ 如果没有选项（简答题）
            instruction = self.SAQ_RULE_INSTRUCTION if self.add_rule else self.SAQ_INSTRUCTION
        instruction += self.COT if self.cot else ""
        instruction += self.EXPLAIN if self.explain else ""
        instruction += self.EACH_LINE if self.each_line else ""

        # 如果添加规则，构造包含指令和输入的提示
        if self.add_rule:
            other_prompt = self.prompt_template.format(instruction=instruction,
                                                       input=self.GRAPH_CONTEXT.format(context="") + input)
            # 检查提示长度，并根据最大令牌数调整上下文
            context = self.check_prompt_length(other_prompt,
                                               prediction_paths,
                                               self.maximum_token,
                                               )
            # context = self.check_prompt_length(other_prompt,
            #                                    lists_of_paths,
            #                                    self.maximum_token,
            #                                    question_dict['output'].strip())
            # 将调整后的上下文添加到输入中
            input = self.GRAPH_CONTEXT.format(context=context) + input
        input_data = {
            "instruction": instruction + "\n\n",
            "input": input,
            "output": sample['answer'],
            "system": "",
            "history": [],
            "tokens_num": self.tokenize(instruction + "\n\n") + self.tokenize(input),
            "flag_lists_of_paths_empty": flag_lists_of_paths_empty,
            "flag_has_answer": flag_has_answer,
            "flag_has_ground_paths": flag_has_ground_paths,
            "flag_using_changed_rules": flag_using_changed_rules,
        }
        input_str = input_data["instruction"] + input_data["input"]

        return input_str, input_data
