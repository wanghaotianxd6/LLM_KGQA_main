import argparse

from src.utils.util_graph import build_graph
from src.common.util_format import print_args
from src.common.util_llm_predict import LLMChat
from src.process_dataset.qa_builder import QABuilder, read_and_filter_triples_csv, apply_rules
from src.process_kg.util_predictor import path_to_string_with_score_from_dict, load_scores_from_csv, \
    path_rank_with_score_by_dict


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="/home/lx/datasets")
    parser.add_argument("--dataset_name", type=str, default="RoG-webqsp")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--predict_dir", type=str, default="results-KGQA")
    parser.add_argument("--model_name_or_path", type=str, default="glm-4-flash")
    parser.add_argument("--prompt_path", type=str, default="prompts/llama2_predict.txt")
    parser.add_argument("--rule_path", type=str,
                        default="results/gen_rule_path/webqsp/RoG/test/predictions_3_False.jsonl",
                        )
    parser.add_argument("--cpu_thread", default=1, type=int, help="number of processes")
    # store_true表示如果有这个参数，则为True，否则为False
    parser.add_argument("--add_rule", action="store_true")
    parser.add_argument("--use_true", action="store_true")
    parser.add_argument("--cot", action="store_true")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--use_random", action="store_true")
    parser.add_argument("--each_line", action="store_true")
    parser.add_argument("--force", action="store_true", help="force to overwrite the results")
    parser.add_argument("--filter_empty", action="store_true")
    parser.add_argument("--debug", action="store_true")
    # 新增参数
    parser.add_argument("--use_choices", action="store_true")
    parser.add_argument("--use_choices_entity", action="store_true")
    parser.add_argument("--use_answer_entity", action="store_true")

    parsed_args = parser.parse_args(arguments)

    print_args(parsed_args)

    return parsed_args


if __name__ == '__main__':
    q_entities = ["Diabetes mellitus type 1","Osteoarthritis","Aspirin","Diabetes mellitus type 2","Clopidogrel","Naproxen","Metoprolol","Insulin","Unstable angina","Male sex"]
    a_entities = ["Cholesterol embolism"]
    rules = [
        [
            "may_cause",
            "may_cause",
            "may_cause"
        ],
    ]
    graph_csv_path = "/home/lx/datasets2025/medkgqa/kge_result_csv/241114_3/train.csv"
    question_entities = q_entities

    filtered_triples = read_and_filter_triples_csv(graph_csv_path, rules, question_entities)
    graph = build_graph(filtered_triples)

    graph_csv_score_path = "/home/lx/datasets2025/medkgqa/kge_result_csv/241114_3/train_with_scores.csv"
    score_dict = load_scores_from_csv(graph_csv_score_path)
    reasoning_paths = apply_rules(graph, rules, question_entities)

    path_results = []

    for p in reasoning_paths:
        # 对每条路径计算分数并获取字典结果
        path_dict_with_score = path_rank_with_score_by_dict(p, score_dict)
        # 将结果字典添加到path_results列表中
        path_results.append(path_dict_with_score)

    # 对path_results根据分数进行降序排序
    path_results.sort(key=lambda x: x['score'], reverse=False)

    # 此时path_results即为按score降序排列的列表
    for result in path_results:
        print(result['path'], result['score'])



    # user_args = parse_args()
    # llm_generator = LLMChat(user_args.model_name_or_path)    # 加载语言模型生成器
    # print(f"✨ Finished load model ➡️  {user_args.model_name_or_path}")
    #
    # input_builder = QABuilder(
    #     prompt_path=user_args.prompt_path,
    #     tokenizer=llm_generator.tokenizer,
    #     add_rule=True,
    #     use_true=False,
    #     cot=False,
    #     explain=False,
    #     use_random=False,
    #     each_line=False,
    #     maximum_token=llm_generator.maximum_token,
    #     dataset_name="medkgqa",
    #     embedding_model_path="/home/lx/models/LaBSE",
    #     use_external_prompt=True,
    #     eval_mode=True,
    #     use_choices=True,
    #     use_choices_entity=False,
    # )
    # print(f"✨ Finished load prompt_builder ➡️ {os.path.abspath(user_args.prompt_path)}")


