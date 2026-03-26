"""
评测大模型效果
@Author: Aqua Li(@ideallove)
"""
import argparse
import json
import os.path
import re
import string

from src.utils.format_helper import print_args


def parse_args(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', type=str, default='results/KGQA/csqa/alpaca_default/test')
    parser.add_argument('--cal_f1', action="store_true")
    parser.add_argument('--top_k', type=int, default=-1)
    parsed_args = parser.parse_args(arguments)

    print_args(parsed_args)

    return parsed_args


def normalize(s: str) -> str:
    """
    Lower text and remove punctuation, articles and extra whitespace.
    小写文本并删除标点符号、冠词和额外的空格。
    """
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove <pad> token:
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1


def eval_acc(prediction, answer):
    matched = 0.
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)


def eval_hit(prediction, answer):
    for a in answer:
        if match(prediction, a):
            return 1
    return 0


def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = ' '.join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    else:
        return 2 * precision * recall / (precision + recall), precision, recall


def extract_top_k_prediction(prediction, k=-1):
    results = {}
    for p in prediction:
        if p in results:
            results[p] += 1
        else:
            results[p] = 1
    if k > len(results) or k < 0:
        k = len(results)
    results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    return [r[0] for r in results[:k]]


def eval_result(predict_file, cal_f1=True, top_k=-1):
    # 生成详细评估结果的文件名
    eval_name = f"detailed_eval_result_top_{top_k}.jsonl" if top_k > 0 else 'detailed_eval_result.jsonl'
    detailed_eval_file = predict_file.replace('predictions.jsonl', eval_name)

    # 生成已删除行的文件名，用于存储未命中的问题
    removed_lines_file = "未命中的数据分析.jsonl"
    removed_lines_path = os.path.abspath(removed_lines_file)

    # Load results 加载预测结果
    acc_list = []  # Accuracy
    hit_list = []  # Hit
    f1_list = []  # F1
    precision_list = []  # Precision
    recall_list = []  # Recall
    count_line = 0  # 总行数
    count_removed_line_answer = 0  # 无答案的行数
    count_removed_line_a_entity = 0  # 无答案实体的行数
    count_removed_line_ground_paths = 0  # 无真实路径的行数
    count_line_empty_path = 0  # 空路径的行数(未检索到路径的行数)
    with (open(predict_file, 'r', encoding="utf-8") as f,
          open(detailed_eval_file, 'w', encoding="utf-8") as f2,
          open(removed_lines_path, 'w', encoding="utf-8") as f3):
        for line in f:
            try:
                data_obj = json.loads(line)
            except json.JSONDecodeError:
                print("⚠️ eval_result 中 Error decoding JSON line ⬇️")
                print(line)
                continue

            # 从预测结果中提取数据
            question_id = data_obj['id']
            prediction = data_obj['prediction']
            answer = data_obj['ground_truth']
            a_entity = data_obj['a_entity']
            count_removed_line_answer += 1 if len(answer) == 0 else 0
            count_removed_line_a_entity += 1 if len(a_entity) == 0 else 0
            count_removed_line_ground_paths += 1 if len(data_obj['ground_paths']) == 0 else 0
            count_line_empty_path += 1 if data_obj['flag_lists_of_paths_empty'] else 0

            # 分析1: path
            ground_paths = data_obj['ground_paths']
            predicted_paths = data_obj['predicted_paths']
            # 转换为集合（集合中的元素必须是不可变类型，因此需要转换为元组）
            ground_paths_set = set(tuple(path) for path in ground_paths)
            predicted_paths_set = set(tuple(path) for path in predicted_paths)
            # 找出交集
            unite_paths = ground_paths_set & predicted_paths_set
            # 写入data_obj
            data_obj['unite_paths'] = [list(path) for path in unite_paths]
            data_obj['unite_paths_count'] = len(unite_paths)

            # if not data_obj['flag_has_answer']:
            #     continue
            # if not data_obj['flag_has_ground_paths']:
            #     continue

            if cal_f1:
                count_line += 1
                if not isinstance(prediction, list):
                    # 情况1：prediction 是字符串（如 "[Writer, Philosopher]"）
                    if prediction.startswith("[") and prediction.endswith("]"):
                        prediction = prediction.strip("[]").split(",")  # 拆成 ["Writer", " Philosopher"]
                        prediction = [p.strip().strip('"').strip("'") for p in prediction if p.strip()]
                    # 情况2：prediction 是普通字符串（按原有逻辑处理）
                    else:
                        prediction = prediction.split("\n")
                        prediction = [line for line in prediction if line.strip()]  # 过滤空行
                    # 统一去重 + top_k 筛选
                    unique_prediction = list(set(prediction))
                    prediction = extract_top_k_prediction(unique_prediction, top_k)
                else:
                    # 情况3：prediction 已经是列表（如 ["Writer", "Philosopher"]）
                    unique_prediction = list(set(prediction))
                    prediction = extract_top_k_prediction(unique_prediction, top_k)
                # if len(a_entity) == 0:
                #     f1_score, precision_score, recall_score = eval_f1(prediction, answer)
                # elif len(answer) == 0:
                #     print(f"❗️{question_id} has no answer")
                # else:
                f1_score, precision_score, recall_score = eval_f1(prediction, answer)

                f1_list.append(f1_score)
                precision_list.append(precision_score)
                recall_list.append(recall_score)
                prediction_str = ' '.join(prediction)
                # if len(a_entity) == 0:
                #     acc = eval_acc(prediction_str, answer)
                #     hit = eval_hit(prediction_str, answer)
                # elif len(answer) == 0:
                #     print(f"❗️{question_id} has no answer 2")
                # else:
                #     acc = eval_acc(prediction_str, a_entity)
                #     hit = eval_hit(prediction_str, a_entity)
                acc = eval_acc(prediction_str, answer)
                hit = eval_hit(prediction_str, answer)

                if hit != 1:
                    f3.write(json.dumps(data_obj, indent=4) + '\n')

                acc_list.append(acc)
                hit_list.append(hit)

                f2.write(
                    json.dumps({
                        'id': question_id,
                        'prediction': prediction,
                        'a_entity': a_entity,
                        'ground_truth': answer,
                        'unite_paths': [list(path) for path in unite_paths],
                        'unite_paths_count': len(unite_paths),
                        'acc': acc,
                        'hit': hit,
                        'f1': f1_score,
                        'precision': precision_score,
                        'recall': recall_score
                    }, indent=4) + '\n'
                )
            else:
                acc = eval_acc(prediction, answer)
                hit = eval_hit(prediction, answer)
                acc_list.append(acc)
                hit_list.append(hit)
                f2.write(
                    json.dumps(
                        {
                            'id': question_id,
                            'prediction': prediction,
                            'ground_truth': answer,
                            'acc': acc,
                            'hit': hit
                        }
                    ) + '\n'
                )

    if len(f1_list) > 0:
        result_str = (
                "Accuracy:\t" + f"{sum(acc_list) * 100 / len(acc_list):.3f}" + '\n' +
                "Hit:\t\t" + f"{sum(hit_list) * 100 / len(hit_list):.3f}" + '\n' +
                "F1:\t\t" + f"{sum(f1_list) * 100 / len(f1_list):.3f}" + '\n' +
                "Precision:\t" + f"{sum(precision_list) * 100 / len(precision_list):.3f}" + '\n' +
                "Recall:\t\t" + f"{sum(recall_list) * 100 / len(recall_list):.3f}" + '\n' +
                "测试集:\t" + f"{count_line}" + " 个样本" + '\n' +
                "\t" + f"{count_removed_line_answer}" + " 个无正确答案(没有answer)" + '\n' +
                "\t" + f"{count_removed_line_a_entity}" + " 个无正确答案实体(没有a_entity)" + '\n' +
                "\t" + f"{count_removed_line_ground_paths}" + " 个无正确真实路径(即问题实体和答案实体之间无路径)" + '\n' +
                "\t" + f"{count_line_empty_path}" + " 个未检索到完整实体关系路径(即大模型预测的关系路径匹配图谱为空)"
        )


    else:
        result_str = ("Accuracy: " + str(sum(acc_list) * 100 / len(acc_list)) +
                      " Hit: " + str(sum(hit_list) * 100 / len(hit_list)))

    print(result_str)

    # 保存评估结果
    result_name = f"eval_result_top_{top_k}.txt" if top_k > 0 else 'eval_result.txt'
    eval_result_path = predict_file.replace('predictions.jsonl', result_name)
    with open(eval_result_path, 'w', encoding="utf-8") as f:
        f.write(result_str)

    print(f"🚀 评估结果指标 已保存在 ➡️ {os.path.abspath(eval_result_path)}")


def eval_result_by_entity(predict_file, cal_f1=True, top_k=-1):
    print(f"🚀 使用实体评估模式")
    # 生成详细评估结果的文件名
    eval_name = f"detailed_eval_result_top_{top_k}.jsonl" if top_k > 0 else 'detailed_eval_result.jsonl'
    detailed_eval_file = predict_file.replace('predictions.jsonl', eval_name)

    # 生成已删除行的文件名，用于存储未命中的问题
    removed_lines_file = "未命中的数据分析.jsonl"
    removed_lines_path = os.path.abspath(removed_lines_file)

    # Load results 加载预测结果
    acc_list = []  # Accuracy
    hit_list = []  # Hit
    f1_list = []  # F1
    precision_list = []  # Precision
    recall_list = []  # Recall
    count_line = 0  # 总行数
    count_removed_line_answer = 0  # 无答案的行数
    count_removed_line_a_entity = 0  # 无答案实体的行数
    count_removed_line_ground_paths = 0  # 无真实路径的行数
    count_line_empty_path = 0  # 空路径的行数(未检索到路径的行数)
    with (open(predict_file, 'r', encoding="utf-8") as f,
          open(detailed_eval_file, 'w', encoding="utf-8") as f2,
          open(removed_lines_path, 'w', encoding="utf-8") as f3):
        for line in f:
            count_line += 1
            try:
                data_obj = json.loads(line)
            except json.JSONDecodeError:
                print("⚠️ eval_result 中 Error decoding JSON line ⬇️")
                print(line)
                continue

            # 从预测结果中提取数据
            question_id = data_obj['id']
            prediction = data_obj['prediction']
            answer = data_obj['ground_truth']
            a_entity = data_obj['a_entity']
            count_removed_line_answer += 1 if len(answer) == 0 else 0
            count_removed_line_a_entity += 1 if len(a_entity) == 0 else 0
            count_removed_line_ground_paths += 1 if len(data_obj['ground_paths']) == 0 else 0
            count_line_empty_path += 1 if data_obj['flag_lists_of_paths_empty'] else 0

            # 分析1: path
            ground_paths = data_obj['ground_paths']
            predicted_paths = data_obj['predicted_paths']
            # 转换为集合（集合中的元素必须是不可变类型，因此需要转换为元组）
            ground_paths_set = set(tuple(path) for path in ground_paths)
            predicted_paths_set = set(tuple(path) for path in predicted_paths)
            # 找出交集
            # 找出交集
            unite_paths = ground_paths_set & predicted_paths_set
            # 写入data_obj
            data_obj['unite_paths'] = [list(path) for path in unite_paths]
            data_obj['unite_paths_count'] = len(unite_paths)

            if cal_f1:
                if not isinstance(prediction, list):
                    prediction = prediction.split("\n")
                    unique_prediction = list(set(prediction))
                    prediction = extract_top_k_prediction(unique_prediction, top_k)
                else:
                    unique_prediction = list(set(prediction))
                    prediction = extract_top_k_prediction(unique_prediction, top_k)

                f1_score, precision_score, recall_score = eval_f1(prediction, a_entity)

                f1_list.append(f1_score)
                precision_list.append(precision_score)
                recall_list.append(recall_score)
                prediction_str = ' '.join(prediction)

                acc = eval_acc(prediction_str, a_entity)
                hit = eval_hit(prediction_str, a_entity)

                if hit != 1:
                    f3.write(json.dumps(data_obj, indent=4) + '\n')

                acc_list.append(acc)
                hit_list.append(hit)

                f2.write(
                    json.dumps({
                        'id': question_id,
                        'prediction': prediction,
                        'a_entity': a_entity,
                        'ground_truth': answer,
                        'unite_paths': [list(path) for path in unite_paths],
                        'unite_paths_count': len(unite_paths),
                        'acc': acc,
                        'hit': hit,
                        'f1': f1_score,
                        'precision': precision_score,
                        'recall': recall_score
                    }, indent=4) + '\n'
                )
            else:
                acc = eval_acc(prediction, answer)
                hit = eval_hit(prediction, answer)
                acc_list.append(acc)
                hit_list.append(hit)
                f2.write(
                    json.dumps(
                        {
                            'id': question_id,
                            'prediction': prediction,
                            'ground_truth': answer,
                            'acc': acc,
                            'hit': hit
                        }
                    ) + '\n'
                )

    if len(f1_list) > 0:
        result_str = (
                "Accuracy:\t" + f"{sum(acc_list) * 100 / len(acc_list):.3f}" + '\n' +
                "Hit:\t\t" + f"{sum(hit_list) * 100 / len(hit_list):.3f}" + '\n' +
                "F1:\t\t" + f"{sum(f1_list) * 100 / len(f1_list):.3f}" + '\n' +
                "Precision:\t" + f"{sum(precision_list) * 100 / len(precision_list):.3f}" + '\n' +
                "Recall:\t\t" + f"{sum(recall_list) * 100 / len(recall_list):.3f}" + '\n' +
                "测试集:\t" + f"{count_line}" + " 个样本" + '\n' +
                "\t" + f"{count_removed_line_answer}" + " 个无正确答案(没有answer)" + '\n' +
                "\t" + f"{count_removed_line_a_entity}" + " 个无正确答案实体(没有a_entity)" + '\n' +
                "\t" + f"{count_removed_line_ground_paths}" + " 个无正确真实路径(即问题实体和答案实体之间无路径)" + '\n' +
                "\t" + f"{count_line_empty_path}" + " 个未检索到完整实体关系路径(即大模型预测的关系路径匹配图谱为空)"
        )


    else:
        result_str = ("Accuracy: " + str(sum(acc_list) * 100 / len(acc_list)) +
                      " Hit: " + str(sum(hit_list) * 100 / len(hit_list)))

    print(result_str)

    # 保存评估结果
    result_name = f"eval_result_top_{top_k}.txt" if top_k > 0 else 'eval_result.txt'
    eval_result_path = predict_file.replace('predictions.jsonl', result_name)
    with open(eval_result_path, 'w', encoding="utf-8") as f:
        f.write(result_str)

    print(f"🚀 评估结果指标 已保存在 ➡️ {os.path.abspath(eval_result_path)}")


if __name__ == "__main__":
    # args = parse_args()
    # eval_result(args.d, args.cal_f1, args.top_k)
    eval_result(
        "/home/lx/kgqa_results/QA/pql/250617deepseek+R-no_rule+M-Llama-2-7b-chat-hf+test/no_rule/predictions.jsonl"
    )
