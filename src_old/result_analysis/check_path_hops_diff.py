import json


def determine_hops(paths: list) -> list:
    hops_count_list = [len(path) for path in paths]
    return hops_count_list


def has_different_hops(paths: list) -> bool:
    hops_count_list = determine_hops(paths)
    return len(set(hops_count_list)) > 1


def process_jsonl(file_path: str):
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line)
            line_id = data.get('id', 'Unknown ID')  # 获取行的ID
            ground_paths = data.get('ground_paths', [])
            predicted_paths = data.get('predicted_paths', [])

            if predicted_paths and has_different_hops(predicted_paths):
                ground_hops = determine_hops(ground_paths)
                predicted_hops = determine_hops(predicted_paths)

                print(f'ID: {line_id}, Predicted paths have different hops')
                print(f'Ground paths: {ground_paths}')
                print(f'Ground hops: {ground_hops}')
                print(f'Predicted paths: {predicted_paths}')
                print(f'Predicted hops: {predicted_hops}')


# 调用函数并传入jsonl文件路径
file_name = '/home/lx/ideallove/LLM-KGQA-dev-all/results/QA_240710/小图RoG-webqsp+R-rog_llama3_240701_merged+M-rog_llama3_240701_merged/results_gen_rule_path_RoG-webqsp_rog_llama3_240701_merged_test_predictions_3_False_jsonl/predictions.jsonl'
process_jsonl(file_name)
