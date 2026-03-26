import json

def determine_hops(paths: list) -> list:
    hops_count_list = [len(path) for path in paths]
    return hops_count_list

def get_max_hops(paths: list) -> int:
    hops_count_list = determine_hops(paths)
    max_hop_count = max(hops_count_list)
    return max_hop_count

def process_jsonl(file_path: str):
    count = 0
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line)
            line_id = data.get('id', 'Unknown ID')  # 获取行的ID
            ground_paths = data.get('ground_paths', [])
            if ground_paths:
                max_hops = get_max_hops(ground_paths)
                if max_hops >= 3:
                    count += 1
                    print(f'ID: {line_id}, Max hops: {max_hops}')
            # else:
            #     print(f'ID: {line_id}, No ground_paths found.')
    print(f'Total number of paths with hops >= 3: {count}')

# 调用函数并传入jsonl文件路径
file_name = '/home/lx/ideallove/LLM-KGQA-dev-all/results/QA_240710/RoG-webqsp+R-rog_llama3_240701_merged+M-rog_llama3_240701_merged/results_gen_rule_path_RoG-webqsp_rog_llama3_240701_merged_test_predictions_3_False_jsonl/predictions.jsonl'
process_jsonl(file_name)
