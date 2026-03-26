import json


def find_non_empty_ground_paths(file_path):
    non_empty_records = []

    with open(file_path, 'r') as file:
        for line in file:
            record = json.loads(line)
            ground_paths = record.get("ground_paths")
            if ground_paths and ground_paths != [[]]:
                non_empty_record = {
                    'id': record.get('id'),
                    'ground_paths': record.get('ground_paths'),
                    'predicted_paths': record.get('predicted_paths')
                }
                non_empty_records.append(non_empty_record)

    return non_empty_records


def find_empty_ground_paths(file_path):
    empty_records = []

    with open(file_path, 'r') as file:
        for line in file:
            record = json.loads(line)
            ground_paths = record.get("ground_paths")
            if not ground_paths or ground_paths == [[]]:
                empty_record = {
                    'id': record.get('id'),
                    'ground_paths': record.get('ground_paths'),
                    'predicted_paths': record.get('predicted_paths')
                }
                empty_records.append(empty_record)

    return empty_records

def find_partial_matches(records):
    matching_records = []

    for record in records:
        ground_paths = record.get("ground_paths")
        predicted_paths = record.get("predicted_paths")

        for predicted in predicted_paths:
            for ground in ground_paths:
                if any(p in ground for p in predicted):
                    matching_records.append(record)
                    break
            else:
                continue
            break

    return matching_records


file_path = '/home/lx/ideallove/LLM-KGQA-dev-all/results/QA_240710_test/RoG-webqsp+R-rog_llama3_240701_merged+M-rog_llama3_240701_merged/predictions_3_False.jsonl/predictions.jsonl'

# 查找 ground_paths 为空的记录
empty_ground_paths = find_empty_ground_paths(file_path)
print(f"Found {len(empty_ground_paths)} records with empty ground paths.")


# # 查找 ground_paths 不为空的记录
# non_empty_ground_paths = find_non_empty_ground_paths(file_path)
#
# # 查找部分匹配的记录
# matching_records = find_partial_matches(non_empty_ground_paths)
#
# # 打印找到的记录
# for record in matching_records:
#     print(json.dumps(record, ensure_ascii=False))
#
# # 输出到文件
# with open('/home/lx/ideallove/LLM-KGQA-dev-all/matching_records.jsonl', 'w') as file:
#     for record in matching_records:
#         file.write(json.dumps(record, ensure_ascii=False) + '\n')
