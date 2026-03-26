import json

def read_and_collect_predicted_paths_with_ids(file_path):
    collected_predicted_paths = []
    with open(file_path, 'r') as file:
        for line in file:
            record = json.loads(line)
            ground_paths = record.get("ground_paths")
            if ground_paths and ground_paths != [[]]:
                predicted_paths = record.get("predicted_paths", [])
                record_id = record.get("id")
                for path in predicted_paths:
                    collected_predicted_paths.append({"id": record_id, "predicted_path": path})
    return collected_predicted_paths

file_path = '/home/lx/ideallove/LLM-KGQA-dev-all/dev_removed_lines_webqsp.jsonl'

# 读取文件并返回所有符合条件的 predicted_paths 及其对应的id
predicted_paths_with_ids = read_and_collect_predicted_paths_with_ids(file_path)

# 打印返回的所有 predicted_paths 及其对应的id
for item in predicted_paths_with_ids:
    print(f"ID: {item['id']}, Predicted Path: {item['predicted_path']}")
