import json


def collect_entities_from_alias_jsonl(jsonl_file_path):
    entity_set = set()
    with open(jsonl_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                data = json.loads(line.strip())
                # secondary为列表，直接添加
                entity_set.update(data.get("secondary", []))
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
    # print(entity_set)
    print(f"Total: {len(entity_set)} entities in Alias JSONL file")
    return entity_set


if __name__ == '__main__':
    alias_jsonl_file_path = "/home/lx/datasets2025/medkgqa/graph_entity_alias/sorted_ddb_names_output.jsonl"
    entities_set = collect_entities_from_alias_jsonl(alias_jsonl_file_path)
    entity_from_prediction_file_path = "/home/lx/ideallove/LLM-KGQA/results/QA_241119_test/medkgqa+R-rog_med_llama3.1_241119_merged+M-rog_med_llama3.1_241119_merged/predictions_3_False.jsonl/predictions.jsonl"
    with open(entity_from_prediction_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line.strip())
            prediction_entity = data['prediction_entity']   # 从预测文件中获取实体list
            # 转为set
            prediction_entity = set(prediction_entity)
            if prediction_entity in entities_set:
                print(prediction_entity)
    print("Done")
