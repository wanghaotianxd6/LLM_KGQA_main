import json
import os
from datasets import load_dataset
from tqdm import tqdm


def ensure_dir_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)


def load_data(dataset_path):
    return load_dataset(dataset_path)


def get_num_rows(dataset):
    num_rows = len(dataset)
    print(f"✨ 数据集行数 ➡️ {num_rows}")
    return num_rows


def parse_data(data):
    return json.loads(json.dumps(data))


def extract_graph(parsed_data):
    return parsed_data.get("graph")


def write_mapping_to_file(mapping, file_name):
    ensure_dir_exists(SAVE_PATH)
    with open(f"{SAVE_PATH}/{file_name}", "w", encoding='utf-8') as file:
        for item, item_id in sorted(mapping.items(), key=lambda item: item[1]):
            file.write(f"{item}\t{item_id}\n")
    print(f"Mapping has been written to {file_name} at {SAVE_PATH}")


def write_data_to_file(graph, file_name):
    ensure_dir_exists(SAVE_PATH)
    with open(f"{SAVE_PATH}/{file_name}", "w", encoding='utf-8') as file:
        if graph:
            for sublist in graph:
                head_entity, relation, tail_entity = sublist
                file.write(f"{head_entity}\t{relation}\t{tail_entity}\n")
        else:
            file.write("Graph not found\n")
    print(f"Data has been written to {file_name} at {SAVE_PATH}")


def process_entire_test_data(datasets):
    all_graphs = []
    seen_triples = set()
    entity_to_id = {}
    relation_to_id = {}
    current_entity_id = 0
    current_relation_id = 0

    for dataset in datasets:
        for data in tqdm(dataset, desc="Processing data", unit="record"):
            parsed_data = parse_data(data)
            graph = extract_graph(parsed_data)

            for sublist in graph:
                head_entity, relation, tail_entity = sublist
                h = head_entity.strip()
                r = relation.strip()
                t = tail_entity.strip()
                triple = (h, r, t)
                if triple not in seen_triples:
                    seen_triples.add(triple)
                    all_graphs.append(triple)
                    if h not in entity_to_id:
                        entity_to_id[h] = current_entity_id
                        current_entity_id += 1
                    if t not in entity_to_id:
                        entity_to_id[t] = current_entity_id
                        current_entity_id += 1
                    if r not in relation_to_id:
                        relation_to_id[r] = current_relation_id
                        current_relation_id += 1

    # Check for uniqueness
    if len(set(entity_to_id.values())) != len(entity_to_id):
        raise ValueError("Duplicate entity IDs found")
    if len(set(relation_to_id.values())) != len(relation_to_id):
        raise ValueError("Duplicate relation IDs found")

    return all_graphs, entity_to_id, relation_to_id


if __name__ == "__main__":
    # python ./src/kg/preprocess_hrt2id.py
    DATASETS = ['webqsp', 'cwq']
    for DATASET in DATASETS:
        DATASET_PATH = f"/home/lx/datasets/RoG-{DATASET}"
        SAVE_PATH = f"/home/lx/datasets/graph_set/{DATASET}"
        # 加载数据集
        dataset = load_data(DATASET_PATH)
        datasets = [dataset["train"], dataset["validation"]]
        total_num_rows = sum(get_num_rows(d) for d in datasets)

        all_graphs, entity_to_id, relation_to_id = process_entire_test_data(datasets)

        write_mapping_to_file(entity_to_id, "entity2id.txt")
        write_mapping_to_file(relation_to_id, "relation2id.txt")
        write_data_to_file(all_graphs, "train.txt")
        print(f"✨ {DATASET} dataset processed successfully")
