import json
from datasets import load_dataset


def load_data(dataset_path):
    return load_dataset(dataset_path)


def get_num_rows(dataset):
    num_rows = len(dataset)
    print(f"✨ 数据集行数 ➡️ {num_rows}")
    return num_rows


def parse_data(data):
    return json.loads(json.dumps(data))


def extract_graph(parsed_data):
    return parsed_data.get("graph", None)


def create_mapping(graph):
    entity_to_id = {}
    relation_to_id = {}
    current_entity_id = 0
    current_relation_id = 0

    if graph:
        for sublist in graph:
            head_entity, relation, tail_entity = sublist

            if head_entity not in entity_to_id:
                entity_to_id[head_entity] = current_entity_id
                current_entity_id += 1

            if tail_entity not in entity_to_id:
                entity_to_id[tail_entity] = current_entity_id
                current_entity_id += 1

            if relation not in relation_to_id:
                relation_to_id[relation] = current_relation_id
                current_relation_id += 1

    return entity_to_id, relation_to_id


def write_mapping_to_file(mapping, file_name):
    with open(file_name, "w", encoding='utf-8') as file:
        for item, item_id in sorted(mapping.items(), key=lambda item: item[1]):
            file.write(f"{item}\t{item_id}\n")
    print(f"Mapping has been written to {file_name}")


def write_data_to_file(graph, file_name):
    with open(file_name, "w", encoding='utf-8') as file:
        if graph:
            for sublist in graph:
                head_entity, relation, tail_entity = sublist
                file.write(f"{head_entity}\t{relation}\t{tail_entity}\n")
        else:
            file.write("Graph not found\n")
    print(f"Data has been written to {file_name}")


def process_entire_test_data(dataset):
    all_graphs = []
    seen_triples = set()
    entity_to_id = {}
    relation_to_id = {}
    current_entity_id = 0
    current_relation_id = 0

    for data in dataset:
        parsed_data = parse_data(data)
        graph = extract_graph(parsed_data)
        if graph:
            for sublist in graph:
                head_entity, relation, tail_entity = sublist
                triple = (head_entity, relation, tail_entity)

                if triple not in seen_triples:
                    seen_triples.add(triple)
                    all_graphs.append(triple)

                    if head_entity not in entity_to_id:
                        entity_to_id[head_entity] = current_entity_id
                        current_entity_id += 1

                    if tail_entity not in entity_to_id:
                        entity_to_id[tail_entity] = current_entity_id
                        current_entity_id += 1

                    if relation not in relation_to_id:
                        relation_to_id[relation] = current_relation_id
                        current_relation_id += 1

    # Check for uniqueness
    if len(set(entity_to_id.values())) != len(entity_to_id):
        raise ValueError("Duplicate entity IDs found")
    if len(set(relation_to_id.values())) != len(relation_to_id):
        raise ValueError("Duplicate relation IDs found")

    return all_graphs, entity_to_id, relation_to_id


if __name__ == "__main__":
    dataset = load_data("/home/lx/datasets/RoG-webqsp")
    test_dataset = dataset["test"]
    num_rows = get_num_rows(test_dataset)

    all_graphs, entity_to_id, relation_to_id = process_entire_test_data(test_dataset)

    write_mapping_to_file(entity_to_id, "entity2id.txt")
    write_mapping_to_file(relation_to_id, "relation2id.txt")
    write_data_to_file(all_graphs, "train.txt")
