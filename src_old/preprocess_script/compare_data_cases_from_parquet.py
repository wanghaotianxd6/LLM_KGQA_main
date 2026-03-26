from datasets import load_dataset


def compare_answer_equal_entity_data_cases(used_dataset, split_name):
    print(f"compare_answer_equal_entity_data_cases {split_name}...")
    count_all = len(used_dataset[split_name])
    count_diff = 0
    for entry in used_dataset[split_name]:
        # 获取条目的 id、a_entity 和 answer
        entry_id = entry.get("id")
        a_entity = entry.get("a_entity")
        answer = entry.get("answer")

        # 比较 a_entity 和 answer 是否相同
        if a_entity != answer:
            count_diff += 1
            # print(f"ID: {entry_id}")
            # print(f"a_entity: {a_entity}")
            # print(f"answer: {answer}")
            # print("-" * 50)
    print(f"Total different cases: {count_diff} / {count_all}")
    print(f"Done comparing {split_name}.")


def compare_answer_in_entities_data_cases(used_dataset, split_name):
    print(f"compare_answer_in_entities_data_cases {split_name}...")
    count_all = len(used_dataset[split_name])
    count_diff = 0
    for entry in used_dataset[split_name]:
        # 获取条目的 id、answer 和 graph
        entry_id = entry.get("id")
        answer = entry.get("answer")
        graph = entry.get("graph")

        # 将 graph 中所有三元组的实体收集到一个集合中
        graph_entities = set()
        for triple in graph:
            graph_entities.update(triple)

        # 检查 answer 中的每个元素是否都在 graph_entities 中
        if not set(answer).issubset(graph_entities):
            count_diff += 1
            # print(f"ID: {entry_id}")
            # print(f"answer: {answer}")
            # print(f"graph_entities: {graph_entities}")
            # print("-" * 50)
    print(f"Total different cases: {count_diff} / {count_all}")
    print(f"Done comparing {split_name}.")


if __name__ == '__main__':
    # 设置查询参数
    dataset_path = "/home/lx/datasets/RoG-webqsp"
    used_dataset = load_dataset(dataset_path)
    split_list = used_dataset.keys()
    for split_name in split_list:
        # compare_answer_equal_entity_data_cases(used_dataset, split_name)
        compare_answer_in_entities_data_cases(used_dataset, split_name)
    print("Done.")
