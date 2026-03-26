def read_and_filter_triples(file_path, rules, q_entities):
    with open(file_path, 'r', encoding='utf-8') as f:
        triples = f.readlines()

    filtered_triples = []
    for triple in triples:
        head, relation, tail = triple.strip().split('\t')
        for rule in rules:
            # 处理规则列表中的第一个关系并检查 q_entities
            if relation == rule[0] and (head in q_entities or tail in q_entities):
                filtered_triples.append([head, relation, tail])
                break
            # 处理规则列表中的其他关系
            elif relation in rule[1:]:
                filtered_triples.append([head, relation, tail])
                break

    return filtered_triples


if __name__ == '__main__':
    dataset_name = "webqsp"
    file_path = f'/home/lx/datasets/graph_train_set/{dataset_name}/train.txt'
    rules = [
        ["government.government_position_held.office_holder", "government.government_position_held.office_position_or_title"],
        ["government.government_position_held.office_holder", "government.government_position_held.basic_title"],
        ["government.government_position_held.office_holder", "government.government_office_or_title.office_holders"]
    ]
    rules = sorted(rules, key=len)  # 根据内部列表的长度排序，从短到长

    q_entities = ['James K. Polk']

    filtered_triples = read_and_filter_triples(file_path, rules, q_entities)
    for triple in filtered_triples:
        print(triple)

    count = len(filtered_triples)
    print(f"Total triples after filtering: {count}")
