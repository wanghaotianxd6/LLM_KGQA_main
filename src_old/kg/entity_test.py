from pykeen.triples import TriplesFactory

def load_mapping(file_path):
    mapping = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            key, value = line.strip().split('\t')
            mapping[key] = int(value)
    return mapping

def get_entity_id(entity_name, triples_factory):
    if entity_name in triples_factory.entity_to_id:
        return triples_factory.entity_to_id[entity_name]
    else:
        return None

def get_relation_id(relation_name, triples_factory):
    if relation_name in triples_factory.relation_to_id:
        return triples_factory.relation_to_id[relation_name]
    else:
        return None

# 加载实体和关系的ID映射
entity_to_id_path = '/home/lx/datasets/kg/graph/entity2id.txt'
relation_to_id_path = '/home/lx/datasets/kg/graph/relation2id.txt'

entity_to_id = load_mapping(entity_to_id_path)
relation_to_id = load_mapping(relation_to_id_path)

# 加载训练数据
training_path = '/home/lx/datasets/kg/graph/train.txt'
testing_path = '/home/lx/datasets/kg/graph/test.txt'
validation_path = '/home/lx/datasets/kg/graph/valid.txt'

print("training_triples_factory⬇️")
training_triples_factory = TriplesFactory.from_path(
    training_path,
    entity_to_id=entity_to_id,
    relation_to_id=relation_to_id,
)
print("training_triples_factory⬆️")
print("testing_triples_factory⬇️")
testing_triples_factory = TriplesFactory.from_path(
    testing_path,
    entity_to_id=training_triples_factory.entity_to_id,
    relation_to_id=training_triples_factory.relation_to_id
)
print("testing_triples_factory⬆️")
print("validation_triples_factory⬇️")
validation_triples_factory = TriplesFactory.from_path(
    validation_path,
    entity_to_id=training_triples_factory.entity_to_id,
    relation_to_id=training_triples_factory.relation_to_id,
)
print("validation_triples_factory⬆️")

# 示例调用
entity_name = 'Jamaica'
entity_id = get_entity_id(entity_name, training_triples_factory)
if entity_id is not None:
    print(f"实体 '{entity_name}' 的ID是: {entity_id}")
else:
    print(f"实体 '{entity_name}' 不存在于训练数据中")

relation_name = 'language.human_language.countries_spoken_in'
relation_id = get_relation_id(relation_name, training_triples_factory)
if relation_id is not None:
    print(f"关系 '{relation_name}' 的ID是: {relation_id}")
else:
    print(f"关系 '{relation_name}' 不存在于训练数据中")
