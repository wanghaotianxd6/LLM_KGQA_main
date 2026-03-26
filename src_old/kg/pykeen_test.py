import pykeen.nn
from pykeen.datasets import Nations
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

import torch

result = pipeline(model='RotatE', dataset='Nations')
model = result.model

entity_representation_modules = model.entity_representations
relation_representation_modules = model.relation_representations

entity_embeddings: pykeen.nn.Embedding = entity_representation_modules[0]
relation_embeddings: pykeen.nn.Embedding = relation_representation_modules[0]

entity_embedding_tensor: torch.FloatTensor = entity_embeddings(indices=None)
relation_embedding_tensor: torch.FloatTensor = relation_embeddings(indices=None)

# 获取实体和关系的索引列表
entity_ids = torch.arange(entity_embedding_tensor.shape[0])
relation_ids = torch.arange(relation_embedding_tensor.shape[0])


# 假设您知道您想要查找的实体名称
entity_label = "china"
# 使用entities_to_ids方法将实体标签转换为实体ID
try:
    entity_id = result.training.entities_to_ids([entity_label])[0]
except ValueError as e:
    print(f"Error: {e}")
    entity_id = None

if entity_id is not None:
    # 如果成功获取了实体ID，您可以进行下一步操作，例如获取实体的嵌入
    print(f"Entity ID for '{entity_label}': {entity_id}")
else:
    print(f"Could not find an ID for entity '{entity_label}'")

entity_embedding = entity_embedding_tensor[entity_id]
print("✨ Log - entity_embedding for entity_id ⬇️")
print(entity_embedding)


# print("✨ Log - entity_embedding_tensor ⬇️")
# print(entity_embedding_tensor)
# print("✨ Log - relation_embedding_tensor ⬇️")
# print(relation_embedding_tensor)

# 获取特定关系的嵌入
relation_embeddings = model.relation_representations[0]
specific_relation_embedding = relation_embedding_tensor[2]

# 打印特定关系的嵌入
print(f"Specific relation embedding: {specific_relation_embedding}")
