import torch
from pykeen.constants import PYKEEN_CHECKPOINTS
from pykeen.models import RotatE
from pykeen.triples import TriplesFactory
from datasets import load_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = '/home/lx/models/kg/rotatE_webqsp/ckpt240602/my_checkpoint.pt'
checkpoint = torch.load(PYKEEN_CHECKPOINTS.joinpath(checkpoint_path), map_location=device)
training_path = '/home/lx/datasets/graph_train_set/webqsp/train.txt'

train = TriplesFactory.from_path(
    path=training_path,
    entity_to_id=checkpoint['entity_to_id_dict'],
    relation_to_id=checkpoint['relation_to_id_dict'],
    create_inverse_triples=True,
)

my_model = RotatE(
    triples_factory=train,
    predict_with_sigmoid=True,
    random_seed=42,
)
my_model.load_state_dict(checkpoint['model_state_dict'])

# 加载数据集
dataset_path = "/home/lx/datasets/RoG-webqsp"
test_dataset = load_dataset(dataset_path)
first_test_data = test_dataset["test"][7]
entry_id = first_test_data.get("id")
graph = first_test_data.get("graph")
print(f"ID: {entry_id}")
# print(f"graph: {graph}")

# 提取关系并添加到 relations 列表中
# relations = []
# for triple in graph:
#     relation = triple[1]
#     relations.append(relation)
# relations = list(set(relations))

# 获取 relation_to_id 字典
def find_similar_relations_with_kge(my_model, target_relation, train, similarity_threshold=0.6):
    # 获取关系ID
    relation_id = train.relation_to_id[target_relation]

    # 获取所有关系的嵌入
    relation_representation_modules = my_model.relation_representations
    relation_embeddings = relation_representation_modules[0]
    relation_embedding_tensor = relation_embeddings(indices=None)

    # 获取特定关系的嵌入
    specific_relation_embedding = relation_embedding_tensor[relation_id]

    # 将复数嵌入向量转换为实数向量
    relation_embedding_real = relation_embedding_tensor.real
    relation_embedding_imag = relation_embedding_tensor.imag
    specific_relation_embedding_real = specific_relation_embedding.real
    specific_relation_embedding_imag = specific_relation_embedding.imag
    # 计算实部和虚部的余弦相似度
    cosine_similarities_real = torch.nn.functional.cosine_similarity(
        relation_embedding_real,
        specific_relation_embedding_real.unsqueeze(0),
        dim=1
    )
    cosine_similarities_imag = torch.nn.functional.cosine_similarity(
        relation_embedding_imag,
        specific_relation_embedding_imag.unsqueeze(0),
        dim=1
    )
    # 综合实部和虚部的余弦相似度
    cosine_similarities = (cosine_similarities_real + cosine_similarities_imag) / 2
    # 使用sigmoid函数将余弦相似度归一化到0-1之间
    normalized_cosine_similarities = torch.sigmoid(cosine_similarities)
    # 获取所有关系的ID并排序
    sorted_indices = torch.argsort(normalized_cosine_similarities, descending=True)
    # 获取所有相似关系的标签和相似度
    all_closest_relations = []
    all_closest_relations_with_similarity = []
    id_to_relation = {v: k for k, v in train.relation_to_id.items()}
    for idx in sorted_indices:
        if idx.item() in id_to_relation:
            similarity = normalized_cosine_similarities[idx].item()
            if similarity > similarity_threshold:
                relation_label = id_to_relation[idx.item()]
                all_closest_relations.append(relation_label)
                all_closest_relations_with_similarity.append((relation_label, similarity))
    return all_closest_relations

# 示例调用
target_relation = "government.governmental_jurisdiction.governing_officials"
all_closest_relations = find_similar_relations_with_kge(my_model, target_relation, train, similarity_threshold=0.6)
print(all_closest_relations)


# # 计算所有关系与特定关系之间的欧氏距离
# distances = torch.norm(relation_embedding_tensor - specific_relation_embedding, dim=1)
# closest_relation_ids = torch.argsort(distances)  # 排序所有距离
#
# closest_relations = []
# id_to_relation = {v: k for k, v in train.relation_to_id.items()}
# for idx in closest_relation_ids:
#     if idx.item() in id_to_relation:
#         relation_label = id_to_relation[idx.item()]
#         distance = distances[idx].item()
#         closest_relations.append((relation_label, distance))
#
# # 输出所有关系及其距离
# count = 0
# for i, (label, distance) in enumerate(closest_relations):
#     if label in relations:
#         count += 1
#         print(f"✨ Closest relation {i+1}, {count}: '{label}' with distance {distance}")



# # 计算所有关系与特定关系之间的欧氏距离
# distances = torch.norm(relation_embedding_tensor - specific_relation_embedding, dim=1)
# # 获取前5个最相似关系的ID
# top_k = 10000
# closest_relation_ids = torch.topk(distances, top_k + 1, largest=False).indices  # top_k + 1 to skip the same relation itself
# # 获取最相似关系的标签和距离
# closest_relations = []
# id_to_relation = {v: k for k, v in train.relation_to_id.items()}
# for idx in closest_relation_ids:
#     if idx.item() in id_to_relation:
#         relation_label = id_to_relation[idx.item()]
#         distance = distances[idx].item()
#         closest_relations.append((relation_label, distance))
# # 打印最相似的5个关系及其距离
# for i, (label, distance) in enumerate(closest_relations[:top_k]):
#     if label in relations:
#         print(f"✨ Closest relation {i+1}: '{label}' with distance {distance}")

# # 余弦相似度
# # 将复数嵌入向量转换为实数向量
# relation_embedding_real = relation_embedding_tensor.real
# relation_embedding_imag = relation_embedding_tensor.imag
# specific_relation_embedding_real = specific_relation_embedding.real
# specific_relation_embedding_imag = specific_relation_embedding.imag
#
# # 计算实部和虚部的余弦相似度
# cosine_similarities_real = torch.nn.functional.cosine_similarity(
#     relation_embedding_real,
#     specific_relation_embedding_real.unsqueeze(0),
#     dim=1
# )
# cosine_similarities_imag = torch.nn.functional.cosine_similarity(
#     relation_embedding_imag,
#     specific_relation_embedding_imag.unsqueeze(0),
#     dim=1
# )
#
# # 综合实部和虚部的余弦相似度
# cosine_similarities = (cosine_similarities_real + cosine_similarities_imag) / 2
#
# # 获取前5个最相似关系的ID
# top_k = 10
# closest_relation_ids = torch.topk(cosine_similarities, top_k, largest=True).indices
#
# # 获取最相似关系的标签和相似度
# closest_relations = []
# id_to_relation = {v: k for k, v in train.relation_to_id.items()}
# for idx in closest_relation_ids:
#     if idx.item() in id_to_relation:
#         relation_label = id_to_relation[idx.item()]
#         similarity = cosine_similarities[idx].item()
#         closest_relations.append((relation_label, similarity))
#
# # 打印最相似的5个关系及其相似度
# for i, (label, similarity) in enumerate(closest_relations[:top_k]):
#     print(f"✨ Closest relation {i+1}: '{label}' with similarity {similarity}")
