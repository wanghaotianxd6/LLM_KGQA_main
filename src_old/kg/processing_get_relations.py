import torch
from pykeen.constants import PYKEEN_CHECKPOINTS
from pykeen.models import RotatE
from pykeen.triples import TriplesFactory

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = '/home/lx/models/kg/rotatE_webqsp/ckpt240602/my_checkpoint.pt'
training_path = '/home/lx/datasets/graph_train_set/webqsp/train.txt'
checkpoint = torch.load(PYKEEN_CHECKPOINTS.joinpath(checkpoint_path))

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

# 获取 relation_to_id 字典
relation_label = "language.human_language.countries_spoken_in"
relation_id = train.relation_to_id[relation_label]
# 获取关系的嵌入
relation_representation_modules = my_model.relation_representations
relation_embeddings = relation_representation_modules[0]
relation_embedding_tensor = relation_embeddings(indices=None)
# 获取特定关系的嵌入
relation_embeddings = my_model.relation_representations[0]
specific_relation_embedding = relation_embedding_tensor[relation_id]
# 打印特定关系的嵌入
print(f"✨ Specific relation embedding ⬇️")
print(specific_relation_embedding)

# CUDA_VISIBLE_DEVICES=0 python ./src/kg/processing_get_relations.py
