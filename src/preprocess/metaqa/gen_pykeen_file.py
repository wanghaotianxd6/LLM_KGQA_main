from src.utils.data_helper.kg_helper import gen_split, create_mapping, write_mapping_to_file_path, \
    convert_triples_to_list_and_save
from src.utils.file_helper import read_graph_file

if __name__ == "__main__":
    # 1
    convert_triples_to_list_and_save(
        "/home/lx/data_kgqa/dataset/KGs/MetaQA/graph_train_set/train.txt",
        "/home/lx/data_kgqa/dataset/graphs_in_list/graphs_metaqa_list.txt"
    )

    # 2
    graph_data = read_graph_file("/home/lx/data_kgqa/dataset/graphs_in_list/graphs_metaqa_list.txt")

    entity_to_id, relation_to_id = create_mapping(graph_data)

    SAVE_PATH = "/home/lx/data_kgqa/dataset/KGs/MetaQA/graph_train_set"
    write_mapping_to_file_path(entity_to_id, SAVE_PATH, "entity2id.txt")
    write_mapping_to_file_path(relation_to_id, SAVE_PATH, "relation2id.txt")

    # 3
    gen_split(
        "/home/lx/data_kgqa/dataset/KGs/MetaQA/graph_train_set/train.txt",
        "/home/lx/data_kgqa/dataset/KGs/MetaQA/graph_train_set"
    )
