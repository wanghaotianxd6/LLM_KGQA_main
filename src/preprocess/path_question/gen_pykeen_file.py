from src.utils.data_helper.kg_helper import gen_split, create_mapping, write_mapping_to_file_path, \
    convert_triples_to_list_and_save
from src.utils.file_helper import read_graph_file

if __name__ == "__main__":
    HOST_DIR = '/home/lx/data_kgqa/dataset'
    data_name = 'pql'
    graph_list_path = f"{HOST_DIR}/graphs_in_list/graphs_{data_name}_list.txt"

    # 1
    convert_triples_to_list_and_save(
        f"{HOST_DIR}/KGs/{data_name}/graph_train_set/train.txt",
        graph_list_path
    )

    # 2
    graph_data = read_graph_file(graph_list_path)

    entity_to_id, relation_to_id = create_mapping(graph_data)

    SAVE_PATH = f"{HOST_DIR}/KGs/{data_name}/graph_train_set"
    write_mapping_to_file_path(entity_to_id, SAVE_PATH, "entity2id.txt")
    write_mapping_to_file_path(relation_to_id, SAVE_PATH, "relation2id.txt")

    # 3
    gen_split(
        f"{HOST_DIR}/KGs/{data_name}/graph_train_set/train.txt",
        f"{HOST_DIR}/KGs/{data_name}/graph_train_set"
    )
