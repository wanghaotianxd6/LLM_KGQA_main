from src.utils.data_helper.kg_helper import convert_triples_to_list_and_save

if __name__ == '__main__':
    convert_triples_to_list_and_save(
        "/home/lx/data_kgqa/dataset/original/PathQuestion/PQL2-KB.txt",
        "/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2_kg_list.txt"
    )

    convert_triples_to_list_and_save(
        "/home/lx/data_kgqa/dataset/original/PathQuestion/PQL3-KB.txt",
        "/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql3_kg_list.txt"
    )

    convert_triples_to_list_and_save(
        "/home/lx/data_kgqa/dataset/original/PathQuestion/2H-kb.txt",
        "/home/lx/data_kgqa/dataset/original/PathQuestion/course/pq2_kg_list.txt"
    )

    convert_triples_to_list_and_save(
        "/home/lx/data_kgqa/dataset/original/PathQuestion/3H-kb.txt",
        "/home/lx/data_kgqa/dataset/original/PathQuestion/course/pq3_kg_list.txt"
    )
