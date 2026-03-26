from multiprocessing import Pool
from tqdm import tqdm


def read_file_to_list(file_path):
    """
    读取文件，并将内容存储到列表中。
    """
    entity_list = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            entity = line.strip().split('\t')[0]
            entity_list.append(entity)
    return entity_list


def compare_entity(entity):
    if entity not in full_entities:
        return entity


def compare_files(subset_file, full_file):
    """
    比较两个文件中的实体，输出在subset_file中但不在full_file中的实体。
    """
    subset_entities = read_file_to_list(subset_file)
    global full_entities
    full_entities = read_file_to_list(full_file)

    # Debugging information
    print(f"Subset file contains {len(subset_entities)} entities.")
    print(f"Full file contains {len(full_entities)} entities.")

    # 使用多进程加速比较
    with Pool() as pool:
        missing_in_full_file = list(tqdm(pool.imap(compare_entity, subset_entities), total=len(subset_entities), desc="Comparing entities", unit="entity"))

    # 去除空值
    missing_in_full_file = [entity for entity in missing_in_full_file if entity]

    # 输出结果
    if not missing_in_full_file:
        print("所有实体都存在于完整文件中。")
    else:
        print("在子集文件中但不在完整文件中的实体:")
        for entity in missing_in_full_file:
            print(entity)


if __name__ == "__main__":
    subset_file_path = '/home/lx/datasets/kg240601/entity2id.txt'
    full_file_path = '/home/lx/datasets/kg240601/unique_entities.txt'
    compare_files(subset_file_path, full_file_path)
