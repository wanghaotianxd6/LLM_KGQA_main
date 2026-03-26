"""
通过datasets库读parquet文件
"""
from datasets import load_dataset


def read_parquet_row(file_path, split, row_index):
    """
    读取特定 parquet 文件中的指定行数据
    """
    # 加载 parquet 文件
    dataset = load_dataset('parquet', data_files=file_path, split=split)
    # 检查指定的行是否在数据集范围内
    if row_index < 0 or row_index >= len(dataset):
        raise IndexError("行索引超出范围")
    # 返回指定行的数据
    return dataset[row_index]


def get_parquet_data_split(parquet_path, split):
    # 加载数据集
    dataset = load_dataset(parquet_path)
    # 获取指定数据集分割
    data = dataset[split]
    return data


def get_data_by_index(data, index):
    """
    通过索引获取数据集中的数据
    """
    # 获取指定索引的数据
    data_item = data[index]     # 获取数据为dict格式
    # 返回字典数据
    return data_item


def get_parquet_data_with_split_index(parquet_path, split, index):
    """
    获取指定 parquet 文件中的指定数据集分割和索引的数据
    """
    # 加载数据集
    dataset = get_parquet_data_split(parquet_path, split)
    # 获取指定索引的数据
    data_item = get_data_by_index(dataset, index)
    # 返回数据
    return data_item


def print_data(data):
    """
    打印数据集中的数据
    """
    for key, value in data.items():
        print(f"{key}: {value}")


def print_data_with_key(data, key):
    """
    打印数据集中指定键的数据
    """
    print(f"{key}: {data[key]}")


if __name__ == '__main__':
    # 加载数据集
    dataset_path = "/home/lx/data_kgqa/dataset/MetaQA"
    test_dataset = get_parquet_data_with_split_index(dataset_path, "test", 9948)
    # 打印数据
    print_data_with_key(test_dataset, "id")
    print_data_with_key(test_dataset, "question")
    print_data_with_key(test_dataset, "answer")
    print_data_with_key(test_dataset, "q_entity")
    print_data_with_key(test_dataset, "a_entity")
    # print_data_with_key(test_dataset, "graph")
    print_data_with_key(test_dataset, "choices")
