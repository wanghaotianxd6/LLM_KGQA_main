"""
parquet文件的帮助类
@Author: Aqua Li(@ideallove)
"""
from datasets import load_dataset

def get_row_by_id(dataset, split, target_id):
    """
    定义一个函数根据 id 获取行数据
    """
    data_split = dataset[split]
    for data in data_split:
        if data.get("id") == target_id:
            return data
    return None


def get_split_row_count(dataset, split_name):
    """
    获取数据集中指定分片的行数

    Args:
        dataset: 已加载的数据集对象
        split_name: 分片名称(如"train", "validation", "test")

    Returns:
        int: 指定分片中的行数
    """
    return len(dataset[split_name])


if __name__ == '__main__':
    print(get_split_row_count(load_dataset("/home/lx/data_kgqa/dataset/medkgqa"), "validation"))
