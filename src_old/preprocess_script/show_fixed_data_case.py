from datasets import load_dataset

from common import util_parquet


def find_data_by_index(use_dataset, split_name, index):
    print(use_dataset[split_name][index])


def find_data_by_id(use_dataset, split_name, target_id):
    sample_data = util_parquet.get_row_by_id(use_dataset, split_name, target_id)
    return sample_data


dataset_name_after = "webqsp"
dataset_path = f"/home/lx/datasets_new/{dataset_name_after}"
used_dataset = load_dataset(dataset_path)
split_name = "test"
# 选择一个目标 id
target_id = 'WebQTest-32'

data_row = find_data_by_id(used_dataset, split_name, target_id)

print(data_row)
