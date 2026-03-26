import os

from datasets import load_dataset, load_from_disk

from common import util_parquet


# 定义一个修改函数，用于 map 操作
def modify_answer(example, idx):
    if example.get("id") == target_id:
        example["answer"] = new_answer
    return example


if __name__ == '__main__':
    split = "test"
    dataset_name_origin = "RoG-webqsp"
    dataset_name_after = "webqsp"
    dataset_path = f"/home/lx/datasets/{dataset_name_origin}"
    dataset = load_dataset(dataset_path)

    target_id = 'WebQTest-32'  # 获取目标行数据
    new_answer = ["Australian dollar"]  # 将答案改为列表类型以保持一致性

    data_row = util_parquet.get_row_by_id(dataset, split, target_id)

    # 修改 answer 列的内容
    if data_row:
        data_row["answer"] = new_answer

        # 修改数据集
        dataset[split] = dataset[split].map(modify_answer, with_indices=True)

        # 保存修改后的数据集
        modified_dataset_path = f"/home/lx/datasets_new/modified_{dataset_name_origin}"
        os.makedirs(modified_dataset_path, exist_ok=True)
        dataset.save_to_disk(modified_dataset_path)

        # 读取修改后的数据集
        modified_dataset = load_from_disk(modified_dataset_path)

        # 将每个 split 保存为单独的 parquet 文件
        parquet_dataset_path = f"/home/lx/datasets_new/{dataset_name_after}"
        os.makedirs(parquet_dataset_path, exist_ok=True)

        for split_name, split_data in modified_dataset.items():
            split_data.to_parquet(os.path.join(parquet_dataset_path, f"{split_name}.parquet"))

        print(f"ID 为 {target_id} 的answer数据已修改为 {new_answer}")
    else:
        print(f"ID 为 {target_id} 的数据未找到")
