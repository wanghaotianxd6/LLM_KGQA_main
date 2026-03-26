import json
import os

from datasets import load_dataset
from tqdm import tqdm


def merge_graphs_from_datasets(dataset_list):
    """
    Merges and deduplicates graphs from multiple datasets and saves them to files.

    Args:
        dataset_list (list of str): A list of dataset names to be processed.

    """
    for dataset_name in dataset_list:
        dataset_path = f"/home/lx/datasets/{dataset_name}"
        loaded_dataset = load_dataset(dataset_path)

        split_list = loaded_dataset.keys()  # Get the list of splits in the dataset
        merged_graphs_set = set()  # Use a set to merge and deduplicate all graphs from the splits

        for split in split_list:
            split_dataset = loaded_dataset[split]
            # Use tqdm to display progress
            for record in tqdm(split_dataset, desc=f"Processing {split} of {dataset_name}"):
                # Add each graph element from the list to the set
                for graph in record['graph']:
                    merged_graphs_set.add(tuple(graph))  # Convert list to tuple before adding to the set

        # Convert the set back to a list
        merged_graphs = [list(graph) for graph in merged_graphs_set]

        # Output the merged and deduplicated graph list to a file
        output_dir = '/home/lx/datasets_new/graph_large'
        os.makedirs(output_dir, exist_ok=True)  # 如果不存在，则创建目录
        output_file = os.path.join(output_dir, f'graphs_{dataset_name}_list.txt')
        with open(output_file, 'w') as f:
            json.dump(merged_graphs, f)

        print(f"Merged graphs have been saved to {output_file}")


if __name__ == '__main__':
    dataset_list = ["RoG-webqsp", "RoG-cwq"]
    merge_graphs_from_datasets(dataset_list)
