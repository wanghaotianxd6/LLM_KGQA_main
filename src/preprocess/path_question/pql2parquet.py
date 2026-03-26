import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.file_helper import read_graph_file


def convert_and_split_qa_to_parquet(input_file: str, output_prefix: str, graph_data: list, id_prefix: str, random_seed: int = 42) -> None:
    """
    Convert QA data from tab-separated text file to parquet format and split into train/val/test sets.

    Args:
        input_file: Path to input text file
        output_prefix: Prefix for output parquet files (will append _all.parquet, _train.parquet etc.)
        graph_data: Graph data to include in records
        random_seed: Random seed for reproducibility (default: 42)
    """
    os.makedirs(output_prefix, exist_ok=True)

    # Set random seed for reproducibility
    np.random.seed(random_seed)

    data = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) != 3:
                continue

            question, answer_part, graph_part = parts

            # Process answer
            answer_start = answer_part.find('(')
            answer_end = answer_part.find(')')
            if answer_start == -1 or answer_end == -1:
                continue

            # Split answers and filter out empty strings
            answers = [ans for ans in answer_part[answer_start + 1:answer_end].split('/') if ans]

            # Process entities and graph
            graph_parts = graph_part.split('#')
            q_entity = []
            a_entity = []

            # Extract question entity (first part)
            if len(graph_parts) > 0:
                q_entity = [graph_parts[0]]

            # Extract answer entities - take the last part from graph
            if len(graph_parts) > 0:
                a_entity = [graph_parts[-1]]

            # Combine a_entity and answers into final a_entity (union with duplicates removed)
            final_a_entity = list(set(a_entity + answers))

            # Create record
            record = {
                "id": f"{id_prefix}-all-{idx}",
                "question": question,
                "answer": answers,
                "q_entity": q_entity,
                "a_entity": final_a_entity,
                "graph": graph_data,
                "choices": []
            }

            data.append(record)

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Save complete dataset
    df.to_parquet(f"{output_prefix}/all.parquet", index=False)

    # Split into train (80%), val (10%), test (10%)
    # First split into train (80%) and temp (20%)
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=random_seed)

    # Then split temp into val (50%) and test (50%) of the temp (10% each of original)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=random_seed)

    # Save the splits
    train_df.to_parquet(f"{output_prefix}/train.parquet", index=False)
    val_df.to_parquet(f"{output_prefix}/validation.parquet", index=False)
    test_df.to_parquet(f"{output_prefix}/test.parquet", index=False)

    # Print statistics
    print(f"Total samples: {len(df)}")
    print(f"Train samples: {len(train_df)} ({len(train_df)/len(df):.1%})")
    print(f"Validation samples: {len(val_df)} ({len(val_df)/len(df):.1%})")
    print(f"Test samples: {len(test_df)} ({len(test_df)/len(df):.1%})")


def convert_qa_to_parquet(input_file, output_file, graph_data) -> None:
    """
    Convert QA data from tab-separated text file to parquet format.

    Args:
        input_file: Path to input text file
        output_file: Path to output parquet file
    """
    data = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) != 3:
                continue

            question, answer_part, graph_part = parts

            # Process answer
            answer_start = answer_part.find('(')
            answer_end = answer_part.find(')')
            if answer_start == -1 or answer_end == -1:
                continue

            # Split answers and filter out empty strings
            answers = [ans for ans in answer_part[answer_start + 1:answer_end].split('/') if ans]

            # Process entities and graph
            graph_parts = graph_part.split('#')
            q_entity = []
            a_entity = []

            # Extract question entity (first part)
            if len(graph_parts) > 0:
                q_entity = [graph_parts[0]]

            # Extract answer entities - take the last part from graph
            if len(graph_parts) > 0:
                a_entity = [graph_parts[-1]]

            # Combine a_entity and answers into final a_entity (union with duplicates removed)
            final_a_entity = list(set(a_entity + answers))

            # Create record
            record = {
                "id": f"PQL-2hop-all-{idx}",
                "question": question,
                "answer": answers,
                "q_entity": q_entity,
                "a_entity": final_a_entity,  # Use the combined version
                "graph": graph_data,
                "choices": []
            }

            data.append(record)

    # Convert to DataFrame and save as parquet
    df = pd.DataFrame(data)
    df.to_parquet(output_file, index=False)


def check_consistency(df: pd.DataFrame) -> dict:
    """
    Check if all a_entity values are present in corresponding answer lists,
    and count the matches.

    Args:
        df: Input DataFrame containing the QA data

    Returns:
        Dictionary with statistics:
        {
            "total_samples": int,
            "matched_samples": int,
            "mismatched_samples": int,
            "match_rate": float,
            "mismatched_examples": list  # optional, for debugging
        }
    """
    total = len(df)
    matched = 0
    mismatched = []

    for idx, row in df.iterrows():
        # Get the a_entity (it's a list, we take the first element)
        a_entity = row['a_entity'][0] if row['a_entity'] else None

        # Check if this entity exists in answer list
        if a_entity and a_entity in row['answer']:
            matched += 1
        else:
            mismatched.append({
                "id": row['id'],
                "question": row['question'],
                "answer": row['answer'],
                "a_entity": row['a_entity']
            })

    return {
        "total_samples": total,
        "matched_samples": matched,
        "mismatched_samples": total - matched,
        "match_rate": matched / total if total > 0 else 0.0,
        "mismatched_examples": mismatched[:10]  # return first 10 mismatches for inspection
    }


if __name__ == '__main__':
    # convert_and_split_qa_to_parquet(
    #     "/home/lx/data_kgqa/dataset/original/PathQuestion/PQL-2H.txt",
    #     "/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2_all.parquet",
    #     read_graph_file("/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2_kg_list.txt")
    # )
    # convert_and_split_qa_to_parquet(
    #     "/home/lx/data_kgqa/dataset/original/PathQuestion/PQL-2H.txt",
    #     "/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2h",
    #     read_graph_file("/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2_kg_list.txt")
    # )

    # df = pd.read_parquet("/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2_all.parquet")
    # stats = check_consistency(df)
    # print(stats)

    convert_and_split_qa_to_parquet(
        "/home/lx/data_kgqa/dataset/original/PathQuestion/PQL-2H.txt",
        "/home/lx/data_kgqa/dataset/pql2h",
        read_graph_file("/home/lx/data_kgqa/dataset/original/PathQuestion/course/pql2_kg_list.txt"),
        "PQL-2hop"
    )
