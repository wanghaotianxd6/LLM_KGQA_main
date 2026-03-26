import csv


# (h,r,t) -> h/tr/tt
def convert_hrt_csv_to_txt(input_csv_path, output_txt_path):
    """
    Convert a CSV file with 'Subject,Relation,Object' format into a tab-separated TXT file,
    starting from the second line.

    Parameters:
    input_csv_path (str): Path to the input CSV file.
    output_txt_path (str): Path to the output TXT file.
    """
    try:
        # Open the CSV file and read the rows
        with open(input_csv_path, 'r', encoding='utf-8') as csv_file:
            reader = csv.reader(csv_file)

            # Skip the header row
            next(reader)

            # Open the output text file for writing
            with open(output_txt_path, 'w', encoding='utf-8') as txt_file:
                # Write each row in the desired format
                for row in reader:
                    head, relation, tail = row
                    txt_file.write(f"{head}\t{relation}\t{tail}\n")

        print("Conversion completed successfully!")

    except Exception as e:
        print(f"An error occurred: {e}")

# convert_hrt_csv_to_txt(
#     '/home/lx/datasets/medqa2024/triplets_replaced.csv',
#     '/home/lx/datasets/medqa2024/triplets_replaced.txt'
# )


#
def convert_entities2id_csv_to_txt(input_csv_path, output_txt_path):
    try:
        # Open the CSV file and read the rows
        with open(input_csv_path, 'r', encoding='utf-8') as csv_file:
            reader = csv.reader(csv_file)

            # Skip the header row
            next(reader)

            # Open the output text file for writing
            with open(output_txt_path, 'w', encoding='utf-8') as txt_file:
                # Write each row in the desired format
                for row in reader:
                    entity, entity_id = row
                    txt_file.write(f"{entity}\t{entity_id}\n")

        print("Conversion completed successfully!")

    except Exception as e:
        print(f"An error occurred: {e}")


# convert_entities2id_csv_to_txt(
#     '/home/lx/datasets/medqa2024/origin/entity2id.csv',
#     '/home/lx/datasets/medqa2024/origin/entity2id.txt'
# )

def encode_relations(input_txt_path, output_relation2id_path):
    """
    Encode unique relations from the input text file to IDs and save to a new file.

    Parameters:
    input_txt_path (str): Path to the input TXT file (output.txt).
    output_relation2id_path (str): Path to the output relation2id.txt file.
    """
    try:
        # Set to collect unique relations
        relations = set()

        # Read the input file and extract relations
        with open(input_txt_path, 'r', encoding='utf-8') as file:
            for line in file:
                _, relation, _ = line.strip().split('\t')
                relations.add(relation)

        # Assign an ID to each unique relation
        relation_to_id = {relation: idx for idx, relation in enumerate(sorted(relations))}

        # Write the relations and their IDs to the output file
        with open(output_relation2id_path, 'w', encoding='utf-8') as file:
            for relation, id in relation_to_id.items():
                file.write(f"{relation}\t{id}\n")

        print("Relations encoding completed successfully!")

    except Exception as e:
        print(f"An error occurred: {e}")


# encode_relations(
#     '/home/lx/datasets/medqa2024/triplets_replaced.txt',
#     '/home/lx/datasets/medqa2024/origin/relation2id.txt'
# )

def assign_ids_to_vocab(input_vocab_path, output_vocab_with_ids_path):
    """
    Assign unique IDs to each line in the vocab file and save them in the format 'data\tid'.

    Parameters:
    input_vocab_path (str): Path to the input vocab.txt file.
    output_vocab_with_ids_path (str): Path to the output file with data and ids.
    """
    try:
        # Open the input vocab file and read all lines
        with open(input_vocab_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()

        # Open the output file and write each line with its assigned ID
        with open(output_vocab_with_ids_path, 'w', encoding='utf-8') as file:
            for idx, line in enumerate(lines):
                data = line.strip()  # Remove any leading/trailing whitespace
                file.write(f"{data}\t{idx}\n")

        print("ID assignment completed successfully!")

    except Exception as e:
        print(f"An error occurred: {e}")


# assign_ids_to_vocab(
#     '/home/lx/datasets/medqa2024/origin/vocab.txt',
#     '/home/lx/datasets/medqa2024/origin/entity2id.txt'
# )
