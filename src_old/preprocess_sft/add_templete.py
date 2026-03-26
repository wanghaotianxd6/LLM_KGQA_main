import json

def extract_paths_from_file(file_path, target_path):
    extracted_paths = []

    with open(file_path, 'r', encoding='utf-8') as file:
        json_data = json.load(file)

        for item in json_data:
            if 'output' in item and item['output'] == target_path:
                extracted_paths.append(item['output'])

    return extracted_paths

# 示例文件路径和目标路径
file_path = '/home/lx/datasets/rog_train_shuffled_new3.json'
target_path = "<PATH>base.aareas.schema.administrative_area.administrative_children</PATH>"

# 从文件中提取符合条件的输出路径
extracted_paths = extract_paths_from_file(file_path, target_path)

print("Extracted Paths:")
count = 0
for path in extracted_paths:
    count += 1
print(f"{count}")
