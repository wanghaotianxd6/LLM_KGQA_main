import json
import os

from tqdm import tqdm

from common_utils.llm.native_llm import parse_json_response, extract_unique_values
from src.utils.util_file import load_jsonl
from src.utils.util_model import load_embedding_model
from src.common.util_llm_predict import LLMChat
from common_utils.llm.prompt_loader import load_prompt


if __name__ == '__main__':
    # 加载模型
    local_llm = LLMChat("/home/lx/models/Meta-Llama-3.1-8B-Instruct")
    # 加载embedding模型
    emb_model = load_embedding_model("/home/lx/models/all-mpnet-base-v2")
    # 加载提示词
    prompt = load_prompt(os.path.join(os.path.dirname(__file__), 'txt2ner_en_zero_shot.txt'))
    # 加载数据集
    split_list = ['train', 'validation', 'test']
    for split in split_list:
        data_path = f"/home/lx/datasets2025/medkgqa/qa_data_clean/cleaned/{split}.jsonl"
        output_path_q = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_q1.jsonl"
        output_path_a = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_a1.jsonl"

        # 加载输入数据
        data = load_jsonl(data_path)

        # 读取目标文件已处理的数据
        processed_ids = set()
        if os.path.exists(output_path_q):
            with open(output_path_q, "r", encoding="utf-8") as existing_file:
                for line in existing_file:
                    item = json.loads(line)
                    processed_ids.add(item['id'])

        processed_ids_a = set()
        if os.path.exists(output_path_a):
            with open(output_path_a, "r", encoding="utf-8") as existing_file:
                for line in existing_file:
                    item = json.loads(line)
                    processed_ids_a.add(item['id'])

        # 处理数据
        count_q = 0
        with open(output_path_q, "a", encoding="utf-8") as f:  # 使用追加模式 'a'
            for item in tqdm(data, desc="Processing items", unit="item"):
                # 如果当前数据已经处理过，则跳过
                if item['id'] in processed_ids:
                    continue
                if not item['q_entity']:
                    # print(item['id'])
                    input_str = prompt.format(
                        real_txt=item['question']
                    )
                    msg = [
                        {"role": "system", "content": "You are a helpful Knowledge Graph assistant."},
                        {"role": "user", "content": input_str}
                    ]
                    response = local_llm.generate_text(msg, max_new_tokens=1024)
                    output_str = extract_unique_values(parse_json_response(response))
                    item['q_entity_process1'] = output_str
                    count_q += 1
                    # 写入处理后的条目，不添加未处理的数据
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                    f.flush()
        print(f"处理完成，共处理 {count_q} 条数据")

        count_a = 0
        with open(output_path_a, "a", encoding="utf-8") as f:  # 使用追加模式 'a'
            for item in tqdm(data, desc="Processing items", unit="item"):
                # 如果当前数据已经处理过，则跳过
                if item['id'] in processed_ids_a:
                    continue
                if not item['a_entity']:
                    # print(item['id'])
                    input_str = prompt.format(
                        real_txt=item['answer']
                    )
                    msg = [
                        {"role": "system", "content": "You are a helpful Knowledge Graph assistant."},
                        {"role": "user", "content": input_str}
                    ]
                    response = local_llm.generate_text(msg, max_new_tokens=1024)
                    output_str = extract_unique_values(parse_json_response(response))
                    item['a_entity_process1'] = output_str
                    count_a += 1
                    # 写入处理后的条目，不添加未处理的数据
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                    f.flush()
        print(f"处理完成，共处理 {count_a} 条数据")
