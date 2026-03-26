import json
import os

from tqdm import tqdm

from common_utils.llm.native_llm import parse_json_response, extract_unique_values
from common_utils.llm.prompt_loader import load_prompt
from src.utils.util_file import load_jsonl
from src.utils.util_model import load_embedding_model
from src.common.util_llm_predict import LLMChat


def fix_single():
    # 加载模型
    local_llm = LLMChat("/home/lx/models/Meta-Llama-3.1-8B-Instruct")
    # 加载提示词
    prompt = load_prompt(os.path.join(os.path.dirname(__file__), 'txt2ner_en_zero_shot.txt'))
    input_str = prompt.format(
        real_txt="A 55-year-old gentleman has been working in a sand blasting factory for over 25 years. He presents to his primary care physician with what he describes as increasing shortness of breath. PFTs are performed describing a restrictive lung process. Which of the following has most likely been the long-term mechanism of his disease development?"
    )
    msg = [
        {"role": "system", "content": "You are a helpful Knowledge Graph assistant."},
        {"role": "user", "content": input_str}
    ]
    response = local_llm.generate_text_with_temperature(msg, max_new_tokens=1024)
    output_str = extract_unique_values(parse_json_response(response))
    # print输出时改为双引号
    # 使用 json.dumps 输出带双引号的字符串
    print(json.dumps(output_str, ensure_ascii=False))

def check_error_obj():
    # 加载模型
    local_llm = LLMChat("/home/lx/models/Meta-Llama-3.1-8B-Instruct")
    # 加载embedding模型
    emb_model = load_embedding_model("/home/lx/models/all-mpnet-base-v2")
    # 加载提示词
    prompt = load_prompt(os.path.join(os.path.dirname(__file__), 'txt2ner_en_zero_shot.txt'))
    # 加载数据集
    split_list = ['train', 'validation', 'test']
    for split in split_list:
        print(f"正在处理 {split} 数据集")
        output_path_q = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_q1.jsonl"
        output_path_a = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_a1.jsonl"

        # 加载输入数据
        data_q = load_jsonl(output_path_q)
        data_a = load_jsonl(output_path_a)

        # 处理数据
        count_q = 0
        with open(output_path_q, "a", encoding="utf-8") as f:  # 使用追加模式 'a'
            for item in tqdm(data_q, desc="Processing items", unit="item"):
                if "error_obj" in item['q_entity_process1']:
                    # 如果 item['q_entity_process1'] 中包含 "error_obj"，就执行这里的代码
                    # print("q_entity_process1 中包含 error_obj")
                    count_q += 1
        print(f"处理完成，共处理 {count_q} 条数据")

        count_a = 0
        with open(output_path_a, "a", encoding="utf-8") as f:  # 使用追加模式 'a'
            for item in tqdm(data_a, desc="Processing items", unit="item"):
                if "error_obj" in item['a_entity_process1']:
                    # 如果 item['a_entity_process1'] 中包含 "error_obj"，就执行这里的代码
                    # print("a_entity_process1 中包含 error_obj")
                    count_a += 1
        print(f"处理完成，共处理 {count_a} 条数据")


def fix_error_obj():
    # 加载模型
    local_llm = LLMChat("/home/lx/models/Meta-Llama-3.1-8B-Instruct")
    # 加载embedding模型
    emb_model = load_embedding_model("/home/lx/models/all-mpnet-base-v2")
    # 加载提示词
    prompt = load_prompt(os.path.join(os.path.dirname(__file__), 'txt2ner_en_zero_shot.txt'))
    # 加载数据集
    split_list = ['train', 'validation', 'test']
    for split in split_list:
        print(f"正在处理 {split} 数据集")
        output_path_q = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_q1.jsonl"
        output_path_a = f"/home/lx/datasets2025/medkgqa/qa_data_clean/process/{split}_a1.jsonl"

        # 加载输入数据
        data_q = load_jsonl(output_path_q)
        data_a = load_jsonl(output_path_a)

        # 处理数据
        count_q = 0
        with open(output_path_q, "w", encoding="utf-8") as f:
            for item in tqdm(data_q, desc="Processing items", unit="item"):
                if "error_obj" in item['q_entity_process1']:
                    # 如果 item['q_entity_process1'] 中包含 "error_obj"，就执行这里的代码
                    # print(item['id'])
                    input_str = prompt.format(
                        real_txt=item['question']
                    )
                    msg = [
                        {"role": "system", "content": "You are a helpful Knowledge Graph assistant."},
                        {"role": "user", "content": input_str}
                    ]
                    response = local_llm.generate_text_with_temperature(msg, max_new_tokens=1024)
                    output_str = extract_unique_values(parse_json_response(response))
                    item['q_entity_process1'] = output_str
                    count_q += 1
                    # 写入处理后的条目，不添加未处理的数据
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                else:
                    # 如果 item['q_entity_process1'] 中不包含 "error_obj"，就执行这里的代码
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')    # 直接写入原始数据
                f.flush()
        print(f"处理完成，共处理 {count_q} 条数据")

        count_a = 0
        with open(output_path_a, "w", encoding="utf-8") as f:  # 使用追加模式 'a'
            for item in tqdm(data_a, desc="Processing items", unit="item"):
                if "error_obj" in item['a_entity_process1']:
                    # 如果 item['a_entity_process1'] 中包含 "error_obj"，就执行这里的代码
                    # print(item['id'])
                    input_str = prompt.format(
                        real_txt=item['answer']
                    )
                    msg = [
                        {"role": "system", "content": "You are a helpful Knowledge Graph assistant."},
                        {"role": "user", "content": input_str}
                    ]
                    response = local_llm.generate_text_with_temperature(msg, max_new_tokens=1024)
                    output_str = extract_unique_values(parse_json_response(response))
                    item['a_entity_process1'] = output_str
                    count_a += 1
                    # 写入处理后的条目，不添加未处理的数据
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                else:
                    # 如果 item['a_entity_process1'] 中不包含 "error_obj"，就执行这里的代码
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                f.flush()
        print(f"处理完成，共处理 {count_a} 条数据")


if __name__ == '__main__':
    fix_error_obj()