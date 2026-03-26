"""
大模型API调用的帮助类
@Author: Aqua Li(@ideallove)
"""
from openai import OpenAI

base_url = "https://api.deepseek.com"
api_key = "sk-11d0876778d84e30aa332d3805830c81"

# base_url = "https://api.vveai.com/v1"
# api_key = "sk-RNejwoXKrx10d3DD78E2Bc84A9A84461B97eD154B9D5EaFf"
client = OpenAI(api_key=api_key, base_url=base_url)


def simple_chat(question="Who are you", use_stream=False):
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": question},
    ]
    response = client.chat.completions.create(
        model="deepseek-chat",    # "qwen2-instruct" vllm命令行可以不填，xinf需要填模型名称
        messages=messages,
        stream=use_stream,
        # max_tokens=512,
        # temperature=None,
        # top_p=None,
    )
    if response:
        if use_stream:
            result = ""
            for chunk in response:
                result += chunk
            return result
        else:
            return response.choices[0].message.content
    else:
        print("Error:", response.status_code)
        return None


if __name__ == "__main__":
    response = simple_chat()
    print(response)
    # test_data = {
    #     "question": "What is the capital of France?",
    #     "answer": "Paris",
    #     "id": "1",
    #     "ground_paths": [],
    #     "predicted_paths": []
    # }
    # processed_list = []
    # input_builder = None  # 替换为实际的input_builder实例
    # print(prediction_with_api(test_data, processed_list, input_builder))