import json
import re

from openai import OpenAI

from common_utils.llm.config_loader import config_data


class OpenAIClient:
    """
    OpenAI API 客户端
    """

    def __init__(
            self,
            api_key: str = None,
            base_url: str = None,
            model_name: str = None
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
        self.tokenizer = None

    @classmethod
    def new_from_config(cls):
        """
        从配置文件初始化 OpenAIClient 的实例
        """
        return cls(
            api_key=config_data['llm']['api_key'],
            base_url=config_data['llm']['base_url'],
            model_name=config_data['llm']['model_name']
        )

    @classmethod
    def from_config_with_model_name(cls, model_name: str):
        """
        从配置文件初始化 OpenAIClient 的实例
        """
        return cls(
            api_key=config_data['llm']['api_key'],
            base_url=config_data['llm']['base_url'],
            model_name=model_name
        )

    def simple_chat(self, question: str, use_stream: bool = False):
        messages = [{"role": "user", "content": question}]
        llm_response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=use_stream,
        )
        if llm_response:
            if use_stream:
                result = ""
                for chunk in llm_response:
                    result += chunk
                return result
            else:
                return llm_response.choices[0].message.content

    def simple_chat_json(self, question: str, use_stream: bool = False):
        """
        聊天系统，返回 JSON 格式的回复
        """
        return parse_json_response(self.simple_chat(question, use_stream))

    def system_chat(self, system_prompt: str, user_prompt: str):
        """
        聊天系统，返回回复
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            stream=False,
        ).choices[0].message.content

    def system_chat_json(self, system_prompt: str, user_prompt: str):
        """
        聊天系统，返回 JSON 格式的回复
        """
        return parse_json_response(self.system_chat(system_prompt, user_prompt))


def parse_json_response(txt):
    """
    解析 JSON 格式的响应，支持去除代码块标记，解析成功返回 Python 的字典对象，解析失败返回 None
    :param txt: JSON 格式的字符串
    :return: Python 字典对象/列表或 None
    """
    try:
        # 使用正则表达式匹配
        json_match = re.search(r'\{.*?}', txt, re.DOTALL)
        cleaned_txt = json_match.group(0) if json_match else txt
        # 尝试解析 JSON 数据
        data = json.loads(cleaned_txt)  # 将 JSON 字符串转换为 Python 字典/列表
        return data
    except json.JSONDecodeError as e:
        # 处理 JSON 格式错误
        # print(f"JSON 解析错误: {e}")
        # print(f"⚠️ 解析错误的字符串 ⬇️")
        print(f"\n{txt}")
        return txt
    except Exception as e:
        # 处理其他未知的错误
        # print(f"出现了其他错误: {e}")
        # print(f"⚠️ 解析错误的字符串 ⬇️")
        print(f"\n{txt}")
        return txt


def extract_unique_values(json_obj):
    """
    从JSON对象中提取所有值并去重

    Args:
        json_obj (dict): 输入的JSON对象

    Returns:
        list: 去重后的值列表
    """
    try:
        # 创建一个空集合用于存储所有值
        unique_values = set()

        # 遍历JSON对象的所有值
        for value_list in json_obj.values():
            # 将列表中的每个值添加到集合中
            unique_values.update(value_list)

        # 将集合转换为列表并返回
        return list(unique_values)
    except Exception as e:
        return [f"error_obj", f"{e}", f"{json_obj}"]


if __name__ == '__main__':
    openai_client = OpenAIClient.new_from_config()
    response = openai_client.system_chat("你是知识图谱助手。", "你好，你是什么角色？")
    print(response)

