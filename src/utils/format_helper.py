"""
格式化帮助类
@Author: Aqua Li(@ideallove)
"""


def ensure_question_format(question_str):
    """
    从问题字典中提取原始问题文本并确保其以问号结尾。
    """
    # 从问题字典中提取原始问题文本 确保问题以问号结尾
    if not question_str.endswith('?'):
        question_str += '?'  # 添加问号
    return question_str


def print_args(parsed_args):
    """
    打印所有参数及其值
    """
    max_length = max(len(parsed_args) for parsed_args in parsed_args.__dict__)
    print("✨=====输入的参数=====⬇️")
    for arg, value in parsed_args.__dict__.items():
        print(f"    {arg:<{max_length}}   :   {value} ")
    print("✨====================⬆️")
