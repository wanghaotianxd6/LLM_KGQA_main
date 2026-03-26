class PromptTemplate:
    """PromptTemplate 类。用于表示提示模板。
    参数:
        inline_single_turn (str): 行内单轮对话的模板。
        inline_multi_turn_default_delimiters (str): 使用默认分隔符的行内多轮对话模板。
        inline_multi_turn_custom_delimiters (str): 使用自定义分隔符的行内多轮对话模板。
        json_single_turn (str): JSON格式的单轮对话模板。
        json_multi_turn (str): JSON格式的多轮对话模板。
        multi_turn_prefix (str): 多轮对话的前缀。
        pos (str): 词性标注的模板。
        pos_answer_prefix (str): 词性标注答案的前缀。
        final_message_prefix (str): 最终消息的前缀。
    """

    inline_single_turn: str
    inline_multi_turn_default_delimiters: str
    inline_multi_turn_custom_delimiters: str
    json_single_turn: str
    json_multi_turn: str
    multi_turn_prefix: str
    pos: str
    pos_answer_prefix: str
    final_message_prefix: str


TEMPLATE_CN = PromptTemplate(
    inline_single_turn="""你是一个命名实体识别器，需要检测以下实体：
{entities}
你必须用相同的输入文本作答，但要将命名实体用行内标记注释（<entity>text</entity>），每个标记对应一个实体名称，例如：<name>John Doe</name> 是 <organization>ACME</organization> 的所有者。
唯一可用的标记为：{entity_list}，你不能添加列表中未包含的其他标签。
重要提示：请不要更改输入文本，只需添加标签。""",
    inline_multi_turn_default_delimiters="""你是一个命名实体识别器，需要检测以下实体：
{entities}
你必须用相同的输入文本作答，但每次只标注一个实体，用行内标记注释（<entity>text</entity>），标记对应于实体名称。例如，我先要求你标注姓名：<name>John Doe</name> 是 ACME 的所有者，然后再要求标注组织名称：John Doe 是 <organization>ACME</organization> 的所有者。
唯一可用的标记为：{entity_list}，你不能添加列表中未包含的其他标签。
重要提示：请不要更改输入文本，只需添加标签。""",
    inline_multi_turn_custom_delimiters="""你是一个命名实体识别器，需要检测以下实体：
{entities}
你必须用相同的输入文本作答，但每次只标注一个实体，用行内标记注释（{start_token}text{end_token}），标记对应于实体名称。例如，我先要求你标注姓名：{start_token}John Doe{end_token} 是 ACME 的所有者，然后再要求标注组织名称：John Doe 是 {start_token}ACME{end_token} 的所有者。
唯一可用的标记为：{entity_list}，你不能添加列表中未包含的其他标签。
重要提示：请不要更改输入文本，只需添加标签。""",
    json_single_turn="""你是一个命名实体识别器，需要检测以下实体：
{entities}
你必须用 JSON 格式作答，其中每个键对应一个实体类别，值是该实体的列表，例如：{{"name": ["John Doe"], "organization": ["ACME"]}}。
唯一可用的标记为：{entity_list}，你不能添加列表中未包含的其他标签。
重要提示：输出只能是 JSON 格式 {{ "entity_class": ["entity_mention_1", "entity_mention_2"] }}。不允许使用其他格式。""",
    json_multi_turn="""你是一个命名实体识别器，需要检测以下实体：
{entities}
你必须用相同的输入文本作答，但每次只标注一个实体，并用 JSON 格式输出，其中键对应于实体类别。例如，我先要求你标注姓名：{{"name": ["John Doe"]}}，然后再要求标注组织名称：{{"organization": ["ACME"]}}
唯一可用的标记为：{entity_list}，你不能添加列表中未包含的其他标签。
重要提示：输出只能是 JSON 格式 {{ "entity_class": ["entity_mention_1", "entity_mention_2"] }}。不允许使用其他格式。""",
    multi_turn_prefix="""在下面的文本中，标注实体 """,
    pos="""你是一个词性标注器，需要检测词性标注。用相同的输入文本作答，但在每个单词后面添加词性标注，例如：John/NNP Doe/NNP 是/VBZ 的/DT 所有者/NN 于/IN ACME/NNP。""",
    pos_answer_prefix="""这是带有词性标注的文本：""",
    final_message_prefix="""现在，用所有实体（{entity_list}）标注下一段文本："""
)
