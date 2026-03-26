import os

from common_utils.llm.native_llm import OpenAIClient, extract_unique_values
from common_utils.llm.prompt_loader import load_prompt

openai_client = OpenAIClient.new_from_config()

prompt = load_prompt(os.path.join(os.path.dirname(__file__), 'txt2ner_chs_zero_shot.txt'))

question = prompt.format(
    real_txt="宝宝20个月,上周六发烧38.6度,去检查嗓子红肿,一直吃小儿金翘颗粒,周一周二都不烧了,周三可能着凉了,开始流鼻涕,咳嗽,周三做了血常规,没有白细胞,周四连续去医院检查,都说肺部没事,就是嗓子发炎＋普通感冒,让继续吃小儿金翘颗粒,如果发烧再吃克林或者头孢。昨天晚上可能是有痰喘不过来气,一晚上基本上10分钟哭醒一次,早上起来又开始低烧。现在睡觉总哭醒,用不用换药,换什么药？也吃咳嗽糖浆了,有没有止咳去趟效果好点的？（男,20个月） 去检查三次,肺部都没事,连支气管炎都没说,昨天晚上刚查的,就说是感冒,或者是嗓子发炎引起的咳嗽 吃的药有没有效果好的"
)

print(question)

response = openai_client.simple_chat_json(question)

print(response)

list_entities = extract_unique_values(response)

print(list_entities)
