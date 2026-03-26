"""
检查tokenizer类型的帮助类
@Author: Aqua Li(@ideallove)
"""
import transformers
import os

model_name_or_path = "/home/lx/models/kgqa-llama-3.1-8B-250328-merged"
print(f"模型路径: {model_name_or_path}")
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
print(f"Tokenizer类型: {type(tokenizer)}")  # 应该显示PreTrainedTokenizer类型

model_name_or_path = "/home/lx/models/rog_llama3.1_240802_merged"
print(f"模型路径: {model_name_or_path}")
tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
print(f"Tokenizer类型: {type(tokenizer)}")  # 应该显示PreTrainedTokenizer类型

# # 检查第一个模型路径是否存在
# print(os.path.exists("/home/lx/models/kgqa-llama-3.1-8B-250328-merged"))
# # 检查该目录下是否有tokenizer文件
# print(os.listdir("/home/lx/models/kgqa-llama-3.1-8B-250328-merged"))
# # 检查第2个模型路径是否存在
# print(os.path.exists("/home/lx/models/rog_llama3.1_240802_merged"))
# # 检查该目录下是否有tokenizer文件
# print(os.listdir("/home/lx/models/rog_llama3.1_240802_merged"))
