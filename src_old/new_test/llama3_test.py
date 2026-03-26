import transformers
import torch

model_id = "/home/lx/models/Meta-Llama-3.1-8B-Instruct"

pipeline = transformers.pipeline(
    "text-generation",
    model=model_id,
    model_kwargs={"torch_dtype": torch.float16},
    device_map="auto",
)

messages = [
    # {"role": "system", "content": ""},
    {"role": "user", "content": "Who are you?"},
    {"role": "assistant", "content": "I am a language model assistant."},
    {"role": "user", "content": "What is your name?"},
]

prompt = pipeline.tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    # chat_template=chat_template
)

terminators = [
    pipeline.tokenizer.eos_token_id,
    pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
]

outputs = pipeline(
    prompt,
    max_new_tokens=256,
    eos_token_id=terminators,
    do_sample=True,
    temperature=0.6,
    top_p=0.9,
)

print("✨ Log - prompt ⬇️")
print(prompt)
print("✨ Log - response 1 ⬇️")
print(outputs[0]["generated_text"])
print("✨ Log - response 2 ⬇️")
print(outputs[0]["generated_text"][len(prompt):])
