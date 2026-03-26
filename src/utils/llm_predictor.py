"""
大模型推理的帮助类
@Author: Aqua Li(@ideallove)
"""
import transformers
import torch


class LLMChat:
    def __init__(self, model_name_or_path):
        self.model_path = model_name_or_path
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=True,
        )
        # self.chat_template = "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\\n' + system_message + '<</SYS>>\\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + content.strip() + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' '  + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}"
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            trust_remote_code=True,
        )
        # self.tokenizer.chat_template=self.chat_template

        self.pipe = transformers.pipeline(
            task="text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            trust_remote_code=True,
        )
        self.terminators = [self.pipe.tokenizer.eos_token_id]
        self.maximum_token = 4096 - 100
        print("✨ 加载模型 ➡️", self.model_path)

    def generate_text(self, message, max_new_tokens=512):
        prompt = self.pipe.tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        output = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.terminators,
            # pad_token_id=self.tokenizer.eos_token_id,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            return_full_text=False,
        )
        # return output[0]["generated_text"][len(prompt):] # return_full_text=True时使用
        return output[0]['generated_text']

    def generate_text_with_temperature(self, message, max_new_tokens=512):
        prompt = self.pipe.tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
        output = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.terminators,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7,
            return_full_text=False,
        )
        return output[0]['generated_text']

    def tokenize(self, text):
        return len(self.tokenizer.tokenize(text))

    def generate_text_with_topk(self, message):
        prompt = self.tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        input_ids = self.tokenizer.encode(
            prompt,
            return_tensors="pt").to("cuda")
        outputs = self.model.generate(
            input_ids=input_ids,  # 输入的ID张量，表示要为其生成文本的初始序列
            # num_beams=3,             # Beam search的大小，即并行搜索的序列数量
            # num_return_sequences=num_beam,  # 要返回的独立序列的数量，通常与num_beams相同
            early_stopping=True,  # 是否启用早期停止，如果为True，则在所有beam都达到EOS令牌时停止
            do_sample=True,  # 是否使用采样而不是beam search，如果为True，将随机选择下一个令牌
            return_dict_in_generate=True,  # 是否以字典形式返回生成结果，如果为True，将返回一个包含各种生成信息的字典
            output_scores=True,  # 是否返回每个生成序列的分数，这些分数可以用于后续的排序或分析
            max_new_tokens=100,  # 生成序列的最大新令牌数量，限制生成文本的长度
            # temperature=None,
            top_k=50,
            num_return_sequences=3,
        )
        prediction = self.tokenizer.batch_decode(
            outputs.sequences[:, input_ids.shape[1]:],
            skip_special_tokens=True,
        )
        print(prediction)

    def generate_text_pipe_beam(self, message, num_beams=3):
        """
        生成文本，使用管道和beam search，默认生成3个输出序列，使用3个beam
        :param message: 输入的消息
        :param num_beams: beam search的大小
        :return: 包含生成的序列、原始分数和归一化分数
        """
        try:
            prompt = self.pipe.tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            outputs = self.pipe(
                prompt,
                max_new_tokens=100,
                eos_token_id=self.terminators,
                do_sample=False,
                temperature=None,
                top_p=None,
                num_return_sequences=num_beams,
                num_beams=num_beams,
                return_full_text=False,
            )
            predictions = [output['generated_text'] for output in outputs]
            return_dict = {
                "paths": predictions,
                "prompt": prompt,
            }
            return return_dict
        except Exception as e:
            print(f"An error occurred during text generation: {e}")
            return None

    def generate_text_with_beam(self, message, num_beam=3, do_sample=False, max_new_tokens=100):
        prompt = self.tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        input_ids = self.tokenizer.encode(
            prompt,
            return_tensors="pt").to("cuda")
        output = self.model.generate(
            input_ids=input_ids,  # 输入的ID张量，表示要为其生成文本的初始序列
            num_beams=num_beam,  # Beam search的大小，即并行搜索的序列数量
            num_return_sequences=num_beam,  # 要返回的独立序列的数量，通常与num_beams相同
            early_stopping=False,  # 是否启用早期停止，如果为True，则在所有beam都达到EOS令牌时停止
            do_sample=do_sample,  # 是否使用采样而不是beam search，如果为True，将随机选择下一个令牌
            return_dict_in_generate=True,  # 是否以字典形式返回生成结果，如果为True，将返回一个包含各种生成信息的字典
            output_scores=True,  # 是否返回每个生成序列的分数，这些分数可以用于后续的排序或分析
            max_new_tokens=max_new_tokens,  # 生成序列的最大新令牌数量，限制生成文本的长度
            temperature=None,
            top_p=None,
            top_k=None,
        )
        # print("✨ Generate output ⬇️")
        # print(output)
        # print("✨ Generate output ⬆️")
        # 使用 tokenizer.batch_decode 解码生成的序列
        prediction = self.tokenizer.batch_decode(
            # output.sequences 是模型生成的完整序列，其中包含输入的 prompt 和生成的文本
            # 只关心生成的文本部分，因此从 input_ids.shape[1] 开始进行切片
            # output.sequences[:, input_ids.shape[1]:],
            output.sequences[:, input_ids.shape[1]:],
            # skip_special_tokens=True 表示在解码时跳过特殊的控制标记（如 <s>, </s>, <pad> 等）
            skip_special_tokens=True,
        )
        # print("✨ prediction ⬇️")
        # print(prediction)
        # print("✨ prediction ⬆️")
        # 对每个生成的序列进行清理，去除首尾空格
        prediction = [p.strip() for p in prediction]
        # 如果使用了多个beam，则获取分数和归一化分数
        if num_beam > 1:
            scores = output.sequences_scores.tolist()  # 获取原始分数
            norm_scores = torch.softmax(output.sequences_scores, dim=0).tolist()  # 获取归一化分数
        else:
            # 如果只使用了单个beam，则设置分数为1（或默认值）
            scores = [1]
            norm_scores = [1]
        # 返回包含生成的序列、原始分数和归一化分数的字典
        return_dict = {
            "paths": prediction,
            "scores": scores,
            "norm_scores": norm_scores,
            "prompt": prompt,
        }
        return return_dict


class LLMChatBatch:
    def __init__(self, model_name_or_path):
        self.model_path = model_name_or_path
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=True,
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            use_fast=False,
            trust_remote_code=True,
        )
        self.pipe = transformers.pipeline(
            task="text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            trust_remote_code=True,
            batch_size=4  # 设置批处理大小
        )
        self.terminators = [self.pipe.tokenizer.eos_token_id]
        self.maximum_token = 4096 - 100

    def generate_text(self, conversations):
        prompts = [self._build_prompt(conversation) for conversation in conversations]

        outputs = self.pipe(
            prompts,
            max_new_tokens=512,
            eos_token_id=self.terminators,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            return_full_text=False,
        )

        # print(outputs)

        return [output[0]['generated_text'] for output in outputs]

    def _build_prompt(self, conversation):
        return self.pipe.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )

    def tokenize(self, text):
        return len(self.tokenizer.tokenize(text))


class LLMChat2:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
            token=True,
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=self.model_path,
            use_fast=False,
            trust_remote_code=True,
        )
        self.pipe = transformers.pipeline(
            task="text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            # device='cuda',
            device_map="auto",
            trust_remote_code=True,
        )

    def generate_text(self, message):
        prompt = message
        output = self.pipe(
            prompt,
            max_new_tokens=512,
            # do_sample=False,
            # temperature=None,
            # top_p=None,
            return_full_text=False,
        )
        # return output[0]["generated_text"][len(prompt):] # return_full_text=True时使用
        return output[0]['generated_text']

    def generate_text_pipe_beam(self, message, num_beam=3, do_sample=False, max_new_tokens=512):
        prompt = message
        input_ids = self.tokenizer.encode(
            message,
            return_tensors="pt").to("cuda")
        output = self.model.generate(
            input_ids=input_ids,  # 输入的ID张量，表示要为其生成文本的初始序列
            num_beams=num_beam,  # Beam search的大小，即并行搜索的序列数量
            num_return_sequences=num_beam,  # 要返回的独立序列的数量，通常与num_beams相同
            early_stopping=False,  # 是否启用早期停止，如果为True，则在所有beam都达到EOS令牌时停止
            do_sample=do_sample,  # 是否使用采样而不是beam search，如果为True，将随机选择下一个令牌
            return_dict_in_generate=True,  # 是否以字典形式返回生成结果，如果为True，将返回一个包含各种生成信息的字典
            output_scores=True,  # 是否返回每个生成序列的分数，这些分数可以用于后续的排序或分析
            max_new_tokens=max_new_tokens,  # 生成序列的最大新令牌数量，限制生成文本的长度
            temperature=None,
            top_p=None,
        )
        # print("✨ Generate output ⬇️")
        # print(output)
        # print("✨ Generate output ⬆️")
        # 使用 tokenizer.batch_decode 解码生成的序列
        prediction = self.tokenizer.batch_decode(
            # output.sequences 是模型生成的完整序列，其中包含输入的 prompt 和生成的文本
            # 只关心生成的文本部分，因此从 input_ids.shape[1] 开始进行切片
            # output.sequences[:, input_ids.shape[1]:],
            output.sequences[:, input_ids.shape[1]:],
            # skip_special_tokens=True 表示在解码时跳过特殊的控制标记（如 <s>, </s>, <pad> 等）
            skip_special_tokens=True
        )
        # 对每个生成的序列进行清理，去除首尾空格
        prediction = [p.strip() for p in prediction]
        # 如果使用了多个beam，则获取分数和归一化分数
        if num_beam > 1:
            scores = output.sequences_scores.tolist()  # 获取原始分数
            norm_scores = torch.softmax(output.sequences_scores, dim=0).tolist()  # 获取归一化分数
        else:
            # 如果只使用了单个beam，则设置分数为1（或默认值）
            scores = [1]
            norm_scores = [1]
        # 返回包含生成的序列、原始分数和归一化分数的字典
        return_dict = {
            "paths": prediction,
            "scores": scores,
            "norm_scores": norm_scores,
            "prompt": prompt,
        }
        return return_dict


if __name__ == "__main__":
    # model_path = "/home/lx/models/Phi-3-small-8k-instruct"
    # model_path = "/home/lx/models/Llama-2-7b-chat-hf"
    # model_path = "/home/lx/models/rog_240529_merged"
    # model_path = "/home/lx/models/RoG"
    # model_path = "/home/lx/models/rog_llama3.1_240802_merged"
    # model_path = "/home/lx/models/rog_qwen2_240704_merged"
    model_path = "/home/lx/models/rog_med_llama3.1_241120_merged"
    generator = LLMChat(model_path)
    messages = [
        {
            "role": "system",
            "content": ""
        },
        {
            "role": "user",
            "content": "Please generate a valid relation path that can be helpful for answering the following question: \nA patient with congestive heart failure with viral myocarditis due to coxsackievirus infection presents to a local hospital for treatment and then returns home. Which of the following cardiac conditions are the most likely long-term consequence of the patient’s clinical presentation and hospitalization?"
            # "content": "Based on the reasoning paths with their respective scores, where a higher score indicates a better choice, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list.\n\nReasoning Paths:\nCentral America -> common.topic.notable_types -> Region (0.610)\nCentral America -> location.location.containedby -> Gran Colombia (0.095)\nCentral America -> location.location.containedby -> Guatemala (0.139)\nCentral America -> location.location.containedby -> El Salvador (0.135)\nCentral America -> location.location.contains -> Honduras (0.780)\nCentral America -> location.location.contains -> La Amistad International Park (0.689)\nCentral America -> location.location.contains -> Costa Rica (0.471)\nCentral America -> location.location.contains -> Belize (0.655)\nCentral America -> location.location.contains -> Panama (0.572)\nCentral America -> location.location.contains -> Americas (0.282)\nCentral America -> location.location.contains -> Condominios Panorama Life Torre I (1.003)\nAlta Verapaz Department -> common.topic.notable_types -> Administrative Division (0.423)\nAlta Verapaz Department -> location.location.containedby -> Santa Cruz Verapaz (0.091)\nAlta Verapaz Department -> location.location.containedby -> Cob\u00e1n (0.084)\nAlta Verapaz Department -> location.location.contains -> Chisec (1.660)\nAlta Verapaz Department -> location.location.contains -> Panz\u00f3s (0.803)\nAlta Verapaz Department -> location.location.contains -> Santa Catalina la Tinta (1.196)\nAlta Verapaz Department -> location.location.contains -> San Agust\u00edn Lanqu\u00edn (0.869)\nAlta Verapaz Department -> location.location.contains -> Santa Mar\u00eda Cahab\u00f3n (0.853)\nAlta Verapaz Department -> location.location.contains -> Raxruha (0.753)\nAlta Verapaz Department -> location.location.contains -> Senah\u00fa (0.808)\nAlta Verapaz Department -> location.location.contains -> San Pedro Carch\u00e1 (1.328)\n\nQuestion:\nWhich nation has the Alta Verapaz Department and is in Central America?"
            # "content": "Based on the reasoning paths with their respective scores, where a higher score indicates a better choice, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list.\n\nReasoning Paths:\nDarth Vader -> film.performance.character -> m.04m6bsf -> film.performance.actor -> Matt Lanter (1.267), Darth Vader -> film.performance.character -> m.02nv74t -> film.performance.actor -> James Earl Jones (0.587)', 'Darth Vader -> film.performance.character -> m.0j7zstf -> film.performance.actor -> James Earl Jones (0.663)', 'Darth Vader -> film.performance.character -> m.0235q84 -> film.performance.actor -> David Prowse (0.766)', 'Darth Vader -> film.performance.character -> m.04htxl0 -> film.performance.actor -> James Earl Jones (0.657)', 'Darth Vader -> film.performance.character -> m.03jr0x9 -> film.performance.actor -> James Earl Jones (0.529)', 'Darth Vader -> film.performance.character -> m.0113l35j -> film.performance.actor -> Michael Fox (0.914)', 'Darth Vader -> film.film_character.portrayed_in_films -> m.02nwtmz -> film.performance.actor -> James Earl Jones (1.641)', 'Darth Vader -> film.film_character.portrayed_in_films -> m.02sg5ry -> film.performance.actor -> Hayden Christensen (1.774)', 'Darth Vader -> film.film_character.portrayed_in_films -> m.0z7bw_q -> film.performance.actor -> Jesse Todd (1.752)', 'Darth Vader -> film.film_character.portrayed_in_films -> m.0y5kksv -> film.performance.actor -> Zac Efron (1.574)', 'Darth Vader -> film.film_character.portrayed_in_films -> m.02nwtmm -> film.performance.actor -> James Earl Jones (1.076)', 'Darth Vader -> film.film_character.portrayed_in_films -> m.010wvb1d -> film.performance.actor -> Abraham Benrubi (1.296)\n\nQuestion:\nwho is governor of ohio 2011?"
            # "content": """who did jackie robinson first play for"""
        }
    ]
    # generated_text = generator.generate_text(message=messages)
    generated_text = generator.generate_text_with_beam(message=messages)
    print(generated_text)

    # CUDA_VISIBLE_DEVICES=1 python src/eval/llm_predictor.py

    # chat = LLMChatBatch(model_name_or_path=model_path)
    #
    # conversations = [
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    #     [
    #         {"role": "system", "content": ""},
    #         {
    #             "role": "user",
    #             "content": "Please generate a valid relation path that can be helpful for answering the following question: \nwhat countries are part of the uk?"
    #         }
    #     ],
    # ]
    #
    # results = chat.generate_text(conversations)
    # for result in results:
    #     print(result)
