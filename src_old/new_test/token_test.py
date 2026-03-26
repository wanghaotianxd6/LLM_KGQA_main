from transformers import AutoTokenizer

# 加载预训练的tokenizer
# tokenizer = AutoTokenizer.from_pretrained("/home/lx/models/RoG")
# tokenizer = AutoTokenizer.from_pretrained("/home/lx/models/rog_240529_merged")
# tokenizer = AutoTokenizer.from_pretrained("/home/lx/models/Llama-2-7b-chat-hf")
# tokenizer = AutoTokenizer.from_pretrained("/home/lx/models/Mistral-7B-Instruct-v0.3")
tokenizer = AutoTokenizer.from_pretrained("/home/lx/models/Meta-Llama-3-8B-Instruct",
                                          trust_remote_code=True,  # 允许加载远程代码
                                          )


# test_str = """
# <s> [INST] Please generate a valid relation path that can be helpful for answering the following question:
# Where has the nominal gdp currency of the United States Dollar? [/INST]  <PATH> base.coinsdaily.coin_type.country <SEP> base.aareas.schema.administrative_area.administrative_area_type <SEP> base.aareas.schema.administrative_area.administrative_area_type </PATH> </s>
# """
test_str ="""{"instruction": "Based on the reasoning paths with their respective scores, where a higher score indicates a better choice, please answer the given question. Please keep the answer as simple as possible and return all the possible answers as a list.\n", "input": "Reasoning Paths:\nJohnny Depp -> award.award_honor.award_winner -> m.07ynq8l -> award.award_honor.honored_for -> Sweeney Todd: The Demon Barber of Fleet Street (1.500)\nJohnny Depp -> award.award_honor.award_winner -> m.07ynq8l -> award.award_honor.honored_for -> Sweeney Todd: The Demon Barber of Fleet Street (1.500)\nJohnny Depp -> award.award_honor.award_winner -> m.0sgklb1 -> award.award_honor.honored_for -> Dark Shadows (2.031)\nJohnny Depp -> award.award_honor.award_winner -> m.0sgklb1 -> award.award_honor.honored_for -> Dark Shadows (2.031)\nJohnny Depp -> award.award_honor.award_winner -> m.09ly995 -> award.award_honor.honored_for -> Don Juan DeMarco (1.061)\nJohnny Depp -> award.award_honor.award_winner -> m.09ly995 -> award.award_honor.honored_for -> Don Juan DeMarco (1.061)\nJohnny Depp -> award.award_honor.award_winner -> m.0nfkvxj -> award.award_honor.honored_for -> Pirates of the Caribbean: The Curse of the Black Pearl (1.371)\nJohnny Depp -> award.award_honor.award_winner -> m.0nfkvxj -> award.award_honor.honored_for -> Pirates of the Caribbean: The Curse of the Black Pearl (1.371)\nJohnny Depp -> award.award_honor.award_winner -> m.09vqfmt -> award.award_honor.honored_for -> Pirates of the Caribbean: Dead Man's Chest (1.568)\nJohnny Depp -> award.award_honor.award_winner -> m.09vqfmt -> award.award_honor.honored_for -> Pirates of the Caribbean: Dead Man's Chest (1.568)\nJohnny Depp -> award.award_honor.award_winner -> m.0b0bfzl -> award.award_honor.honored_for -> Pirates of the Caribbean: At World's End (1.459)\nJohnny Depp -> award.award_honor.award_winner -> m.0b0bfzl -> award.award_honor.honored_for -> Pirates of the Caribbean: At World's End (1.459)\nJohnny Depp -> award.award_honor.award_winner -> m.09vqfmm -> award.award_honor.honored_for -> Pirates of the Caribbean: At World's End (1.234)\nJohnny Depp -> award.award_honor.award_winner -> m.09vqfmm -> award.award_honor.honored_for -> Pirates of the Caribbean: At World's End (1.234)\nJohnny Depp -> award.award_winner.awards_won -> m.0nftjb1 -> award.award_honor.honored_for -> Alice in Wonderland (4.126)\nJohnny Depp -> award.award_winner.awards_won -> m.0nftjb1 -> award.award_honor.honored_for -> Alice in Wonderland (4.126)\nJohnny Depp -> award.award_winner.awards_won -> m.0b0bqf_ -> award.award_honor.honored_for -> Pirates of the Caribbean: The Curse of the Black Pearl (3.175)\nJohnny Depp -> award.award_winner.awards_won -> m.0b0bqf_ -> award.award_honor.honored_for -> Pirates of the Caribbean: The Curse of the Black Pearl (3.175)\nJohnny Depp -> award.award_winner.awards_won -> m.0nfkwqj -> award.award_honor.honored_for -> Pirates of the Caribbean: Dead Man's Chest (2.653)\nJohnny Depp -> award.award_winner.awards_won -> m.0nfkwqj -> award.award_honor.honored_for -> Pirates of the Caribbean: Dead Man's Chest (2.653)\nJohnny Depp -> award.award_winner.awards_won -> m.0gm04v3 -> award.award_honor.honored_for -> Charlie and the Chocolate Factory (2.307)\nJohnny Depp -> award.award_winner.awards_won -> m.0gm04v3 -> award.award_honor.honored_for -> Charlie and the Chocolate Factory (2.307)\nJohnny Depp -> award.award_winner.awards_won -> m.0n7xlkn -> award.award_honor.honored_for -> Pirates of the Caribbean: The Curse of the Black Pearl (3.006)\nJohnny Depp -> award.award_winner.awards_won -> m.0n7xlkn -> award.award_honor.honored_for -> Pirates of the Caribbean: The Curse of the Black Pearl (3.006)\nJohnny Depp -> award.award_winner.awards_won -> m.0yyv9zg -> award.award_honor.honored_for -> The Tourist (3.066)\nJohnny Depp -> award.award_winner.awards_won -> m.0yyv9zg -> award.award_honor.honored_for -> The Tourist (3.066)\nJohnny Depp -> award.award_winner.awards_won -> m.0y86vy3 -> award.award_honor.honored_for -> Pirates of the Caribbean: On Stranger Tides (2.444)\n\nQuestion:\nwhat movies does johnny depp play in?", "output": "Pirates of the Caribbean: On Stranger Tides\nThe Imaginarium of Doctor Parnassus\nSonic the Hedgehog\nInto the Woods\nJack and Jill\nEdward Scissorhands\n21 Jump Street\nShantaram\nPublic Enemies\nL.A. Without a Map\nPirates of the Caribbean: Dead Men Tell No Tales\nThe Tourist\nDonnie Brasco\nWhen You're Strange\nTusk\nSweeney Todd: The Demon Barber of Fleet Street\nAlice in Wonderland: Through the Looking Glass\nHappily Ever After\nThe Source\nBenny & Joon\nRango\nWild Roses, Tender Roses\nPirates of the Caribbean: The Curse of the Black Pearl\nSecret Window\nDon Juan DeMarco\nThe Rum Diary\nFinding Neverland\nWhat's Eating Gilbert Grape\nEd Wood\nDivine Rapture\nChocolat\nThe Devil, the Sinner, and His Journey\nDead Man\nA Nightmare on Elm Street\nCorpse Bride\nSleepy Hollow\nThe Ninth Gate\nDeep Sea 3D\nTranscendence\nNick of Time\nAlice in Wonderland\nCharlie and the Chocolate Factory\nPlatoon\nThe Libertine\nBlack Mass\nThe Lone Ranger\nOnce Upon a Time in Mexico\nCry-Baby\nThe Brave\nBefore Night Falls\nFear and Loathing in Las Vegas\nSlow Burn\nDark Shadows\nArizona Dream\nPirates of the Caribbean: At World's End\nCannes Man\nFreddy's Dead: The Final Nightmare\nYoga Hosers\nPrivate Resort\nLondon Fields\nMortdecai\nFrom Hell\nThe Astronaut's Wife\nPirates of the Caribbean: Dead Man's Chest\nBlow\nThe Man Who Cried"}"""
# Tokenize the input string
tokens = tokenizer.tokenize(test_str)
# print("Tokens:\n", tokens)
print("test_str length:\n", len(test_str))
print("Tokens length:\n", len(tokens))

# Convert tokens to IDs
ids = tokenizer.convert_tokens_to_ids(tokens)
# print("Token IDs:\n", ids)


# 查看当前的 pad token
current_pad_token = tokenizer.pad_token
print(f"Current pad token: {current_pad_token}")

# 查看当前的 special tokens
current_special_tokens = tokenizer.all_special_tokens
print(f"Current special tokens: {current_special_tokens}")

# 打印原始token对应的id
test_token1 = '<s>'
test_token2 = '</s>'
print(f"Original token id for '{test_token1}': {tokenizer.convert_tokens_to_ids([test_token1])}")
print(f"Original token id for '{test_token2}': {tokenizer.convert_tokens_to_ids([test_token2])}")

token1 = '<|reserved_special_token_0|>'
token2 = '<|reserved_special_token_1|>'
token3 = '<|reserved_special_token_2|>'
token4 = '<|reserved_special_token_3|>'
print(f"Original token id for '{token1}': {tokenizer.convert_tokens_to_ids([token1])}")
print(f"Original token id for '{token2}': {tokenizer.convert_tokens_to_ids([token2])}")
print(f"Original token id for '{token3}': {tokenizer.convert_tokens_to_ids([token3])}")
print(f"Original token id for '{token4}': {tokenizer.convert_tokens_to_ids([token4])}")

new_token1 = '<PATH>'
new_token2 = '</PATH>'
new_token3 = '<SEP>'
new_token4 = '<PAD>'
print(f"Original token id for '{new_token1}': {tokenizer.convert_tokens_to_ids([new_token1])}")
print(f"Original token id for '{new_token2}': {tokenizer.convert_tokens_to_ids([new_token2])}")
print(f"Original token id for '{new_token3}': {tokenizer.convert_tokens_to_ids([new_token3])}")
print(f"Original token id for '{new_token4}': {tokenizer.convert_tokens_to_ids([new_token4])}")

# 修改tokenizer的词典，将'token'对应的id修改为<PATH>
# tokenizer.vocab[token1] = tokenizer.vocab["<PATH>"]
# tokenizer.ids_to_tokens[tokenizer.vocab["<PATH>"]] = "hello"
#
# # 打印修改后的token对应的id
# print(f"Modified token id for 'hello': {tokenizer.convert_tokens_to_ids(['hello'])}")
#
# # 测试tokenizer
# print(tokenizer.tokenize("hello world"))
# print(tokenizer.convert_tokens_to_ids(["hello", "world"]))
# print(tokenizer.convert_ids_to_tokens(tokenizer.convert_tokens_to_ids(["hello", "world"])))
