# 定义 ground_paths 和 predicted_paths
ground_paths = [
    ["may_contraindicate", "may_cause", "may_cause"],
    ["may_treat", "may_treat"],
    ["is_a_risk_factor_of", "may_cause", "may_treat"],
    ["belongs_to_the_category_of", "is_a_category", "is_a_category", "belongs_to_the_category_of"],
    ["may_cause", "may_treat"],
    ["may_contraindicate", "may_treat", "may_treat"],
    ["is_a_risk_factor_of", "may_cause", "may_cause"],
    ["may_cause", "may_cause"],
    ["may_treat", "may_treat", "may_cause"],
    ["may_contraindicate", "belongs_to_the_category_of", "belongs_to_the_category_of"],
    ["belongs_to_the_category_of", "belongs_to_the_category_of"],
    ["may_treat", "may_cause", "may_cause"],
    ["may_cause", "may_cause", "may_treat"],
    ["may_treat", "belongs_to_the_category_of", "belongs_to_the_category_of"],
    ["may_treat", "may_treat", "may_treat"],
    ["is_associated_with", "may_treat"],
    ["is_a_risk_factor_of", "may_treat"]
]

predicted_paths = [
    ["belongs_to_the_category_of", "belongs_to_the_category_of", "may_treat"],
    ["belongs_to_the_category_of", "belongs_to_the_category_of", "may_cause"]
]

# 转换为集合（集合中的元素必须是不可变类型，因此需要转换为元组）
ground_paths_set = set(tuple(path) for path in ground_paths)
predicted_paths_set = set(tuple(path) for path in predicted_paths)

# 找出交集
common_paths = ground_paths_set & predicted_paths_set

# 输出结果
print("共同项:", [list(path) for path in common_paths])
print(len(common_paths), "个共同项")
