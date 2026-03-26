predicted_paths = [
    [],
    ['location.location.contains', 'location.location.time_zones'],
    ['time.time_zone.locations_in_this_time_zone']
]
# 提取每个内部列表的前两个元素
rules = [path[:2] for path in predicted_paths if path]
# 根据内部列表的长度排序，从短到长
sorted_rules = sorted(rules, key=len)
print(sorted_rules)
