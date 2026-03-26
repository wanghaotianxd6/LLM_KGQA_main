import networkx as nx

def build_multigraph(graph: list) -> nx.MultiGraph:
    G = nx.MultiGraph()
    for triplet in graph:
        h, r, t = triplet
        G.add_edge(h, t, relation=r.strip())
    return G

# 创建一个多重图
graph_list = [
    (1, 'friend', 2),
    (1, 'colleague', 2),
    (2, 'sibling', 3),
]

G = build_multigraph(graph_list)

# 打印多重图中的边和它们的属性
for edge in G.edges(data=True):
    print(edge)

# 检查实体1和实体2之间是否有多个关系
relations_between_1_and_2 = []
for h, t, key, data in G.edges(data=True, keys=True):
    if h == 1 and t == 2:
        relations_between_1_and_2.append(data['relation'])

print(f"Relations between 1 and 2: {relations_between_1_and_2}")
