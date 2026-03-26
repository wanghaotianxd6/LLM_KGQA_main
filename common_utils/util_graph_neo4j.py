import time

from neo4j import GraphDatabase


class Neo4jGraphBuilder:
    def __init__(
            self,
            uri: str = "bolt://119.45.160.92:7688",
            user: str = "neo4j",
            password: str = "sport-vodka-lunar-armor-tactic-4579"
    ):
        """
        初始化 Neo4j 连接
        """
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def check_connection(self):
        """
        检查 Neo4j 连接是否正常
        """
        try:
            with self.driver.session() as session:
                result = session.run("RETURN 'Connection Successful' AS message")
                message = result.single()["message"]
                print("🚀 Neo4j Connection check:", message)
                return True
        except Exception as e:
            print(f"⚠️ Neo4j Connection failed: {e}")
            return False

    def close(self):
        """
        关闭 Neo4j 连接
        """
        self.driver.close()
        print("⬜ Neo4j Connection closed.")

    def build_graph(self, graph: list):
        """
        从列表构建图并导入到 Neo4j 中。
        """

        def create_relationship(tx, triplet):
            h, r, t = triplet
            tx.run(
                """
                MERGE (h:Node {id: $h})
                MERGE (t:Node {id: $t})
                MERGE (h)-[:RELATION {relation: $r}]->(t)
                """,
                h=h, r=r.strip(), t=t
            )

        with self.driver.session() as session:
            for triplet in graph:
                session.execute_write(create_relationship, triplet)

    def get_graph_statistics(self):
        """
        获取图数据库的统计信息。
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (n)
                RETURN count(n) AS nodes
                """
            )
            nodes = result.single()["nodes"]
            print(f"Graph has {nodes} nodes.")

    def clear_graph(self):
        """
        清空整个图数据库。
        """
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def batch_insert_triples(self, triples, batch_size=1000):
        """
        批量插入三元组数据
        :param triples: 需要插入的三元组列表 [[subject, predicate, object], ...]
        :param batch_size: 每批插入的数据大小
        """
        def insert_triples(tx, triples):
            query = """
            UNWIND $triples AS triple
            MERGE (a:Entity {name: triple[0]})
            MERGE (b:Entity {name: triple[2]})
            MERGE (a)-[:RELATION {type: triple[1]}]->(b)
            """
            tx.run(query, triples=triples)

        with self.driver.session() as session:
            for i in range(0, len(triples), batch_size):
                batch = triples[i:i + batch_size]
                session.execute_write(insert_triples, batch)

    def get_truth_paths_neo4j(self, q_entity: list, a_entity: list) -> list:
        """
        使用 Neo4j 查询所有最短路径，并返回与原函数类似的结构列表：
        每条路径返回格式为：[(u, relation, v), ...]
        其中 u, v 为节点 id，relation 为关系类型。
        """

        def find_paths(tx, h, t):
            # 在事务函数中直接执行查询
            results = tx.run(
                """
                MATCH p = allShortestPaths((h {name: $hName})-[r*..5]-(t {name: $tName}))
                RETURN p
                """,
                hName=h, tName=t
            )

            paths = []
            for record in results:
                p = record["p"]
                nodes = p.nodes
                rels = p.relationships
                tmp = []

                # 遍历路径中的节点和关系，构建 (u, relation, v) 的列表
                for i in range(len(nodes) - 1):
                    u_id = nodes[i]["name"]
                    v_id = nodes[i + 1]["name"]
                    # 这里假设关系类型存储在 'relation' 属性中
                    relation_type = rels[i]["type"]
                    tmp.append((u_id, relation_type, v_id))

                if tmp:
                    paths.append(tmp)
            return paths

        result_paths = []
        with self.driver.session() as session:
            for h in q_entity:
                for t in a_entity:
                    # 执行只读事务以查找所有最短路径
                    paths = session.execute_read(find_paths, h, t)
                    result_paths.extend(paths)

        return result_paths


if __name__ == '__main__':
    # 检查运行时间
    start_time = time.time()

    # 创建图构建器对象
    graph_builder = Neo4jGraphBuilder()
    # 检查连接
    graph_builder.check_connection()

    # # 示例数据
    # graph_path = "/home/lx/datasets2025/standard/graphs_in_list/graphs_medkgqa_list.txt"
    # graph_data = read_graph_file(graph_path)
    # # 构建图
    # graph_builder.batch_insert_triples(graph_data)
    # 获取统计信息
    # graph_builder.get_graph_statistics()

    # 示例查询
    q_entities = ["Metformin","Glibenclamide","Fatigue","Chronic lymphocytic leukaemia","Obesity","Alcohols","Thrombotic thrombocytopenic purpura","Male sex","Cerebrovascular accident","Ethanol"]
    a_entities = ["Parvovirus B19 infection"]
    paths = graph_builder.get_truth_paths_neo4j(q_entities, a_entities)
    # print(paths)
    print(len(paths))

    # 关闭连接
    graph_builder.close()

    # 检查运行时间
    end_time = time.time()
    print(f"Time cost: {end_time - start_time:.4f} seconds")
