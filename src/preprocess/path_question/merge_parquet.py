import pyarrow as pa
import pyarrow.parquet as pq

# 获取所有parquet文件路径
parquet_files = [
    "/home/lx/data_kgqa/dataset/pql2h/all.parquet",
    "/home/lx/data_kgqa/dataset/pql3h/all.parquet",
    "/home/lx/data_kgqa/dataset/pql3hm/all.parquet",
]

# 读取所有文件并合并
tables = [pq.read_table(file) for file in parquet_files]
combined_table = pa.concat_tables(tables)

# 保存合并后的文件
pq.write_table(combined_table, '/home/lx/data_kgqa/dataset/pql/all.parquet')
print("合并完成")
